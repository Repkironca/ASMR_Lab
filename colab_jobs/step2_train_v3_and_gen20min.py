"""Headless Colab GPU script: Train pure ear-licking LoRA v3 + generate 20-min escalating track & 60s countdown bed."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import sys
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from diffusers import StableAudioPipeline
from diffusers.models.embeddings import get_1d_rotary_pos_embed
from huggingface_hub import login
from peft import LoraConfig, PeftModel, get_peft_model
from scipy.signal import resample_poly

_WHISPER_BOILERPLATE: tuple[str, ...] = (
    "字幕志愿者", "李宗盛", "杨茜茜", "楊茜茜", "请不吝点赞", "明镜与点点",
    "明镜需要您的支持", "欢迎订阅明镜", "优优独播剧场", "YoYo Television",
    "中文字幕提供", "中文字幕", "Amara", "谢谢观看", "謝謝觀看", "感谢观看",
    "ご視聴ありがとうございました", "ご視聴ありがとう", "チャンネル登録",
    "高評価", "字幕作成", "最後までご視聴",
    "시청해 주셔서 감사합니다", "구독과 좋아요", "한글자막", "자막 제공", "MBC 뉴스",
)


def _swap_prompt_lr(prompt: str) -> str:
    if "left ear dominant" in prompt:
        return prompt.replace("left ear dominant", "right ear dominant")
    if "right ear dominant" in prompt:
        return prompt.replace("right ear dominant", "left ear dominant")
    return prompt


def _apply_tail_fade(wav: torch.Tensor, sr: int, fade_ms: float = 20.0) -> torch.Tensor:
    fade_len = min(int(sr * fade_ms / 1000.0), wav.shape[1] // 4)
    if fade_len <= 1:
        return wav
    out = wav.clone()
    t = torch.linspace(0.0, 0.5 * math.pi, fade_len, dtype=out.dtype)
    out[:, -fade_len:] *= torch.cos(t).unsqueeze(0)
    return out


def _discover_lora_targets(transformer: torch.nn.Module) -> list[str]:
    preferred_suffixes = ("to_q", "to_k", "to_v", "to_out.0", "net.0.proj", "net.2")
    targets: set[str] = set()
    for name, mod in transformer.named_modules():
        if isinstance(mod, torch.nn.Linear) and "transformer_blocks" in name:
            for suf in preferred_suffixes:
                if name.endswith(suf):
                    targets.add(suf)
    if not targets:
        for name, mod in transformer.named_modules():
            if isinstance(mod, torch.nn.Linear) and "transformer_blocks" in name:
                targets.add(name.split(".")[-1])
    return sorted(targets)


def _compute_chunk_metrics(arr: np.ndarray, sr: int) -> dict[str, float]:
    left = arr[:, 0].astype(np.float64, copy=False)
    right = arr[:, 1].astype(np.float64, copy=False)
    l_rms = math.sqrt(float(np.mean(left * left)) + 1e-12)
    r_rms = math.sqrt(float(np.mean(right * right)) + 1e-12)
    l_db = 20.0 * math.log10(l_rms + 1e-12)
    r_db = 20.0 * math.log10(r_rms + 1e-12)
    ild_mean_db = l_db - r_db
    overall_db = 20.0 * math.log10(math.sqrt(0.5 * (l_rms * l_rms + r_rms * r_rms)) + 1e-12)

    l_c = left - np.mean(left)
    r_c = right - np.mean(right)
    denom = math.sqrt(float(np.dot(l_c, l_c)) * float(np.dot(r_c, r_c)))
    lr_corr = float(max(-1.0, min(1.0, np.dot(l_c, r_c) / denom))) if denom > 1e-18 else 1.0

    win = sr
    n_win = arr.shape[0] // win
    ild_std_db = 0.0
    if n_win >= 2:
        lw = np.sqrt(np.mean(left[: n_win * win].reshape(n_win, win) ** 2, axis=1) + 1e-12)
        rw = np.sqrt(np.mean(right[: n_win * win].reshape(n_win, win) ** 2, axis=1) + 1e-12)
        act = (20.0 * np.log10(np.sqrt(0.5 * (lw**2 + rw**2)) + 1e-12)) > -55.0
        if np.any(act):
            ilds = 20.0 * np.log10((lw[act] + 1e-6) / (rw[act] + 1e-6))
            ild_std_db = float(np.std(ilds))

    return {
        "rms_db": round(overall_db, 2),
        "left_db": round(l_db, 2),
        "right_db": round(r_db, 2),
        "ild_mean_db": round(ild_mean_db, 2),
        "ild_std_db": round(ild_std_db, 2),
        "lr_corr": round(lr_corr, 4),
    }


def _prepare_16k_for_whisper(arr: np.ndarray, sr: int) -> np.ndarray:
    norm_chs: list[np.ndarray] = []
    for idx in range(min(2, arr.shape[1])):
        ch = arr[:, idx]
        ch_16k = resample_poly(ch, 160, 441).astype(np.float32) if sr == 44100 else ch.astype(np.float32)
        rms = math.sqrt(float(np.mean(ch_16k * ch_16k)) + 1e-12)
        if rms > 5e-4:
            peak = float(np.max(np.abs(ch_16k)))
            ch_16k = ch_16k / max(peak, 1e-4) * 0.75
        norm_chs.append(ch_16k)
    mix = 0.5 * (norm_chs[0] + norm_chs[1]) if len(norm_chs) >= 2 else norm_chs[0]
    return np.clip(mix, -1.0, 1.0).astype(np.float32)


_EN_BREATH_WORDS: frozenset[str] = frozenset(
    {
        "oh", "ah", "uh", "um", "mm", "hmm", "so", "okay", "ok",
        "yeah", "hey", "ooh", "aah", "huh", "shh", "whoa",
    }
)


def _is_whisper_real_speech(res: dict[str, Any]) -> tuple[bool, str]:
    full_txt = str(res.get("text", "")).strip()
    det_lang = str(res.get("language", "")).strip().lower()
    if len(full_txt) >= 40:
        raw_b = full_txt.encode("utf-8")
        if (len(raw_b) / max(len(zlib.compress(raw_b)), 1)) >= 2.1:
            return False, ""

    for seg in res.get("segments", []):
        txt = str(seg.get("text", "")).strip()
        if len(txt) < 2:
            continue
        if any(b in txt for b in _WHISPER_BOILERPLATE):
            continue
        if len(txt) >= 40:
            seg_b = txt.encode("utf-8")
            if (len(seg_b) / max(len(zlib.compress(seg_b)), 1)) >= 2.1:
                continue
        lp = float(seg.get("avg_logprob", -5.0))
        cr = float(seg.get("compression_ratio", 1.0))
        nsp = float(seg.get("no_speech_prob", 1.0))
        if nsp >= 0.78 or lp < -1.25 or cr >= 1.9:
            continue
        clean_chars = re.sub(r"[\s\W_]+", "", txt)
        if len(clean_chars) < 2:
            continue
        if len(clean_chars) >= 4 and len(set(clean_chars)) <= 3:
            continue
        if det_lang == "en" and not re.search(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", txt):
            words = re.findall(r"[a-zA-Z]+", txt.lower())
            if 1 <= len(words) <= 3 and all(w in _EN_BREATH_WORDS for w in words):
                continue
        return True, full_txt or txt
    return False, ""


def _transcribe_cjk_auto(whisper_model: Any, whisper_mod: Any, audio_16k: np.ndarray, use_fp16: bool) -> dict[str, Any]:
    res = whisper_model.transcribe(
        audio_16k,
        language=None,
        fp16=use_fp16,
        temperature=0.0,
        beam_size=2,
        condition_on_previous_text=False,
        no_speech_threshold=0.75,
        logprob_threshold=-1.2,
        verbose=False,
    )
    det_lang = str(res.get("language", "")).strip().lower()
    segs = res.get("segments") or []
    min_nsp = min((float(s.get("no_speech_prob", 1.0)) for s in segs), default=1.0)
    if det_lang not in ("zh", "ja", "ko", "en") and min_nsp < 0.78:
        mel = whisper_mod.log_mel_spectrogram(
            whisper_mod.pad_or_trim(audio_16k), n_mels=whisper_model.dims.n_mels
        ).to(whisper_model.device)
        _, probs = whisper_model.detect_language(mel)
        cjk_best = max(("zh", "ja", "ko"), key=lambda lg: float(probs.get(lg, 0.0)))
        res = whisper_model.transcribe(
            audio_16k,
            language=cjk_best,
            fp16=use_fp16,
            temperature=0.0,
            beam_size=2,
            condition_on_previous_text=False,
            no_speech_threshold=0.75,
            logprob_threshold=-1.2,
            verbose=False,
        )
    return res


def _preencode_prompts(
    pipe: StableAudioPipeline,
    prompts: list[str],
    negative_prompt: str,
    audio_end_in_s: float,
    guidance_scale: float,
    device: str,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    pipe.text_encoder.to(device).eval()
    pipe.projection_model.to(device).eval()
    do_cfg = guidance_scale > 1.0
    encoded: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    with torch.no_grad():
        s_start, s_end = pipe.encode_duration(
            0.0,
            audio_end_in_s,
            device=device,
            do_classifier_free_guidance=do_cfg,
            batch_size=1,
        )
        dur_embeds_cpu = torch.cat([s_start, s_end], dim=2).detach().cpu()
        s_st_cpu = s_start.detach().cpu()
        s_en_cpu = s_end.detach().cpu()
        for p_txt in dict.fromkeys(prompts):
            p_emb = pipe.encode_prompt(
                p_txt,
                device=device,
                do_classifier_free_guidance=do_cfg,
                negative_prompt=negative_prompt if do_cfg else None,
            ).detach().cpu()
            text_dur_cpu = torch.cat([p_emb, s_st_cpu, s_en_cpu], dim=1)
            encoded[p_txt] = (text_dur_cpu, dur_embeds_cpu)
    return encoded


def _generate_chunk(
    pipe: StableAudioPipeline,
    text_dur_embeds_cpu: torch.Tensor,
    dur_embeds_cpu: torch.Tensor,
    total_frames: int,
    overlap_frames: int,
    z_prefix: torch.Tensor | None,
    seed: int,
    num_inference_steps: int,
    guidance_scale: float,
    device: str,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> tuple[np.ndarray, torch.Tensor]:
    hop = int(pipe.vae.hop_length)
    latent_len = int(pipe.transformer.config.sample_size)
    in_channels = int(pipe.transformer.config.in_channels)
    do_cfg = guidance_scale > 1.0

    with torch.no_grad():
        text_dur_embeds = text_dur_embeds_cpu.to(device=device)
        dur_embeds = dur_embeds_cpu.to(device=device)

        pipe.scheduler.set_timesteps(num_inference_steps, device=device)
        timesteps = pipe.scheduler.timesteps

        gen = torch.Generator(device=device).manual_seed(seed)
        latents = (
            torch.randn(
                (1, in_channels, latent_len),
                generator=gen,
                device=device,
                dtype=torch.float32,
            )
            * float(pipe.scheduler.init_noise_sigma)
        )

        rotary_embedding = get_1d_rotary_pos_embed(
            pipe.rotary_embed_dim,
            latent_len + dur_embeds.shape[1],
            use_real=True,
            repeat_interleave_real=False,
        )
        if isinstance(rotary_embedding, tuple):
            rotary_embedding = tuple(r.to(device=device, dtype=amp_dtype) for r in rotary_embedding)
        else:
            rotary_embedding = rotary_embedding.to(device=device, dtype=amp_dtype)

        prefix_noise = None
        feather_mask = None
        if z_prefix is not None and overlap_frames > 0:
            z_prefix = z_prefix.to(device=device, dtype=torch.float32)
            prefix_noise = torch.randn(
                z_prefix.shape, generator=gen, device=device, dtype=torch.float32
            )
            feather_len = min(20, max(4, overlap_frames // 5))
            flat_len = overlap_frames - feather_len
            ramp = 0.5 * (1.0 + torch.cos(torch.linspace(0.0, math.pi, feather_len, device=device)))
            feather_mask = torch.cat(
                [torch.ones(flat_len, device=device), ramp]
            ).view(1, 1, overlap_frames)

        extra_kwargs = pipe.prepare_extra_step_kwargs(gen, eta=0.0)
        repaint_stop = max(0, num_inference_steps - 5)

        for i, t in enumerate(timesteps):
            if z_prefix is not None and i < repaint_stop and prefix_noise is not None and feather_mask is not None:
                sigma_i = pipe.scheduler.sigmas[i].to(device=device, dtype=torch.float32)
                noisy_prefix = z_prefix + sigma_i * prefix_noise
                latents[:, :, :overlap_frames] = (
                    feather_mask * noisy_prefix + (1.0 - feather_mask) * latents[:, :, :overlap_frames]
                )

            latent_model_input = torch.cat([latents] * 2) if do_cfg else latents
            latent_model_input = pipe.scheduler.scale_model_input(latent_model_input, t)

            with torch.amp.autocast("cuda", dtype=amp_dtype):
                noise_pred = pipe.transformer(
                    latent_model_input.to(amp_dtype),
                    t.unsqueeze(0),
                    encoder_hidden_states=text_dur_embeds.to(amp_dtype),
                    global_hidden_states=dur_embeds.to(amp_dtype),
                    rotary_embedding=rotary_embedding,
                    return_dict=False,
                )[0]

            noise_pred = noise_pred.float()
            if do_cfg:
                uncond_pred, text_pred = noise_pred.chunk(2)
                noise_pred = uncond_pred + guidance_scale * (text_pred - uncond_pred)

            latents = pipe.scheduler.step(noise_pred, t, latents, **extra_kwargs).prev_sample

        wav_t = pipe.vae.decode(latents.float()).sample
        target_samples = total_frames * hop
        wav_np = wav_t[0, :, :target_samples].detach().cpu().numpy().T.astype(np.float32)
        latents_cpu = latents.detach().cpu()

    return wav_np, latents_cpu


def _align_polarity(wav: np.ndarray, target_side: str) -> np.ndarray:
    l_rms = math.sqrt(float(np.mean(wav[:, 0] ** 2)) + 1e-12)
    r_rms = math.sqrt(float(np.mean(wav[:, 1] ** 2)) + 1e-12)
    if target_side == "L" and l_rms < r_rms:
        return wav[:, [1, 0]].copy()
    if target_side == "R" and r_rms < l_rms:
        return wav[:, [1, 0]].copy()
    return wav


def _stitch_stream(
    stream_chunks: list[dict[str, Any]],
    stride_samples: int,
    overlap_samples: int,
    sr: int,
    out_len_samples: int,
) -> np.ndarray:
    out = stream_chunks[0]["wav_aligned"].copy()
    fade_len = min(int(round(2.5 * sr)), overlap_samples // 2)
    t_curve = np.linspace(0.0, 0.5 * math.pi, fade_len, dtype=np.float32)[:, None]

    for idx in range(1, len(stream_chunks)):
        nxt = stream_chunks[idx]["wav_aligned"]
        use_repaint_seam = stream_chunks[idx]["repainted"] and stream_chunks[idx - 1].get("retries", 0) == 0
        if use_repaint_seam:
            offset_in_overlap = int(round(1.2 * sr))
            cf_start = len(out) - overlap_samples + offset_in_overlap
            cf_end = cf_start + fade_len
            blended = (
                out[cf_start:cf_end] * np.cos(t_curve)
                + nxt[offset_in_overlap : offset_in_overlap + fade_len] * np.sin(t_curve)
            )
            out = np.concatenate([out[:cf_start], blended, nxt[offset_in_overlap + fade_len :]], axis=0)
        else:
            sec_fade = min(int(round(3.0 * sr)), overlap_samples)
            t_sec = np.linspace(0.0, 0.5 * math.pi, sec_fade, dtype=np.float32)[:, None]
            cf_start = idx * stride_samples
            prev_tail = out[cf_start : cf_start + sec_fade]
            blended = prev_tail * np.cos(t_sec) + nxt[:sec_fade] * np.sin(t_sec)
            out = np.concatenate([out[:cf_start], blended, nxt[sec_fade:]], axis=0)

        expected_len = idx * stride_samples + nxt.shape[0]
        if len(out) > expected_len:
            out = out[:expected_len]

    if out.shape[0] < out_len_samples:
        pad = np.zeros((out_len_samples - out.shape[0], 2), dtype=np.float32)
        out = np.concatenate([out, pad], axis=0)
    return out[:out_len_samples].astype(np.float32)


def _active_db(sig: np.ndarray, sr: int) -> float:
    hop = max(sr // 10, 1)
    n = (len(sig) // hop) * hop
    if n < hop:
        return 20.0 * math.log10(math.sqrt(float(np.mean(sig * sig)) + 1e-12))
    rms = np.sqrt(np.mean(sig[:n].reshape(-1, hop) ** 2, axis=1) + 1e-12)
    dbs = 20.0 * np.log10(rms + 1e-12)
    act = dbs[dbs > -48.0]
    return float(np.mean(act)) if act.size > 0 else float(np.median(dbs))


def _balance_pair_per_quarter(
    s_l: np.ndarray, s_r: np.ndarray, sr: int, max_boost_db: float = 4.0
) -> tuple[np.ndarray, np.ndarray]:
    n_samples = min(len(s_l), len(s_r))
    q_len = n_samples / 4.0
    centers, gains_l, gains_r = [], [], []
    for q in range(4):
        i0 = int(round(q * q_len))
        i1 = int(round((q + 1) * q_len)) if q < 3 else n_samples
        ldb = _active_db(s_l[i0:i1, 0], sr)
        rdb = _active_db(s_r[i0:i1, 1], sr)
        target_db = 0.5 * (ldb + rdb)
        gl_db = max(-max_boost_db, min(max_boost_db, target_db - ldb))
        gr_db = max(-max_boost_db, min(max_boost_db, target_db - rdb))
        centers.append(0.5 * (i0 + i1))
        gains_l.append(10.0 ** (gl_db / 20.0))
        gains_r.append(10.0 ** (gr_db / 20.0))

    idx_arr = np.arange(n_samples, dtype=np.float64)
    g_l_env = np.interp(idx_arr, centers, gains_l)[:, None].astype(np.float32)
    g_r_env = np.interp(idx_arr, centers, gains_r)[:, None].astype(np.float32)
    return s_l[:n_samples] * g_l_env, s_r[:n_samples] * g_r_env


def _assemble_alternating_section(
    s_l_in: np.ndarray,
    s_r_in: np.ndarray,
    sr: int,
    schedule: list[tuple[float, float]],
) -> tuple[np.ndarray, list[dict[str, float]]]:
    s_l, s_r = _balance_pair_per_quarter(s_l_in, s_r_in, sr, max_boost_db=3.5)
    n_samples = len(s_l)
    q_len = max(n_samples // 4, 1)

    hop = max(sr // 10, 1)
    n_win = n_samples // hop
    comb_mono = 0.5 * (s_l[: n_win * hop, 0] + s_r[: n_win * hop, 1])
    rms100 = np.sqrt(np.mean(comb_mono.reshape(n_win, hop) ** 2, axis=1) + 1e-12)

    out = np.zeros((n_samples, 2), dtype=np.float32)
    pos = 0
    cur_side = 0
    switches: list[dict[str, float]] = []

    while pos < n_samples:
        q_idx = min(len(schedule) - 1, pos // q_len)
        turn_sec, xf_sec = schedule[q_idx]
        target = pos + int(round(turn_sec * sr))
        xf_len = int(round(xf_sec * sr))
        src_cur = s_l if cur_side == 0 else s_r
        src_nxt = s_r if cur_side == 0 else s_l

        if target + int(round(2.2 * sr)) + xf_len >= n_samples:
            out[pos:] = src_cur[pos:]
            break

        lo_win = max(0, (target - int(1.8 * sr)) // hop)
        hi_win = min(n_win - 1, (target + int(1.8 * sr)) // hop)
        if hi_win > lo_win:
            best_win = lo_win + int(np.argmin(rms100[lo_win : hi_win + 1]))
            valley_idx = best_win * hop
        else:
            valley_idx = target

        xf0 = max(pos + sr, min(n_samples - xf_len - sr, valley_idx - xf_len // 2))
        xf1 = xf0 + xf_len
        out[pos:xf0] = src_cur[pos:xf0]
        t_curve = np.linspace(0.0, 0.5 * math.pi, xf_len, dtype=np.float32)[:, None]
        out[xf0:xf1] = src_cur[xf0:xf1] * np.cos(t_curve) + src_nxt[xf0:xf1] * np.sin(t_curve)
        switches.append(
            {
                "time_sec": round(xf0 / sr, 2),
                "from_side": "L" if cur_side == 0 else "R",
                "to_side": "R" if cur_side == 0 else "L",
                "xfade_sec": xf_sec,
            }
        )
        pos = xf1
        cur_side = 1 - cur_side

    return out, switches


def _assemble_dual_section(s_l_in: np.ndarray, s_r_in: np.ndarray, sr: int) -> np.ndarray:
    s_l, s_r = _balance_pair_per_quarter(s_l_in, s_r_in, sr, max_boost_db=4.0)
    mix = 0.72 * s_l + 0.72 * s_r
    pk = float(np.max(np.abs(mix)))
    if pk > 0.90:
        mix *= 0.90 / pk
    return mix.astype(np.float32)


def _join_sections(sections: list[np.ndarray], sec_stride: int, sec_xfade: int) -> np.ndarray:
    out = sections[0].copy()
    t_curve = np.linspace(0.0, 0.5 * math.pi, sec_xfade, dtype=np.float32)[:, None]
    for idx in range(1, len(sections)):
        nxt = sections[idx]
        cf_start = idx * sec_stride
        blended = (
            out[cf_start : cf_start + sec_xfade] * np.cos(t_curve)
            + nxt[:sec_xfade] * np.sin(t_curve)
        )
        out = np.concatenate([out[:cf_start], blended, nxt[sec_xfade:]], axis=0)
    return out[: len(sections) * sec_stride].astype(np.float32)


_NEG_PROMPT = (
    "human speech, talking, whispering words, voice, singing, ear cleaning, cotton swab, scratching, "
    "music, BGM, melody, mic hiss, white noise, static, loud click, harsh distortion"
)

_P_GENTLE = (
    "binaural close-up ASMR, gentle light delicate ear licking, low ear pressure, soft soothing non-erotic, "
    "left ear dominant, slow pace, soft breathy texture, with natural breathing pauses, ultra clean silent background"
)
_P_WARM = (
    "binaural close-up ASMR, moist rhythmic close-up ear licking, balanced warm ear pressure, "
    "left ear dominant, slow pace, moist rhythmic texture, with natural breathing pauses, ultra clean silent background"
)
_P_TEASE_SLOW = (
    "binaural close-up ASMR, teasing tongue tip ear licking and light sucking, balanced warm ear pressure, "
    "left ear dominant, slow pace, moist rhythmic texture, with natural breathing pauses, ultra clean silent background"
)
_P_TEASE_MED = (
    "binaural close-up ASMR, teasing tongue tip ear licking and light sucking, balanced warm ear pressure, "
    "left ear dominant, medium pace, moist rhythmic texture, continuous steady flow, ultra clean silent background"
)
_P_SENSUAL_MED = (
    "binaural close-up ASMR, intense deep enveloping wet ear licking and suction, rich high ear pressure, sensual erotic climax, "
    "left ear dominant, medium pace, wet intense saliva texture, continuous steady flow, ultra clean silent background"
)
_P_SENSUAL_FAST = (
    "binaural close-up ASMR, intense deep enveloping wet ear licking and suction, rich high ear pressure, sensual erotic climax, "
    "left ear dominant, fast pace, wet intense saliva texture, continuous steady flow, ultra clean silent background"
)


def _prompt_for_side(base_prompt: str, side: str) -> str:
    return _swap_prompt_lr(base_prompt) if side == "R" else base_prompt


def _build_stream_blueprints() -> list[tuple[str, str, int, list[str]]]:
    return [
        ("c1_L", "L", 1101, [_P_GENTLE, _P_GENTLE, _P_GENTLE, _P_WARM]),
        ("c1_R", "R", 1201, [_P_GENTLE, _P_GENTLE, _P_GENTLE, _P_WARM]),
        ("c2_R", "R", 2101, [_P_GENTLE, _P_GENTLE, _P_WARM, _P_TEASE_SLOW]),
        ("c3_L", "L", 3101, [_P_TEASE_SLOW, _P_TEASE_SLOW, _P_TEASE_MED, _P_TEASE_MED]),
        ("c4_L", "L", 4101, [_P_TEASE_SLOW, _P_TEASE_MED, _P_TEASE_MED, _P_WARM]),
        ("c4_R", "R", 4201, [_P_TEASE_SLOW, _P_TEASE_MED, _P_TEASE_MED, _P_WARM]),
        ("c5_L", "L", 5101, [_P_WARM, _P_TEASE_SLOW, _P_TEASE_MED, _P_SENSUAL_MED]),
        ("c5_R", "R", 5201, [_P_WARM, _P_TEASE_SLOW, _P_TEASE_MED, _P_SENSUAL_MED]),
        ("c6_L", "L", 6101, [_P_TEASE_MED, _P_SENSUAL_MED, _P_SENSUAL_FAST, _P_SENSUAL_FAST]),
        ("c6_R", "R", 6201, [_P_TEASE_MED, _P_SENSUAL_MED, _P_SENSUAL_FAST, _P_SENSUAL_FAST]),
        ("c7_L", "L", 7101, [_P_SENSUAL_FAST, _P_SENSUAL_FAST]),
        ("c7_R", "R", 7201, [_P_SENSUAL_FAST, _P_SENSUAL_FAST]),
        ("c8_L", "L", 8101, [_P_SENSUAL_MED, _P_SENSUAL_FAST, _P_SENSUAL_FAST, _P_SENSUAL_FAST]),
        ("c8_R", "R", 8201, [_P_SENSUAL_MED, _P_SENSUAL_FAST, _P_SENSUAL_FAST, _P_SENSUAL_FAST]),
        ("bed_L", "L", 9101, [_P_TEASE_MED, _P_SENSUAL_FAST]),
        ("bed_R", "R", 9201, [_P_TEASE_MED, _P_SENSUAL_FAST]),
    ]


def _write_ok_flag(out_dir: Path, stage: str) -> None:
    tmp = out_dir / f".tmp_{stage}_ok.flag"
    dst = out_dir / f"stage_{stage}_ok.flag"
    tmp.write_text("OK\n", encoding="utf-8")
    os.replace(tmp, dst)


def _get_hw_profile() -> tuple[str, float, torch.dtype, int]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if torch.cuda.is_available()
        else 0.0
    )
    amp_dtype = (
        torch.bfloat16
        if (torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8)
        else torch.float16
    )
    infer_steps = 50 if vram_gb < 20.0 else 85
    return device, vram_gb, amp_dtype, infer_steps


def _load_lora_inference_pipe(
    lora_save_dir: Path,
    prompts_to_encode: list[str],
    device: str,
    amp_dtype: torch.dtype,
) -> tuple[StableAudioPipeline, dict[str, tuple[torch.Tensor, torch.Tensor]], int, int, int, int, float]:
    pipe = StableAudioPipeline.from_pretrained(
        "stabilityai/stable-audio-open-1.0",
        torch_dtype=torch.float32,
    )
    sr = int(pipe.vae.config.sampling_rate)
    hop = int(pipe.vae.hop_length)
    stride_frames = 808
    overlap_frames = 128
    total_frames = stride_frames + overlap_frames
    audio_end_in_s = float(total_frames * hop) / float(sr)

    transformer = PeftModel.from_pretrained(pipe.transformer, str(lora_save_dir))
    transformer.to(device=device, dtype=amp_dtype).eval()
    pipe.transformer = transformer

    encoded_prompts = _preencode_prompts(
        pipe,
        prompts=prompts_to_encode,
        negative_prompt=_NEG_PROMPT,
        audio_end_in_s=audio_end_in_s,
        guidance_scale=6.5,
        device=device,
    )
    pipe.text_encoder = None
    pipe.projection_model = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    pipe.vae.to(device=device, dtype=torch.float32).eval()
    return pipe, encoded_prompts, sr, hop, stride_frames, overlap_frames, audio_end_in_s


def _gen_chunk_with_guard(
    pipe: StableAudioPipeline,
    encoded_prompts: dict[str, tuple[torch.Tensor, torch.Tensor]],
    base_prompt: str,
    desired_native_side: str | None,
    z_prefix: torch.Tensor | None,
    base_seed: int,
    sr: int,
    stride_frames: int,
    overlap_frames: int,
    total_frames: int,
    infer_steps: int,
    device: str,
    amp_dtype: torch.dtype,
    force_no_repaint: bool = False,
) -> tuple[np.ndarray, torch.Tensor, dict[str, float], int, bool, str]:
    last_wav = np.zeros((total_frames * int(pipe.vae.hop_length), 2), dtype=np.float32)
    last_tail = torch.zeros((1, int(pipe.transformer.config.in_channels), overlap_frames), dtype=torch.float32)
    last_metrics: dict[str, float] = {"rms_db": -99.0, "left_db": -99.0, "right_db": -99.0, "ild_mean_db": 0.0, "ild_std_db": 0.0, "lr_corr": 1.0}
    last_prompt = _prompt_for_side(base_prompt, desired_native_side or "L")

    for attempt in range(3):
        s_val = base_seed + attempt * 97
        use_repaint = (not force_no_repaint) and (z_prefix is not None) and (attempt < 2)
        z_in = z_prefix if use_repaint else None
        p_side = desired_native_side or "L"
        p_use = _prompt_for_side(base_prompt, p_side)
        text_dur_cpu, dur_cpu = encoded_prompts[p_use]

        wav, lat = _generate_chunk(
            pipe,
            text_dur_embeds_cpu=text_dur_cpu,
            dur_embeds_cpu=dur_cpu,
            total_frames=total_frames,
            overlap_frames=overlap_frames,
            z_prefix=z_in,
            seed=s_val,
            num_inference_steps=infer_steps,
            guidance_scale=6.5,
            device=device,
            amp_dtype=amp_dtype,
        )
        m = _compute_chunk_metrics(wav, sr)
        last_wav = wav
        last_tail = lat[:, :, stride_frames : stride_frames + overlap_frames]
        last_metrics = m
        last_prompt = p_use

        loud_ok = max(m["left_db"], m["right_db"]) > -45.0
        if use_repaint and desired_native_side is not None:
            signed_ild = m["ild_mean_db"] if desired_native_side == "L" else -m["ild_mean_db"]
            ild_ok = signed_ild >= 9.0
        elif desired_native_side is None:
            ild_ok = abs(m["ild_mean_db"]) >= 10.0
        else:
            ild_ok = abs(m["ild_mean_db"]) >= 9.0

        if loud_ok and ild_ok:
            return wav, last_tail, m, attempt, use_repaint, p_use
        print(
            f"    [Guard retry {attempt+1}/2] seed={s_val} repaint={use_repaint} "
            f"(L={m['left_db']}, R={m['right_db']}, ILD={m['ild_mean_db']:+.2f}, tgt_native={desired_native_side})"
        )

    final_repaint = (not force_no_repaint) and (z_prefix is not None) and False
    return last_wav, last_tail, last_metrics, 2, final_repaint, last_prompt


def _stage_train(args: argparse.Namespace, out_dir: Path, lora_save_dir: Path, device: str, vram_gb: float, amp_dtype: torch.dtype, infer_steps: int) -> None:
    dataset_dir = Path(args.dataset_dir)
    meta_path = dataset_dir / "metadata.jsonl"
    records = [
        json.loads(line)
        for line in meta_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    print(f"Loaded {len(records)} dataset records from {meta_path}")

    pipe = StableAudioPipeline.from_pretrained(
        "stabilityai/stable-audio-open-1.0",
        torch_dtype=torch.float32,
    )
    sr = int(pipe.vae.config.sampling_rate)
    hop = int(pipe.vae.hop_length)
    latent_len = int(pipe.transformer.config.sample_size)
    target_samples = latent_len * hop

    cache_path = out_dir / "cached_latents.pt"
    cached_items: list[dict[str, Any]] = []
    if cache_path.exists():
        print(f"Found disk latent cache {cache_path}; loading directly...")
        cached_items = torch.load(str(cache_path), weights_only=False)
        pipe.transformer.to("cpu")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"Loaded {len(cached_items)} cached training samples from {cache_path}")
    else:
        pipe.vae.to(device).eval()
        pipe.text_encoder.to(device).eval()
        pipe.projection_model.to(device).eval()
        pipe.transformer.to("cpu")

        cond_cache: dict[tuple[str, float], tuple[torch.Tensor, torch.Tensor]] = {}

        def _get_cond(prompt_txt: str, sec_val: float) -> tuple[torch.Tensor, torch.Tensor]:
            min_v = max(1.0, float(pipe.projection_model.config.min_value))
            max_v = min(47.5, float(pipe.projection_model.config.max_value))
            sec_clamped = round(max(min_v, min(max_v, sec_val)), 1)
            key = (prompt_txt, sec_clamped)
            if key not in cond_cache:
                with torch.no_grad():
                    p_emb = pipe.encode_prompt(
                        prompt_txt, device=device, do_classifier_free_guidance=False
                    )
                    s_st, s_en = pipe.encode_duration(
                        0.0,
                        sec_clamped,
                        device=device,
                        do_classifier_free_guidance=False,
                        batch_size=1,
                    )
                    enc_h = torch.cat([p_emb, s_st, s_en], dim=1)[0].half().cpu()
                    glob_h = torch.cat([s_st, s_en], dim=2)[0].half().cpu()
                    cond_cache[key] = (enc_h, glob_h)
            return cond_cache[key]

        vae_batch = 2
        use_fp16_vae: bool | None = None if device == "cuda" else False
        batch_buf: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

        def _flush_vae_batch() -> None:
            nonlocal use_fp16_vae
            if not batch_buf:
                return
            b_wav = torch.stack([x[0] for x in batch_buf]).to(device)
            if use_fp16_vae is None:
                dist_fp32 = pipe.vae.encode(b_wav).latent_dist
                use_fast = False
                max_diff = float("inf")
                dist_fp16 = None
                try:
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        dist_fp16 = pipe.vae.encode(b_wav).latent_dist
                    if torch.isfinite(dist_fp16.mean).all() and torch.isfinite(dist_fp16.std).all():
                        max_diff = float((dist_fp16.mean.float() - dist_fp32.mean.float()).abs().max().item())
                        use_fast = max_diff < 0.05
                except Exception as exc:
                    print(f"  [VAE amp probe] fallback to float32 ({exc})")
                use_fp16_vae = use_fast
                dist = dist_fp16 if (use_fp16_vae and dist_fp16 is not None) else dist_fp32
                print(f"  [VAE batch={vae_batch}] amp_diff={max_diff:.5f} -> use_fp16_vae={use_fp16_vae}")
            elif use_fp16_vae:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    dist = pipe.vae.encode(b_wav).latent_dist
                if not (torch.isfinite(dist.mean).all() and torch.isfinite(dist.std).all()):
                    print("  [VAE WARN] Non-finite fp16 batch detected; retrying batch in float32...")
                    dist = pipe.vae.encode(b_wav).latent_dist
            else:
                dist = pipe.vae.encode(b_wav).latent_dist

            means_cpu = dist.mean.half().cpu()
            stds_cpu = dist.std.half().cpu()
            for bi, (_, enc_h, glob_h) in enumerate(batch_buf):
                cached_items.append(
                    {
                        "mean": means_cpu[bi],
                        "std": stds_cpu[bi],
                        "enc_h": enc_h,
                        "glob_h": glob_h,
                    }
                )
            batch_buf.clear()

        t_cache0 = time.time()
        print(f"Pre-caching VAE latents (vae_batch={vae_batch}) + T5 embeddings...")
        with torch.no_grad():
            for idx, rec in enumerate(records, start=1):
                clip_path = dataset_dir / rec["file_name"]
                if not clip_path.exists():
                    continue
                arr, file_sr = sf.read(str(clip_path), dtype="float32", always_2d=True)
                if arr.shape[1] < 2 or file_sr != sr:
                    continue

                orig_sec = arr.shape[0] / sr
                wav = torch.from_numpy(arr[:, :2].T.copy())
                if wav.shape[1] > target_samples:
                    wav = wav[:, :target_samples]
                    orig_sec = target_samples / sr
                wav = _apply_tail_fade(wav, sr, fade_ms=20.0)
                if wav.shape[1] < target_samples:
                    wav = F.pad(wav, (0, target_samples - wav.shape[1]))

                variants: list[tuple[torch.Tensor, str]] = [(wav, rec["prompt"])]
                if rec.get("ear_side") in ("left_ear", "right_ear", "alternating_binaural"):
                    variants.append((wav[[1, 0], :], _swap_prompt_lr(rec["prompt"])))

                for v_wav, v_prompt in variants:
                    enc_h, glob_h = _get_cond(v_prompt, orig_sec)
                    batch_buf.append((v_wav, enc_h, glob_h))
                    if len(batch_buf) >= vae_batch:
                        _flush_vae_batch()

                if idx % 100 == 0 or idx == len(records):
                    if idx == len(records):
                        _flush_vae_batch()
                    print(f"  Cached clips: {idx}/{len(records)} -> {len(cached_items)} training samples ({len(cond_cache)} unique prompts, {time.time() - t_cache0:.1f}s)")

            _flush_vae_batch()

        pipe.vae.to("cpu")
        pipe.text_encoder.to("cpu")
        pipe.projection_model.to("cpu")
        del cond_cache
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        torch.save(cached_items, str(cache_path))
        print(f"Saved disk latent cache -> {cache_path} ({len(cached_items)} samples)")

    if len(cached_items) < 10:
        raise RuntimeError(f"Too few cached samples ({len(cached_items)})")

    print(f"Using transformer dtype: {amp_dtype}")
    pipe.transformer.to(device=device, dtype=amp_dtype)

    target_modules = _discover_lora_targets(pipe.transformer)
    print(f"Injecting LoRA (r={args.lora_rank}) on targets: {target_modules}")
    lora_cfg = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_rank,
        lora_dropout=0.05,
        bias="none",
        target_modules=target_modules,
    )
    transformer = get_peft_model(pipe.transformer, lora_cfg)
    transformer.print_trainable_parameters()

    for p in transformer.parameters():
        if p.requires_grad:
            p.data = p.data.float()
        else:
            p.data = p.data.to(amp_dtype)

    trainable_params = [p for p in transformer.parameters() if p.requires_grad]
    ema_decay = 0.995
    ema_shadow = [p.detach().clone().float() for p in trainable_params]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-2)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    warmup_steps = min(100, max(10, args.steps // 10))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, args.steps - warmup_steps))
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler_lr = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    rotary_embedding = get_1d_rotary_pos_embed(
        pipe.rotary_embed_dim,
        latent_len + 1,
        use_real=True,
        repeat_interleave_real=False,
    )
    if isinstance(rotary_embedding, tuple):
        rotary_embedding = tuple(r.to(device=device, dtype=amp_dtype) for r in rotary_embedding)
    else:
        rotary_embedding = rotary_embedding.to(device=device, dtype=amp_dtype)

    def _sample_probe_batch(bs: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        items = [cached_items[i % len(cached_items)] for i in range(bs)]
        mean_b = torch.stack([it["mean"] for it in items]).float().to(device)
        std_b = torch.stack([it["std"] for it in items]).float().to(device)
        return mean_b + std_b * torch.randn_like(std_b), torch.stack([it["enc_h"] for it in items]).to(device), torch.stack([it["glob_h"] for it in items]).to(device)

    def _probe_once(cand_mb: int, cand_ga: int, cand_ckpt: bool) -> float:
        x0_p, enc_p, glob_p = _sample_probe_batch(cand_mb)
        t_p = torch.full((cand_mb,), 0.5, device=device, dtype=torch.float32)
        phi_p = t_p * (0.5 * math.pi)
        alpha_p = torch.cos(phi_p).view(cand_mb, 1, 1)
        sigma_p = torch.sin(phi_p).view(cand_mb, 1, 1)
        eps_p = torch.randn_like(x0_p)
        noisy_p = alpha_p * x0_p + sigma_p * eps_p
        v_tgt_p = alpha_p * eps_p - sigma_p * x0_p
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            lat_p = noisy_p.to(amp_dtype)
            if cand_ckpt:
                lat_p = lat_p.requires_grad_(True)
            v_pred_p = transformer(
                lat_p,
                t_p,
                encoder_hidden_states=enc_p.to(amp_dtype),
                global_hidden_states=glob_p.to(amp_dtype),
                rotary_embedding=rotary_embedding,
                return_dict=False,
            )[0]
            loss_p = F.mse_loss(v_pred_p.float(), v_tgt_p.float()) / float(cand_ga)
        scaler.scale(loss_p).backward()
        return torch.cuda.max_memory_allocated() / (1024**3)

    candidates = (
        [(4, 2, False), (2, 4, True), (1, 8, True)]
        if vram_gb >= 32.0
        else [(4, 2, False), (2, 4, False), (1, 8, False), (2, 4, True), (1, 8, True)]
    )
    vram_limit_gb = max(4.0, vram_gb - 1.2) if device == "cuda" else 999.0

    micro_batch, grad_accum, use_grad_ckpt = candidates[-1]
    selected_peak_gb = 0.0
    ckpt_enabled = False
    transformer.train()

    if device == "cuda":
        for cand_mb, cand_ga, cand_ckpt in candidates:
            if cand_ckpt and not ckpt_enabled:
                pipe.transformer.enable_gradient_checkpointing()
                ckpt_enabled = True
            optimizer.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            try:
                peak_gb = _probe_once(cand_mb, cand_ga, cand_ckpt)
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                if peak_gb <= vram_limit_gb or (cand_mb, cand_ga, cand_ckpt) == candidates[-1]:
                    micro_batch, grad_accum, use_grad_ckpt = cand_mb, cand_ga, cand_ckpt
                    selected_peak_gb = peak_gb
                    print(f"  [Probe PASS] mb={cand_mb}, ga={cand_ga}, grad_ckpt={cand_ckpt} (peak={peak_gb:.2f}/{vram_gb:.1f} GB)")
                    break
                print(f"  [Probe SKIP] mb={cand_mb}, ga={cand_ga}, grad_ckpt={cand_ckpt} peak={peak_gb:.2f} > limit {vram_limit_gb:.2f} GB")
            except torch.cuda.OutOfMemoryError:
                optimizer.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
                print(f"  [Probe OOM] mb={cand_mb}, ga={cand_ga}, grad_ckpt={cand_ckpt}")

    print(
        f"Training LoRA v3 for {args.steps} steps "
        f"(micro_batch={micro_batch}, grad_accum={grad_accum}, grad_ckpt={use_grad_ckpt}, "
        f"probe_peak={selected_peak_gb:.2f} GB, infer_steps={infer_steps})..."
    )
    indices = list(range(len(cached_items)))
    ptr = len(indices)
    loss_history: list[dict[str, float]] = []
    t_train_start = time.time()

    def _next_batch(bs: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        nonlocal ptr
        means, stds, encs, globs = [], [], [], []
        for _ in range(bs):
            if ptr >= len(indices):
                random.shuffle(indices)
                ptr = 0
            it = cached_items[indices[ptr]]
            ptr += 1
            means.append(it["mean"])
            stds.append(it["std"])
            encs.append(it["enc_h"])
            globs.append(it["glob_h"])
        mean_b = torch.stack(means).float().to(device)
        std_b = torch.stack(stds).float().to(device)
        x0 = mean_b + std_b * torch.randn_like(std_b)
        return x0, torch.stack(encs).to(device), torch.stack(globs).to(device)

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(grad_accum):
            x0, enc_b, glob_b = _next_batch(micro_batch)
            t = torch.sigmoid(torch.randn(micro_batch, device=device, dtype=torch.float32)).clamp(1e-4, 1.0 - 1e-4)
            phi = t * (0.5 * math.pi)
            alpha = torch.cos(phi).view(micro_batch, 1, 1)
            sigma_v = torch.sin(phi).view(micro_batch, 1, 1)
            eps = torch.randn_like(x0)
            noisy_latents = alpha * x0 + sigma_v * eps
            v_target = alpha * eps - sigma_v * x0

            drop_mask = torch.rand(micro_batch, device=device) < 0.10
            if torch.any(drop_mask):
                enc_b = enc_b.clone()
                enc_b[drop_mask] = 0.0

            with torch.amp.autocast("cuda", dtype=amp_dtype):
                lat_in = noisy_latents.to(amp_dtype)
                if use_grad_ckpt:
                    lat_in = lat_in.requires_grad_(True)
                v_pred = transformer(
                    lat_in,
                    t,
                    encoder_hidden_states=enc_b.to(amp_dtype),
                    global_hidden_states=glob_b.to(amp_dtype),
                    rotary_embedding=rotary_embedding,
                    return_dict=False,
                )[0]
                loss = F.mse_loss(v_pred.float(), v_target.float()) / float(grad_accum)

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at step {step}: {loss.item()}")
            scaler.scale(loss).backward()
            accum_loss += float(loss.item())

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler_lr.step()
        with torch.no_grad():
            for s_p, p in zip(ema_shadow, trainable_params):
                s_p.mul_(ema_decay).add_(p.detach().float(), alpha=(1.0 - ema_decay))

        if step == 1 or step % 25 == 0 or step == args.steps:
            lr_now = scheduler_lr.get_last_lr()[0]
            elapsed_s = max(time.time() - t_train_start, 1e-6)
            sec_per_step = elapsed_s / float(step)
            eta_min = (float(args.steps - step) * sec_per_step) / 60.0
            print(f"  [step {step:4d}/{args.steps}] loss={accum_loss:.5f} lr={lr_now:.2e} ({sec_per_step:.2f}s/step, ETA={eta_min:.1f}m)")
            loss_history.append({"step": step, "loss": round(accum_loss, 5), "lr": lr_now})

    with torch.no_grad():
        for p, s_p in zip(trainable_params, ema_shadow):
            p.copy_(s_p.to(p.dtype))
    del ema_shadow, cached_items
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    transformer.eval()
    transformer.save_pretrained(str(lora_save_dir))
    train_metrics = {
        "train_steps": args.steps,
        "loss_history": loss_history,
        "vram_gb": round(vram_gb, 2),
        "micro_batch": micro_batch,
        "grad_accum": grad_accum,
        "grad_ckpt": use_grad_ckpt,
        "probe_peak_gb": round(selected_peak_gb, 2),
        "infer_steps": infer_steps,
    }
    (out_dir / "train_metrics.json").write_text(json.dumps(train_metrics, indent=2), encoding="utf-8")
    _write_ok_flag(out_dir, "train")
    print(f"STAGE_TRAIN_DONE: saved {lora_save_dir} and train_metrics.json")


def _stage_generate(out_dir: Path, lora_save_dir: Path, device: str, amp_dtype: torch.dtype, infer_steps: int) -> None:
    if not (lora_save_dir / "adapter_model.safetensors").exists():
        raise FileNotFoundError(f"Missing LoRA weights in {lora_save_dir}")

    stream_blueprints = _build_stream_blueprints()
    unique_base_prompts = sorted({p for _, _, _, plist in stream_blueprints for p in plist})
    all_dir_prompts = [p for bp in unique_base_prompts for p in (_prompt_for_side(bp, "L"), _prompt_for_side(bp, "R"))]

    pipe, encoded_prompts, sr, hop, stride_frames, overlap_frames, _ = _load_lora_inference_pipe(
        lora_save_dir, all_dir_prompts, device=device, amp_dtype=amp_dtype
    )
    total_frames = stride_frames + overlap_frames
    chunks_dir = out_dir / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)

    chunks_meta: list[dict[str, Any]] = []
    total_target_chunks = sum(len(x[3]) for x in stream_blueprints)
    print(f"Stage generate: {total_target_chunks} chunks (infer_steps={infer_steps})...")

    for stream_name, target_side, base_seed, prompt_list in stream_blueprints:
        z_prev: torch.Tensor | None = None
        stream_native_side: str | None = None

        for q_idx, base_prompt in enumerate(prompt_list):
            seed_now = base_seed + q_idx * 19
            wav, next_z, metrics, ac_retries, used_repaint, used_prompt = _gen_chunk_with_guard(
                pipe=pipe,
                encoded_prompts=encoded_prompts,
                base_prompt=base_prompt,
                desired_native_side=stream_native_side if q_idx > 0 else None,
                z_prefix=z_prev if q_idx > 0 else None,
                base_seed=seed_now,
                sr=sr,
                stride_frames=stride_frames,
                overlap_frames=overlap_frames,
                total_frames=total_frames,
                infer_steps=infer_steps,
                device=device,
                amp_dtype=amp_dtype,
                force_no_repaint=(q_idx == 0),
            )
            if q_idx == 0 or not used_repaint:
                stream_native_side = "L" if metrics["ild_mean_db"] >= 0.0 else "R"

            cid = len(chunks_meta)
            rel_name = f"chunks/chunk_{cid:02d}.wav"
            sf.write(str(out_dir / rel_name), wav, sr, subtype="FLOAT", format="WAV")

            item = {
                "chunk_id": cid,
                "stream": stream_name,
                "target_side": target_side,
                "q_idx": q_idx,
                "base_prompt": base_prompt,
                "prompt": used_prompt,
                "stream_native_side": stream_native_side,
                "repainted": bool(used_repaint),
                "seed": seed_now,
                "acoustic_retries": ac_retries,
                "retries": 0,
                "qc_checked": False,
                "speech_flagged": False,
                "whisper_text": "",
                "whisper_lang": "",
                "native_metrics": metrics,
                "file_name": rel_name,
            }
            print(
                f"  Chunk {cid:02d}/{total_target_chunks} [{stream_name}->{target_side}|native={stream_native_side}] "
                f"repaint={used_repaint} ILD={metrics['ild_mean_db']:+.1f}dB RMS={metrics['rms_db']:.1f}dB"
            )
            chunks_meta.append(item)
            z_prev = next_z

    meta_payload = {
        "sample_rate": sr,
        "hop_length": hop,
        "stride_frames": stride_frames,
        "overlap_frames": overlap_frames,
        "infer_steps": infer_steps,
        "chunks": chunks_meta,
    }
    (out_dir / "chunks_meta.json").write_text(json.dumps(meta_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_ok_flag(out_dir, "generate")
    print(f"STAGE_GENERATE_DONE: wrote {len(chunks_meta)} FLAC chunks to {chunks_dir}")


def _stage_qc(out_dir: Path, device: str) -> None:
    import whisper as whisper_mod

    meta_path = out_dir / "chunks_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    sr = int(meta["sample_rate"])
    chunks = meta["chunks"]

    pending = [c for c in chunks if not c.get("qc_checked", False)]
    print(f"Stage QC: checking {len(pending)}/{len(chunks)} chunks with Whisper turbo...")
    if pending:
        whisper_model = whisper_mod.load_model("turbo", device=device)
        use_fp16 = device == "cuda"
        for item in pending:
            cid = item["chunk_id"]
            wav, _ = sf.read(str(out_dir / item["file_name"]), dtype="float32", always_2d=True)
            audio_16k = _prepare_16k_for_whisper(wav, sr)
            w_res = _transcribe_cjk_auto(whisper_model, whisper_mod, audio_16k, use_fp16=use_fp16)
            hit, w_txt = _is_whisper_real_speech(w_res)
            det_lang = str(w_res.get("language", ""))
            item["speech_flagged"] = hit
            item["whisper_text"] = w_txt
            item["whisper_lang"] = det_lang
            item["qc_checked"] = True
            if hit:
                print(f"  [QC FLAGGED] Chunk {cid:02d} ({item['stream']}, retries={item['retries']}, {det_lang}): {w_txt!r}")
            else:
                print(f"  [QC OK] Chunk {cid:02d} clean ({item['stream']})")
        del whisper_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    flagged_ids = [
        int(c["chunk_id"])
        for c in chunks
        if c.get("speech_flagged") and int(c.get("retries", 0)) < 3
    ]
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "qc_flagged.json").write_text(json.dumps(flagged_ids, indent=2), encoding="utf-8")
    _write_ok_flag(out_dir, "qc")
    print(f"STAGE_QC_DONE: checked={len(pending)}, flagged_retryable={len(flagged_ids)} -> {flagged_ids}")


def _stage_regen_flagged(out_dir: Path, lora_save_dir: Path, device: str, amp_dtype: torch.dtype, infer_steps: int) -> None:
    flagged_path = out_dir / "qc_flagged.json"
    flagged_ids = set(json.loads(flagged_path.read_text(encoding="utf-8"))) if flagged_path.exists() else set()
    if not flagged_ids:
        print("Stage regen_flagged: 0 flagged chunks, nothing to regenerate.")
        _write_ok_flag(out_dir, "regen_flagged")
        return

    meta_path = out_dir / "chunks_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    chunks_by_id = {int(c["chunk_id"]): c for c in meta["chunks"]}
    needed_prompts: list[str] = []
    for cid in sorted(flagged_ids):
        c = chunks_by_id[cid]
        side = c.get("stream_native_side") or c["target_side"]
        needed_prompts.append(_prompt_for_side(c["base_prompt"], side))

    pipe, encoded_prompts, sr, _, stride_frames, overlap_frames, _ = _load_lora_inference_pipe(
        lora_save_dir, needed_prompts, device=device, amp_dtype=amp_dtype
    )
    total_frames = stride_frames + overlap_frames

    for cid in sorted(flagged_ids):
        item = chunks_by_id[cid]
        new_retry = int(item.get("retries", 0)) + 1
        new_seed = int(item["seed"]) + new_retry * 1009
        side = item.get("stream_native_side") or item["target_side"]
        wav, _, metrics, ac_retries, _, used_prompt = _gen_chunk_with_guard(
            pipe=pipe,
            encoded_prompts=encoded_prompts,
            base_prompt=item["base_prompt"],
            desired_native_side=side,
            z_prefix=None,
            base_seed=new_seed,
            sr=sr,
            stride_frames=stride_frames,
            overlap_frames=overlap_frames,
            total_frames=total_frames,
            infer_steps=infer_steps,
            device=device,
            amp_dtype=amp_dtype,
            force_no_repaint=True,
        )
        sf.write(str(out_dir / item["file_name"]), wav, sr, subtype="FLOAT", format="WAV")
        item["seed"] = new_seed
        item["prompt"] = used_prompt
        item["repainted"] = False
        item["retries"] = new_retry
        item["acoustic_retries"] = ac_retries
        item["qc_checked"] = False
        item["speech_flagged"] = False
        item["whisper_text"] = ""
        item["whisper_lang"] = ""
        item["native_metrics"] = metrics
        print(f"  [REGEN {new_retry}/3] Chunk {cid:02d} ({item['stream']}) seed={new_seed} ILD={metrics['ild_mean_db']:+.1f}dB")

    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_ok_flag(out_dir, "regen_flagged")
    print(f"STAGE_REGEN_FLAGGED_DONE: regenerated {len(flagged_ids)} chunks.")


def _stage_stitch(out_dir: Path, default_steps: int) -> None:
    meta = json.loads((out_dir / "chunks_meta.json").read_text(encoding="utf-8"))
    tm_path = out_dir / "train_metrics.json"
    train_metrics = json.loads(tm_path.read_text(encoding="utf-8")) if tm_path.exists() else {}

    sr = int(meta["sample_rate"])
    hop = int(meta["hop_length"])
    stride_samples = int(meta["stride_frames"]) * hop
    overlap_samples = int(meta["overlap_frames"]) * hop

    streams_chunks: dict[str, list[dict[str, Any]]] = {}
    qc_rows: list[dict[str, Any]] = []
    for item in sorted(meta["chunks"], key=lambda x: int(x["chunk_id"])):
        wav, _ = sf.read(str(out_dir / item["file_name"]), dtype="float32", always_2d=True)
        aligned = _align_polarity(wav, item["target_side"])
        aligned_metrics = _compute_chunk_metrics(aligned, sr)
        st_item = {
            "chunk_id": item["chunk_id"],
            "stream": item["stream"],
            "q_idx": item["q_idx"],
            "repainted": bool(item.get("repainted", False)),
            "retries": int(item.get("retries", 0)),
            "wav_aligned": aligned,
        }
        streams_chunks.setdefault(item["stream"], []).append(st_item)
        qc_rows.append(
            {
                "chunk_id": item["chunk_id"],
                "stream": item["stream"],
                "target_side": item["target_side"],
                "acoustic_retries": item.get("acoustic_retries", 0),
                "retries": item.get("retries", 0),
                "speech_flagged": bool(item.get("speech_flagged", False)),
                "whisper_text": item.get("whisper_text", ""),
                "whisper_lang": item.get("whisper_lang", ""),
                "aligned_metrics": aligned_metrics,
            }
        )

    for sname in streams_chunks:
        streams_chunks[sname].sort(key=lambda x: int(x["q_idx"]))

    sec_stride = int(round(150.0 * sr))
    sec_xfade = int(round(2.0 * sr))
    sec_len = sec_stride + sec_xfade

    stitched_4ch: dict[str, np.ndarray] = {}
    for sname in ("c1_L", "c1_R", "c2_R", "c3_L", "c4_L", "c4_R", "c5_L", "c5_R", "c6_L", "c6_R", "c8_L", "c8_R"):
        stitched_4ch[sname] = _stitch_stream(
            streams_chunks[sname], stride_samples=stride_samples, overlap_samples=overlap_samples, sr=sr, out_len_samples=sec_len
        )

    ch1, ch1_sw = _assemble_alternating_section(
        stitched_4ch["c1_L"], stitched_4ch["c1_R"], sr,
        schedule=[(14.5, 1.8), (13.0, 1.6), (12.0, 1.5), (10.5, 1.3)],
    )
    ch2 = stitched_4ch["c2_R"]
    ch3 = stitched_4ch["c3_L"]
    ch4, ch4_sw = _assemble_alternating_section(
        stitched_4ch["c4_L"], stitched_4ch["c4_R"], sr,
        schedule=[(10.5, 0.9), (9.0, 0.8), (7.8, 0.65), (6.5, 0.55)],
    )
    ch5 = _assemble_dual_section(stitched_4ch["c5_L"], stitched_4ch["c5_R"], sr)
    ch6, ch6_sw = _assemble_alternating_section(
        stitched_4ch["c6_L"], stitched_4ch["c6_R"], sr,
        schedule=[(6.8, 0.55), (5.8, 0.48), (4.8, 0.42), (4.0, 0.35)],
    )

    half_stride = int(round(75.0 * sr))
    half_len = half_stride + sec_xfade
    c7_l = _stitch_stream(streams_chunks["c7_L"], stride_samples=stride_samples, overlap_samples=overlap_samples, sr=sr, out_len_samples=half_len)
    c7_r = _stitch_stream(streams_chunks["c7_R"], stride_samples=stride_samples, overlap_samples=overlap_samples, sr=sr, out_len_samples=half_len)
    ch7 = _join_sections([c7_l, c7_r], sec_stride=half_stride, sec_xfade=sec_xfade)
    if ch7.shape[0] < sec_len:
        ch7 = np.concatenate([ch7, np.zeros((sec_len - ch7.shape[0], 2), dtype=np.float32)], axis=0)
    ch7 = ch7[:sec_len]

    ch8 = _assemble_dual_section(stitched_4ch["c8_L"], stitched_4ch["c8_R"], sr)

    chapters = [ch1, ch2, ch3, ch4, ch5, ch6, ch7, ch8]
    full_raw = _join_sections(chapters, sec_stride=sec_stride, sec_xfade=sec_xfade)
    pk = max(float(np.max(np.abs(full_raw))), 1e-6)
    if pk > 0.90:
        full_raw *= 0.90 / pk

    raw_flac_path = out_dir / "asmr_20min_raw.flac"
    sf.write(str(raw_flac_path), full_raw, sr, subtype="PCM_16", format="FLAC")

    bed_len = int(round(62.0 * sr))
    bed_l = _stitch_stream(streams_chunks["bed_L"], stride_samples=stride_samples, overlap_samples=overlap_samples, sr=sr, out_len_samples=bed_len)
    bed_r = _stitch_stream(streams_chunks["bed_R"], stride_samples=stride_samples, overlap_samples=overlap_samples, sr=sr, out_len_samples=bed_len)
    sf.write(str(out_dir / "countdown_bed_L.flac"), bed_l, sr, subtype="PCM_16", format="FLAC")
    sf.write(str(out_dir / "countdown_bed_R.flac"), bed_r, sr, subtype="PCM_16", format="FLAC")

    ch_metrics: dict[str, Any] = {}
    ch_names = [
        "ch1_gentle_alt", "ch2_right_warm", "ch3_left_tease", "ch4_alt_tease",
        "ch5_dual_wrap", "ch6_alt_climax", "ch7_lr_deep", "ch8_dual_climax",
    ]
    for idx, cname in enumerate(ch_names):
        ch_metrics[cname] = _compute_chunk_metrics(full_raw[idx * sec_stride : (idx + 1) * sec_stride], sr)

    speech_count = sum(1 for r in qc_rows if r["speech_flagged"])
    qc_summary = {
        "pipeline": "lora_lick_v3_20min",
        "train_steps": int(train_metrics.get("train_steps", default_steps)),
        "loss_history": train_metrics.get("loss_history", []),
        "duration_sec": round(full_raw.shape[0] / sr, 3),
        "sample_rate": sr,
        "total_chunks": len(qc_rows),
        "speech_flagged_chunks": speech_count,
        "chapter_metrics": ch_metrics,
        "alt_switches_counts": {"ch1": len(ch1_sw), "ch4": len(ch4_sw), "ch6": len(ch6_sw)},
        "chunks": qc_rows,
    }
    (out_dir / "asmr_20min_qc.json").write_text(
        json.dumps(qc_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _write_ok_flag(out_dir, "stitch")
    print(f"DONE! Saved {raw_flac_path} ({qc_summary['duration_sec']}s, speech_chunks={speech_count}) + 60s countdown beds.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Staged Colab GPU script: train / generate / qc / regen_flagged / stitch")
    parser.add_argument("--stage", choices=["train", "generate", "qc", "regen_flagged", "stitch"], default=os.environ.get("ASMR_STAGE", "train"))
    parser.add_argument("--dataset-dir", default=os.environ.get("ASMR_DATASET_DIR", "/content/dataset_v3_lick_train"))
    parser.add_argument("--out-dir", default=os.environ.get("ASMR_LORA_OUT_DIR", "/content/lora_v3_out"))
    parser.add_argument("--steps", type=int, default=int(os.environ.get("ASMR_TRAIN_STEPS", "900")))
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--seed", type=int, default=77)
    args, _ = parser.parse_known_args()

    out_dir = Path(args.out_dir)
    lora_save_dir = out_dir / "lora_ema"
    out_dir.mkdir(parents=True, exist_ok=True)
    lora_save_dir.mkdir(parents=True, exist_ok=True)

    flag_file = out_dir / f"stage_{args.stage}_ok.flag"
    if flag_file.exists():
        flag_file.unlink()

    if args.stage in ("train", "generate", "regen_flagged"):
        hf_token = os.environ.get("HF_TOKEN", "").strip()
        if not hf_token:
            print("ERROR: HF_TOKEN is missing.", file=sys.stderr)
            sys.exit(1)
        login(token=hf_token, add_to_git_credential=False)

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    device, vram_gb, amp_dtype, infer_steps = _get_hw_profile()
    print(f"[STAGE={args.stage}] Device={device} | VRAM={vram_gb:.1f} GB | AMP={amp_dtype} | Steps={args.steps}")

    if args.stage == "train":
        _stage_train(args, out_dir, lora_save_dir, device, vram_gb, amp_dtype, infer_steps)
    elif args.stage == "generate":
        _stage_generate(out_dir, lora_save_dir, device, amp_dtype, infer_steps)
    elif args.stage == "qc":
        _stage_qc(out_dir, device)
    elif args.stage == "regen_flagged":
        _stage_regen_flagged(out_dir, lora_save_dir, device, amp_dtype, infer_steps)
    elif args.stage == "stitch":
        _stage_stitch(out_dir, args.steps)


if __name__ == "__main__":
    main()
