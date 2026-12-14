"""Headless Colab GPU script: Spatial-routed 10-min neural ASMR generation from trained PEFT LoRA."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import whisper
from diffusers import StableAudioPipeline
from diffusers.models.embeddings import get_1d_rotary_pos_embed
from huggingface_hub import login
from peft import PeftModel
from scipy.signal import resample_poly

_WHISPER_BOILERPLATE: tuple[str, ...] = (
    "字幕志愿者",
    "李宗盛",
    "杨茜茜",
    "楊茜茜",
    "请不吝点赞",
    "明镜与点点",
    "明镜需要您的支持",
    "欢迎订阅明镜",
    "优优独播剧场",
    "YoYo Television",
    "中文字幕提供",
    "中文字幕",
    "Amara",
    "谢谢观看",
    "謝謝觀看",
    "感谢观看",
)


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


def _is_whisper_real_speech(res: dict[str, Any]) -> tuple[bool, str]:
    for seg in res.get("segments", []):
        txt = str(seg.get("text", "")).strip()
        if len(txt) < 2:
            continue
        if any(b in txt for b in _WHISPER_BOILERPLATE):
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
        return True, str(res.get("text", txt)).strip()
    return False, ""


def _generate_chunk(
    pipe: StableAudioPipeline,
    prompt: str,
    negative_prompt: str,
    audio_end_in_s: float,
    total_frames: int,
    overlap_frames: int,
    z_prefix: torch.Tensor | None,
    seed: int,
    num_inference_steps: int,
    guidance_scale: float,
    device: str,
) -> tuple[np.ndarray, torch.Tensor]:
    hop = int(pipe.vae.hop_length)
    latent_len = int(pipe.transformer.config.sample_size)
    in_channels = int(pipe.transformer.config.in_channels)
    do_cfg = guidance_scale > 1.0

    with torch.no_grad():
        prompt_embeds = pipe.encode_prompt(
            prompt,
            device=device,
            do_classifier_free_guidance=do_cfg,
            negative_prompt=negative_prompt if do_cfg else None,
        )
        s_start, s_end = pipe.encode_duration(
            0.0,
            audio_end_in_s,
            device=device,
            do_classifier_free_guidance=do_cfg,
            batch_size=1,
        )
        text_dur_embeds = torch.cat([prompt_embeds, s_start, s_end], dim=1)
        dur_embeds = torch.cat([s_start, s_end], dim=2)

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
            rotary_embedding = tuple(r.to(device=device, dtype=torch.bfloat16) for r in rotary_embedding)
        else:
            rotary_embedding = rotary_embedding.to(device=device, dtype=torch.bfloat16)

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

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                noise_pred = pipe.transformer(
                    latent_model_input.to(torch.bfloat16),
                    t.unsqueeze(0),
                    encoder_hidden_states=text_dur_embeds.to(torch.bfloat16),
                    global_hidden_states=dur_embeds.to(torch.bfloat16),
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
    """Align unilateral binaural chunk to L or R via physical dummy-head mirror symmetry."""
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
    """Stitch 4 polarity-aligned chunks into a 152.0s seamless stream."""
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
            blended = out[cf_start:cf_end] * np.cos(t_curve) + nxt[offset_in_overlap : offset_in_overlap + fade_len] * np.sin(t_curve)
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


def _balance_pair_per_quarter(s_l: np.ndarray, s_r: np.ndarray, sr: int, max_boost_db: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
    """Smoothly balance active loudness between independent L and R streams per quarter."""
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


def _assemble_alternating_section(s3_l: np.ndarray, s3_r: np.ndarray, sr: int) -> tuple[np.ndarray, list[dict[str, float]]]:
    """Organic valley-aligned Left <-> Right ear alternation with escalating turn cadence."""
    s_l, s_r = _balance_pair_per_quarter(s3_l, s3_r, sr, max_boost_db=3.5)
    n_samples = len(s_l)
    q_len = int(round(37.5 * sr))

    # Precompute 100ms mono energy profile across combined streams for natural quiet-valley switching
    hop = max(sr // 10, 1)
    n_win = n_samples // hop
    comb_mono = 0.5 * ((s_l[: n_win * hop, 0] + s_r[: n_win * hop, 1]))
    rms100 = np.sqrt(np.mean(comb_mono.reshape(n_win, hop) ** 2, axis=1) + 1e-12)

    schedule = [
        (11.5, 0.85),  # Q1: lingering calm alternating
        (9.0, 0.70),   # Q2: warming up
        (6.8, 0.55),   # Q3: faster rhythmic switching
        (4.8, 0.45),   # Q4: rapid teasing climax
    ]

    out = np.zeros((n_samples, 2), dtype=np.float32)
    pos = 0
    cur_side = 0  # 0=Left, 1=Right
    switches: list[dict[str, float]] = []

    while pos < n_samples:
        q_idx = min(3, pos // max(q_len, 1))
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


def _assemble_dual_section(s4_l: np.ndarray, s4_r: np.ndarray, sr: int) -> np.ndarray:
    """Simultaneous independent dual-ear fusion preserving uncorrelated head-shadow depth."""
    s_l, s_r = _balance_pair_per_quarter(s4_l, s4_r, sr, max_boost_db=4.0)
    mix = 0.72 * s_l + 0.72 * s_r
    pk = float(np.max(np.abs(mix)))
    if pk > 0.90:
        mix *= 0.90 / pk
    return mix.astype(np.float32)


def _join_sections(sections: list[np.ndarray], sec_stride: int, sec_xfade: int) -> np.ndarray:
    """Join 4 x 152.0s sections with 2.0s equal-power crossfades into exact 600.0s."""
    out = sections[0].copy()
    t_curve = np.linspace(0.0, 0.5 * math.pi, sec_xfade, dtype=np.float32)[:, None]
    for idx in range(1, len(sections)):
        nxt = sections[idx]
        cf_start = idx * sec_stride
        blended = out[cf_start : cf_start + sec_xfade] * np.cos(t_curve) + nxt[:sec_xfade] * np.sin(t_curve)
        out = np.concatenate([out[:cf_start], blended, nxt[sec_xfade:]], axis=0)
    exact_len = len(sections) * sec_stride
    return out[:exact_len].astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Spatial-routed 10-min neural ASMR generation using trained LoRA")
    parser.add_argument("--lora-dir", default=os.environ.get("ASMR_LORA_DIR", "/content/lora_ema"))
    parser.add_argument("--out-dir", default=os.environ.get("ASMR_LORA_OUT_DIR", "/content/lora_out_v2"))
    args, _ = parser.parse_known_args()

    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if not hf_token:
        print("ERROR: HF_TOKEN is missing.", file=sys.stderr)
        sys.exit(1)
    login(token=hf_token, add_to_git_credential=False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    lora_dir = Path(args.lora_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not (lora_dir / "adapter_model.safetensors").exists():
        raise FileNotFoundError(f"Missing LoRA weights in {lora_dir}")

    print(f"Loading StableAudioPipeline + PEFT LoRA from {lora_dir} on {device}...")
    pipe = StableAudioPipeline.from_pretrained(
        "stabilityai/stable-audio-open-1.0",
        torch_dtype=torch.float32,
    )
    pipe.transformer.to(device=device, dtype=torch.bfloat16)
    pipe.transformer = PeftModel.from_pretrained(pipe.transformer, str(lora_dir))
    lora_param_count = 0
    for name, p in pipe.transformer.named_parameters():
        if "lora_" in name:
            p.data = p.data.float()
            lora_param_count += p.numel()
        else:
            p.data = p.data.to(torch.bfloat16)
    assert lora_param_count > 0, "Loaded PEFT adapter contains 0 lora_ parameters!"
    print(f"Loaded PEFT LoRA parameters: {lora_param_count:,}")

    pipe.transformer.eval()
    pipe.vae.to(device=device, dtype=torch.float32).eval()
    pipe.text_encoder.to(device=device, dtype=torch.float32).eval()
    pipe.projection_model.to(device=device, dtype=torch.float32).eval()

    sr = int(pipe.vae.config.sampling_rate)
    hop = int(pipe.vae.hop_length)
    stride_frames = 808
    overlap_frames = 128
    total_frames = stride_frames + overlap_frames
    audio_end_in_s = float(total_frames * hop) / float(sr)
    stride_samples = stride_frames * hop
    overlap_samples = overlap_frames * hop

    neg_prompt = (
        "human speech, talking, whispering words, voice, singing, "
        "music, BGM, melody, mic hiss, white noise, static, loud click, harsh distortion"
    )
    tiers = [
        ("tier1_weak", "binaural close-up ASMR, ear licking, breathy exhale, left ear dominant, slow pace, soft breathy texture, with natural breathing pauses, ultra clean silent background"),
        ("tier2_warm", "binaural close-up ASMR, ear licking, left ear dominant, slow pace, moist rhythmic texture, with natural breathing pauses, ultra clean silent background"),
        ("tier3_med", "binaural close-up ASMR, ear licking, left ear dominant, medium pace, moist rhythmic texture, continuous steady flow, ultra clean silent background"),
        ("tier4_strong", "binaural close-up ASMR, ear licking, ear sucking, left ear dominant, fast pace, wet intense saliva texture, continuous steady flow, ultra clean silent background"),
    ]
    streams_spec = [
        ("s1_L", "L", 1001),
        ("s2_R", "R", 2001),
        ("s3_L", "L", 3001),
        ("s3_R", "R", 3501),
        ("s4_L", "L", 4001),
        ("s4_R", "R", 4501),
    ]

    def _gen_with_guard(prompt: str, z_prefix: torch.Tensor | None, base_seed: int) -> tuple[np.ndarray, torch.Tensor, dict[str, float], int]:
        for attempt in range(3):
            s_val = base_seed + attempt * 97
            wav, lat = _generate_chunk(
                pipe,
                prompt=prompt,
                negative_prompt=neg_prompt,
                audio_end_in_s=audio_end_in_s,
                total_frames=total_frames,
                overlap_frames=overlap_frames,
                z_prefix=z_prefix,
                seed=s_val,
                num_inference_steps=90,
                guidance_scale=6.5,
                device=device,
            )
            m = _compute_chunk_metrics(wav, sr)
            if max(m["left_db"], m["right_db"]) > -45.0 and abs(m["ild_mean_db"]) >= 10.0:
                return wav, lat[:, :, stride_frames : stride_frames + overlap_frames], m, attempt
            print(f"    [Guard retry {attempt+1}/2] seed={s_val} weak/collapsed (L={m['left_db']}, R={m['right_db']}, ILD={m['ild_mean_db']})")
        return wav, lat[:, :, stride_frames : stride_frames + overlap_frames], m, 2

    all_chunks: list[dict[str, Any]] = []
    streams_chunks: dict[str, list[dict[str, Any]]] = {}
    print("Generating 6 independent 4-chunk unilateral neural streams (24 chunks total)...")

    for stream_name, target_side, base_seed in streams_spec:
        z_prev: torch.Tensor | None = None
        stream_list: list[dict[str, Any]] = []
        for q_idx, (tier_name, prompt) in enumerate(tiers):
            seed_now = base_seed + q_idx * 17
            wav, next_z, metrics, ac_retries = _gen_with_guard(
                prompt, z_prev if q_idx > 0 else None, seed_now
            )
            item = {
                "chunk_id": len(all_chunks),
                "stream": stream_name,
                "target_side": target_side,
                "q_idx": q_idx,
                "tier": tier_name,
                "prompt": prompt,
                "repainted": q_idx > 0,
                "seed": seed_now,
                "acoustic_retries": ac_retries,
                "retries": 0,
                "wav": wav,
                "z_prefix_used": z_prev if q_idx > 0 else None,
                "native_metrics": metrics,
            }
            print(f"  Chunk {item['chunk_id']:02d} [{stream_name}->{target_side}/{tier_name}] native ILD={metrics['ild_mean_db']:+.1f}dB L={metrics['left_db']:.1f} R={metrics['right_db']:.1f}")
            all_chunks.append(item)
            stream_list.append(item)
            z_prev = next_z
        streams_chunks[stream_name] = stream_list

    # Built-in Whisper turbo QC across all 24 chunks
    pipe.to("cpu")
    torch.cuda.empty_cache()
    whisper_model = whisper.load_model("turbo", device=device)
    print("Running Whisper turbo zero-speech verification across all 24 neural chunks...")

    qc_rows: list[dict[str, Any]] = []
    for item in all_chunks:
        c_idx = item["chunk_id"]
        attempt = 0
        while True:
            audio_16k = _prepare_16k_for_whisper(item["wav"], sr)
            w_res = whisper_model.transcribe(
                audio_16k,
                language="zh",
                fp16=(device == "cuda"),
                temperature=0.0,
                beam_size=2,
                condition_on_previous_text=False,
                no_speech_threshold=0.75,
                logprob_threshold=-1.2,
                verbose=False,
            )
            hit, w_txt = _is_whisper_real_speech(w_res)
            if not hit or attempt >= 3:
                if hit:
                    print(f"  [WARN] Chunk {c_idx:02d} still flagged after 3 retries: {w_txt!r}")
                else:
                    print(f"  [QC OK] Chunk {c_idx:02d} clean ({item['stream']}/{item['tier']})")
                item["speech_flagged"] = hit
                item["whisper_text"] = w_txt
                break

            attempt += 1
            print(f"  [QC RETRY {attempt}/3] Chunk {c_idx:02d} detected speech: {w_txt!r} -> regenerating...")
            whisper_model.to("cpu")
            torch.cuda.empty_cache()
            pipe.vae.to(device=device, dtype=torch.float32)
            pipe.text_encoder.to(device=device, dtype=torch.float32)
            pipe.projection_model.to(device=device, dtype=torch.float32)
            pipe.transformer.to(device=device)

            new_seed = item["seed"] + attempt * 1009
            new_wav, _, new_metrics, _ = _gen_with_guard(
                item["prompt"], item["z_prefix_used"], new_seed
            )
            item["wav"] = new_wav
            item["seed"] = new_seed
            item["retries"] = attempt
            item["native_metrics"] = new_metrics

            pipe.to("cpu")
            torch.cuda.empty_cache()
            whisper_model.to(device)

    del whisper_model
    gc.collect()
    torch.cuda.empty_cache()

    # Polarity-align every chunk cleanly AFTER generation & Whisper QC
    for item in all_chunks:
        aligned = _align_polarity(item["wav"], item["target_side"])
        item["wav_aligned"] = aligned
        item["aligned_metrics"] = _compute_chunk_metrics(aligned, sr)
        qc_rows.append(
            {
                "chunk_id": item["chunk_id"],
                "stream": item["stream"],
                "target_side": item["target_side"],
                "tier": item["tier"],
                "acoustic_retries": item["acoustic_retries"],
                "retries": item["retries"],
                "speech_flagged": item["speech_flagged"],
                "whisper_text": item["whisper_text"],
                "aligned_metrics": item["aligned_metrics"],
            }
        )

    # Assemble 4 x 152.0s sections -> join with 2.0s crossfades -> exact 600.0s
    sec_stride = int(round(150.0 * sr))
    sec_xfade = int(round(2.0 * sr))
    sec_len = sec_stride + sec_xfade

    stitched: dict[str, np.ndarray] = {}
    for sname, s_list in streams_chunks.items():
        stitched[sname] = _stitch_stream(
            s_list,
            stride_samples=stride_samples,
            overlap_samples=overlap_samples,
            sr=sr,
            out_len_samples=sec_len,
        )

    sec1 = stitched["s1_L"]
    sec2 = stitched["s2_R"]
    sec3, alt_switches = _assemble_alternating_section(stitched["s3_L"], stitched["s3_R"], sr)
    sec4 = _assemble_dual_section(stitched["s4_L"], stitched["s4_R"], sr)

    full_raw = _join_sections([sec1, sec2, sec3, sec4], sec_stride=sec_stride, sec_xfade=sec_xfade)
    pk = max(float(np.max(np.abs(full_raw))), 1e-6)
    if pk > 0.90:
        full_raw *= 0.90 / pk

    raw_flac_path = out_dir / "asmr_10min_raw.flac"
    sf.write(str(raw_flac_path), full_raw, sr, subtype="PCM_16", format="FLAC")

    sec_metrics: dict[str, Any] = {}
    for idx, name in enumerate(["sec1_left", "sec2_right", "sec3_alt", "sec4_dual"]):
        seg = full_raw[idx * sec_stride : (idx + 1) * sec_stride]
        sec_metrics[name] = _compute_chunk_metrics(seg, sr)

    speech_count = sum(1 for r in qc_rows if r["speech_flagged"])
    qc_summary = {
        "pipeline": "spatial_routed_peft_lora_v2",
        "duration_sec": round(full_raw.shape[0] / sr, 3),
        "sample_rate": sr,
        "total_chunks": len(qc_rows),
        "speech_flagged_chunks": speech_count,
        "section_metrics": sec_metrics,
        "alternating_switches": alt_switches,
        "chunks": qc_rows,
    }
    (out_dir / "asmr_10min_qc.json").write_text(
        json.dumps(qc_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"DONE! Saved {raw_flac_path} ({qc_summary['duration_sec']}s, speech_chunks={speech_count})")
    print("SECTION METRICS:", json.dumps(sec_metrics, ensure_ascii=False))


if __name__ == "__main__":
    main()
