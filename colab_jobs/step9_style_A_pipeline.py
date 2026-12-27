"""Generic Colab GPU pipeline for multi-mode specialist LoRA training, probing, and resumable batch generation."""

from __future__ import annotations

import argparse
import base64
import gc
import json
import math
import random
import shutil
import sys
import time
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
from scipy.signal import butter, sosfiltfilt, welch

import step2_train_v3_and_gen20min as s2

# Canonical prompts matching src/build_style_A_dataset.py & src/build_tools_dataset.py verbatim
_LICK_PROMPTS: dict[tuple[str, str], str] = {
    ("mid_wet_breath", "left_ear"): "style_A binaural close-up ASMR, sensual slow to medium wet ear licking with soft warm breathing pauses and gentle exhales, left ear only",
    ("mid_wet_breath", "right_ear"): "style_A binaural close-up ASMR, sensual slow to medium wet ear licking with soft warm breathing pauses and gentle exhales, right ear only",
    ("mid_wet_breath", "dual"): "style_A binaural close-up ASMR, sensual slow to medium wet ear licking with soft warm breathing pauses and gentle exhales, both ears simultaneously",
    ("suction_kiss", "left_ear"): "style_A binaural close-up ASMR, erotic close ear-canal tongue suction and wet sealing lip-licking pulls with subtle breathing, left ear only",
    ("suction_kiss", "right_ear"): "style_A binaural close-up ASMR, erotic close ear-canal tongue suction and wet sealing lip-licking pulls with subtle breathing, right ear only",
    ("suction_kiss", "dual"): "style_A binaural close-up ASMR, erotic close ear-canal tongue suction and wet sealing lip-licking pulls with subtle breathing, both ears simultaneously",
    ("fast_flick", "left_ear"): "style_A binaural close-up ASMR, rapid agile back-and-forth wet tongue flicking and fast teasing ear licking with brief breath catches, left ear only",
    ("fast_flick", "right_ear"): "style_A binaural close-up ASMR, rapid agile back-and-forth wet tongue flicking and fast teasing ear licking with brief breath catches, right ear only",
    ("fast_flick", "dual"): "style_A binaural close-up ASMR, rapid agile back-and-forth wet tongue flicking and fast teasing ear licking with brief breath catches, both ears simultaneously",
    ("deep_wave_80", "left_ear"): "style_A binaural close-up ASMR, intense deep wet ear-canal licking and churning pressure waves with natural breathing recovery, left ear only",
    ("deep_wave_80", "right_ear"): "style_A binaural close-up ASMR, intense deep wet ear-canal licking and churning pressure waves with natural breathing recovery, right ear only",
    ("deep_wave_80", "dual"): "style_A binaural close-up ASMR, intense deep wet ear-canal licking and churning pressure waves with natural breathing recovery, both ears simultaneously",
}

_TOOL_PROMPTS: dict[tuple[str, str], str] = {
    ("rapid_ear_rub", "dual"): "tool_rapid_rub binaural close-up ASMR, fast rhythmic energetic ear rubbing and brisk binaural ear massage friction, both ears simultaneously",
    ("cotton_swab", "left_ear"): "tool_cotton_swab binaural close-up ASMR, gentle dry fluffy cotton swab ear cleaning brushing inside ear canal, left ear only",
    ("cotton_swab", "right_ear"): "tool_cotton_swab binaural close-up ASMR, gentle dry fluffy cotton swab ear cleaning brushing inside ear canal, right ear only",
}

_NEG_LICK = (
    "human speech, talking, whispering words, spoken language, dialogue, singing, humming, loud moaning, "
    "music, BGM, dry cotton swab, ear picking, tapping, wind noise, clipping, distortion, sub-bass drone, "
    "metallic robotic artifacts, distant muffled room"
)
_NEG_TOOL_RUB = (
    "human speech, talking, whispering words, dialogue, singing, music, BGM, "
    "wet ear licking, saliva clicks, tongue suction, clipping, distortion, sub-bass drone, robotic artifacts"
)
_NEG_TOOL_SWAB = (
    "human speech, talking, whispering words, dialogue, singing, music, BGM, "
    "wet ear licking, saliva, tongue suction, rapid rubbing, both ears loud, clipping, distortion, hiss, robotic artifacts"
)


def _apply_hpf(arr: np.ndarray, sr: int, cutoff_hz: float = 48.0) -> np.ndarray:
    if arr.shape[0] < 64:
        return arr.astype(np.float64, copy=True)
    sos = butter(4, float(cutoff_hz), btype="highpass", fs=sr, output="sos")
    return sosfiltfilt(sos, arr.astype(np.float64), axis=0)


def _bp_env(sig: np.ndarray, sr: int, f0: float, f1: float, hop_sec: float = 0.05) -> tuple[float, np.ndarray]:
    hi = min(float(f1), 0.48 * sr)
    lo = min(float(f0), hi - 10.0)
    sos = butter(4, [max(10.0, lo), hi], btype="bandpass", fs=sr, output="sos")
    b = sosfiltfilt(sos, sig)
    rms_db = 20.0 * math.log10(math.sqrt(float(np.mean(b * b)) + 1e-12) + 1e-12)
    hop = max(int(round(hop_sec * sr)), 1)
    n_f = len(b) // hop
    env = np.sqrt(np.mean(b[: n_f * hop].reshape(n_f, hop) ** 2, axis=1) + 1e-12) if n_f >= 2 else np.array([math.sqrt(float(np.mean(b * b)) + 1e-12)])
    return rms_db, env


def _count_onsets(env: np.ndarray, dur_sec: float, delta_db: float = 6.0, floor_db: float = -35.0) -> float:
    db = 20.0 * np.log10(env + 1e-12)
    thr = max(float(np.median(db)) + delta_db, floor_db)
    above = db > thr
    onsets = int(np.sum(np.diff(above.astype(np.int32)) == 1)) if len(above) > 1 else 0
    return onsets / max(dur_sec, 1e-6) * 10.0


def _extended_metrics(arr: np.ndarray, sr: int, target_side: str | None = None) -> dict[str, Any]:
    x = arr.astype(np.float64, copy=False)
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)
    raw_dom = x[:, 0] if target_side == "L" else (x[:, 1] if target_side == "R" else (x[:, 0] if np.mean(x[:, 0] ** 2) >= np.mean(x[:, 1] ** 2) else x[:, 1]))
    fr, pxx_r = welch(raw_dom, fs=sr, nperseg=min(4096, max(len(raw_dom), 256)))
    raw_sub30 = 100.0 * float(np.sum(pxx_r[fr < 30.0])) / (float(np.sum(pxx_r)) + 1e-18)

    y = _apply_hpf(x, sr, 48.0)
    l_ch, r_ch = y[:, 0], y[:, 1]
    l_rms = math.sqrt(float(np.mean(l_ch * l_ch)) + 1e-12)
    r_rms = math.sqrt(float(np.mean(r_ch * r_ch)) + 1e-12)
    l_db = 20.0 * math.log10(l_rms + 1e-12)
    r_db = 20.0 * math.log10(r_rms + 1e-12)
    rms_db = 20.0 * math.log10(math.sqrt(0.5 * (l_rms * l_rms + r_rms * r_rms)) + 1e-12)
    ild_db = l_db - r_db
    dom = l_ch if target_side == "L" else (r_ch if target_side == "R" else (l_ch if l_rms >= r_rms else r_ch))

    hop_a = max(int(round(0.25 * sr)), 1)
    n_win = len(dom) // hop_a
    active_frac, pause_ratio, dom_pause_ratio = 0.0, 1.0, 1.0
    if n_win >= 2:
        lw = np.sqrt(np.mean(l_ch[: n_win * hop_a].reshape(n_win, hop_a) ** 2, axis=1) + 1e-12)
        rw = np.sqrt(np.mean(r_ch[: n_win * hop_a].reshape(n_win, hop_a) ** 2, axis=1) + 1e-12)
        dw = np.sqrt(np.mean(dom[: n_win * hop_a].reshape(n_win, hop_a) ** 2, axis=1) + 1e-12)
        comb_db = 20.0 * np.log10(np.sqrt(0.5 * (lw * lw + rw * rw)) + 1e-12)
        dom_db = 20.0 * np.log10(dw + 1e-12)
        active_frac = float(np.mean(comb_db > -48.0))
        pause_ratio = float(np.mean(comb_db < -38.0))
        dom_pause_ratio = float(np.mean(dom_db < -36.0))

    dur_sec = max(len(dom) / float(sr), 1e-6)
    b_60_250, env_c = _bp_env(dom, sr, 60.0, 250.0, 0.05)
    b_250_1k, _ = _bp_env(dom, sr, 250.0, 1000.0, 0.05)
    b_1k_6k, env_hf = _bp_env(dom, sr, 1000.0, 6000.0, 0.03)
    _, env_mod = _bp_env(dom, sr, 250.0, 4000.0, 0.02)

    mod_rate_hz, mod_high_ratio = 0.0, 0.0
    if len(env_mod) >= 32:
        em = env_mod - float(np.mean(env_mod))
        spec = np.abs(np.fft.rfft(em * np.hanning(len(em)))) ** 2
        mf = np.fft.rfftfreq(len(em), d=0.02)
        band = (mf >= 0.5) & (mf <= 10.0)
        if np.any(band) and float(np.sum(spec[band])) > 1e-18:
            mod_rate_hz = float(mf[band][int(np.argmax(spec[band]))])
            mod_high_ratio = float(np.sum(spec[(mf >= 3.0) & (mf <= 9.0)]) / (np.sum(spec[band]) + 1e-18))

    fh, pxx_h = welch(dom, fs=sr, nperseg=min(4096, max(len(dom), 256)))
    mask_f = (fh >= 1000.0) & (fh <= min(8000.0, 0.48 * sr))
    flat = 0.0
    if np.any(mask_f):
        ps = np.maximum(pxx_h[mask_f], 1e-18)
        flat = math.exp(float(np.mean(np.log(ps)))) / max(float(np.mean(ps)), 1e-18)

    db_c = 20.0 * np.log10(env_c + 1e-12)
    p95_c, _, p20_c = (float(v) for v in np.percentile(db_c, [95, 50, 20]))
    return {
        "raw_sub30_pct": round(raw_sub30, 2),
        "left_db": round(l_db, 2),
        "right_db": round(r_db, 2),
        "rms_db": round(rms_db, 2),
        "peak_db": round(20.0 * math.log10(max(float(np.max(np.abs(y))), 1e-9)), 2),
        "ild_db": round(ild_db, 2),
        "active_frac": round(active_frac, 3),
        "pause_ratio": round(pause_ratio, 3),
        "dom_pause_ratio": round(dom_pause_ratio, 3),
        "b_60_250_db": round(b_60_250, 2),
        "b_250_1k_db": round(b_250_1k, 2),
        "b_1k_6k_db": round(b_1k_6k, 2),
        "canal_vs_surf_db": round(b_60_250 - b_1k_6k, 2),
        "p95_60_250_db": round(p95_c, 2),
        "swing_60_250_db": round(p95_c - p20_c, 2),
        "bursts_per_10s": round(_count_onsets(env_c, dur_sec, 6.0, -35.0), 2),
        "hf_onsets_per_10s": round(_count_onsets(env_hf, dur_sec, 6.0, -45.0), 2),
        "mod_rate_hz": round(mod_rate_hz, 3),
        "mod_high_ratio": round(mod_high_ratio, 3),
        "spec_flatness_1k_8k": round(flat, 4),
    }


def _swap_lr_prompt(p: str) -> str:
    if "left ear only" in p:
        return p.replace("left ear only", "right ear only")
    if "right ear only" in p:
        return p.replace("right ear only", "left ear only")
    return p


def _check_mode_guard(mode: str, ear_side: str, m: dict[str, Any]) -> tuple[bool, float]:
    """Generic per-mode sanity guard matching acoustic expectations."""
    pen = 0.0
    if m["raw_sub30_pct"] > 35.0:
        pen += 0.6 * (m["raw_sub30_pct"] - 35.0)
    # Guard against high-CFG runaway loudness explosions
    if m["rms_db"] > -13.5:
        pen += 4.0 * (m["rms_db"] - (-13.5))
    if ear_side in ("left_ear", "right_ear"):
        if abs(m["ild_db"]) < 8.0:
            pen += 2.0 * (8.0 - abs(m["ild_db"]))
    elif ear_side == "dual":
        if abs(m["ild_db"]) > 5.5:
            pen += 2.0 * (abs(m["ild_db"]) - 5.5)

    if mode == "mid_wet_breath":
        if m["b_60_250_db"] < -29.0:
            pen += 1.5 * (-29.0 - m["b_60_250_db"])
        if m["dom_pause_ratio"] < 0.08:
            pen += 15.0 * (0.08 - m["dom_pause_ratio"])
        if m["active_frac"] < 0.35:
            pen += 20.0 * (0.35 - m["active_frac"])
    elif mode == "suction_kiss":
        if m["b_60_250_db"] < -28.0:
            pen += 1.5 * (-28.0 - m["b_60_250_db"])
        if m["swing_60_250_db"] < 12.0:
            pen += 1.0 * (12.0 - m["swing_60_250_db"])
        if m["active_frac"] < 0.50:
            pen += 20.0 * (0.50 - m["active_frac"])
    elif mode == "fast_flick":
        if m["b_60_250_db"] < -32.0:
            pen += 1.2 * (-32.0 - m["b_60_250_db"])
        if m["b_250_1k_db"] < -31.5:
            pen += 1.5 * (-31.5 - m["b_250_1k_db"])
        if m["hf_onsets_per_10s"] < 28.0:
            pen += 0.8 * (28.0 - m["hf_onsets_per_10s"])
        if m["active_frac"] < 0.60:
            pen += 20.0 * (0.60 - m["active_frac"])
    elif mode == "deep_wave_80":
        if m["b_60_250_db"] < -30.5:
            pen += 1.5 * (-30.5 - m["b_60_250_db"])
        if m["b_250_1k_db"] < -29.0:
            pen += 1.5 * (-29.0 - m["b_250_1k_db"])
        if m["bursts_per_10s"] < 8.0:
            pen += 1.2 * (8.0 - m["bursts_per_10s"])
        if m["hf_onsets_per_10s"] < 25.0:
            pen += 0.6 * (25.0 - m["hf_onsets_per_10s"])
        if m["active_frac"] < 0.65:
            pen += 20.0 * (0.65 - m["active_frac"])
    elif mode == "rapid_ear_rub":
        if m["mod_high_ratio"] < 0.45:
            pen += 25.0 * (0.45 - m["mod_high_ratio"])
        if m["canal_vs_surf_db"] > 10.0:
            pen += 1.5 * (m["canal_vs_surf_db"] - 10.0)
        if abs(m["ild_db"]) > 5.0:
            pen += 2.0 * (abs(m["ild_db"]) - 5.0)
        if m["active_frac"] < 0.50:
            pen += 20.0 * (0.50 - m["active_frac"])
        if m["rms_db"] < -36.0:
            pen += 1.5 * (-36.0 - m["rms_db"])
    elif mode == "cotton_swab":
        if m["rms_db"] < -53.0:
            pen += 1.5 * (-53.0 - m["rms_db"])
        if m["b_60_250_db"] > -18.0:
            pen += 1.5 * (m["b_60_250_db"] - (-18.0))
        if abs(m["ild_db"]) < 10.0:
            pen += 2.0 * (10.0 - abs(m["ild_db"]))
        if m["active_frac"] < 0.05:
            pen += 30.0 * (0.05 - m["active_frac"])

    ok = pen <= 0.01
    return ok, round((30.0 if ok else 0.0) - pen, 3)


_EXTRA_BP: tuple[str, ...] = (
    "thank you",
    "thanks for watching",
    "i'm going to go to the next video",
    "i'm not sure how to do this",
    "continuing",
    "продолжение следует",
    "구독과 좋아요",
    "영상에서 만나요",
    "치즈가 너무 좋아요",
    "너무 맛있",
    "訂閱",
    "按讚",
    "おやすみなさい",
    "お疲れ様",
    "お疲れさま",
    "ありがとうございます",
)


def _whisper_check_stereo(w_model: Any, whisper_mod: Any, wav: np.ndarray, sr: int, ear_side: str, use_fp16: bool) -> tuple[bool, str]:
    from scipy.signal import resample_poly

    l_db = 20.0 * math.log10(math.sqrt(float(np.mean(wav[:, 0] ** 2)) + 1e-12) + 1e-12)
    r_db = 20.0 * math.log10(math.sqrt(float(np.mean(wav[:, 1] ** 2)) + 1e-12) + 1e-12)
    probes: list[np.ndarray] = []
    if l_db > -42.0 and l_db >= r_db - 12.0:
        probes.append(wav[:, 0])
    if r_db > -42.0 and r_db >= l_db - 12.0:
        probes.append(wav[:, 1])
    if not probes:
        return False, ""

    for ch in probes:
        s16 = resample_poly(ch, 160, 441).astype(np.float32) if sr == 44100 else ch.astype(np.float32)
        pk = float(np.max(np.abs(s16)))
        if pk > 1e-3:
            s16 = (s16 * min(4.0, 0.70 / pk)).astype(np.float32)
        res = s2._transcribe_cjk_auto(w_model, whisper_mod, s16, use_fp16=use_fp16)
        flagged, txt = s2._is_whisper_real_speech(res)
        if flagged:
            low = txt.lower().strip(" .!,?~。，！？")
            if any(b in low for b in _EXTRA_BP):
                continue
            return True, txt
    return False, ""


def _train_specialist_lora(
    args: argparse.Namespace,
    out_dir: Path,
    probe_specs: list[dict[str, Any]],
    device: str,
    vram_gb: float,
    amp_dtype: torch.dtype,
) -> None:
    dataset_dir = Path(args.dataset_dir)
    records = [json.loads(l) for l in (dataset_dir / "metadata.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    steps = int(args.steps)
    probes_dir = out_dir / "probes"
    probes_dir.mkdir(parents=True, exist_ok=True)

    pipe = StableAudioPipeline.from_pretrained("stabilityai/stable-audio-open-1.0", torch_dtype=torch.float32)
    sr = int(pipe.vae.config.sampling_rate)
    hop = int(pipe.vae.hop_length)
    latent_len = int(pipe.transformer.config.sample_size)
    target_samples = latent_len * hop
    stride_f, overlap_f = 754, 64
    total_f = stride_f + overlap_f
    audio_end = float(total_f * hop) / float(sr)

    # Pre-encode all probe prompt/neg pairs BEFORE unloading T5
    probe_conds: dict[tuple[str, float], tuple[torch.Tensor, torch.Tensor]] = {}
    for ps in probe_specs:
        key = (ps["prompt"], float(ps["cfg"]))
        if key not in probe_conds:
            enc = s2._preencode_prompts(pipe, [ps["prompt"]], ps["neg_prompt"], audio_end, float(ps["cfg"]), device)
            probe_conds[key] = enc[ps["prompt"]]

    cache_path = out_dir / "cached_latents.pt"
    if cache_path.exists():
        cached_items = torch.load(str(cache_path), weights_only=False)
        print(f"[train] Loaded cached latents: {len(cached_items)}", flush=True)
    else:
        pipe.vae.to(device=device, dtype=torch.float32).eval()
        pipe.text_encoder.to(device).eval()
        pipe.projection_model.to(device).eval()
        pipe.transformer.to("cpu")

        cond_cache: dict[tuple[str, float], tuple[torch.Tensor, torch.Tensor]] = {}
        cached_items = []
        batch_buf: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

        def _get_cond(prompt_txt: str, sec_val: float) -> tuple[torch.Tensor, torch.Tensor]:
            min_v = max(1.0, float(pipe.projection_model.config.min_value))
            max_v = min(47.5, float(pipe.projection_model.config.max_value))
            sc = round(max(min_v, min(max_v, sec_val)), 1)
            k = (prompt_txt, sc)
            if k not in cond_cache:
                with torch.no_grad():
                    pe = pipe.encode_prompt(prompt_txt, device=device, do_classifier_free_guidance=False)
                    ss, se = pipe.encode_duration(0.0, sc, device=device, do_classifier_free_guidance=False, batch_size=1)
                    cond_cache[k] = (
                        torch.cat([pe, ss, se], dim=1)[0].half().cpu(),
                        torch.cat([ss, se], dim=2)[0].half().cpu(),
                    )
            return cond_cache[k]

        def _flush() -> None:
            if not batch_buf:
                return
            bw = torch.stack([x[0] for x in batch_buf]).to(device=device, dtype=torch.float32)
            dist = pipe.vae.encode(bw).latent_dist
            mc, sc = dist.mean.half().cpu(), dist.std.half().cpu()
            for bi, (_, eh, gh) in enumerate(batch_buf):
                cached_items.append({"mean": mc[bi], "std": sc[bi], "enc_h": eh, "glob_h": gh})
            batch_buf.clear()

        with torch.no_grad():
            for idx, rec in enumerate(records, start=1):
                cp = dataset_dir / rec["file_name"]
                if not cp.exists():
                    continue
                arr, fs = sf.read(str(cp), dtype="float32", always_2d=True)
                if arr.shape[1] < 2 or fs != sr:
                    continue
                orig_sec = min(arr.shape[0] / sr, target_samples / sr)
                wav = torch.from_numpy(arr[:target_samples, :2].T.copy())
                wav = s2._apply_tail_fade(wav, sr, fade_ms=20.0)
                if wav.shape[1] < target_samples:
                    wav = F.pad(wav, (0, target_samples - wav.shape[1]))
                variants = [(wav, rec["prompt"])]
                if rec.get("ear_side") in ("left_ear", "right_ear"):
                    variants.append((wav[[1, 0], :], _swap_lr_prompt(rec["prompt"])))
                elif getattr(args, "swap_dual", False) and rec.get("ear_side") == "dual":
                    variants.append((wav[[1, 0], :], rec["prompt"]))
                for vw, vp in variants:
                    eh, gh = _get_cond(vp, orig_sec)
                    batch_buf.append((vw, eh, gh))
                    if len(batch_buf) >= 2:
                        _flush()
                if idx % 40 == 0 or idx == len(records):
                    if idx == len(records):
                        _flush()
                    print(f"  Cached {idx}/{len(records)} -> {len(cached_items)} samples", flush=True)
            _flush()
        torch.save(cached_items, str(cache_path))

    pipe.vae.to("cpu")
    pipe.text_encoder = None
    pipe.projection_model = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    all_idxs = list(range(len(cached_items)))
    rng_val = random.Random(2026)
    rng_val.shuffle(all_idxs)
    n_val = min(10, max(2, len(all_idxs) // 16))
    val_idxs = all_idxs[:n_val]
    train_idxs = all_idxs[n_val:]

    pipe.transformer.to(device=device, dtype=amp_dtype)
    targets = s2._discover_lora_targets(pipe.transformer)
    lora_cfg = LoraConfig(
        r=args.lora_rank, lora_alpha=args.lora_alpha, lora_dropout=0.05, bias="none", target_modules=targets
    )
    transformer = get_peft_model(pipe.transformer, lora_cfg)
    transformer.print_trainable_parameters()
    for p in transformer.parameters():
        p.data = p.data.float() if p.requires_grad else p.data.to(amp_dtype)

    trainable = [p for p in transformer.parameters() if p.requires_grad]
    ema_decay = 0.990
    ema_shadow = [p.detach().clone().float() for p in trainable]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-2)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    warmup = min(80, max(10, steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda st: (st + 1) / warmup
        if st < warmup
        else max(0.10, 0.5 * (1.0 + math.cos(math.pi * (st - warmup) / max(1, steps - warmup)))),
    )
    rotary = get_1d_rotary_pos_embed(pipe.rotary_embed_dim, latent_len + 1, use_real=True, repeat_interleave_real=False)
    rotary = tuple(r.to(device=device, dtype=amp_dtype) for r in rotary) if isinstance(rotary, tuple) else rotary.to(device=device, dtype=amp_dtype)

    gen_val = torch.Generator(device="cpu").manual_seed(777)
    val_ts = (0.25, 0.50, 0.75)
    val_tensors = []
    for vi in val_idxs:
        it = cached_items[vi]
        x0_v = it["mean"].float() + it["std"].float() * torch.randn(it["std"].shape, generator=gen_val)
        for tv in val_ts:
            eps_n = torch.randn(x0_v.shape, generator=gen_val)
            phi_v = tv * (0.5 * math.pi)
            al_v, sg_v = math.cos(phi_v), math.sin(phi_v)
            val_tensors.append((tv, al_v * x0_v + sg_v * eps_n, al_v * eps_n - sg_v * x0_v, it["enc_h"], it["glob_h"]))

    def _eval_val() -> dict[str, float]:
        transformer.eval()
        by_t: dict[float, list[float]] = {tv: [] for tv in val_ts}
        with torch.no_grad():
            for tv, nl_v, vt_v, eh_v, gh_v in val_tensors:
                t_v = torch.full((1,), tv, device=device, dtype=torch.float32)
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    vp = transformer(
                        nl_v.unsqueeze(0).to(device=device, dtype=amp_dtype),
                        t_v,
                        encoder_hidden_states=eh_v.unsqueeze(0).to(device=device, dtype=amp_dtype),
                        global_hidden_states=gh_v.unsqueeze(0).to(device=device, dtype=amp_dtype),
                        rotary_embedding=rotary,
                        return_dict=False,
                    )[0]
                    by_t[tv].append(float(F.mse_loss(vp.float(), vt_v.unsqueeze(0).to(device=device)).item()))
        transformer.train()
        res = {f"t{int(tv*100)}": round(float(np.mean(vs)), 5) for tv, vs in by_t.items()}
        res["mean"] = round(float(np.mean([v for vs in by_t.values() for v in vs])), 5)
        return res

    pipe.transformer = transformer

    def _run_probes(step_num: int, is_final: bool) -> list[dict[str, Any]]:
        print(f"  [probe @ step {step_num}] Saving EMA snapshot...", flush=True)
        live_backup = [p.detach().clone() for p in trainable]
        with torch.no_grad():
            for p, sp in zip(trainable, ema_shadow):
                p.copy_(sp.to(p.dtype))
        transformer.eval()
        snap_dir = out_dir / f"lora_ema_step{step_num}"
        transformer.save_pretrained(str(snap_dir))

        pipe.vae.to(device=device, dtype=torch.float32).eval()
        rows: list[dict[str, Any]] = []
        active_specs = [ps for ps in probe_specs if is_final or ps.get("mid_step", False)]
        for ps in active_specs:
            t_cpu, d_cpu = probe_conds[(ps["prompt"], float(ps["cfg"]))]
            side_code = "L" if ps["ear_side"] == "left_ear" else ("R" if ps["ear_side"] == "right_ear" else None)
            fname = f"probe_s{step_num}_{ps['tag']}_cfg{int(round(float(ps['cfg'])*10))}.flac"
            wav, _ = s2._generate_chunk(
                pipe, t_cpu, d_cpu, total_f, overlap_f,
                z_prefix=None, seed=int(ps["seed"]), num_inference_steps=50,
                guidance_scale=float(ps["cfg"]), device=device, amp_dtype=amp_dtype,
            )
            if side_code:
                wav = s2._align_polarity(wav, side_code)
            wav_c = np.clip(wav, -0.99, 0.99).astype(np.float32)
            sf.write(str(probes_dir / fname), wav_c, sr, subtype="PCM_16", format="FLAC")
            m = _extended_metrics(wav_c, sr, target_side=side_code)
            ok, sc = _check_mode_guard(ps["mode"], ps["ear_side"], m)
            row = {
                "file": f"probes/{fname}",
                "step": step_num,
                "snapshot": snap_dir.name,
                "tag": ps["tag"],
                "mode": ps["mode"],
                "ear_side": ps["ear_side"],
                "cfg": float(ps["cfg"]),
                "seed": int(ps["seed"]),
                "acoustic_ok": ok,
                "acoustic_score": sc,
                **m,
            }
            rows.append(row)
            print(
                f"    [{fname}] 60-250={m['b_60_250_db']:5.1f} 1k-6k={m['b_1k_6k_db']:5.1f} "
                f"pause={m['dom_pause_ratio']:.2f} mod={m['mod_rate_hz']:.2f} hfOn={m['hf_onsets_per_10s']:4.1f} "
                f"flat={m['spec_flatness_1k_8k']:.2f} ILD={m['ild_db']:+5.1f} ok={ok}",
                flush=True,
            )
        pipe.vae.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        with torch.no_grad():
            for p, bp in zip(trainable, live_backup):
                p.copy_(bp)
        del live_backup
        transformer.train()
        return rows

    if vram_gb >= 22.0:
        mb, ga, use_gc = 4, 2, False
    elif vram_gb >= 14.0:
        mb, ga, use_gc = 2, 2, True
    else:
        mb, ga, use_gc = 1, 4, True
    if use_gc:
        pipe.transformer.base_model.model.enable_gradient_checkpointing()
    print(f"[train] {args.stage} | Train={len(train_idxs)} Val={len(val_idxs)} | steps={steps} mb={mb} ga={ga} gc={use_gc} VRAM={vram_gb:.1f}GB", flush=True)

    mid_probe_step = int(args.mid_probe_step)
    val_hist: list[dict[str, Any]] = [{"step": 0, **_eval_val()}]
    print(f"  [val step 0/{steps}] {val_hist[0]}", flush=True)

    pool = list(train_idxs)
    ptr = len(pool)
    loss_hist: list[dict[str, float]] = []
    probe_results: list[dict[str, Any]] = []
    t0 = time.time()

    def _next(bs: int):
        nonlocal ptr
        ms, ss, es, gs = [], [], [], []
        for _ in range(bs):
            if ptr >= len(pool):
                random.shuffle(pool)
                ptr = 0
            it = cached_items[pool[ptr]]
            ptr += 1
            ms.append(it["mean"]); ss.append(it["std"]); es.append(it["enc_h"]); gs.append(it["glob_h"])
        mb_t = torch.stack(ms).float().to(device)
        sb_t = torch.stack(ss).float().to(device)
        return mb_t + sb_t * torch.randn_like(sb_t), torch.stack(es).to(device), torch.stack(gs).to(device)

    transformer.train()
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        acc = 0.0
        for _ in range(ga):
            x0, eb, gb = _next(mb)
            t = torch.sigmoid(torch.randn(mb, device=device)).clamp(1e-4, 1.0 - 1e-4)
            phi = t * (0.5 * math.pi)
            al = torch.cos(phi).view(mb, 1, 1)
            sg = torch.sin(phi).view(mb, 1, 1)
            eps = torch.randn_like(x0)
            nl = al * x0 + sg * eps
            vt = al * eps - sg * x0
            dm = torch.rand(mb, device=device) < 0.10
            if torch.any(dm):
                eb = eb.clone()
                eb[dm] = 0.0
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                li = nl.to(amp_dtype)
                if use_gc:
                    li = li.requires_grad_(True)
                vp = transformer(
                    li, t,
                    encoder_hidden_states=eb.to(amp_dtype),
                    global_hidden_states=gb.to(amp_dtype),
                    rotary_embedding=rotary,
                    return_dict=False,
                )[0]
                loss = F.mse_loss(vp.float(), vt.float()) / float(ga)
            scaler.scale(loss).backward()
            acc += float(loss.item())
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        with torch.no_grad():
            for sp, p in zip(ema_shadow, trainable):
                sp.mul_(ema_decay).add_(p.detach().float(), alpha=1.0 - ema_decay)

        if step == 1 or step % 50 == 0 or step == steps:
            el = max(time.time() - t0, 1e-6)
            eta = (steps - step) * (el / step) / 60.0
            print(f"  [step {step:4d}/{steps}] loss={acc:.5f} lr={sched.get_last_lr()[0]:.2e} (ETA={eta:.1f}m)", flush=True)
            loss_hist.append({"step": step, "loss": round(acc, 5), "lr": sched.get_last_lr()[0]})
        if step % 150 == 0 or step == steps:
            vv = _eval_val()
            val_hist.append({"step": step, **vv})
            print(f"  [val step {step:4d}/{steps}] {vv}", flush=True)
        if step == mid_probe_step:
            probe_results.extend(_run_probes(step, is_final=False))
        elif step == steps:
            probe_results.extend(_run_probes(step, is_final=True))

    # Save final EMA adapter directly as lora_ema (keep mid-step snapshot too)
    lora_final = out_dir / "lora_ema"
    if lora_final.exists():
        shutil.rmtree(lora_final)
    shutil.copytree(out_dir / f"lora_ema_step{steps}", lora_final)

    del opt, scaler, ema_shadow, pipe
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    import whisper
    print("[probe QC] Running Whisper zero-speech check on all probes...", flush=True)
    w_model = whisper.load_model("turbo" if device == "cuda" else "small", device=device)
    for row in probe_results:
        wav, fs = sf.read(str(out_dir / row["file"]), dtype="float32", always_2d=True)
        flagged, wtxt = _whisper_check_stereo(w_model, whisper, wav, fs, row["ear_side"], use_fp16=(device == "cuda"))
        row["speech_flagged"] = bool(flagged)
        row["whisper_text"] = wtxt
        row["gate_pass"] = bool(row["acoustic_ok"] and not flagged)
    del w_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    (out_dir / "probe_metrics.json").write_text(json.dumps({"probes": probe_results}, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "train_metrics.json").write_text(
        json.dumps(
            {
                "stage": args.stage,
                "train_steps": steps,
                "lora_rank": args.lora_rank,
                "lora_alpha": args.lora_alpha,
                "lr": args.lr,
                "train_samples": len(train_idxs),
                "val_samples": len(val_idxs),
                "vram_gb": round(vram_gb, 2),
                "loss_history": loss_hist,
                "val_loss_history": val_hist,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"[train DONE] {args.stage} | probes={len(probe_results)} pass={sum(1 for r in probe_results if r['gate_pass'])}", flush=True)


def _stage_gen_batch(args: argparse.Namespace, out_dir: Path, device: str, amp_dtype: torch.dtype) -> None:
    raw_spec = args.batch_spec.strip()
    if raw_spec.startswith("b64:"):
        raw_spec = base64.b64decode(raw_spec[4:]).decode("utf-8")
    batch_spec = json.loads(raw_spec)
    slots: list[dict[str, Any]] = batch_spec["slots"]
    stride_f = int(batch_spec.get("stride_f", 754))
    overlap_f = int(batch_spec.get("overlap_f", 64))
    total_f = stride_f + overlap_f
    infer_steps = int(batch_spec.get("infer_steps", args.infer_steps))
    max_attempts = int(batch_spec.get("max_attempts", 8))

    chunks_dir = out_dir / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    lora_dir = Path(args.lora_dir) if args.lora_dir else (out_dir / "lora_ema")

    pipe = StableAudioPipeline.from_pretrained("stabilityai/stable-audio-open-1.0", torch_dtype=torch.float32)
    sr = int(pipe.vae.config.sampling_rate)
    hop = int(pipe.vae.hop_length)
    audio_end = float(total_f * hop) / float(sr)

    tr = PeftModel.from_pretrained(pipe.transformer, str(lora_dir))
    tr.to(device=device, dtype=amp_dtype).eval()
    pipe.transformer = tr

    cond_map: dict[tuple[str, str, float], tuple[torch.Tensor, torch.Tensor]] = {}
    for sl in slots:
        neg = sl.get("neg_prompt", _NEG_LICK)
        key = (sl["prompt"], neg, float(sl["cfg"]))
        if key not in cond_map:
            enc = s2._preencode_prompts(pipe, [sl["prompt"]], neg, audio_end, float(sl["cfg"]), device)
            cond_map[key] = enc[sl["prompt"]]

    pipe.text_encoder = None
    pipe.projection_model = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    pipe.vae.to(device=device, dtype=torch.float32).eval()

    meta_list: list[dict[str, Any]] = []
    for idx, sl in enumerate(slots, start=1):
        slot_id = str(sl["slot_id"])
        mode = str(sl["mode"])
        ear_side = str(sl["ear_side"])
        side_code = "L" if ear_side == "left_ear" else ("R" if ear_side == "right_ear" else None)
        cfg_val = float(sl["cfg"])
        base_seed = int(sl["seed"])
        t_cpu, d_cpu = cond_map[(sl["prompt"], sl.get("neg_prompt", _NEG_LICK), cfg_val)]

        best_wav: np.ndarray | None = None
        best_m: dict[str, Any] = {}
        best_sc = -1e9
        best_ok = False
        used_att = 0

        for att in range(max_attempts):
            seed_now = base_seed + att * 173
            wav, _ = s2._generate_chunk(
                pipe, t_cpu, d_cpu, total_f, overlap_f,
                z_prefix=None, seed=seed_now, num_inference_steps=infer_steps,
                guidance_scale=cfg_val, device=device, amp_dtype=amp_dtype,
            )
            if side_code:
                wav = s2._align_polarity(wav, side_code)
            m = _extended_metrics(wav, sr, target_side=side_code)
            ok, sc = _check_mode_guard(mode, ear_side, m)
            if best_wav is None or sc > best_sc:
                best_wav, best_m, best_sc, best_ok, used_att = wav, m, sc, ok, att
            if ok:
                break

        assert best_wav is not None
        fname = f"{slot_id}.flac"
        sf.write(str(chunks_dir / fname), np.clip(best_wav, -0.99, 0.99).astype(np.float32), sr, subtype="PCM_16", format="FLAC")
        meta_list.append({
            **sl,
            "file": f"chunks/{fname}",
            "acoustic_ok": best_ok,
            "acoustic_score": best_sc,
            "acoustic_retries": used_att,
            "speech_flagged": False,
            "whisper_text": "",
            "speech_retries": 0,
            "metrics": best_m,
        })
        print(f"[gen {idx}/{len(slots)} {slot_id}] {mode}/{ear_side} ok={best_ok} tries={used_att+1} 60-250={best_m['b_60_250_db']:.1f} ILD={best_m['ild_db']:+.1f}", flush=True)

    # Whisper QC + up to 3 speech regen rounds while pipe is still loaded on GPU
    import whisper
    for qc_round in range(1, 4):
        pipe.transformer.to("cpu")
        pipe.vae.to("cpu")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        w_model = whisper.load_model("turbo" if device == "cuda" else "small", device=device)
        flagged: list[dict[str, Any]] = []
        for rec in meta_list:
            if qc_round > 1 and not rec["speech_flagged"]:
                continue
            wav, fs = sf.read(str(out_dir / rec["file"]), dtype="float32", always_2d=True)
            fl, txt = _whisper_check_stereo(w_model, whisper, wav, fs, rec["ear_side"], use_fp16=(device == "cuda"))
            rec["speech_flagged"] = bool(fl)
            rec["whisper_text"] = txt
            if fl:
                flagged.append(rec)
                print(f"  [QC round {qc_round} SPEECH FLAG] {rec['slot_id']} -> {txt!r}", flush=True)
        del w_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if not flagged or qc_round == 3:
            break

        pipe.transformer.to(device=device, dtype=amp_dtype).eval()
        pipe.vae.to(device=device, dtype=torch.float32).eval()
        for rec in flagged:
            rec["speech_retries"] = int(rec.get("speech_retries", 0)) + 1
            side_code = "L" if rec["ear_side"] == "left_ear" else ("R" if rec["ear_side"] == "right_ear" else None)
            t_cpu, d_cpu = cond_map[(rec["prompt"], rec.get("neg_prompt", _NEG_LICK), float(rec["cfg"]))]
            new_seed = int(rec["seed"]) + rec["speech_retries"] * 2111
            best_wav = None
            best_m = {}
            best_sc = -1e9
            best_ok = False
            for att in range(6):
                wav, _ = s2._generate_chunk(
                    pipe, t_cpu, d_cpu, total_f, overlap_f,
                    z_prefix=None, seed=new_seed + att * 173, num_inference_steps=infer_steps,
                    guidance_scale=float(rec["cfg"]), device=device, amp_dtype=amp_dtype,
                )
                if side_code:
                    wav = s2._align_polarity(wav, side_code)
                m = _extended_metrics(wav, sr, target_side=side_code)
                ok, sc = _check_mode_guard(rec["mode"], rec["ear_side"], m)
                if best_wav is None or sc > best_sc:
                    best_wav, best_m, best_sc, best_ok = wav, m, sc, ok
                if ok:
                    break
            assert best_wav is not None
            sf.write(str(out_dir / rec["file"]), np.clip(best_wav, -0.99, 0.99).astype(np.float32), sr, subtype="PCM_16", format="FLAC")
            rec["acoustic_ok"] = best_ok
            rec["acoustic_score"] = best_sc
            rec["metrics"] = best_m

    (out_dir / "batch_meta.json").write_text(json.dumps({"slots": meta_list}, indent=2, ensure_ascii=False), encoding="utf-8")
    still_fl = [r["slot_id"] for r in meta_list if r["speech_flagged"]]
    print(f"[gen_batch DONE] total={len(meta_list)} speech_remaining={len(still_fl)} {still_fl}", flush=True)


def _lick_probe_specs() -> list[dict[str, Any]]:
    return [
        {"tag": "mid_breath_L", "mode": "mid_wet_breath", "ear_side": "left_ear", "prompt": _LICK_PROMPTS[("mid_wet_breath", "left_ear")], "neg_prompt": _NEG_LICK, "cfg": 3.5, "seed": 8101, "mid_step": True},
        {"tag": "suction_L", "mode": "suction_kiss", "ear_side": "left_ear", "prompt": _LICK_PROMPTS[("suction_kiss", "left_ear")], "neg_prompt": _NEG_LICK, "cfg": 3.5, "seed": 8102, "mid_step": True},
        {"tag": "fast_flick_L", "mode": "fast_flick", "ear_side": "left_ear", "prompt": _LICK_PROMPTS[("fast_flick", "left_ear")], "neg_prompt": _NEG_LICK, "cfg": 3.5, "seed": 8103, "mid_step": True},
        {"tag": "deep80_L", "mode": "deep_wave_80", "ear_side": "left_ear", "prompt": _LICK_PROMPTS[("deep_wave_80", "left_ear")], "neg_prompt": _NEG_LICK, "cfg": 3.5, "seed": 8104, "mid_step": True},
        {"tag": "mid_breath_L", "mode": "mid_wet_breath", "ear_side": "left_ear", "prompt": _LICK_PROMPTS[("mid_wet_breath", "left_ear")], "neg_prompt": _NEG_LICK, "cfg": 4.5, "seed": 8111, "mid_step": False},
        {"tag": "suction_L", "mode": "suction_kiss", "ear_side": "left_ear", "prompt": _LICK_PROMPTS[("suction_kiss", "left_ear")], "neg_prompt": _NEG_LICK, "cfg": 4.5, "seed": 8112, "mid_step": False},
        {"tag": "fast_flick_L", "mode": "fast_flick", "ear_side": "left_ear", "prompt": _LICK_PROMPTS[("fast_flick", "left_ear")], "neg_prompt": _NEG_LICK, "cfg": 4.5, "seed": 8113, "mid_step": False},
        {"tag": "deep80_L", "mode": "deep_wave_80", "ear_side": "left_ear", "prompt": _LICK_PROMPTS[("deep_wave_80", "left_ear")], "neg_prompt": _NEG_LICK, "cfg": 4.5, "seed": 8114, "mid_step": False},
        {"tag": "mid_breath_R", "mode": "mid_wet_breath", "ear_side": "right_ear", "prompt": _LICK_PROMPTS[("mid_wet_breath", "right_ear")], "neg_prompt": _NEG_LICK, "cfg": 4.0, "seed": 8121, "mid_step": False},
        {"tag": "suction_dual", "mode": "suction_kiss", "ear_side": "dual", "prompt": _LICK_PROMPTS[("suction_kiss", "dual")], "neg_prompt": _NEG_LICK, "cfg": 4.0, "seed": 8131, "mid_step": False},
        {"tag": "fast_flick_dual", "mode": "fast_flick", "ear_side": "dual", "prompt": _LICK_PROMPTS[("fast_flick", "dual")], "neg_prompt": _NEG_LICK, "cfg": 4.0, "seed": 8132, "mid_step": False},
        {"tag": "deep80_dual", "mode": "deep_wave_80", "ear_side": "dual", "prompt": _LICK_PROMPTS[("deep_wave_80", "dual")], "neg_prompt": _NEG_LICK, "cfg": 4.0, "seed": 8133, "mid_step": False},
    ]


def _tools_probe_specs() -> list[dict[str, Any]]:
    return [
        {"tag": "rapid_rub_dual", "mode": "rapid_ear_rub", "ear_side": "dual", "prompt": _TOOL_PROMPTS[("rapid_ear_rub", "dual")], "neg_prompt": _NEG_TOOL_RUB, "cfg": 3.5, "seed": 8201, "mid_step": True},
        {"tag": "cotton_swab_L", "mode": "cotton_swab", "ear_side": "left_ear", "prompt": _TOOL_PROMPTS[("cotton_swab", "left_ear")], "neg_prompt": _NEG_TOOL_SWAB, "cfg": 3.5, "seed": 8202, "mid_step": True},
        {"tag": "rapid_rub_dual", "mode": "rapid_ear_rub", "ear_side": "dual", "prompt": _TOOL_PROMPTS[("rapid_ear_rub", "dual")], "neg_prompt": _NEG_TOOL_RUB, "cfg": 4.5, "seed": 8211, "mid_step": False},
        {"tag": "cotton_swab_L", "mode": "cotton_swab", "ear_side": "left_ear", "prompt": _TOOL_PROMPTS[("cotton_swab", "left_ear")], "neg_prompt": _NEG_TOOL_SWAB, "cfg": 4.5, "seed": 8212, "mid_step": False},
    ]


def _rapid_rub_probe_specs() -> list[dict[str, Any]]:
    p = _TOOL_PROMPTS[("rapid_ear_rub", "dual")]
    return [
        {"tag": "rapid_rub_s1", "mode": "rapid_ear_rub", "ear_side": "dual", "prompt": p, "neg_prompt": _NEG_TOOL_RUB, "cfg": 3.5, "seed": 8301, "mid_step": True},
        {"tag": "rapid_rub_s2", "mode": "rapid_ear_rub", "ear_side": "dual", "prompt": p, "neg_prompt": _NEG_TOOL_RUB, "cfg": 4.5, "seed": 8302, "mid_step": True},
        {"tag": "rapid_rub_s3", "mode": "rapid_ear_rub", "ear_side": "dual", "prompt": p, "neg_prompt": _NEG_TOOL_RUB, "cfg": 3.5, "seed": 8311, "mid_step": False},
        {"tag": "rapid_rub_s4", "mode": "rapid_ear_rub", "ear_side": "dual", "prompt": p, "neg_prompt": _NEG_TOOL_RUB, "cfg": 4.5, "seed": 8312, "mid_step": False},
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generic multi-mode ASMR LoRA training & batch generation pipeline")
    parser.add_argument("--stage", required=True, choices=["train_lick", "train_tools", "train_rapid_rub", "gen_batch"])
    parser.add_argument("--dataset-dir", default="/content/dataset")
    parser.add_argument("--out-dir", default="/content/pipeline_out")
    parser.add_argument("--lora-dir", default="")
    parser.add_argument("--hf-token", default="")
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--mid-probe-step", type=int, default=500)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--infer-steps", type=int, default=50)
    parser.add_argument("--batch-spec", default="")
    parser.add_argument("--swap-dual", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    flag_path = out_dir / f"stage_{args.stage}_ok.flag"
    if flag_path.exists():
        flag_path.unlink()

    if args.hf_token:
        login(token=args.hf_token)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)) if device == "cuda" else 0.0
    is_ampere = device == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8
    amp_dtype = torch.bfloat16 if is_ampere else (torch.float16 if device == "cuda" else torch.float32)

    if args.stage == "train_lick":
        _train_specialist_lora(args, out_dir, _lick_probe_specs(), device, vram_gb, amp_dtype)
    elif args.stage == "train_tools":
        _train_specialist_lora(args, out_dir, _tools_probe_specs(), device, vram_gb, amp_dtype)
    elif args.stage == "train_rapid_rub":
        args.swap_dual = True
        _train_specialist_lora(args, out_dir, _rapid_rub_probe_specs(), device, vram_gb, amp_dtype)
    elif args.stage == "gen_batch":
        _stage_gen_batch(args, out_dir, device, amp_dtype)

    flag_path.write_text("ok\n", encoding="utf-8")


if __name__ == "__main__":
    main()
