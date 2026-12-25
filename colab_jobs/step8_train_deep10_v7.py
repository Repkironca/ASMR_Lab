"""Staged Colab GPU script: VAE Depth-10 ceiling check, specialist LoRA v7 training with 38s probes, and progressive bed generation."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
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

# Exact 3 canonical prompts shared verbatim with src/build_v7_pure_deep10.py
_P7_DEEP_L = (
    "binaural extreme close-up ASMR, wet tongue penetrating deep inside ear canal, "
    "heavy rhythmic eardrum suction and thick wet cavity squelching, left ear only"
)
_P7_DEEP_R = (
    "binaural extreme close-up ASMR, wet tongue penetrating deep inside ear canal, "
    "heavy rhythmic eardrum suction and thick wet cavity squelching, right ear only"
)
_NEG_DEEP10 = (
    "sub-bass drone, low frequency rumble, wind, blowing air, clipping, distortion, "
    "distant, quiet, faint, shallow outer ear, dry tapping, ear picking, "
    "bright, treble, crisp, sharp clicks, harsh high frequency, loud saliva clicking, surface mouth sounds, hiss, "
    "human speech, talking, whispering words, voice, moaning, humming, music, BGM"
)


def _apply_hpf_30(arr: np.ndarray, sr: int, cutoff_hz: float = 30.0) -> np.ndarray:
    if arr.shape[0] < 64:
        return arr.astype(np.float64, copy=True)
    sos = butter(4, float(cutoff_hz), btype="highpass", fs=sr, output="sos")
    return sosfiltfilt(sos, arr.astype(np.float64), axis=0)


def _bp_stats(sig: np.ndarray, sr: int, f0: float, f1: float) -> tuple[float, np.ndarray]:
    sos = butter(4, [float(f0), float(f1)], btype="bandpass", fs=sr, output="sos")
    b = sosfiltfilt(sos, sig)
    rms_db = 20.0 * math.log10(math.sqrt(float(np.mean(b * b)) + 1e-12) + 1e-12)
    hop = max(int(round(0.05 * sr)), 1)
    n_f = len(b) // hop
    if n_f >= 2:
        env = np.sqrt(np.mean(b[: n_f * hop].reshape(n_f, hop) ** 2, axis=1) + 1e-12)
    else:
        env = np.array([math.sqrt(float(np.mean(b * b)) + 1e-12)], dtype=np.float64)
    return rms_db, env


def _audible_depth10_metrics(
    arr: np.ndarray,
    sr: int,
    target_side: str | None = None,
) -> dict[str, Any]:
    """Exact mirror of src.build_v7_pure_deep10.audible_depth10_metrics (after 4th-order 30Hz HPF)."""
    x = arr.astype(np.float64, copy=False)
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)
    elif x.shape[1] > 2:
        x = x[:, :2]

    raw_l_rms = math.sqrt(float(np.mean(x[:, 0] ** 2)) + 1e-12)
    raw_r_rms = math.sqrt(float(np.mean(x[:, 1] ** 2)) + 1e-12)
    if target_side == "L":
        raw_dom = x[:, 0]
    elif target_side == "R":
        raw_dom = x[:, 1]
    else:
        raw_dom = x[:, 0] if raw_l_rms >= raw_r_rms else x[:, 1]

    freqs_r, pxx_r = welch(raw_dom, fs=sr, nperseg=min(4096, max(len(raw_dom), 256)))
    raw_sub30_pct = 100.0 * float(np.sum(pxx_r[freqs_r < 30.0])) / (float(np.sum(pxx_r)) + 1e-18)

    y = _apply_hpf_30(x, sr, cutoff_hz=30.0)
    l_ch, r_ch = y[:, 0], y[:, 1]
    l_rms = math.sqrt(float(np.mean(l_ch * l_ch)) + 1e-12)
    r_rms = math.sqrt(float(np.mean(r_ch * r_ch)) + 1e-12)
    l_db = 20.0 * math.log10(l_rms + 1e-12)
    r_db = 20.0 * math.log10(r_rms + 1e-12)
    rms_db = 20.0 * math.log10(math.sqrt(0.5 * (l_rms * l_rms + r_rms * r_rms)) + 1e-12)
    ild_db = l_db - r_db

    dom = l_ch if target_side == "L" else (r_ch if target_side == "R" else (l_ch if l_rms >= r_rms else r_ch))
    b_30_55_db, _ = _bp_stats(dom, sr, 30.0, 55.0)
    b_60_250_db, env_c = _bp_stats(dom, sr, 60.0, 250.0)
    b_250_1k_db, env_m = _bp_stats(dom, sr, 250.0, 1000.0)
    b_1k_6k_db, _ = _bp_stats(dom, sr, 1000.0, 6000.0)

    freqs_h, pxx_h = welch(dom, fs=sr, nperseg=min(4096, max(len(dom), 256)))
    tot_h = float(np.sum(pxx_h[freqs_h >= 30.0])) + 1e-18
    hp30_sub55_pct = 100.0 * float(np.sum(pxx_h[(freqs_h >= 30.0) & (freqs_h < 55.0)])) / tot_h

    db_c = 20.0 * np.log10(env_c + 1e-12)
    p95_c, med_c, p20_c = (float(v) for v in np.percentile(db_c, [95, 50, 20]))
    swing_c = p95_c - p20_c
    above = db_c > max(med_c + 6.0, -35.0)
    onsets = int(np.sum(np.diff(above.astype(np.int32)) == 1)) if len(above) > 1 else 0
    bursts_per_10s = onsets / max(len(dom) / float(sr), 1e-6) * 10.0

    corr_cc = 0.0
    if len(env_c) > 2 and len(env_m) == len(env_c) and np.std(env_c) > 1e-12 and np.std(env_m) > 1e-12:
        corr_cc = float(np.corrcoef(env_c, env_m)[0, 1])

    return {
        "raw_sub30_pct": round(raw_sub30_pct, 2),
        "hp30_sub55_pct": round(hp30_sub55_pct, 2),
        "left_db": round(l_db, 2),
        "right_db": round(r_db, 2),
        "rms_db": round(rms_db, 2),
        "peak_db": round(20.0 * math.log10(max(float(np.max(np.abs(y))), 1e-9)), 2),
        "ild_db": round(ild_db, 2),
        "b_30_55_db": round(b_30_55_db, 2),
        "b_60_250_db": round(b_60_250_db, 2),
        "b_250_1k_db": round(b_250_1k_db, 2),
        "b_1k_6k_db": round(b_1k_6k_db, 2),
        "canal_vs_surf_db": round(b_60_250_db - b_1k_6k_db, 2),
        "canal_vs_rumble_db": round(b_60_250_db - b_30_55_db, 2),
        "p95_60_250_db": round(p95_c, 2),
        "med_60_250_db": round(med_c, 2),
        "swing_60_250_db": round(swing_c, 2),
        "bursts_per_10s": round(bursts_per_10s, 2),
        "corr_canal_cavity": round(corr_cc, 3),
    }


def _score_depth10(m: dict[str, Any], tier: str = "probe", speech_flagged: bool = False) -> tuple[bool, float]:
    """Score audible Depth-10 quality against Step 3 / Step 4 hard gates."""
    if tier == "deep_mid":
        req_b60, req_b250, max_sub55, max_sub30 = -22.0, -31.5, 50.0, 40.0
        req_cs, req_p95, req_bursts, req_ild = 11.0, -16.0, 7.0, 8.0
    elif tier == "climax":
        req_b60, req_b250, max_sub55, max_sub30 = -20.0, -30.5, 45.0, 35.0
        req_cs, req_p95, req_bursts, req_ild = 12.0, -14.0, 8.0, 8.0
    else:  # "probe" (Step 3 Hard Gate)
        req_b60, req_b250, max_sub55, max_sub30 = -20.5, -30.5, 48.0, 35.0
        req_cs, req_p95, req_bursts, req_ild = 11.5, -14.5, 7.0, 8.0

    pen = 0.0
    if m["raw_sub30_pct"] > max_sub30:
        pen += 0.6 * (m["raw_sub30_pct"] - max_sub30)
    if m["hp30_sub55_pct"] > max_sub55:
        pen += 0.8 * (m["hp30_sub55_pct"] - max_sub55)
    if m["b_60_250_db"] < req_b60:
        pen += 2.5 * (req_b60 - m["b_60_250_db"])
    if m["b_250_1k_db"] < req_b250:
        pen += 2.0 * (req_b250 - m["b_250_1k_db"])
    if m["canal_vs_surf_db"] < req_cs:
        pen += 1.5 * (req_cs - m["canal_vs_surf_db"])
    if m["p95_60_250_db"] < req_p95:
        pen += 2.0 * (req_p95 - m["p95_60_250_db"])
    if m["bursts_per_10s"] < req_bursts:
        pen += 1.2 * (req_bursts - m["bursts_per_10s"])
    if abs(m["ild_db"]) < req_ild:
        pen += 1.0 * (req_ild - abs(m["ild_db"]))
    if speech_flagged:
        pen += 100.0

    ok = (
        not speech_flagged
        and m["raw_sub30_pct"] <= max_sub30
        and m["hp30_sub55_pct"] <= max_sub55
        and m["b_60_250_db"] >= req_b60
        and m["b_250_1k_db"] >= req_b250
        and m["canal_vs_surf_db"] >= req_cs
        and m["p95_60_250_db"] >= req_p95
        and m["bursts_per_10s"] >= req_bursts
        and abs(m["ild_db"]) >= req_ild
    )
    bonus = (
        -0.18 * abs(m["b_60_250_db"] - (-17.0))
        - 0.14 * abs(m["b_250_1k_db"] - (-26.5))
        - 0.08 * abs(m["canal_vs_surf_db"] - 19.4)
        - 0.06 * abs(m["bursts_per_10s"] - 15.0)
    )
    score = (30.0 if ok else 0.0) - pen + bonus
    return bool(ok), round(float(score), 3)


def _select_vae_ref_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select two diverse high-depth reference clips generically by ear-canal energy metrics."""
    ranked = sorted(
        records,
        key=lambda r: float(r.get("b_60_250_db", -99.0)) + 0.35 * float(r.get("canal_vs_surf_db", 0.0)),
        reverse=True,
    )
    picked: list[dict[str, Any]] = []
    for r in ranked:
        if r.get("ear_side") == "left_ear":
            picked.append(r)
            break
    if not picked and ranked:
        picked.append(ranked[0])
    # Pick a second distinct clip (prefer a different time/side or source for diversity)
    for r in ranked:
        if len(picked) >= 2:
            break
        if all(p["file_name"] != r["file_name"] for p in picked):
            if r.get("source_tag") != picked[0].get("source_tag") or abs(
                float(r.get("source_start_sec", 0.0)) - float(picked[0].get("source_start_sec", 0.0))
            ) >= 600.0:
                picked.append(r)
    for r in ranked:
        if len(picked) >= 2:
            break
        if all(p["file_name"] != r["file_name"] for p in picked):
            picked.append(r)
    return picked[:2]


def _stage_vae_check(args: argparse.Namespace, out_dir: Path, device: str) -> None:
    dataset_dir = Path(args.dataset_dir)
    records = [json.loads(l) for l in (dataset_dir / "metadata.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    picked = _select_vae_ref_records(records)
    if not picked:
        raise RuntimeError("No clips found in metadata.jsonl for VAE check")

    pipe = StableAudioPipeline.from_pretrained("stabilityai/stable-audio-open-1.0", torch_dtype=torch.float32)
    sr = int(pipe.vae.config.sampling_rate)
    hop = int(pipe.vae.hop_length)
    latent_len = int(pipe.transformer.config.sample_size)
    target_samples = latent_len * hop
    vae = pipe.vae.to(device=device, dtype=torch.float32).eval()
    del pipe.transformer, pipe.text_encoder, pipe.projection_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    cases: list[dict[str, Any]] = []
    with torch.no_grad():
        for idx, rec in enumerate(picked):
            arr, fs = sf.read(str(dataset_dir / rec["file_name"]), dtype="float32", always_2d=True)
            n_use = min(arr.shape[0], target_samples)
            orig = arr[:n_use, :2].copy()
            pad_n = target_samples - n_use
            wav_t = torch.from_numpy(orig.T.copy())
            if pad_n > 0:
                wav_t = F.pad(wav_t, (0, pad_n))
            wav_t = wav_t.unsqueeze(0).to(device=device, dtype=torch.float32)

            z = vae.encode(wav_t).latent_dist.mean
            recon_t = vae.decode(z).sample
            recon = recon_t[0, :, :n_use].detach().cpu().numpy().T.astype(np.float32)

            m_orig = _audible_depth10_metrics(orig, fs)
            m_recon = _audible_depth10_metrics(recon, sr)
            loss_60_250 = round(float(m_orig["b_60_250_db"] - m_recon["b_60_250_db"]), 2)
            loss_250_1k = round(float(m_orig["b_250_1k_db"] - m_recon["b_250_1k_db"]), 2)
            case_pass = (loss_60_250 <= 4.0) and (loss_250_1k <= 4.0)

            sf.write(str(out_dir / f"vae_orig_{idx}.flac"), np.clip(orig, -0.99, 0.99), fs, subtype="PCM_16", format="FLAC")
            sf.write(str(out_dir / f"vae_recon_{idx}.flac"), np.clip(recon, -0.99, 0.99), sr, subtype="PCM_16", format="FLAC")
            cases.append({
                "index": idx,
                "clip": rec["file_name"],
                "source_tag": rec.get("source_tag"),
                "source_start_sec": rec.get("source_start_sec"),
                "orig": m_orig,
                "recon": m_recon,
                "loss_60_250_db": loss_60_250,
                "loss_250_1k_db": loss_250_1k,
                "case_pass": case_pass,
            })
            print(
                f"[VAE check #{idx}] {rec['file_name']} (t={rec.get('source_start_sec')}s) | "
                f"60-250: {m_orig['b_60_250_db']:.1f}->{m_recon['b_60_250_db']:.1f} (loss={loss_60_250:+.2f}dB) | "
                f"250-1k: {m_orig['b_250_1k_db']:.1f}->{m_recon['b_250_1k_db']:.1f} (loss={loss_250_1k:+.2f}dB) | "
                f"raw<30%: {m_orig['raw_sub30_pct']:.1f}->{m_recon['raw_sub30_pct']:.1f} | pass={case_pass}"
            )

    vae_pass = all(c["case_pass"] for c in cases)
    report = {"vae_pass": vae_pass, "cases": cases}
    (out_dir / "vae_check_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if not vae_pass:
        print("GATE_0_FAILED: VAE loses > 4.0 dB in 60-250 Hz or 250-1000 Hz!", flush=True)
        sys.exit(2)
    print("GATE_0_PASSED: Stable Audio Open VAE preserves Depth-10 ear-canal bands.", flush=True)


def _swap_v7_lr(p: str) -> str:
    if "left ear only" in p:
        return p.replace("left ear only", "right ear only")
    if "right ear only" in p:
        return p.replace("right ear only", "left ear only")
    return p


def _stage_train_v7(
    args: argparse.Namespace,
    out_dir: Path,
    device: str,
    vram_gb: float,
    amp_dtype: torch.dtype,
) -> None:
    dataset_dir = Path(args.dataset_dir)
    records = [json.loads(l) for l in (dataset_dir / "metadata.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    steps = int(args.steps)
    if vram_gb < 16.0 and steps > 700:
        print(f"[v7 train] VRAM={vram_gb:.1f}GB < 16GB, capping steps {steps} -> 700 for fast T4 completion.")
        steps = 700

    probes_dir = out_dir / "probes"
    probes_dir.mkdir(parents=True, exist_ok=True)

    pipe = StableAudioPipeline.from_pretrained("stabilityai/stable-audio-open-1.0", torch_dtype=torch.float32)
    sr = int(pipe.vae.config.sampling_rate)
    hop = int(pipe.vae.hop_length)
    latent_len = int(pipe.transformer.config.sample_size)
    target_samples = latent_len * hop
    stride_f, overlap_f = 824, 64
    total_f = stride_f + overlap_f
    audio_end = float(total_f * hop) / float(sr)

    # Pre-encode probe prompt conditioning BEFORE unloading T5 / projection_model
    enc_probe = s2._preencode_prompts(pipe, [_P7_DEEP_L], _NEG_DEEP10, audio_end, 5.0, device)
    probe_t_cpu, probe_d_cpu = enc_probe[_P7_DEEP_L]

    cache_path = out_dir / "cached_latents_v7.pt"
    if cache_path.exists():
        cached_items = torch.load(str(cache_path), weights_only=False)
        print(f"[v7 train] Loaded cached latents: {len(cached_items)}")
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
                    variants.append((wav[[1, 0], :], _swap_v7_lr(rec["prompt"])))
                for vw, vp in variants:
                    eh, gh = _get_cond(vp, orig_sec)
                    batch_buf.append((vw, eh, gh))
                    if len(batch_buf) >= 2:
                        _flush()
                if idx % 50 == 0 or idx == len(records):
                    if idx == len(records):
                        _flush()
                    print(f"  Cached {idx}/{len(records)} -> {len(cached_items)} samples")
            _flush()
        torch.save(cached_items, str(cache_path))

    # Free text encoder / projection_model completely during training; keep VAE on CPU until probe steps
    pipe.vae.to("cpu")
    pipe.text_encoder = None
    pipe.projection_model = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Deterministic 8-clip validation holdout
    all_idxs = list(range(len(cached_items)))
    rng_val = random.Random(2026)
    rng_val.shuffle(all_idxs)
    n_val = min(8, max(2, len(all_idxs) // 12))
    val_idxs = all_idxs[:n_val]
    train_idxs = all_idxs[n_val:]
    print(f"[v7 train] Train={len(train_idxs)}, Val={len(val_idxs)} | steps={steps} | VRAM={vram_gb:.1f}GB")

    pipe.transformer.to(device=device, dtype=amp_dtype)
    targets = s2._discover_lora_targets(pipe.transformer)
    lora_cfg = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        target_modules=targets,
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

    # Multi-timestep validation tensors (t = 0.25, 0.50, 0.75)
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

    def _run_step_probes(step_num: int) -> list[dict[str, Any]]:
        print(f"  [v7 probe @ step {step_num}] Swapping in EMA weights & saving snapshot...")
        live_backup = [p.detach().clone() for p in trainable]
        with torch.no_grad():
            for p, sp in zip(trainable, ema_shadow):
                p.copy_(sp.to(p.dtype))
        transformer.eval()
        snap_dir = out_dir / f"lora_ema_step{step_num}"
        transformer.save_pretrained(str(snap_dir))

        pipe.vae.to(device=device, dtype=torch.float32).eval()
        step_rows: list[dict[str, Any]] = []
        for cfg_val, seed_off in ((1.5, 0), (2.5, 1), (3.5, 2), (5.0, 3)):
            fname = f"probe_s{step_num}_L_cfg{int(round(cfg_val*10))}.flac"
            wav, _ = s2._generate_chunk(
                pipe, probe_t_cpu, probe_d_cpu, total_f, overlap_f,
                z_prefix=None,
                seed=7100 + seed_off,
                num_inference_steps=50,
                guidance_scale=cfg_val,
                device=device,
                amp_dtype=amp_dtype,
            )
            wav = s2._align_polarity(wav, "L")
            wav_clip = np.clip(wav, -0.99, 0.99).astype(np.float32)
            sf.write(str(probes_dir / fname), wav_clip, sr, subtype="PCM_16", format="FLAC")
            m = _audible_depth10_metrics(wav_clip, sr, target_side="L")
            ok, sc = _score_depth10(m, tier="probe", speech_flagged=False)
            row = {
                "file": f"probes/{fname}",
                "step": step_num,
                "cfg": cfg_val,
                "seed": 7100 + seed_off,
                "snapshot": snap_dir.name,
                "acoustic_ok": ok,
                "acoustic_score": sc,
                **m,
            }
            step_rows.append(row)
            print(
                f"    [{fname}] 60-250={m['b_60_250_db']:5.1f} 250-1k={m['b_250_1k_db']:5.1f} "
                f"C-S={m['canal_vs_surf_db']:+5.1f} <30%={m['raw_sub30_pct']:4.1f} 30-55%={m['hp30_sub55_pct']:4.1f} "
                f"p95={m['p95_60_250_db']:5.1f} bursts={m['bursts_per_10s']:4.1f} ILD={m['ild_db']:+5.1f} ok={ok} sc={sc}"
            )
        pipe.vae.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        with torch.no_grad():
            for p, bp in zip(trainable, live_backup):
                p.copy_(bp)
        del live_backup
        transformer.train()
        return step_rows

    if vram_gb >= 22.0:
        mb, ga, use_gc = 4, 2, False
    elif vram_gb >= 14.0:
        mb, ga, use_gc = 2, 2, True
    else:
        mb, ga, use_gc = 1, 4, True
    if use_gc:
        pipe.transformer.base_model.model.enable_gradient_checkpointing()
    print(f"[v7 train] r={args.lora_rank}, alpha={args.lora_alpha}, lr={args.lr}, mb={mb}, ga={ga}, gc={use_gc}, steps={steps}")

    v0 = _eval_val()
    val_hist: list[dict[str, Any]] = [{"step": 0, **v0}]
    print(f"  [v7 val step    0/{steps}] {v0}")

    probe_steps = sorted({s for s in (450, steps) if 0 < s <= steps})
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
            print(f"  [v7 step {step:4d}/{steps}] loss={acc:.5f} lr={sched.get_last_lr()[0]:.2e} (ETA={eta:.1f}m)", flush=True)
            loss_hist.append({"step": step, "loss": round(acc, 5), "lr": sched.get_last_lr()[0]})
        if step % 150 == 0 or step == steps:
            vv = _eval_val()
            val_hist.append({"step": step, **vv})
            print(f"  [v7 val step {step:4d}/{steps}] {vv}", flush=True)
        if step in probe_steps:
            probe_results.extend(_run_step_probes(step))

    # Free transformer/optimizer before running Whisper zero-speech check on all saved probes
    del opt, scaler, ema_shadow, pipe
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    import whisper
    print("[v7 probe QC] Running Whisper zero-speech check on all saved probes...")
    w_model = whisper.load_model("turbo" if device == "cuda" else "small", device=device)
    for row in probe_results:
        wav, fs = sf.read(str(out_dir / row["file"]), dtype="float32", always_2d=True)
        a16 = s2._prepare_16k_for_whisper(wav, fs)
        res = s2._transcribe_cjk_auto(w_model, whisper, a16, use_fp16=(device == "cuda"))
        flagged, wtxt = s2._is_whisper_real_speech(res)
        ok_f, sc_f = _score_depth10(row, tier="probe", speech_flagged=flagged)
        row["speech_flagged"] = bool(flagged)
        row["whisper_text"] = wtxt
        row["gate_pass"] = ok_f
        row["final_score"] = sc_f
    del w_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    best = max(probe_results, key=lambda r: r["final_score"])
    best_snap = out_dir / best["snapshot"]
    lora_final = out_dir / "lora_ema"
    lora_best = out_dir / "lora_ema_best"
    for dst in (lora_final, lora_best):
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(best_snap, dst)

    probe_report = {
        "best_probe": best,
        "any_gate_pass": any(r["gate_pass"] for r in probe_results),
        "all_probes": sorted(probe_results, key=lambda r: r["final_score"], reverse=True),
    }
    (out_dir / "probe_metrics.json").write_text(json.dumps(probe_report, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "train_metrics.json").write_text(
        json.dumps(
            {
                "train_steps": steps,
                "lora_rank": args.lora_rank,
                "lora_alpha": args.lora_alpha,
                "lr": args.lr,
                "train_samples": len(train_idxs),
                "val_samples": len(val_idxs),
                "vram_gb": round(vram_gb, 2),
                "loss_history": loss_hist,
                "val_loss_history": val_hist,
                "best_probe": best,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"[v7 train DONE] Best probe={best['file']} step={best['step']} cfg={best['cfg']} gate_pass={best['gate_pass']} score={best['final_score']}", flush=True)


def _gen_12_deep_chunks(
    pipe: StableAudioPipeline,
    enc_pos: dict[str, tuple[torch.Tensor, torch.Tensor]],
    prompt: str,
    side: str,
    chunk_id: int,
    tier: str,
    base_seed: int,
    guidance: float,
    sr: int,
    total_f: int,
    overlap_f: int,
    infer_steps: int,
    device: str,
    amp_dtype: torch.dtype,
    max_attempts: int = 10,
) -> tuple[np.ndarray, dict[str, Any], int]:
    t_cpu, d_cpu = enc_pos[prompt]
    best_wav: np.ndarray | None = None
    best_m: dict[str, Any] = {}
    best_att = 0

    for att in range(max_attempts):
        seed_now = base_seed + att * 173
        wav, _ = s2._generate_chunk(
            pipe, t_cpu, d_cpu, total_f, overlap_f,
            z_prefix=None, seed=seed_now,
            num_inference_steps=infer_steps,
            guidance_scale=guidance,
            device=device, amp_dtype=amp_dtype,
        )
        wav = s2._align_polarity(wav, side)
        m = _audible_depth10_metrics(wav, sr, target_side=side)
        ok, sc = _score_depth10(m, tier=tier, speech_flagged=False)
        m["tier"] = tier
        m["sanity_ok"] = ok
        m["sanity_score"] = sc
        if best_wav is None or sc > best_m["sanity_score"]:
            best_wav, best_m, best_att = wav, m, att
        if ok:
            return np.clip(wav, -0.99, 0.99).astype(np.float32), m, att
        print(
            f"    [v7 guard ch{chunk_id} {side} {tier} try {att+1}/{max_attempts}] seed={seed_now} "
            f"60-250={m['b_60_250_db']:.1f} 250-1k={m['b_250_1k_db']:.1f} C-S={m['canal_vs_surf_db']:+.1f} "
            f"<30%={m['raw_sub30_pct']:.1f} 30-55%={m['hp30_sub55_pct']:.1f} bursts={m['bursts_per_10s']:.1f} ILD={m['ild_db']:+.1f}",
            flush=True,
        )
    assert best_wav is not None
    return np.clip(best_wav, -0.99, 0.99).astype(np.float32), best_m, best_att


def _chunk_plan(seed_overrides: dict[str, int] | None = None) -> list[dict[str, Any]]:
    # Generate ONLY the 12 pure Depth-10 chunks: ch2..ch7 for L and R (1:16-5:04)
    ov = seed_overrides or {}
    plan: list[dict[str, Any]] = []
    for side, prompt, seed_base in (("L", _P7_DEEP_L, 7300), ("R", _P7_DEEP_R, 7400)):
        for ci in range(2, 8):
            tier = "deep_mid" if ci in (2, 3) else "climax"
            key = f"{side}_ch{ci}"
            base_s = int(ov[key]) if key in ov else (seed_base + ci * 19)
            plan.append({
                "chunk_id": len(plan),
                "stream": f"bed_{side}",
                "local_idx": ci,
                "side": side,
                "prompt": prompt,
                "tier": tier,
                "base_seed": base_s,
            })
    return plan


def _load_gen_pipe(lora_dir: Path, guidance: float, device: str, amp_dtype: torch.dtype):
    pipe = StableAudioPipeline.from_pretrained("stabilityai/stable-audio-open-1.0", torch_dtype=torch.float32)
    sr = int(pipe.vae.config.sampling_rate)
    hop = int(pipe.vae.hop_length)
    stride_f, overlap_f = 824, 64
    total_f = stride_f + overlap_f
    audio_end = float(total_f * hop) / float(sr)

    tr = PeftModel.from_pretrained(pipe.transformer, str(lora_dir))
    tr.to(device=device, dtype=amp_dtype).eval()
    pipe.transformer = tr
    enc = s2._preencode_prompts(pipe, [_P7_DEEP_L, _P7_DEEP_R], _NEG_DEEP10, audio_end, guidance, device)
    pipe.text_encoder = None
    pipe.projection_model = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    pipe.vae.to(device=device, dtype=torch.float32).eval()
    return pipe, enc, sr, hop, stride_f, overlap_f, total_f


def _stage_generate_v7(args: argparse.Namespace, out_dir: Path, device: str, amp_dtype: torch.dtype) -> None:
    chunks_dir = out_dir / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    lora_dir = Path(args.lora_dir) if args.lora_dir else (out_dir / "lora_ema")
    pipe, enc, sr, hop, stride_f, overlap_f, total_f = _load_gen_pipe(lora_dir, args.guidance_scale, device, amp_dtype)

    seed_overrides: dict[str, int] = {}
    if args.seed_overrides:
        raw_ov = args.seed_overrides.strip()
        if raw_ov.startswith("b64:"):
            import base64
            raw_ov = base64.b64decode(raw_ov[4:]).decode("utf-8")
        seed_overrides = json.loads(raw_ov)
    print(f"[v7 gen] seed_overrides={seed_overrides}", flush=True)
    meta_list: list[dict[str, Any]] = []
    climax_failures: list[str] = []
    for item in _chunk_plan(seed_overrides):
        wav, m, att = _gen_12_deep_chunks(
            pipe, enc, item["prompt"], item["side"], item["chunk_id"], item["tier"],
            item["base_seed"], args.guidance_scale, sr, total_f, overlap_f,
            args.infer_steps, device, amp_dtype, max_attempts=20 if item["tier"] == "climax" else 12,
        )
        fname = f"v7_{item['side']}_ch{item['local_idx']}.flac"
        sf.write(str(chunks_dir / fname), wav, sr, subtype="PCM_16", format="FLAC")
        rec = {
            **item,
            "file": f"chunks/{fname}",
            "retries": 0,
            "acoustic_retries": att,
            "speech_flagged": False,
            "whisper_text": "",
            "metrics": m,
        }
        meta_list.append(rec)
        print(
            f"[v7 gen {fname} ({item['tier']})] ok={m['sanity_ok']} tries={att+1} "
            f"60-250={m['b_60_250_db']:.1f} 250-1k={m['b_250_1k_db']:.1f} C-S={m['canal_vs_surf_db']:+.1f} bursts={m['bursts_per_10s']:.1f}",
            flush=True,
        )
        if item["tier"] == "climax" and not m["sanity_ok"]:
            climax_failures.append(fname)

    (out_dir / "chunks_meta.json").write_text(json.dumps(meta_list, indent=2, ensure_ascii=False), encoding="utf-8")
    if climax_failures:
        print(f"CLIMAX_GUARD_FAILED: {climax_failures}", flush=True)
        sys.exit(3)


def _stage_qc_v7(out_dir: Path, device: str) -> None:
    import whisper
    meta_list = json.loads((out_dir / "chunks_meta.json").read_text(encoding="utf-8"))
    w_model = whisper.load_model("turbo" if device == "cuda" else "small", device=device)
    flagged_ids: list[int] = []
    for rec in meta_list:
        wav, fs = sf.read(str(out_dir / rec["file"]), dtype="float32", always_2d=True)
        a16 = s2._prepare_16k_for_whisper(wav, fs)
        res = s2._transcribe_cjk_auto(w_model, whisper, a16, use_fp16=(device == "cuda"))
        fl, txt = s2._is_whisper_real_speech(res)
        rec["speech_flagged"] = bool(fl)
        rec["whisper_text"] = txt
        if fl:
            flagged_ids.append(int(rec["chunk_id"]))
            print(f"  [QC SPEECH FLAG] {rec['file']} -> {txt!r}")
    (out_dir / "chunks_meta.json").write_text(json.dumps(meta_list, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "flagged_chunks.json").write_text(json.dumps(flagged_ids), encoding="utf-8")
    print(f"[v7 qc] flagged={len(flagged_ids)} {flagged_ids}", flush=True)


def _stage_regen_v7(args: argparse.Namespace, out_dir: Path, device: str, amp_dtype: torch.dtype) -> None:
    flagged_ids = set(json.loads((out_dir / "flagged_chunks.json").read_text(encoding="utf-8")))
    if not flagged_ids:
        return
    meta_list = json.loads((out_dir / "chunks_meta.json").read_text(encoding="utf-8"))
    lora_dir = Path(args.lora_dir) if args.lora_dir else (out_dir / "lora_ema")
    pipe, enc, sr, hop, stride_f, overlap_f, total_f = _load_gen_pipe(lora_dir, args.guidance_scale, device, amp_dtype)
    for rec in meta_list:
        if int(rec["chunk_id"]) not in flagged_ids:
            continue
        rec["retries"] = int(rec.get("retries", 0)) + 1
        new_seed = int(rec["base_seed"]) + rec["retries"] * 1999
        wav, m, att = _gen_12_deep_chunks(
            pipe, enc, rec["prompt"], rec["side"], rec["chunk_id"], rec["tier"],
            new_seed, args.guidance_scale, sr, total_f, overlap_f,
            args.infer_steps, device, amp_dtype, max_attempts=20 if rec["tier"] == "climax" else 12,
        )
        sf.write(str(out_dir / rec["file"]), wav, sr, subtype="PCM_16", format="FLAC")
        rec["acoustic_retries"] = att
        rec["metrics"] = m
        rec["speech_flagged"] = False
        if rec["tier"] == "climax" and not m["sanity_ok"]:
            (out_dir / "chunks_meta.json").write_text(json.dumps(meta_list, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"CLIMAX_GUARD_FAILED_ON_REGEN: {rec['file']}", flush=True)
            sys.exit(3)
    (out_dir / "chunks_meta.json").write_text(json.dumps(meta_list, indent=2, ensure_ascii=False), encoding="utf-8")


def _stage_stitch_v7(args: argparse.Namespace, out_dir: Path) -> None:
    meta_list = json.loads((out_dir / "chunks_meta.json").read_text(encoding="utf-8"))
    sr = 44100
    hop = 2048
    stride_samples = 824 * hop
    overlap_samples = 64 * hop
    out_total_samples = int(round(304.0 * sr))

    for side, act1_arg in (("L", args.act1_l), ("R", args.act1_r)):
        sub = sorted([r for r in meta_list if r["side"] == side], key=lambda r: int(r["local_idx"]))
        deep_items = []
        for r in sub:
            wav, fs = sf.read(str(out_dir / r["file"]), dtype="float32", always_2d=True)
            if fs != sr:
                raise ValueError(f"SR mismatch: {fs}")
            wav_hp = _apply_hpf_30(wav, sr, cutoff_hz=30.0).astype(np.float32)
            deep_items.append({"wav_aligned": wav_hp, "repainted": False, "retries": r.get("retries", 0)})

        deep_len = out_total_samples - 2 * stride_samples
        deep_stream = s2._stitch_stream(deep_items, stride_samples, overlap_samples, sr, deep_len)

        act1_path = Path(act1_arg) if act1_arg else None
        if act1_path and act1_path.exists():
            a1_raw, a1_sr = sf.read(str(act1_path), dtype="float32", always_2d=True)
            if a1_sr != sr:
                raise ValueError(f"Act1 SR mismatch: {a1_sr}")
            need_a1 = 2 * stride_samples + overlap_samples
            a1_seg = _apply_hpf_30(a1_raw[:need_a1, :2], sr, cutoff_hz=30.0).astype(np.float32)
            if a1_seg.shape[0] < need_a1:
                a1_seg = np.pad(a1_seg, ((0, need_a1 - a1_seg.shape[0]), (0, 0)))
            t_cf = np.linspace(0.0, 0.5 * math.pi, overlap_samples, dtype=np.float32)[:, None]
            cf_start = 2 * stride_samples
            blended = a1_seg[cf_start : cf_start + overlap_samples] * np.cos(t_cf) + deep_stream[:overlap_samples] * np.sin(t_cf)
            full_bed = np.concatenate([a1_seg[:cf_start], blended, deep_stream[overlap_samples:]], axis=0)
        else:
            # Fallback if no Act1 uploaded
            full_bed = deep_stream

        if full_bed.shape[0] < out_total_samples:
            full_bed = np.pad(full_bed, ((0, out_total_samples - full_bed.shape[0]), (0, 0)))
        full_bed = np.clip(full_bed[:out_total_samples], -0.99, 0.99).astype(np.float32)
        sf.write(str(out_dir / f"bed_5min_v7_{side}.flac"), full_bed, sr, subtype="PCM_16", format="FLAC")

    qc_summary = {
        "pipeline": "lora_deep10_v7",
        "guidance_scale": args.guidance_scale,
        "bed_sec": 304.0,
        "total_deep_chunks": len(meta_list),
        "speech_flagged_chunks": sum(1 for r in meta_list if r.get("speech_flagged")),
        "sanity_failed_chunks": sum(1 for r in meta_list if not r.get("metrics", {}).get("sanity_ok", False)),
        "chunks": meta_list,
    }
    (out_dir / "v7_bed_qc.json").write_text(json.dumps(qc_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[v7 stitch DONE] speech_flagged={qc_summary['speech_flagged_chunks']} sanity_failed={qc_summary['sanity_failed_chunks']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Staged Deep-10 LoRA v7 trainer/prober/generator")
    parser.add_argument("--stage", required=True, choices=["vae_check", "train", "generate", "qc", "regen", "stitch"])
    parser.add_argument("--dataset-dir", default="/content/dataset_v7_pure_deep10")
    parser.add_argument("--out-dir", default="/content/deep10_v7_out")
    parser.add_argument("--lora-dir", default="")
    parser.add_argument("--hf-token", default="")
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--guidance-scale", type=float, default=5.0)
    parser.add_argument("--infer-steps", type=int, default=50)
    parser.add_argument("--act1-l", default="")
    parser.add_argument("--act1-r", default="")
    parser.add_argument("--seed-overrides", default="")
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

    if args.stage == "vae_check":
        _stage_vae_check(args, out_dir, device)
    elif args.stage == "train":
        _stage_train_v7(args, out_dir, device, vram_gb, amp_dtype)
    elif args.stage == "generate":
        _stage_generate_v7(args, out_dir, device, amp_dtype)
    elif args.stage == "qc":
        _stage_qc_v7(out_dir, device)
    elif args.stage == "regen":
        _stage_regen_v7(args, out_dir, device, amp_dtype)
    elif args.stage == "stitch":
        _stage_stitch_v7(args, out_dir)

    flag_path.write_text("ok\n", encoding="utf-8")


if __name__ == "__main__":
    main()
