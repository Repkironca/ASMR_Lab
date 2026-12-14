"""Headless Colab GPU script: Stereo VAE fidelity A/B test via diffusers AutoencoderOobleck."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from diffusers import AutoencoderOobleck
from scipy.signal import welch


def _compute_binaural_metrics(audio: np.ndarray, sr: int) -> dict[str, float]:
    left = audio[:, 0].astype(np.float64, copy=False)
    right = audio[:, 1].astype(np.float64, copy=False)
    n = len(left)
    corr = float(np.corrcoef(left, right)[0, 1]) if n > 1 else 1.0

    win = sr
    n_win = n // win
    ild_vals: list[float] = []
    if n_win >= 2:
        lw = left[: n_win * win].reshape(n_win, win)
        rw = right[: n_win * win].reshape(n_win, win)
        lr = np.sqrt(np.mean(lw * lw, axis=1))
        rr = np.sqrt(np.mean(rw * rw, axis=1))
        act = (20.0 * np.log10(np.sqrt(0.5 * (lr**2 + rr**2)) + 1e-12)) > -55.0
        if np.any(act):
            ild_vals = (20.0 * np.log10((lr[act] + 1e-6) / (rr[act] + 1e-6))).tolist()
    ild_std = float(np.std(ild_vals)) if len(ild_vals) >= 2 else 0.0

    mono = 0.5 * (left + right)
    freqs, pxx = welch(mono, fs=sr, nperseg=min(4096, n))
    mid_m = (freqs >= 1000.0) & (freqs <= 8000.0)
    hf_m = (freqs >= 16000.0) & (freqs <= 20000.0)
    mid_p = float(np.sum(pxx[mid_m])) if np.any(mid_m) else 1e-18
    hf_p = float(np.sum(pxx[hf_m])) if np.any(hf_m) else 0.0
    hf_db = 10.0 * math.log10((hf_p + 1e-18) / (mid_p + 1e-18))

    return {
        "ild_std_db": round(ild_std, 3),
        "lr_correlation": round(corr, 5),
        "hf_16k_20k_db": round(hf_db, 2),
    }


def _estimate_noise_floor_db(audio: np.ndarray, sr: int) -> float:
    hop = max(sr // 10, 1)
    n_win = audio.shape[0] // hop
    if n_win == 0:
        rms = math.sqrt(float(np.mean(audio * audio)) + 1e-12)
        return 20.0 * math.log10(rms + 1e-12)
    frames = audio[: n_win * hop].reshape(n_win, hop, audio.shape[1])
    rms_win = np.sqrt(np.mean(frames * frames, axis=(1, 2)) + 1e-12)
    return float(np.percentile(20.0 * np.log10(rms_win + 1e-12), 10))


def _pick_top_diverse_clips(
    records: list[dict[str, Any]], clips_dir: Path, num_samples: int
) -> list[dict[str, Any]]:
    excluded = ("趣声调音测试_seg001", "女仆系列：由_seg028")
    filtered = [
        r for r in records if not any(ex in str(r.get("file_name", "")) for ex in excluded)
    ]

    def _rank_key(r: dict[str, Any]) -> tuple[int, float]:
        # Prefer clean_mic (<= -53 dB) if field present, else probe later
        clean_flag = 1 if r.get("clean_mic", True) else 0
        sep = abs(float(r.get("ild_mean_db", 0.0))) + float(r.get("ild_std_db", 0.0))
        return (clean_flag, sep)

    ranked = sorted(filtered, key=_rank_key, reverse=True)

    # Prefer clips whose source audio is genuinely quiet-mic and from distinct source videos
    picked: list[dict[str, Any]] = []
    seen_sources: set[str] = set()
    for rec in ranked:
        src = str(rec.get("source_file", ""))
        if src in seen_sources:
            continue
        p = clips_dir / Path(rec["file_name"]).name
        if not p.exists():
            continue
        wav, sr = sf.read(str(p), dtype="float32", always_2d=True)
        if _estimate_noise_floor_db(wav, sr) > -52.5:
            continue
        picked.append(rec)
        seen_sources.add(src)
        if len(picked) >= num_samples:
            return picked

    for rec in ranked:
        if rec in picked:
            continue
        p = clips_dir / Path(rec["file_name"]).name
        if p.exists():
            picked.append(rec)
            if len(picked) >= num_samples:
                break
    return picked


def main() -> None:
    parser = argparse.ArgumentParser(description="Stable Audio Open Stereo VAE A/B fidelity test")
    parser.add_argument(
        "--clips-dir",
        default=os.environ.get("ASMR_CLIPS_DIR", "/content/dataset_raw/clips"),
    )
    parser.add_argument(
        "--metadata",
        default=os.environ.get("ASMR_METADATA_PATH", "/content/dataset_raw/metadata.jsonl"),
    )
    parser.add_argument(
        "--out-dir",
        default=os.environ.get("ASMR_VAE_OUT_DIR", "/content/vae_ab_out"),
    )
    parser.add_argument("--num-samples", type=int, default=3)
    args, _ = parser.parse_known_args()

    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if not hf_token:
        print("ERROR: HF_TOKEN environment variable is missing.", file=sys.stderr)
        sys.exit(1)

    clips_dir = Path(args.clips_dir)
    meta_path = Path(args.metadata)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = [
        json.loads(line)
        for line in meta_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    selected = _pick_top_diverse_clips(records, clips_dir, args.num_samples)
    if not selected:
        raise RuntimeError(f"No usable clips found in {meta_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading AutoencoderOobleck (float32) on {device}...")
    vae = AutoencoderOobleck.from_pretrained(
        "stabilityai/stable-audio-open-1.0",
        subfolder="vae",
        torch_dtype=torch.float32,
        token=hf_token,
    ).to(device).eval()
    sr_model = int(vae.config.sampling_rate)

    results: list[dict[str, Any]] = []
    for idx, rec in enumerate(selected, start=1):
        fname = Path(rec["file_name"]).name
        src_path = clips_dir / fname
        wav, sr = sf.read(str(src_path), dtype="float32", always_2d=True)
        if sr != sr_model:
            raise RuntimeError(f"Sample rate mismatch for {src_path}: {sr} vs {sr_model}")

        wav_t = torch.from_numpy(wav.T).unsqueeze(0).to(device=device, dtype=torch.float32)
        pad = (2048 - wav_t.shape[-1] % 2048) % 2048
        if pad:
            wav_t = F.pad(wav_t, (0, pad))

        with torch.no_grad():
            latents = vae.encode(wav_t).latent_dist.mode()
            recon_t = vae.decode(latents).sample

        recon = np.clip(recon_t.squeeze(0).cpu().numpy().T[: wav.shape[0]], -1.0, 1.0)
        n_min = min(wav.shape[0], recon.shape[0])
        wav_c = wav[:n_min]
        recon_c = recon[:n_min]

        orig_out = out_dir / f"vae_ab_orig_{idx}.flac"
        recon_out = out_dir / f"vae_ab_recon_{idx}.flac"
        sf.write(str(orig_out), wav_c, sr_model, subtype="PCM_16", format="FLAC")
        sf.write(str(recon_out), recon_c, sr_model, subtype="PCM_16", format="FLAC")

        orig_m = _compute_binaural_metrics(wav_c, sr_model)
        recon_m = _compute_binaural_metrics(recon_c, sr_model)
        entry = {
            "sample_index": idx,
            "source_clip": fname,
            "prompt": rec.get("prompt", ""),
            "orig_file": orig_out.name,
            "recon_file": recon_out.name,
            "orig_metrics": orig_m,
            "recon_metrics": recon_m,
        }
        results.append(entry)
        print(
            f"[{idx}] {fname}: orig(ILD={orig_m['ild_std_db']}dB, corr={orig_m['lr_correlation']}, HF={orig_m['hf_16k_20k_db']}dB) "
            f"-> recon(ILD={recon_m['ild_std_db']}dB, corr={recon_m['lr_correlation']}, HF={recon_m['hf_16k_20k_db']}dB)"
        )

    metrics_path = out_dir / "vae_metrics.json"
    metrics_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
