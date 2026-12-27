"""Generic acoustic style reference slicer and extended modulation/texture analyzer."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from rich.console import Console
from rich.table import Table
from scipy.signal import butter, sosfiltfilt, welch

console = Console()


def apply_hpf(arr: np.ndarray, sr: int, cutoff_hz: float = 48.0, order: int = 4) -> np.ndarray:
    """Apply zero-phase Butterworth high-pass filter."""
    if arr.shape[0] < 64:
        return arr.astype(np.float64, copy=True)
    sos = butter(order, float(cutoff_hz), btype="highpass", fs=sr, output="sos")
    return sosfiltfilt(sos, arr.astype(np.float64), axis=0)


def _bp_env(sig: np.ndarray, sr: int, f0: float, f1: float, hop_sec: float = 0.05) -> tuple[float, np.ndarray]:
    hi = min(float(f1), 0.48 * sr)
    lo = min(float(f0), hi - 10.0)
    sos = butter(4, [max(10.0, lo), hi], btype="bandpass", fs=sr, output="sos")
    b = sosfiltfilt(sos, sig)
    rms_db = 20.0 * math.log10(math.sqrt(float(np.mean(b * b)) + 1e-12) + 1e-12)
    hop = max(int(round(hop_sec * sr)), 1)
    n_f = len(b) // hop
    if n_f >= 2:
        env = np.sqrt(np.mean(b[: n_f * hop].reshape(n_f, hop) ** 2, axis=1) + 1e-12)
    else:
        env = np.array([math.sqrt(float(np.mean(b * b)) + 1e-12)], dtype=np.float64)
    return rms_db, env


def _count_onsets(env: np.ndarray, dur_sec: float, delta_db: float = 6.0, floor_db: float = -35.0) -> float:
    db = 20.0 * np.log10(env + 1e-12)
    med = float(np.median(db))
    thr = max(med + delta_db, floor_db)
    above = db > thr
    onsets = int(np.sum(np.diff(above.astype(np.int32)) == 1)) if len(above) > 1 else 0
    return onsets / max(dur_sec, 1e-6) * 10.0


def extended_style_metrics(
    arr: np.ndarray,
    sr: int,
    hpf_hz: float = 48.0,
    target_side: str | None = None,
) -> dict[str, Any]:
    """Compute 48Hz-HPF'd band levels, breathing pause ratio, onset rates, modulation rate, and flatness."""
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

    nperseg_r = min(4096, max(len(raw_dom), 256))
    fr, pxx_r = welch(raw_dom, fs=sr, nperseg=nperseg_r)
    raw_sub30_pct = 100.0 * float(np.sum(pxx_r[fr < 30.0])) / (float(np.sum(pxx_r)) + 1e-18)

    y = apply_hpf(x, sr, cutoff_hz=hpf_hz, order=4)
    l_ch, r_ch = y[:, 0], y[:, 1]
    l_rms = math.sqrt(float(np.mean(l_ch * l_ch)) + 1e-12)
    r_rms = math.sqrt(float(np.mean(r_ch * r_ch)) + 1e-12)
    l_db = 20.0 * math.log10(l_rms + 1e-12)
    r_db = 20.0 * math.log10(r_rms + 1e-12)
    rms_db = 20.0 * math.log10(math.sqrt(0.5 * (l_rms * l_rms + r_rms * r_rms)) + 1e-12)
    peak_db = 20.0 * math.log10(max(float(np.max(np.abs(y))), 1e-9))
    ild_db = l_db - r_db

    hop_a = max(int(round(0.25 * sr)), 1)
    n_win = y.shape[0] // hop_a
    active_frac = 0.0
    pause_ratio = 1.0
    ild_std_db = 0.0
    if n_win >= 2:
        lw = np.sqrt(np.mean(l_ch[: n_win * hop_a].reshape(n_win, hop_a) ** 2, axis=1) + 1e-12)
        rw = np.sqrt(np.mean(r_ch[: n_win * hop_a].reshape(n_win, hop_a) ** 2, axis=1) + 1e-12)
        comb_db = 20.0 * np.log10(np.sqrt(0.5 * (lw * lw + rw * rw)) + 1e-12)
        act = comb_db > -48.0
        active_frac = float(np.mean(act))
        pause_ratio = float(np.mean(comb_db < -38.0))
        if np.any(act):
            ilds = 20.0 * np.log10((lw[act] + 1e-6) / (rw[act] + 1e-6))
            ild_std_db = float(np.std(ilds))

    if target_side == "L":
        dom = l_ch
    elif target_side == "R":
        dom = r_ch
    else:
        dom = l_ch if l_rms >= r_rms else r_ch

    dur_sec = max(len(dom) / float(sr), 1e-6)
    b_30_55_db, _ = _bp_env(dom, sr, 30.0, 55.0)
    b_60_250_db, env_c = _bp_env(dom, sr, 60.0, 250.0, hop_sec=0.05)
    b_250_1k_db, env_m = _bp_env(dom, sr, 250.0, 1000.0, hop_sec=0.05)
    b_1k_6k_db, env_hf = _bp_env(dom, sr, 1000.0, 6000.0, hop_sec=0.03)
    b_6k_14k_db, _ = _bp_env(dom, sr, 6000.0, 14000.0, hop_sec=0.05)

    # Also compute modulation rate on 250-4000 Hz envelope (20 ms frames -> 50 Hz envelope SR)
    _, env_mod = _bp_env(dom, sr, 250.0, 4000.0, hop_sec=0.02)
    mod_rate_hz = 0.0
    mod_high_ratio = 0.0
    if len(env_mod) >= 32:
        em = env_mod - float(np.mean(env_mod))
        win = np.hanning(len(em))
        spec = np.abs(np.fft.rfft(em * win)) ** 2
        mf = np.fft.rfftfreq(len(em), d=0.02)
        band = (mf >= 0.5) & (mf <= 10.0)
        if np.any(band) and float(np.sum(spec[band])) > 1e-18:
            sub_mf = mf[band]
            sub_sp = spec[band]
            mod_rate_hz = float(sub_mf[int(np.argmax(sub_sp))])
            hi_band = (mf >= 3.0) & (mf <= 9.0)
            mod_high_ratio = float(np.sum(spec[hi_band]) / (np.sum(spec[band]) + 1e-18))

    # Spectral flatness in 1k-8k Hz (separates dry rubbing/swab broadband friction from wet tonal/sticky licking)
    fh, pxx_h = welch(dom, fs=sr, nperseg=min(4096, max(len(dom), 256)))
    f_hi = min(8000.0, 0.48 * sr)
    mask_f = (fh >= 1000.0) & (fh <= f_hi)
    spec_flatness_1k_8k = 0.0
    if np.any(mask_f):
        ps = np.maximum(pxx_h[mask_f], 1e-18)
        geo = math.exp(float(np.mean(np.log(ps))))
        ari = float(np.mean(ps))
        spec_flatness_1k_8k = geo / max(ari, 1e-18)

    db_c = 20.0 * np.log10(env_c + 1e-12)
    p95_c, med_c, p20_c = (float(v) for v in np.percentile(db_c, [95, 50, 20]))
    swing_c = p95_c - p20_c
    bursts_per_10s = _count_onsets(env_c, dur_sec, delta_db=6.0, floor_db=-35.0)
    hf_onsets_per_10s = _count_onsets(env_hf, dur_sec, delta_db=6.0, floor_db=-45.0)

    corr_cc = 0.0
    if len(env_c) > 2 and len(env_m) == len(env_c) and np.std(env_c) > 1e-12 and np.std(env_m) > 1e-12:
        corr_cc = float(np.corrcoef(env_c, env_m)[0, 1])

    # Dominant-ear pause ratio (useful for single-ear clips!)
    n_win_d = len(dom) // hop_a
    dom_pause_ratio = 1.0
    if n_win_d >= 2:
        dw = np.sqrt(np.mean(dom[: n_win_d * hop_a].reshape(n_win_d, hop_a) ** 2, axis=1) + 1e-12)
        dom_db = 20.0 * np.log10(dw + 1e-12)
        dom_pause_ratio = float(np.mean(dom_db < -36.0))

    return {
        "duration_sec": round(dur_sec, 2),
        "raw_sub30_pct": round(raw_sub30_pct, 2),
        "left_db": round(l_db, 2),
        "right_db": round(r_db, 2),
        "rms_db": round(rms_db, 2),
        "peak_db": round(peak_db, 2),
        "ild_db": round(ild_db, 2),
        "ild_std_db": round(ild_std_db, 2),
        "active_frac": round(active_frac, 3),
        "pause_ratio": round(pause_ratio, 3),
        "dom_pause_ratio": round(dom_pause_ratio, 3),
        "b_30_55_db": round(b_30_55_db, 2),
        "b_60_250_db": round(b_60_250_db, 2),
        "b_250_1k_db": round(b_250_1k_db, 2),
        "b_1k_6k_db": round(b_1k_6k_db, 2),
        "b_6k_14k_db": round(b_6k_14k_db, 2),
        "canal_vs_surf_db": round(b_60_250_db - b_1k_6k_db, 2),
        "canal_vs_rumble_db": round(b_60_250_db - b_30_55_db, 2),
        "p95_60_250_db": round(p95_c, 2),
        "med_60_250_db": round(med_c, 2),
        "swing_60_250_db": round(swing_c, 2),
        "bursts_per_10s": round(bursts_per_10s, 2),
        "hf_onsets_per_10s": round(hf_onsets_per_10s, 2),
        "mod_rate_hz": round(mod_rate_hz, 3),
        "mod_high_ratio": round(mod_high_ratio, 3),
        "spec_flatness_1k_8k": round(spec_flatness_1k_8k, 4),
        "corr_canal_cavity": round(corr_cc, 3),
    }


def extract_slice_flac(src_path: Path, start_sec: float, dur_sec: float, out_path: Path) -> tuple[np.ndarray, int]:
    """Read a single contiguous stereo span (single seek + read) and save as PCM_16 FLAC."""
    info = sf.info(str(src_path))
    sr = int(info.samplerate)
    start_f = max(0, min(int(round(start_sec * sr)), max(0, int(info.frames) - 1)))
    frames = max(1, min(int(round(dur_sec * sr)), int(info.frames) - start_f))
    with sf.SoundFile(str(src_path), mode="r") as f:
        f.seek(start_f)
        arr = f.read(frames=frames, dtype="float32", always_2d=True)
    if arr.shape[1] == 1:
        arr = np.repeat(arr, 2, axis=1)
    elif arr.shape[1] > 2:
        arr = arr[:, :2]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), np.clip(arr, -0.99, 0.99), sr, subtype="PCM_16", format="FLAC")
    return arr, sr


def _parse_slice_spec(spec: str) -> tuple[str, Path, float, float]:
    # Format: label=path:start:dur (handles Windows drive letter like C:\... cleanly)
    if "=" not in spec:
        raise ValueError(f"Invalid --slice spec (expected label=path:start:dur): {spec}")
    label, rest = spec.split("=", 1)
    parts = rest.rsplit(":", 2)
    if len(parts) != 3:
        raise ValueError(f"Invalid --slice path:start:dur: {spec}")
    raw_path, s_start, s_dur = parts
    p = Path(raw_path)
    if not p.exists() and "*" in raw_path:
        matches = sorted(Path(".").glob(raw_path))
        if matches:
            p = matches[0]
    if not p.exists():
        raise FileNotFoundError(f"Source audio not found: {raw_path}")
    return label.strip(), p, float(s_start), float(s_dur)


def main() -> None:
    parser = argparse.ArgumentParser(description="Slice reference audio windows and measure extended ASMR acoustic metrics.")
    parser.add_argument("--slice", action="append", required=True, help="Format: label=path:start_sec:dur_sec")
    parser.add_argument("--out-dir", required=True, help="Output directory for sliced FLACs and ref_metrics.json")
    parser.add_argument("--hpf-hz", type=float, default=48.0, help="High-pass cutoff before measuring (default 48 Hz)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {}
    tbl = Table(title=f"Reference Style Metrics (HPF={args.hpf_hz:.0f} Hz)")
    for col in ("Label", "60-250", "250-1k", "1k-6k", "6k-14k", "C-S", "Pause", "Burst", "HFOn", "ModHz", "Flat", "ILD"):
        tbl.add_column(col, justify="right" if col != "Label" else "left")

    for spec in args.slice:
        label, src_path, start_sec, dur_sec = _parse_slice_spec(spec)
        out_flac = out_dir / f"{label}.flac"
        arr, sr = extract_slice_flac(src_path, start_sec, dur_sec, out_flac)
        m = extended_style_metrics(arr, sr, hpf_hz=args.hpf_hz)
        m["source_file"] = src_path.name
        m["start_sec"] = start_sec
        m["slice_file"] = out_flac.name
        results[label] = m
        tbl.add_row(
            label,
            f"{m['b_60_250_db']:.1f}",
            f"{m['b_250_1k_db']:.1f}",
            f"{m['b_1k_6k_db']:.1f}",
            f"{m['b_6k_14k_db']:.1f}",
            f"{m['canal_vs_surf_db']:+.1f}",
            f"{m['pause_ratio']:.2f}",
            f"{m['bursts_per_10s']:.1f}",
            f"{m['hf_onsets_per_10s']:.1f}",
            f"{m['mod_rate_hz']:.2f}",
            f"{m['spec_flatness_1k_8k']:.3f}",
            f"{m['ild_db']:+.1f}",
        )

    out_json = out_dir / "ref_metrics.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    console.print(tbl)
    console.print(f"[green]Saved metrics to {out_json}[/green]")


if __name__ == "__main__":
    main()
