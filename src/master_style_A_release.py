"""Generic release-candidate ASMR episode master assembler and 30s QA auditor."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from rich.console import Console
from scipy.signal import butter, sosfiltfilt

from .analyze_style_refs import apply_hpf, extended_style_metrics

console = Console()


def _band_rms(arr: np.ndarray, sr: int, f0: float, f1: float, ear_side: str) -> float:
    sos = butter(4, [float(f0), min(float(f1), 0.48 * sr)], btype="bandpass", fs=sr, output="sos")
    cl = sosfiltfilt(sos, arr[:, 0].astype(np.float64))
    cr = sosfiltfilt(sos, arr[:, 1].astype(np.float64))
    l_r = math.sqrt(float(np.mean(cl * cl)) + 1e-12)
    r_r = math.sqrt(float(np.mean(cr * cr)) + 1e-12)
    if ear_side == "dual":
        return math.sqrt(0.5 * (l_r * l_r + r_r * r_r))
    if ear_side == "left_ear":
        return l_r
    return r_r


def _level_clip(
    arr_hp: np.ndarray,
    sr: int,
    ear_side: str,
    target_rms_db: float,
    f0: float,
    f1: float,
    max_gain_db: float = 8.0,
) -> np.ndarray:
    cur_rms = _band_rms(arr_hp, sr, f0, f1, ear_side)
    tgt_lin = 10.0 ** (target_rms_db / 20.0)
    max_lin = 10.0 ** (max_gain_db / 20.0)
    gain = min(max_lin, max(1.0 / max_lin, tgt_lin / max(cur_rms, 1e-9)))
    return (arr_hp * gain).astype(np.float32)


def _attenuate_quiet_bleed(arr: np.ndarray, active_side: str, bleed_thr_db: float = -38.0, atten_db: float = -10.0) -> np.ndarray:
    out = arr.copy()
    opp = 1 if active_side == "left_ear" else 0
    opp_rms_db = 20.0 * math.log10(math.sqrt(float(np.mean(out[:, opp] ** 2)) + 1e-12) + 1e-12)
    if opp_rms_db > bleed_thr_db:
        out[:, opp] *= float(10.0 ** (atten_db / 20.0))
    return out


def _soft_limit_stereo(arr: np.ndarray, knee: float = 0.82, ceiling_db: float = -1.0) -> np.ndarray:
    ceil = float(10.0 ** (ceiling_db / 20.0))
    y = arr.astype(np.float64, copy=True)
    pk = np.maximum(np.abs(y[:, 0]), np.abs(y[:, 1]))
    over = pk > knee
    if np.any(over):
        hr = max(ceil - knee, 1e-6)
        tgt = knee + hr * np.tanh((pk[over] - knee) / hr)
        g = np.ones(y.shape[0], dtype=np.float64)
        g[over] = tgt / np.maximum(pk[over], 1e-9)
        y *= g[:, None]
    return np.clip(y, -ceil, ceil).astype(np.float32)


def _load_slot_audio(chunks_dir: Path, slot_id: str, expected_sr: int, hpf_hz: float) -> np.ndarray:
    candidates = [
        chunks_dir / f"{slot_id}.flac",
        chunks_dir / "chunks" / f"{slot_id}.flac",
    ]
    found = None
    for c in candidates:
        if c.exists():
            found = c
            break
    if found is None:
        # Search one level deep inside chunks_dir subdirectories
        matches = list(chunks_dir.rglob(f"{slot_id}.flac"))
        if matches:
            found = matches[0]
    if found is None:
        raise FileNotFoundError(f"Missing chunk FLAC for slot_id={slot_id} under {chunks_dir}")
    arr, sr = sf.read(str(found), dtype="float32", always_2d=True)
    if sr != expected_sr:
        raise ValueError(f"Sample rate mismatch for {found.name}: {sr} != {expected_sr}")
    if arr.shape[1] == 1:
        arr = np.repeat(arr, 2, axis=1)
    arr_hp = apply_hpf(arr[:, :2], sr, cutoff_hz=hpf_hz, order=4).astype(np.float32)
    return arr_hp


def _intensity_to_db(pct: float, imap: dict[str, float]) -> float:
    pts = sorted((float(k), float(v)) for k, v in imap.items())
    if pct <= pts[0][0]:
        return pts[0][1]
    if pct >= pts[-1][0]:
        return pts[-1][1]
    for (p0, d0), (p1, d1) in zip(pts, pts[1:]):
        if p0 <= pct <= p1:
            alpha = (pct - p0) / max(p1 - p0, 1e-6)
            return d0 + alpha * (d1 - d0)
    return pts[-1][1]


def _stitch_with_crossfades(segments: list[tuple[np.ndarray, float]], sr: int) -> np.ndarray:
    if not segments:
        return np.zeros((0, 2), dtype=np.float32)
    out = segments[0][0].copy()
    for seg, xf_sec in segments[1:]:
        n_xf = min(int(round(xf_sec * sr)), out.shape[0] // 3, seg.shape[0] // 3)
        if n_xf <= 1:
            out = np.concatenate([out, seg], axis=0)
        else:
            theta = np.linspace(0.0, 0.5 * math.pi, n_xf, dtype=np.float32)[:, None]
            blend = out[-n_xf:] * np.cos(theta) + seg[:n_xf] * np.sin(theta)
            out = np.concatenate([out[:-n_xf], blend, seg[n_xf:]], axis=0)
    return out


def master_episode(
    profile_path: Path,
    blueprint_path: Path,
    chunks_dir: Path,
    out_dir: Path,
    name: str,
) -> dict[str, Any]:
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    blueprint = json.loads(blueprint_path.read_text(encoding="utf-8"))
    preset = profile["mastering_preset"]
    imap = profile["intensity_50_to_80_rms_map"]

    sr = int(blueprint.get("sample_rate", 44100))
    target_total_sec = float(blueprint.get("target_duration_sec", 2100.0))
    hpf_hz = float(preset.get("hpf_hz", 48.0))
    base_xf_sec = float(preset.get("crossfade_sec", 2.8))
    trans_xf_sec = float(preset.get("transition_crossfade_sec", 3.5))
    swab_rms_db = float(preset.get("cotton_swab_rms_db", -28.0))
    swab_max_gain_db = float(preset.get("cotton_swab_max_gain_db", 16.0))
    rub_base_db = float(preset.get("rapid_rub_rms_db", -19.5))
    knee = float(preset.get("limiter_knee", 0.82))
    ceiling_db = float(preset.get("limiter_ceiling_db", -1.0))

    slots = blueprint["slots"]
    slot_dur_sec = float(blueprint.get("slot_target_sec", 35.015))
    segments: list[tuple[np.ndarray, float]] = []
    timeline_entries: list[dict[str, Any]] = []
    prev_kind = ""
    cursor_sec = 0.0

    for i, sl in enumerate(slots):
        kind = str(sl["kind"])  # "asym_lick_swab" | "dual_lick" | "dual_rub"
        intensity = float(sl.get("intensity_pct", 65.0))
        target_lick_db = _intensity_to_db(intensity, imap)
        xf_in = 0.0 if i == 0 else (trans_xf_sec if kind != prev_kind else base_xf_sec)

        if kind == "asym_lick_swab":
            lick_side = str(sl["lick_side"])
            swab_side = "right_ear" if lick_side == "left_ear" else "left_ear"
            lick_arr = _load_slot_audio(chunks_dir, sl["lick_slot_id"], sr, hpf_hz)
            swab_arr = _load_slot_audio(chunks_dir, sl["swab_slot_id"], sr, hpf_hz)
            n_use = min(lick_arr.shape[0], swab_arr.shape[0])
            lick_arr = _attenuate_quiet_bleed(lick_arr[:n_use], lick_side, bleed_thr_db=-38.0, atten_db=-10.0)
            swab_arr = _attenuate_quiet_bleed(swab_arr[:n_use], swab_side, bleed_thr_db=-44.0, atten_db=-12.0)
            lick_arr = _level_clip(lick_arr, sr, lick_side, target_lick_db, 60.0, 1000.0, max_gain_db=8.0)
            swab_arr = _level_clip(swab_arr, sr, swab_side, swab_rms_db, 60.0, 6000.0, max_gain_db=swab_max_gain_db)
            # Soft entry/exit envelope on cotton swab around side-swap boundaries
            if sl.get("swab_fade_in_sec", 0.0) > 0:
                nf = min(int(round(float(sl["swab_fade_in_sec"]) * sr)), n_use // 2)
                swab_arr[:nf] *= np.sin(np.linspace(0.0, 0.5 * math.pi, nf, dtype=np.float32))[:, None]
            if sl.get("swab_fade_out_sec", 0.0) > 0:
                nf = min(int(round(float(sl["swab_fade_out_sec"]) * sr)), n_use // 2)
                swab_arr[-nf:] *= np.cos(np.linspace(0.0, 0.5 * math.pi, nf, dtype=np.float32))[:, None]
            comb = lick_arr + swab_arr
        elif kind == "dual_lick":
            if sl.get("lick_l_slot_id") and sl.get("lick_r_slot_id"):
                la = _load_slot_audio(chunks_dir, sl["lick_l_slot_id"], sr, hpf_hz)
                ra = _load_slot_audio(chunks_dir, sl["lick_r_slot_id"], sr, hpf_hz)
                n_use = min(la.shape[0], ra.shape[0])
                la = _attenuate_quiet_bleed(la[:n_use], "left_ear", bleed_thr_db=-38.0, atten_db=-10.0)
                ra = _attenuate_quiet_bleed(ra[:n_use], "right_ear", bleed_thr_db=-38.0, atten_db=-10.0)
                la = _level_clip(la, sr, "left_ear", target_lick_db, 60.0, 1000.0, max_gain_db=8.0)
                ra = _level_clip(ra, sr, "right_ear", target_lick_db, 60.0, 1000.0, max_gain_db=8.0)
                comb = la + ra
            else:
                da = _load_slot_audio(chunks_dir, sl["lick_slot_id"], sr, hpf_hz)
                comb = _level_clip(da, sr, "dual", target_lick_db, 60.0, 1000.0, max_gain_db=8.0)
        elif kind == "dual_rub":
            ra = _load_slot_audio(chunks_dir, sl["rub_slot_id"], sr, hpf_hz)
            # Map 60..80% rubbing gently around rub_base_db (-20.5 .. -18.5 dB)
            rub_db = rub_base_db + (intensity - 70.0) * 0.10
            comb = _level_clip(ra, sr, "dual", rub_db, 60.0, 6000.0, max_gain_db=9.0)
        else:
            raise ValueError(f"Unknown slot kind: {kind}")

        # Keep exact slot footprint (tail crossfade overlaps seamlessly)
        max_f = int(round((slot_dur_sec + xf_in) * sr))
        if comb.shape[0] > max_f:
            comb = comb[:max_f]
        # Avoid clipping per-slot prior to crossfade
        comb = _soft_limit_stereo(comb, knee=0.88, ceiling_db=-0.5)
        segments.append((comb, xf_in))

        actual_len_sec = comb.shape[0] / sr
        start_s = max(0.0, cursor_sec - xf_in)
        timeline_entries.append({
            "index": i,
            "kind": kind,
            "mode": sl.get("mode", kind),
            "chapter": sl.get("chapter", ""),
            "intensity_pct": intensity,
            "start_sec": round(start_s, 2),
            "end_sec": round(start_s + actual_len_sec, 2),
        })
        cursor_sec = start_s + actual_len_sec
        prev_kind = kind

    master = _stitch_with_crossfades(segments, sr)
    target_n = int(round(target_total_sec * sr))
    if master.shape[0] > target_n:
        master = master[:target_n]
    elif master.shape[0] < target_n:
        master = np.pad(master, ((0, target_n - master.shape[0]), (0, 0)))

    # Smooth 2.0s fade-in and 6.0s fade-out
    fi = min(int(round(2.0 * sr)), master.shape[0] // 10)
    fo = min(int(round(6.0 * sr)), master.shape[0] // 10)
    master[:fi] *= np.sin(np.linspace(0.0, 0.5 * math.pi, fi, dtype=np.float32))[:, None]
    master[-fo:] *= np.cos(np.linspace(0.0, 0.5 * math.pi, fo, dtype=np.float32))[:, None]

    # Final safety HPF + soft-knee true-peak limiter
    master = apply_hpf(master, sr, cutoff_hz=hpf_hz, order=4).astype(np.float32)
    master = _soft_limit_stereo(master, knee=knee, ceiling_db=ceiling_db)

    out_dir.mkdir(parents=True, exist_ok=True)
    flac_path = out_dir / f"{name}_master.flac"
    wav_path = out_dir / f"{name}_master.wav"
    sf.write(str(flac_path), master, sr, subtype="PCM_16", format="FLAC")
    sf.write(str(wav_path), master, sr, subtype="PCM_16", format="WAV")

    # 30s rolling window QA across full episode
    win_f = 30 * sr
    n_wins = master.shape[0] // win_f
    qa_wins: list[dict[str, Any]] = []
    for wi in range(n_wins):
        seg = master[wi * win_f : (wi + 1) * win_f]
        m = extended_style_metrics(seg, sr, hpf_hz=hpf_hz)
        m["win_idx"] = wi
        m["start_sec"] = wi * 30
        m["end_sec"] = (wi + 1) * 30
        qa_wins.append(m)

    p1a = [w for w in qa_wins if 30 <= w["start_sec"] < 390]
    p1b = [w for w in qa_wins if 450 <= w["start_sec"] < 810]
    p2_lick = [
        w for w in qa_wins
        if any(
            t["kind"] == "dual_lick" and t["start_sec"] <= w["start_sec"] and w["end_sec"] <= t["end_sec"]
            for t in timeline_entries
        )
    ]
    qa_summary: dict[str, Any] = {
        "name": name,
        "duration_sec": round(master.shape[0] / sr, 2),
        "sample_rate": sr,
        "has_nan": bool(np.isnan(master).any() or np.isinf(master).any()),
        "peak_db": round(20.0 * math.log10(max(float(np.max(np.abs(master))), 1e-9)), 2),
        "max_raw_sub30_pct": max((w["raw_sub30_pct"] for w in qa_wins), default=0.0),
        "p1a_median_ild_db": round(float(np.median([w["ild_db"] for w in p1a])), 2) if p1a else 0.0,
        "p1b_median_ild_db": round(float(np.median([w["ild_db"] for w in p1b])), 2) if p1b else 0.0,
        "p2_lick_b60_spread_db": round(
            float(np.percentile([w["b_60_250_db"] for w in p2_lick], 90) - np.percentile([w["b_60_250_db"] for w in p2_lick], 10)), 2
        ) if len(p2_lick) >= 4 else 0.0,
        "p2_lick_rms_spread_db": round(
            float(np.percentile([w["rms_db"] for w in p2_lick], 90) - np.percentile([w["rms_db"] for w in p2_lick], 10)), 2
        ) if len(p2_lick) >= 4 else 0.0,
        "window_count": len(qa_wins),
        "windows": qa_wins,
    }
    (out_dir / f"{name}_timeline.json").write_text(json.dumps(timeline_entries, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / f"{name}_qa.json").write_text(json.dumps(qa_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    console.print(
        f"[green]Master 完成：{flac_path.name} ({qa_summary['duration_sec']}s, peak={qa_summary['peak_db']} dB, "
        f"max<30Hz={qa_summary['max_raw_sub30_pct']}%, P1A ILD={qa_summary['p1a_median_ild_db']:+.1f}, "
        f"P1B ILD={qa_summary['p1b_median_ild_db']:+.1f}, P2 spread={qa_summary['p2_lick_b60_spread_db']:.1f} dB)[/green]"
    )
    return qa_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Master a release-candidate ASMR episode from generated chunks.")
    parser.add_argument("--profile", required=True)
    parser.add_argument("--blueprint", required=True)
    parser.add_argument("--chunks-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    master_episode(
        profile_path=Path(args.profile),
        blueprint_path=Path(args.blueprint),
        chunks_dir=Path(args.chunks_dir),
        out_dir=Path(args.out_dir),
        name=args.name,
    )


if __name__ == "__main__":
    main()
