"""Build a single-ear isolated 24 kHz close-mic whisper dataset from binaural ASMR FLACs."""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from rich.console import Console
from rich.table import Table
from scipy.signal import butter, resample_poly, sosfilt, welch
from silero_vad_lite import SileroVAD

from .speech_filter import _run_channel_vad

console = Console()


def _parse_source_spec(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise ValueError(f"--sources 格式必須為 group_id=dir_path，收到：{spec!r}")
    group_id, raw_path = spec.split("=", 1)
    group_id = group_id.strip()
    path = Path(raw_path.strip())
    if not group_id:
        raise ValueError(f"group_id 不可為空：{spec!r}")
    return group_id, path


def _resample_1d(sig: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return sig.astype(np.float32, copy=False)
    g = math.gcd(sr_in, sr_out)
    return resample_poly(sig, sr_out // g, sr_in // g).astype(np.float32)


def _find_speech_segments(
    p_max: np.ndarray,
    frame_sec: float,
    total_sec: float,
    vad_thr: float = 0.32,
    merge_gap_sec: float = 0.65,
    pad_sec: float = 0.15,
    min_dur_sec: float = 2.0,
) -> list[tuple[float, float]]:
    active = p_max >= vad_thr
    raw_spans: list[tuple[int, int]] = []
    start_i: int | None = None
    for i, flag in enumerate(active):
        if flag and start_i is None:
            start_i = i
        elif not flag and start_i is not None:
            raw_spans.append((start_i, i))
            start_i = None
    if start_i is not None:
        raw_spans.append((start_i, len(active)))

    if not raw_spans:
        return []

    max_gap_frames = int(round(merge_gap_sec / frame_sec))
    merged: list[tuple[int, int]] = [raw_spans[0]]
    for s0, s1 in raw_spans[1:]:
        p0, p1 = merged[-1]
        if s0 - p1 <= max_gap_frames:
            merged[-1] = (p0, s1)
        else:
            merged.append((s0, s1))

    out: list[tuple[float, float]] = []
    for s0, s1 in merged:
        t0 = max(0.0, s0 * frame_sec - pad_sec)
        t1 = min(total_sec, s1 * frame_sec + pad_sec)
        if (t1 - t0) >= min_dur_sec:
            out.append((t0, t1))
    return out


def _split_long_segment(
    stereo: np.ndarray,
    sr: int,
    t0: float,
    t1: float,
    min_dur_sec: float = 2.0,
    max_dur_sec: float = 9.2,
) -> list[tuple[float, float]]:
    """Split segments longer than max_dur_sec at local 100ms RMS energy valleys."""
    if (t1 - t0) <= max_dur_sec:
        return [(t0, t1)]

    s0 = max(0, int(round(t0 * sr)))
    s1 = min(len(stereo), int(round(t1 * sr)))
    sub = stereo[s0:s1]
    hop = max(int(round(0.10 * sr)), 1)
    n_win = len(sub) // hop
    if n_win < 10:
        return []

    rms = np.sqrt(np.mean(sub[: n_win * hop].reshape(n_win, hop, 2) ** 2, axis=(1, 2)) + 1e-12)
    cuts_sec: list[float] = [t0]
    cur_t = t0

    while (t1 - cur_t) > max_dur_sec:
        win_lo_t = cur_t + max(min_dur_sec + 0.5, max_dur_sec * 0.45)
        win_hi_t = min(t1 - min_dur_sec, cur_t + max_dur_sec - 0.15)
        if win_hi_t <= win_lo_t:
            next_t = min(t1, cur_t + max_dur_sec)
        else:
            w0 = max(0, min(n_win - 1, int(round((win_lo_t - t0) / 0.10))))
            w1 = max(w0 + 1, min(n_win, int(round((win_hi_t - t0) / 0.10))))
            best_w = w0 + int(np.argmin(rms[w0:w1]))
            next_t = t0 + (best_w + 0.5) * 0.10
        cuts_sec.append(next_t)
        cur_t = next_t

    cuts_sec.append(t1)
    pieces: list[tuple[float, float]] = []
    for a, b in zip(cuts_sec[:-1], cuts_sec[1:]):
        dur = b - a
        if dur > max_dur_sec:
            b = a + max_dur_sec
            dur = max_dur_sec
        if dur >= min_dur_sec:
            pieces.append((a, b))
    return pieces


def _isolate_dominant_ear(seg_stereo: np.ndarray, sos_bp: np.ndarray) -> tuple[np.ndarray, str, float, float]:
    """Select dominant vocal channel without destructive binaural phase cancellation."""
    l_ch = seg_stereo[:, 0].astype(np.float64, copy=False)
    r_ch = seg_stereo[:, 1].astype(np.float64, copy=False)
    l_bp = sosfilt(sos_bp, l_ch)
    r_bp = sosfilt(sos_bp, r_ch)

    db_l = 10.0 * math.log10(float(np.mean(l_bp * l_bp)) + 1e-12)
    db_r = 10.0 * math.log10(float(np.mean(r_bp * r_bp)) + 1e-12)
    margin = abs(db_l - db_r)

    lc = l_bp - float(np.mean(l_bp))
    rc = r_bp - float(np.mean(r_bp))
    denom = math.sqrt(float(np.dot(lc, lc)) * float(np.dot(rc, rc)))
    lr_corr = float(max(-1.0, min(1.0, float(np.dot(lc, rc)) / denom))) if denom > 1e-18 else 1.0

    if db_l - db_r >= 2.0:
        mono, ear = l_ch, "L"
    elif db_r - db_l >= 2.0:
        mono, ear = r_ch, "R"
    elif lr_corr >= 0.45:
        mono, ear = 0.5 * (l_ch + r_ch), "C"
    elif db_l >= db_r:
        mono, ear = l_ch, "L"
    else:
        mono, ear = r_ch, "R"

    return mono.astype(np.float32), ear, round(margin, 2), round(lr_corr, 4)


def _compute_whisper_acoustics(mono_24k: np.ndarray, sr: int = 24000) -> dict[str, float]:
    """Measure noise floor, active RMS, voicing ratio, breath air tilt, and RMS dynamics."""
    x = mono_24k.astype(np.float64, copy=False)
    hop100 = max(int(round(0.10 * sr)), 1)
    n100 = len(x) // hop100
    if n100 < 3:
        rms_all = 20.0 * math.log10(math.sqrt(float(np.mean(x * x)) + 1e-12))
        return {
            "noise_floor_db": round(rms_all, 2),
            "active_rms_db": round(rms_all, 2),
            "active_frac": 1.0,
            "voicing_ratio": 1.0,
            "breath_air_db": -20.0,
            "rms_iqr_db": 0.0,
            "arousal_score": 0.0,
        }

    frames100 = x[: n100 * hop100].reshape(n100, hop100)
    db100 = 20.0 * np.log10(np.sqrt(np.mean(frames100 * frames100, axis=1) + 1e-12) + 1e-12)
    noise_floor_db = float(np.percentile(db100, 10))
    act_mask = db100 > max(-55.0, noise_floor_db + 4.5)
    active_frac = float(np.mean(act_mask))
    if np.any(act_mask):
        act_frames = frames100[act_mask]
        active_rms_db = 20.0 * math.log10(math.sqrt(float(np.mean(act_frames * act_frames)) + 1e-12))
        act_dbs = db100[act_mask]
        rms_iqr_db = float(np.percentile(act_dbs, 75) - np.percentile(act_dbs, 25))
    else:
        active_rms_db = float(np.mean(db100))
        rms_iqr_db = 0.0

    # Voicing ratio via normalized autocorrelation peak in 70-500 Hz across 25ms active frames
    win_v = int(round(0.025 * sr))
    hop_v = int(round(0.0125 * sr))
    lag_min = max(1, int(round(sr / 500.0)))
    lag_max = max(lag_min + 2, int(round(sr / 70.0)))
    v_thr_lin = 10.0 ** (max(-52.0, noise_floor_db + 6.0) / 20.0)
    voiced_cnt = 0
    active_v_cnt = 0
    for start in range(0, len(x) - win_v + 1, hop_v):
        fr = x[start : start + win_v]
        fr_rms = math.sqrt(float(np.mean(fr * fr)) + 1e-12)
        if fr_rms < v_thr_lin:
            continue
        active_v_cnt += 1
        fr_c = fr - float(np.mean(fr))
        e0 = float(np.dot(fr_c, fr_c))
        if e0 <= 1e-12:
            continue
        ac = np.correlate(fr_c, fr_c, mode="full")[win_v - 1 :]
        if lag_max < len(ac):
            peak_norm = float(np.max(ac[lag_min : lag_max + 1])) / e0
            if peak_norm >= 0.58:
                voiced_cnt += 1
    voicing_ratio = float(voiced_cnt / max(active_v_cnt, 1)) if active_v_cnt > 0 else 0.5

    # Breath-air energy ratio (4-11 kHz vs 300-2500 Hz)
    nperseg = min(2048, len(x))
    freqs, pxx = welch(x, fs=sr, nperseg=nperseg)
    air_p = float(np.sum(pxx[(freqs >= 4000.0) & (freqs <= 11000.0)])) + 1e-18
    body_p = float(np.sum(pxx[(freqs >= 300.0) & (freqs <= 2500.0)])) + 1e-18
    breath_air_db = 10.0 * math.log10(air_p / body_p)

    arousal_score = (
        0.06 * float(np.clip(breath_air_db + 20.0, 0.0, 28.0))
        + 0.04 * float(np.clip(rms_iqr_db, 0.0, 18.0))
        + 0.04 * float(np.clip(active_rms_db + 42.0, 0.0, 24.0))
        + 0.25 * (1.0 - abs(voicing_ratio - 0.55))
    )

    return {
        "noise_floor_db": round(noise_floor_db, 2),
        "active_rms_db": round(active_rms_db, 2),
        "active_frac": round(active_frac, 3),
        "voicing_ratio": round(voicing_ratio, 4),
        "breath_air_db": round(breath_air_db, 2),
        "rms_iqr_db": round(rms_iqr_db, 2),
        "arousal_score": round(arousal_score, 4),
    }


def _select_group_quantile_diverse(
    cands: list[dict[str, Any]],
    budget_sec: float,
    max_voiced_share: float = 0.25,
) -> list[dict[str, Any]]:
    """Select balanced gentle -> sensual arousal quantiles while capping non-whisper voiced speech."""
    whisper_pool = sorted([c for c in cands if c["voicing_ratio"] <= 0.80], key=lambda c: c["arousal_score"])
    voiced_pool = sorted([c for c in cands if c["voicing_ratio"] > 0.80], key=lambda c: c["arousal_score"])

    # Interleave across 5 arousal quintiles so gentle, tease, and climax tiers stay well represented
    buckets: list[list[dict[str, Any]]] = [[] for _ in range(5)]
    n_w = len(whisper_pool)
    for idx, item in enumerate(whisper_pool):
        b = min(4, int(5 * idx / max(n_w, 1)))
        # Prefer cleaner floor & stronger ear isolation inside each bucket
        buckets[b].append(item)
    for b in buckets:
        b.sort(key=lambda c: (c["noise_floor_db"] > -45.0, -c["dom_ear_margin_db"], c["noise_floor_db"]))

    ordered_whisper: list[dict[str, Any]] = []
    pos = 0
    while True:
        added = False
        for b in (0, 2, 4, 1, 3):
            if pos < len(buckets[b]):
                ordered_whisper.append(buckets[b][pos])
                added = True
        if not added:
            break
        pos += 1

    voiced_pool.sort(key=lambda c: (c["noise_floor_db"], -c["dom_ear_margin_db"]))
    voiced_budget_sec = budget_sec * max_voiced_share

    chosen: list[dict[str, Any]] = []
    used_sec = 0.0
    used_voiced_sec = 0.0
    for c in ordered_whisper:
        if used_sec + c["duration_sec"] > budget_sec and len(chosen) > 0:
            break
        chosen.append(c)
        used_sec += c["duration_sec"]

    for c in voiced_pool:
        if used_sec + c["duration_sec"] > budget_sec or used_voiced_sec + c["duration_sec"] > voiced_budget_sec:
            continue
        chosen.append(c)
        used_sec += c["duration_sec"]
        used_voiced_sec += c["duration_sec"]

    return chosen


def build_dataset(
    sources: list[tuple[str, Path]],
    out_dir: Path,
    primary_group: str = "spk_primary",
    primary_share: float = 0.48,
    max_total_min: float = 70.0,
    min_dur_sec: float = 2.0,
    max_dur_sec: float = 9.2,
    vad_thr: float = 0.32,
    max_noise_floor_db: float = -38.0,
    min_active_rms_db: float = -48.0,
    max_voiced_share: float = 0.25,
    exclude_globs: list[str] | None = None,
) -> dict[str, Any]:
    target_sr = 24000
    clips_dir = out_dir / "clips"
    if clips_dir.exists():
        for old_f in clips_dir.glob("*.wav"):
            old_f.unlink()
    clips_dir.mkdir(parents=True, exist_ok=True)

    vad = SileroVAD(16000)
    vad_frame_sec = int(vad.window_size_samples) / 16000.0
    candidates_by_group: dict[str, list[dict[str, Any]]] = {}
    scanned_files = 0
    raw_segments = 0
    rejected_noise = 0
    rejected_quiet = 0

    for group_id, dir_path in sources:
        if not dir_path.exists():
            console.print(f"[yellow]跳過不存在的資料夾：{dir_path}[/yellow]")
            continue
        audio_files = sorted(
            p for p in dir_path.rglob("*")
            if p.is_file()
            and p.suffix.lower() in (".flac", ".wav")
            and not any(fnmatch.fnmatch(p.name, pat) for pat in (exclude_globs or ()))
        )
        for fpath in audio_files:
            scanned_files += 1
            console.print(f"掃描 [{group_id}] {fpath.name}...")
            info = sf.info(str(fpath))
            sr = int(info.samplerate)
            channels = int(info.channels)
            if channels < 2:
                console.print(f"  [yellow]跳過單聲道檔案：{fpath.name}[/yellow]")
                continue

            audio, sr = sf.read(str(fpath), dtype="float32", always_2d=True)
            total_sec = len(audio) / sr
            l_16k = np.ascontiguousarray(np.clip(_resample_1d(audio[:, 0], sr, 16000), -1.0, 1.0), dtype=np.float32)
            r_16k = np.ascontiguousarray(np.clip(_resample_1d(audio[:, 1], sr, 16000), -1.0, 1.0), dtype=np.float32)

            p_l = _run_channel_vad(vad, l_16k)
            p_r = _run_channel_vad(vad, r_16k)
            n_v = min(len(p_l), len(p_r))
            if n_v < 10:
                continue
            p_max = np.maximum(p_l[:n_v], p_r[:n_v])
            spans = _find_speech_segments(
                p_max, frame_sec=vad_frame_sec, total_sec=total_sec, vad_thr=vad_thr, min_dur_sec=min_dur_sec
            )
            pieces: list[tuple[float, float]] = []
            for a, b in spans:
                pieces.extend(_split_long_segment(audio, sr, a, b, min_dur_sec=min_dur_sec, max_dur_sec=max_dur_sec))

            raw_segments += len(pieces)
            sos_bp = butter(2, [150.0, 4000.0], btype="bandpass", fs=sr, output="sos")
            file_tag = hashlib.sha1(fpath.as_posix().encode("utf-8")).hexdigest()[:8]

            for seg_idx, (t0, t1) in enumerate(pieces):
                i0 = max(0, int(round(t0 * sr)))
                i1 = min(len(audio), int(round(t1 * sr)))
                seg_st = audio[i0:i1]
                if len(seg_st) < int(min_dur_sec * sr):
                    continue

                mono_orig, ear, dom_margin_db, lr_corr = _isolate_dominant_ear(seg_st, sos_bp)
                mono_24k = _resample_1d(mono_orig, sr, target_sr)
                ac = _compute_whisper_acoustics(mono_24k, sr=target_sr)

                if ac["noise_floor_db"] > max_noise_floor_db:
                    rejected_noise += 1
                    continue
                if ac["active_rms_db"] < min_active_rms_db or ac["active_frac"] < 0.25:
                    rejected_quiet += 1
                    continue

                clip_id = f"{group_id}_{file_tag}_{seg_idx:04d}"
                candidates_by_group.setdefault(group_id, []).append(
                    {
                        "clip_id": clip_id,
                        "group_id": group_id,
                        "source_path": str(fpath),
                        "start_sec": round(t0, 3),
                        "end_sec": round(t1, 3),
                        "duration_sec": round(len(mono_24k) / target_sr, 3),
                        "isolated_ear": ear,
                        "dom_ear_margin_db": dom_margin_db,
                        "lr_corr": lr_corr,
                        **ac,
                    }
                )

    total_budget_sec = max_total_min * 60.0
    groups = sorted(candidates_by_group.keys())
    selected_rows: list[dict[str, Any]] = []

    if groups:
        budgets: dict[str, float] = {}
        others = [g for g in groups if g != primary_group]
        if primary_group in candidates_by_group:
            prim_avail = sum(c["duration_sec"] for c in candidates_by_group[primary_group])
            prim_target = min(prim_avail, total_budget_sec * primary_share if others else total_budget_sec)
            budgets[primary_group] = prim_target
            rem = max(0.0, total_budget_sec - prim_target)
        else:
            rem = total_budget_sec

        if others:
            # First pass: split remaining budget fairly; redistribute unused slack from small groups
            per_other = rem / len(others)
            slack = 0.0
            for g in others:
                avail = sum(c["duration_sec"] for c in candidates_by_group[g])
                alloc = min(avail, per_other)
                budgets[g] = alloc
                slack += max(0.0, per_other - avail)
            if slack > 1.0:
                for g in ([primary_group] if primary_group in budgets else []) + others:
                    avail = sum(c["duration_sec"] for c in candidates_by_group[g])
                    extra = min(max(0.0, avail - budgets[g]), slack)
                    budgets[g] += extra
                    slack -= extra
                    if slack <= 0.1:
                        break

        for g in groups:
            picked = _select_group_quantile_diverse(
                candidates_by_group[g], budget_sec=budgets.get(g, 0.0), max_voiced_share=max_voiced_share
            )
            selected_rows.extend(picked)

    # Read back winning segments from cached files, normalize to -22 dBFS, apply 15ms cosine fade, and write 24k WAV
    audio_cache: dict[str, tuple[np.ndarray, int, np.ndarray]] = {}
    target_rms = 10.0 ** (-22.0 / 20.0)
    peak_ceil = 10.0 ** (-1.5 / 20.0)
    fade_24k = int(round(0.015 * target_sr))
    t_fade = np.linspace(0.0, 0.5 * math.pi, fade_24k, dtype=np.float32)

    final_manifest: list[dict[str, Any]] = []
    for row in selected_rows:
        sp = row["source_path"]
        if sp not in audio_cache:
            arr, f_sr = sf.read(sp, dtype="float32", always_2d=True)
            sos_bp = butter(2, [150.0, 4000.0], btype="bandpass", fs=f_sr, output="sos")
            audio_cache[sp] = (arr, int(f_sr), sos_bp)
        arr, f_sr, sos_bp = audio_cache[sp]
        i0 = max(0, int(round(row["start_sec"] * f_sr)))
        i1 = min(len(arr), int(round(row["end_sec"] * f_sr)))
        mono_orig, _, _, _ = _isolate_dominant_ear(arr[i0:i1], sos_bp)
        wav = _resample_1d(mono_orig, f_sr, target_sr)

        act_lin = 10.0 ** (row["active_rms_db"] / 20.0)
        gain = min(8.0, target_rms / max(act_lin, 1e-6))
        wav = (wav * gain).astype(np.float32)
        pk = float(np.max(np.abs(wav)))
        if pk > peak_ceil:
            wav *= peak_ceil / pk

        if len(wav) > 2 * fade_24k + 16:
            wav[:fade_24k] *= np.sin(t_fade)
            wav[-fade_24k:] *= np.cos(t_fade)

        rel_name = f"clips/{row['clip_id']}.wav"
        sf.write(str(out_dir / rel_name), wav, target_sr, subtype="PCM_16", format="WAV")
        rec = {k: v for k, v in row.items() if k != "source_path"}
        rec["file_name"] = rel_name
        rec["source_stem"] = Path(sp).stem[:64]
        rec["is_primary"] = row["group_id"] == primary_group
        final_manifest.append(rec)

    manifest_path = out_dir / "manifest.jsonl"
    manifest_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in final_manifest),
        encoding="utf-8",
    )

    total_sec = sum(r["duration_sec"] for r in final_manifest)
    tbl = Table(title=f"單耳近距離微語資料集建立完成（共 {len(final_manifest)} 段 / {total_sec/60.0:.2f} 分鐘）")
    tbl.add_column("Group", style="bold cyan")
    tbl.add_column("Clips", justify="right")
    tbl.add_column("Minutes", justify="right")
    tbl.add_column("Mean Voicing", justify="right")
    tbl.add_column("Mean Floor dB", justify="right")
    for g in groups:
        g_rows = [r for r in final_manifest if r["group_id"] == g]
        if not g_rows:
            continue
        g_min = sum(r["duration_sec"] for r in g_rows) / 60.0
        g_voic = float(np.mean([r["voicing_ratio"] for r in g_rows]))
        g_fl = float(np.mean([r["noise_floor_db"] for r in g_rows]))
        tbl.add_row(g, str(len(g_rows)), f"{g_min:.2f}", f"{g_voic:.3f}", f"{g_fl:.1f}")
    console.print(tbl)
    console.print(
        f"掃描 {scanned_files} 檔 | VAD 原始切片 {raw_segments} 段 | "
        f"高底噪剔除 {rejected_noise} 段 | 過小聲剔除 {rejected_quiet} 段 | 最終保留 {len(final_manifest)} 段。"
    )

    return {
        "scanned_files": scanned_files,
        "raw_segments": raw_segments,
        "rejected_noise": rejected_noise,
        "rejected_quiet": rejected_quiet,
        "kept_clips": len(final_manifest),
        "total_minutes": round(total_sec / 60.0, 2),
        "out_dir": str(out_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="從雙耳 ASMR 音檔提取單耳隔離 24kHz 近距離氣音耳語資料集")
    parser.add_argument(
        "--sources",
        action="append",
        required=True,
        help="來源群組與資料夾，格式為 group_id=path（可重複傳入多次）",
    )
    parser.add_argument("--out-dir", default="data/dataset_tw_whisper_raw")
    parser.add_argument("--primary-group", default="spk_primary")
    parser.add_argument("--primary-share", type=float, default=0.48)
    parser.add_argument("--max-total-min", type=float, default=70.0)
    parser.add_argument("--min-dur", type=float, default=2.0)
    parser.add_argument("--max-dur", type=float, default=9.2)
    parser.add_argument("--vad-thr", type=float, default=0.32)
    parser.add_argument("--max-noise-floor-db", type=float, default=-38.0)
    parser.add_argument("--min-active-rms-db", type=float, default=-48.0)
    parser.add_argument("--max-voiced-share", type=float, default=0.25)
    parser.add_argument("--exclude-glob", action="append", default=[], help="排除檔名萬用字元（如重複音檔）")
    args = parser.parse_args()

    parsed_sources = [_parse_source_spec(s) for s in args.sources]
    build_dataset(
        sources=parsed_sources,
        out_dir=Path(args.out_dir),
        primary_group=args.primary_group,
        primary_share=args.primary_share,
        max_total_min=args.max_total_min,
        min_dur_sec=args.min_dur,
        max_dur_sec=args.max_dur,
        vad_thr=args.vad_thr,
        max_noise_floor_db=args.max_noise_floor_db,
        min_active_rms_db=args.min_active_rms_db,
        max_voiced_share=args.max_voiced_share,
        exclude_globs=args.exclude_glob,
    )


if __name__ == "__main__":
    main()
