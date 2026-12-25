"""Build a clean, 30Hz-HPF'd, loudness-normalized pure deep ear-canal dataset (v7) with 3 canonical prompts."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from rich.console import Console
from scipy.signal import butter, resample_poly, sosfiltfilt, welch

from .build_v4_dataset import _audit_zero_speech
from .build_v6_depth_lick import _filter_voiced_moaning
from .segment_tagger import _apply_edge_fade
from .speech_filter import _compute_noise_floor_db

console = Console()

# Strictly 3 pure deep ear-canal prompts (no "muffled bass" bias, no shallow dilution)
CANONICAL_PROMPTS_V7: dict[str, str] = {
    "left_ear": (
        "binaural extreme close-up ASMR, wet tongue penetrating deep inside ear canal, "
        "heavy rhythmic eardrum suction and thick wet cavity squelching, left ear only"
    ),
    "right_ear": (
        "binaural extreme close-up ASMR, wet tongue penetrating deep inside ear canal, "
        "heavy rhythmic eardrum suction and thick wet cavity squelching, right ear only"
    ),
    "dual": (
        "binaural extreme close-up ASMR, wet tongue penetrating deep inside ear canal, "
        "heavy rhythmic eardrum suction and thick wet cavity squelching, both ears simultaneously"
    ),
}


def _apply_hpf_30(arr: np.ndarray, sr: int, cutoff_hz: float = 30.0) -> np.ndarray:
    """Apply 4th-order zero-phase Butterworth high-pass filter to strip inaudible DC/subsonic drift."""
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


def audible_depth10_metrics(
    arr: np.ndarray,
    sr: int,
    target_side: str | None = None,
) -> dict[str, Any]:
    """Shared audible Depth-10 metrics computed strictly AFTER a 4th-order 30Hz HPF."""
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

    nperseg = min(4096, max(len(raw_dom), 256))
    freqs_r, pxx_r = welch(raw_dom, fs=sr, nperseg=nperseg)
    tot_r = float(np.sum(pxx_r)) + 1e-18
    raw_sub30_pct = 100.0 * float(np.sum(pxx_r[freqs_r < 30.0])) / tot_r

    y = _apply_hpf_30(x, sr, cutoff_hz=30.0)
    l_ch = y[:, 0]
    r_ch = y[:, 1]
    l_rms = math.sqrt(float(np.mean(l_ch * l_ch)) + 1e-12)
    r_rms = math.sqrt(float(np.mean(r_ch * r_ch)) + 1e-12)
    l_db = 20.0 * math.log10(l_rms + 1e-12)
    r_db = 20.0 * math.log10(r_rms + 1e-12)
    rms_db = 20.0 * math.log10(math.sqrt(0.5 * (l_rms * l_rms + r_rms * r_rms)) + 1e-12)
    ild_db = l_db - r_db

    hop_a = max(int(round(0.25 * sr)), 1)
    n_win = y.shape[0] // hop_a
    active_frac = 0.0
    ild_std_db = 0.0
    if n_win >= 2:
        lw = np.sqrt(np.mean(l_ch[: n_win * hop_a].reshape(n_win, hop_a) ** 2, axis=1) + 1e-12)
        rw = np.sqrt(np.mean(r_ch[: n_win * hop_a].reshape(n_win, hop_a) ** 2, axis=1) + 1e-12)
        comb_db = 20.0 * np.log10(np.sqrt(0.5 * (lw * lw + rw * rw)) + 1e-12)
        act = comb_db > -48.0
        active_frac = float(np.mean(act))
        if np.any(act):
            ilds = 20.0 * np.log10((lw[act] + 1e-6) / (rw[act] + 1e-6))
            ild_std_db = float(np.std(ilds))

    if target_side == "L":
        dom = l_ch
    elif target_side == "R":
        dom = r_ch
    else:
        dom = l_ch if l_rms >= r_rms else r_ch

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
    thr_c = max(med_c + 6.0, -35.0)
    above = db_c > thr_c
    onsets = int(np.sum(np.diff(above.astype(np.int32)) == 1)) if len(above) > 1 else 0
    dur_sec = max(len(dom) / float(sr), 1e-6)
    bursts_per_10s = onsets / dur_sec * 10.0

    corr_cc = 0.0
    if len(env_c) > 2 and len(env_m) == len(env_c) and np.std(env_c) > 1e-12 and np.std(env_m) > 1e-12:
        corr_cc = float(np.corrcoef(env_c, env_m)[0, 1])

    # Alias fields compatible with legacy harmonic/tonal guards
    peak = float(np.max(np.abs(y)))
    peak_db = 20.0 * math.log10(max(peak, 1e-9))

    return {
        "raw_sub30_pct": round(raw_sub30_pct, 2),
        "hp30_sub55_pct": round(hp30_sub55_pct, 2),
        "left_db": round(l_db, 2),
        "right_db": round(r_db, 2),
        "rms_db": round(rms_db, 2),
        "peak_db": round(peak_db, 2),
        "ild_db": round(ild_db, 2),
        "ild_std_db": round(ild_std_db, 2),
        "active_frac": round(active_frac, 3),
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


def _resample_44k(arr: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
    if sr == 44100:
        return arr.astype(np.float32, copy=False), 44100
    g = math.gcd(44100, sr)
    l_rs = resample_poly(arr[:, 0], 44100 // g, sr // g)
    r_rs = resample_poly(arr[:, 1], 44100 // g, sr // g)
    return np.stack([l_rs, r_rs], axis=1).astype(np.float32), 44100


def _soft_normalize_clip(
    arr_hp: np.ndarray,
    sr: int,
    ear_side: str,
    target_rms_db: float = -16.5,
    knee: float = 0.80,
    ceil: float = 0.95,
) -> np.ndarray:
    """Scale stereo HPF'd clip so dominant ear 60-1000 Hz RMS (or active mean for dual) hits target_rms_db."""
    y = arr_hp.astype(np.float64, copy=True)
    sos_c = butter(4, [60.0, 1000.0], btype="bandpass", fs=sr, output="sos")
    c_l = sosfiltfilt(sos_c, y[:, 0])
    c_r = sosfiltfilt(sos_c, y[:, 1])
    l_rms = math.sqrt(float(np.mean(c_l * c_l)) + 1e-12)
    r_rms = math.sqrt(float(np.mean(c_r * c_r)) + 1e-12)
    if ear_side == "dual":
        ref_rms = math.sqrt(0.5 * (l_rms * l_rms + r_rms * r_rms))
    else:
        ref_rms = max(l_rms, r_rms)
    target_lin = 10.0 ** (target_rms_db / 20.0)
    gain = min(10.0 ** (12.0 / 20.0), max(10.0 ** (-12.0 / 20.0), target_lin / max(ref_rms, 1e-9)))
    y *= gain

    pk = np.maximum(np.abs(y[:, 0]), np.abs(y[:, 1]))
    over = pk > knee
    if np.any(over):
        hr = ceil - knee
        tgt = knee + hr * np.tanh((pk[over] - knee) / max(hr, 1e-6))
        g = np.ones(y.shape[0], dtype=np.float64)
        g[over] = tgt / np.maximum(pk[over], 1e-9)
        y *= g[:, None]
    return np.clip(y, -ceil, ceil).astype(np.float32)


def _iter_span_windows_sequential(
    audio_path: Path,
    sr: int,
    chapters: list[list[float]] | None,
    duration_sec: float,
    win_sec: float,
    stride_sec: float,
):
    """Stream windows sequentially without repeated seeks (avoids O(N^2) FLAC seeking)."""
    win_f = int(round(win_sec * sr))
    stride_f = int(round(stride_sec * sr))
    block_f = max(stride_f, int(round(30.0 * sr)))

    if chapters:
        spans = sorted(
            (max(0.0, float(s[0])), min(duration_sec, float(s[1])))
            for s in chapters
            if float(s[1]) - float(s[0]) >= win_sec
        )
    else:
        spans = [(0.0, duration_sec)]
    if not spans:
        return

    # Single sequential stream pass over file using sf.blocks()
    buf = np.zeros((0, 2), dtype=np.float32)
    buf_start_f = 0
    cursor_f = 0
    next_win_f = int(round(spans[0][0] * sr))
    span_idx = 0
    span_end_f = int(round(spans[0][1] * sr))

    for blk in sf.blocks(str(audio_path), blocksize=block_f, dtype="float32", always_2d=True):
        blk2 = blk[:, :2]
        blk_end_f = cursor_f + blk2.shape[0]
        cursor_f = blk_end_f

        # Fast-skip blocks entirely before the current span start
        if blk_end_f <= next_win_f:
            buf_start_f = blk_end_f
            continue

        if buf.shape[0] == 0:
            buf_start_f = blk_end_f - blk2.shape[0]
            buf = blk2.copy()
        else:
            buf = np.concatenate([buf, blk2], axis=0)

        while span_idx < len(spans):
            if next_win_f + win_f > span_end_f:
                span_idx += 1
                if span_idx >= len(spans):
                    return
                next_win_f = int(round(spans[span_idx][0] * sr))
                span_end_f = int(round(spans[span_idx][1] * sr))
                continue
            if next_win_f + win_f > buf_start_f + buf.shape[0]:
                break
            rel0 = next_win_f - buf_start_f
            if rel0 >= 0:
                seg = buf[rel0 : rel0 + win_f].copy()
                yield (next_win_f / float(sr), seg)
            next_win_f += stride_f

        # Drop already-consumed samples before next_win_f
        drop = max(0, next_win_f - buf_start_f)
        if drop > 0:
            if drop >= buf.shape[0]:
                buf = np.zeros((0, 2), dtype=np.float32)
                buf_start_f = blk_end_f
            else:
                buf = buf[drop:].copy()
                buf_start_f += drop


def _resolve_entry_path(raw_path: str) -> Path:
    p = Path(raw_path)
    if p.exists():
        return p
    if "*" in raw_path:
        matches = sorted(Path(".").glob(raw_path))
        if matches:
            return matches[0]
    return p


def _collect_source_v7(
    entry: dict[str, Any],
    defaults: dict[str, Any],
    rng: random.Random,
) -> list[tuple[np.ndarray, int, dict[str, Any]]]:
    audio_path = _resolve_entry_path(str(entry["path"]))
    if not audio_path.exists():
        console.print(f"[red]找不到來源音檔：{entry['path']}[/red]")
        return []
    info = sf.info(str(audio_path))
    if info.channels < 2:
        console.print(f"[yellow]跳過單聲道來源：{audio_path.name}[/yellow]")
        return []

    sr = int(info.samplerate)
    tag = str(entry.get("tag", "src"))
    win_sec = float(entry.get("win_sec", defaults.get("win_sec", 38.0)))
    stride_sec = float(entry.get("stride_sec", defaults.get("stride_sec", 20.0)))
    max_single = int(entry.get("max_single_ear", defaults.get("max_single_ear", 120)))
    max_dual = int(entry.get("max_dual", defaults.get("max_dual", 40)))
    target_rms_db = float(entry.get("target_rms_db", defaults.get("target_rms_db", -15.5)))

    min_active = float(entry.get("min_active_frac", defaults.get("min_active_frac", 0.72)))
    min_60_250 = float(entry.get("min_b_60_250_db", defaults.get("min_b_60_250_db", -22.5)))
    min_250_1k = float(entry.get("min_b_250_1k_db", defaults.get("min_b_250_1k_db", -31.5)))
    min_c_vs_s = float(entry.get("min_canal_vs_surf_db", defaults.get("min_canal_vs_surf_db", 12.5)))
    min_c_vs_r = float(entry.get("min_canal_vs_rumble_db", defaults.get("min_canal_vs_rumble_db", -8.5)))
    min_p95 = float(entry.get("min_p95_60_250_db", defaults.get("min_p95_60_250_db", -16.5)))
    min_bursts = float(entry.get("min_bursts_per_10s", defaults.get("min_bursts_per_10s", 6.0)))
    single_ild_min = float(entry.get("single_ild_min_db", defaults.get("single_ild_min_db", 6.0)))
    single_ild_std_max = float(entry.get("single_ild_std_max_db", defaults.get("single_ild_std_max_db", 14.0)))
    dual_ild_max = float(entry.get("dual_ild_max_db", defaults.get("dual_ild_max_db", 4.0)))
    dual_ear_min_db = float(entry.get("dual_ear_min_db", defaults.get("dual_ear_min_db", -32.0)))

    candidates_l: list[tuple[np.ndarray, int, dict[str, Any]]] = []
    candidates_r: list[tuple[np.ndarray, int, dict[str, Any]]] = []
    candidates_d: list[tuple[np.ndarray, int, dict[str, Any]]] = []
    scanned = 0

    for t0, seg_raw in _iter_span_windows_sequential(
        audio_path, sr, entry.get("chapters"), float(info.duration), win_sec, stride_sec
    ):
        scanned += 1
        seg_44, use_sr = _resample_44k(seg_raw, sr)
        m_pre = audible_depth10_metrics(seg_44, use_sr)

        if (
            m_pre["active_frac"] < min_active
            or m_pre["b_60_250_db"] < min_60_250
            or m_pre["b_250_1k_db"] < min_250_1k
            or m_pre["canal_vs_surf_db"] < min_c_vs_s
            or m_pre["canal_vs_rumble_db"] < min_c_vs_r
            or m_pre["p95_60_250_db"] < min_p95
            or m_pre["bursts_per_10s"] < min_bursts
        ):
            continue

        abs_ild = abs(m_pre["ild_db"])
        if abs_ild >= single_ild_min and m_pre["ild_std_db"] <= single_ild_std_max:
            ear_side = "left_ear" if m_pre["ild_db"] > 0 else "right_ear"
        elif abs_ild <= dual_ild_max and m_pre["left_db"] >= dual_ear_min_db and m_pre["right_db"] >= dual_ear_min_db:
            ear_side = "dual"
        else:
            continue

        # Save 48Hz-HPF'd, 60-1000Hz loudness-normalized audio (target -16.5 dBFS on dominant/active ear)
        y_hp = _apply_hpf_30(seg_44, use_sr, cutoff_hz=48.0)
        y_norm = _soft_normalize_clip(y_hp, use_sr, ear_side, target_rms_db=target_rms_db)
        y_norm = _apply_edge_fade(y_norm, use_sr, fade_ms=20.0)
        m_post = audible_depth10_metrics(y_norm, use_sr)

        h = hashlib.sha1(f"{audio_path.as_posix()}_{t0:.1f}".encode("utf-8")).hexdigest()[:8]
        out_name = f"v7_deep10_{ear_side}_{tag}_{h}.flac"
        rec: dict[str, Any] = {
            "file_name": f"clips/{out_name}",
            "role": "deep_canal",
            "ear_side": ear_side,
            "source_tag": tag,
            "source_file": audio_path.name,
            "source_start_sec": round(float(t0), 2),
            "duration_sec": round(y_norm.shape[0] / use_sr, 3),
            "prompt": CANONICAL_PROMPTS_V7[ear_side],
            "noise_floor_db": _compute_noise_floor_db(y_norm, use_sr),
            "pre_norm_b_60_250_db": m_pre["b_60_250_db"],
            "pre_norm_b_250_1k_db": m_pre["b_250_1k_db"],
            "pre_norm_raw_sub30_pct": m_pre["raw_sub30_pct"],
            **m_post,
        }
        item = (y_norm, use_sr, rec)
        if ear_side == "left_ear":
            candidates_l.append(item)
        elif ear_side == "right_ear":
            candidates_r.append(item)
        else:
            candidates_d.append(item)

    # Sort by strong audible ear-canal quality, keeping top pool then balancing L/R
    def _rank_key(it: tuple[np.ndarray, int, dict[str, Any]]) -> float:
        r = it[2]
        return float(r["pre_norm_b_60_250_db"]) + 0.6 * float(r["pre_norm_b_250_1k_db"]) + 0.35 * float(r["canal_vs_surf_db"])

    candidates_l.sort(key=_rank_key, reverse=True)
    candidates_r.sort(key=_rank_key, reverse=True)
    candidates_d.sort(key=_rank_key, reverse=True)

    cap_each = (max_single + 1) // 2 + 8
    kept_l = candidates_l[:cap_each]
    kept_r = candidates_r[:cap_each]
    single_pool = kept_l + kept_r
    if len(single_pool) > max_single:
        rng.shuffle(kept_l)
        rng.shuffle(kept_r)
        single_pool = []
        li = ri = 0
        while len(single_pool) < max_single and (li < len(kept_l) or ri < len(kept_r)):
            if li < len(kept_l):
                single_pool.append(kept_l[li]); li += 1
            if len(single_pool) < max_single and ri < len(kept_r):
                single_pool.append(kept_r[ri]); ri += 1
    kept_d = candidates_d[:max_dual]

    console.print(
        f"  [{tag}] 掃描 {scanned} 段 -> 通過初篩 L={len(candidates_l)}, R={len(candidates_r)}, Dual={len(candidates_d)} "
        f"-> 保留單耳={len(single_pool)}, 雙耳={len(kept_d)}"
    )
    return single_pool + kept_d


def build_v7_dataset(
    spec_json: Path,
    out_dir: Path,
    audit_speech: bool = True,
    whisper_model: str = "large-v3-turbo",
    min_b_60_250_override: float | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    spec = json.loads(spec_json.read_text(encoding="utf-8"))
    defaults = dict(spec.get("defaults", {}))
    if min_b_60_250_override is not None:
        defaults["min_b_60_250_db"] = float(min_b_60_250_override)
    rng = random.Random(seed)

    clips_dir = out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    for old in clips_dir.glob("*.flac"):
        old.unlink(missing_ok=True)

    all_items: list[tuple[np.ndarray, int, dict[str, Any]]] = []
    for entry in spec.get("sources", []):
        all_items.extend(_collect_source_v7(entry, defaults, rng))

    dropped_tonal = 0
    if spec.get("filter_voiced_moaning", True) and all_items:
        all_items, dropped_tonal = _filter_voiced_moaning(
            all_items, max_harmonic_ratio=float(spec.get("max_mid_tonal_peak_ratio", 0.72))
        )

    dropped_speech = 0
    if audit_speech and all_items:
        all_items, dropped_speech = _audit_zero_speech(all_items, model_name=whisper_model)

    meta_lines: list[str] = []
    for arr, sr, rec in all_items:
        sf.write(str(out_dir / rec["file_name"]), arr, sr, subtype="PCM_16", format="FLAC")
        meta_lines.append(json.dumps(rec, ensure_ascii=False))
    (out_dir / "metadata.jsonl").write_text("\n".join(meta_lines) + "\n", encoding="utf-8")

    recs = [r for _, _, r in all_items]
    if recs:
        summary: dict[str, Any] = {
            "total_clips": len(recs),
            "total_hours": round(sum(r["duration_sec"] for r in recs) / 3600.0, 3),
            "dropped_tonal": dropped_tonal,
            "dropped_whisper_speech": dropped_speech,
            "unique_prompts": len({r["prompt"] for r in recs}),
            "ear_counts": dict(Counter(r["ear_side"] for r in recs)),
            "source_counts": dict(Counter(r["source_tag"] for r in recs)),
            "median_raw_sub30_pct": round(float(np.median([r["raw_sub30_pct"] for r in recs])), 2),
            "median_hp30_sub55_pct": round(float(np.median([r["hp30_sub55_pct"] for r in recs])), 2),
            "median_b_60_250_db": round(float(np.median([r["b_60_250_db"] for r in recs])), 2),
            "median_b_250_1k_db": round(float(np.median([r["b_250_1k_db"] for r in recs])), 2),
            "median_b_1k_6k_db": round(float(np.median([r["b_1k_6k_db"] for r in recs])), 2),
            "median_canal_vs_surf_db": round(float(np.median([r["canal_vs_surf_db"] for r in recs])), 2),
            "median_p95_60_250_db": round(float(np.median([r["p95_60_250_db"] for r in recs])), 2),
            "median_bursts_per_10s": round(float(np.median([r["bursts_per_10s"] for r in recs])), 2),
            "min_b_60_250_used": float(defaults.get("min_b_60_250_db", -22.5)),
        }
    else:
        summary = {"total_clips": 0, "dropped_tonal": dropped_tonal, "dropped_whisper_speech": dropped_speech}

    (out_dir / "v7_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    console.print(f"[green]v7 純極深舔耳資料集完成：{json.dumps(summary, ensure_ascii=False, indent=2)}[/green]")
    return summary


def reprocess_existing_v7(
    out_dir: Path,
    hp_hz: float = 48.0,
    target_rms_db: float = -16.5,
) -> dict[str, Any]:
    """Reprocess already-Whisper-audited clips in-place with 48Hz HPF + 60-1000Hz normalization."""
    meta_path = out_dir / "metadata.jsonl"
    records = [json.loads(l) for l in meta_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    new_lines: list[str] = []
    updated: list[dict[str, Any]] = []
    for rec in records:
        cp = out_dir / rec["file_name"]
        arr, sr = sf.read(str(cp), dtype="float32", always_2d=True)
        y_hp = _apply_hpf_30(arr[:, :2], sr, cutoff_hz=hp_hz)
        y_norm = _soft_normalize_clip(y_hp, sr, str(rec["ear_side"]), target_rms_db=target_rms_db)
        y_norm = _apply_edge_fade(y_norm, sr, fade_ms=20.0)
        sf.write(str(cp), y_norm, sr, subtype="PCM_16", format="FLAC")
        m_post = audible_depth10_metrics(y_norm, sr)
        rec.update(m_post)
        rec["noise_floor_db"] = _compute_noise_floor_db(y_norm, sr)
        rec["saved_hp_hz"] = hp_hz
        rec["saved_norm_band"] = "60-1000Hz"
        rec["saved_target_rms_db"] = target_rms_db
        updated.append(rec)
        new_lines.append(json.dumps(rec, ensure_ascii=False))
    meta_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")

    old_sum = json.loads((out_dir / "v7_summary.json").read_text(encoding="utf-8")) if (out_dir / "v7_summary.json").exists() else {}
    summary: dict[str, Any] = {
        "total_clips": len(updated),
        "total_hours": round(sum(r["duration_sec"] for r in updated) / 3600.0, 3),
        "dropped_tonal": old_sum.get("dropped_tonal", 0),
        "dropped_whisper_speech": old_sum.get("dropped_whisper_speech", 0),
        "unique_prompts": len({r["prompt"] for r in updated}),
        "ear_counts": dict(Counter(r["ear_side"] for r in updated)),
        "source_counts": dict(Counter(r["source_tag"] for r in updated)),
        "saved_hp_hz": hp_hz,
        "saved_norm_band": "60-1000Hz",
        "saved_target_rms_db": target_rms_db,
        "median_raw_sub30_pct": round(float(np.median([r["raw_sub30_pct"] for r in updated])), 2),
        "median_hp30_sub55_pct": round(float(np.median([r["hp30_sub55_pct"] for r in updated])), 2),
        "median_b_60_250_db": round(float(np.median([r["b_60_250_db"] for r in updated])), 2),
        "median_b_250_1k_db": round(float(np.median([r["b_250_1k_db"] for r in updated])), 2),
        "median_b_1k_6k_db": round(float(np.median([r["b_1k_6k_db"] for r in updated])), 2),
        "median_canal_vs_surf_db": round(float(np.median([r["canal_vs_surf_db"] for r in updated])), 2),
        "median_p95_60_250_db": round(float(np.median([r["p95_60_250_db"] for r in updated])), 2),
        "median_bursts_per_10s": round(float(np.median([r["bursts_per_10s"] for r in updated])), 2),
        "min_b_60_250_used": old_sum.get("min_b_60_250_used", -22.5),
    }
    (out_dir / "v7_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    console.print(f"[green]v7 既有切片重處理完成：{json.dumps(summary, ensure_ascii=False, indent=2)}[/green]")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="建置 48Hz 高通＋60-1000Hz 響度正規化純極深耳道舔耳 LoRA v7 資料集")
    parser.add_argument("--spec-json", default="")
    parser.add_argument("--out-dir", default="data/dataset_v7_pure_deep10")
    parser.add_argument("--no-speech-audit", action="store_true")
    parser.add_argument("--whisper-model", default="large-v3-turbo")
    parser.add_argument("--min-b-60-250-db", type=float, default=None)
    parser.add_argument("--reprocess-existing", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.reprocess_existing:
        reprocess_existing_v7(Path(args.out_dir), hp_hz=48.0, target_rms_db=-16.5)
        return
    if not args.spec_json:
        raise ValueError("需要 --spec-json 或 --reprocess-existing")
    build_v7_dataset(
        spec_json=Path(args.spec_json),
        out_dir=Path(args.out_dir),
        audit_speech=not args.no_speech_audit,
        whisper_model=args.whisper_model,
        min_b_60_250_override=args.min_b_60_250_db,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
