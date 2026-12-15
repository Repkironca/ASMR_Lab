"""Automated acoustic segmentation and Stable Audio Open captioning ($0, local)."""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from rich.console import Console
from rich.table import Table
from scipy.signal import find_peaks, welch

from .config_loader import load_config
from .db import connect_db

console = Console()

_STYLE_KEYWORDS: tuple[tuple[str, str], ...] = (
    (r"舔耳|天鹅|天耳|甜耳|👅耳", "ear licking"),
    (r"吮吸", "ear sucking"),
    (r"咬耳朵|啃麦", "ear biting"),
    (r"舔屏|天平|👅屏|玻璃板", "glass licking"),
    (r"吐息|呼吸|哈气", "breathy exhale"),
    (r"跳跳糖", "popping candy"),
    (r"口腔音", "mouth sounds"),
    (r"轻语|輕語", "soft whisper"),
    (r"管麦|管麥|录音笔|錄音筆|tascam", "close tube mic"),
    (r"掏耳|棉签|棉棒", "ear cleaning"),
)


def _extract_style_tags(orig_filename: str, caption_snippet: str) -> list[str]:
    text = f"{orig_filename or ''} {caption_snippet or ''}"
    tags: list[str] = []
    for pattern, label in _STYLE_KEYWORDS:
        if re.search(pattern, text, flags=re.IGNORECASE):
            if label not in tags:
                tags.append(label)
    if not tags:
        tags.append("ear licking")
    return tags


def _find_segment_boundaries(
    audio: np.ndarray, sr: int, min_sec: float, max_sec: float
) -> list[tuple[int, int]]:
    """Split audio along natural RMS valleys between min_sec and max_sec."""
    total_samples = audio.shape[0]
    min_samp = int(min_sec * sr)
    max_samp = int(max_sec * sr)
    if total_samples <= min_samp:
        return []

    hop = max(int(0.05 * sr), 1)  # 50 ms envelope frames
    mono = 0.5 * (audio[:, 0] + audio[:, 1])
    n_frames = total_samples // hop
    if n_frames < 4:
        return [(0, total_samples)]

    frames = mono[: n_frames * hop].reshape(n_frames, hop)
    rms_env = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)

    bounds: list[tuple[int, int]] = []
    start = 0
    while start + min_samp < total_samples:
        remaining = total_samples - start
        if remaining <= max_samp:
            bounds.append((start, total_samples))
            break

        search_start_s = start + min_samp
        search_end_s = min(start + max_samp, total_samples)
        f0 = search_start_s // hop
        f1 = min(search_end_s // hop, n_frames - 1)
        if f1 > f0:
            valley_rel = int(np.argmin(rms_env[f0 : f1 + 1]))
            cut = (f0 + valley_rel) * hop
        else:
            cut = search_end_s

        cut = max(start + min_samp, min(cut, total_samples))
        bounds.append((start, cut))
        start = cut

    return bounds


def _build_prompt(
    style_tags: list[str],
    ear_side: str,
    speed: str,
    wetness: str,
    pause_ratio: float,
) -> str:
    ear_phrase = {
        "left_ear": "left ear dominant",
        "right_ear": "right ear dominant",
        "alternating_binaural": "alternating left and right ears",
        "simultaneous_binaural": "both ears simultaneously, dual binaural close-up",
        "both_ears_simultaneous": "both ears simultaneously, dual binaural close-up",
        "center_binaural": "centered binaural close-up",
    }.get(ear_side, "binaural close-up")
    wet_phrase = {
        "wet_intense": "wet intense saliva texture",
        "moist_rhythmic": "moist rhythmic texture",
        "soft_breathy": "soft breathy texture",
    }[wetness]
    pause_phrase = (
        "with natural breathing pauses"
        if 0.08 <= pause_ratio <= 0.55
        else "continuous steady flow"
    )
    return (
        f"binaural close-up ASMR, {', '.join(style_tags)}, {ear_phrase}, "
        f"{speed} pace, {wet_phrase}, {pause_phrase}"
    )


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or y.size < 2:
        return 1.0
    xc = x - np.mean(x)
    yc = y - np.mean(y)
    denom = math.sqrt(float(np.dot(xc, xc)) * float(np.dot(yc, yc)))
    if denom <= 1e-18:
        return 1.0
    return float(max(-1.0, min(1.0, float(np.dot(xc, yc)) / denom)))


def _analyze_clip(clip: np.ndarray, sr: int, style_tags: list[str]) -> dict[str, Any] | None:
    """Compute physical acoustic descriptors and return None if silent."""
    left = clip[:, 0].astype(np.float64, copy=False)
    right = clip[:, 1].astype(np.float64, copy=False) if clip.shape[1] >= 2 else left
    n = clip.shape[0]
    if n < sr:
        return None

    rms_l = math.sqrt(float(np.mean(left * left)) + 1e-12)
    rms_r = math.sqrt(float(np.mean(right * right)) + 1e-12)
    overall_rms = math.sqrt(0.5 * (rms_l * rms_l + rms_r * rms_r))
    rms_db = 20.0 * math.log10(overall_rms + 1e-12)
    if rms_db < -52.0:
        return None

    ild_mean_db = 20.0 * math.log10((rms_l + 1e-6) / (rms_r + 1e-6))
    lr_corr = _safe_pearson(left, right)

    # 100 ms per-ear envelopes for fine-grained simultaneous vs single-ear & crosstalk checks
    hop_100 = max(int(0.1 * sr), 1)
    n_100 = n // hop_100
    l_win100 = left[: n_100 * hop_100].reshape(n_100, hop_100)
    r_win100 = right[: n_100 * hop_100].reshape(n_100, hop_100)
    l_rms100 = np.sqrt(np.mean(l_win100 * l_win100, axis=1) + 1e-12)
    r_rms100 = np.sqrt(np.mean(r_win100 * r_win100, axis=1) + 1e-12)
    l100_db = 20.0 * np.log10(l_rms100 + 1e-12)
    r100_db = 20.0 * np.log10(r_rms100 + 1e-12)
    t100_db = 20.0 * np.log10(np.sqrt(0.5 * (l_rms100 * l_rms100 + r_rms100 * r_rms100)) + 1e-12)

    act100 = t100_db > max(-55.0, float(np.percentile(t100_db, 95)) - 26.0)
    if int(np.sum(act100)) < 5:
        act100 = np.ones(n_100, dtype=bool)
    ild100 = l100_db[act100] - r100_db[act100]
    only_left_100 = float(np.mean(ild100 > 5.5))
    only_right_100 = float(np.mean(ild100 < -5.5))
    both_bal_100 = float(np.mean(np.abs(ild100) <= 5.5))

    env_lr_corr = _safe_pearson(l100_db, r100_db)
    left_peak_db = float(np.percentile(l100_db, 95))
    right_peak_db = float(np.percentile(r100_db, 95))
    left_dr_db = left_peak_db - float(np.percentile(l100_db, 5))
    right_dr_db = right_peak_db - float(np.percentile(r100_db, 5))

    # 1s macro ILD windows to separate macro alternating panning from simultaneous dual-ear
    win_1s = sr
    n_1s = n // win_1s
    l_w = left[: n_1s * win_1s].reshape(n_1s, win_1s)
    r_w = right[: n_1s * win_1s].reshape(n_1s, win_1s)
    lw_rms = np.sqrt(np.mean(l_w * l_w, axis=1) + 1e-12)
    rw_rms = np.sqrt(np.mean(r_w * r_w, axis=1) + 1e-12)
    l1s_db = 20.0 * np.log10(lw_rms + 1e-12)
    r1s_db = 20.0 * np.log10(rw_rms + 1e-12)
    t1s_db = 20.0 * np.log10(np.sqrt(0.5 * (lw_rms * lw_rms + rw_rms * rw_rms)) + 1e-12)

    act1s = t1s_db > max(-55.0, float(np.percentile(t1s_db, 95)) - 24.0)
    if int(np.sum(act1s)) < 2:
        act1s = np.ones(n_1s, dtype=bool)
    ild1s = l1s_db[act1s] - r1s_db[act1s]
    ild_std_db = float(np.std(ild1s)) if len(ild1s) >= 2 else 0.0
    only_left_1s = float(np.mean(ild1s > 5.0))
    only_right_1s = float(np.mean(ild1s < -5.0))
    both_bal_1s = float(np.mean(np.abs(ild1s) <= 5.0))

    asymmetric_dual = False
    if (
        only_left_1s >= 0.20
        and only_right_1s >= 0.20
        and both_bal_1s < 0.45
        and ild_std_db >= 10.0
        and env_lr_corr < 0.60
    ):
        ear_side = "alternating_binaural"
    elif (
        env_lr_corr >= 0.65
        and abs(ild_mean_db) < 9.5
        and (lr_corr >= 0.15 or both_bal_1s >= 0.45)
    ) or (env_lr_corr >= 0.80 and ild_std_db < 5.0 and abs(ild_mean_db) < 12.0):
        ear_side = "center_binaural"
    elif (only_left_1s >= 0.60 and only_right_1s < 0.10) or (
        ild_mean_db >= 5.5 and only_right_100 < 0.05
    ):
        if (
            env_lr_corr < 0.30
            and right_peak_db > -46.0
            and right_dr_db >= 10.0
            and (
                only_right_100 >= 0.05
                or (right_dr_db >= 14.0 and abs(ild_mean_db) >= 15.0 and lr_corr < 0.15)
            )
        ):
            ear_side = "simultaneous_binaural"
            asymmetric_dual = True
        else:
            ear_side = "left_ear"
    elif (only_right_1s >= 0.60 and only_left_1s < 0.10) or (
        ild_mean_db <= -5.5 and only_left_100 < 0.05
    ):
        if (
            env_lr_corr < 0.30
            and left_peak_db > -46.0
            and left_dr_db >= 10.0
            and (
                only_left_100 >= 0.05
                or (left_dr_db >= 14.0 and abs(ild_mean_db) >= 15.0 and lr_corr < 0.15)
            )
        ):
            ear_side = "simultaneous_binaural"
            asymmetric_dual = True
        else:
            ear_side = "right_ear"
    elif both_bal_1s >= 0.40 or (only_left_100 >= 0.15 and only_right_100 >= 0.15):
        ear_side = "simultaneous_binaural"
    elif ild_mean_db > 0.0:
        ear_side = "left_ear"
    else:
        ear_side = "right_ear"

    # Macro-smoothed onset rate (20ms frames smoothed by 200ms kernel, >= 300ms spacing)
    hop_20 = max(int(0.02 * sr), 1)
    n_20 = n // hop_20
    mono = 0.5 * (left + right)
    onset_rate_hz = 0.0
    kurtosis_val = 3.0
    if n_20 >= 15:
        env20 = np.sqrt(np.mean(mono[: n_20 * hop_20].reshape(n_20, hop_20) ** 2, axis=1) + 1e-12)
        kernel = np.ones(10, dtype=np.float64) / 10.0
        smooth_env = np.convolve(env20, kernel, mode="same")
        sd_smooth = float(np.std(smooth_env))
        peaks, _ = find_peaks(
            smooth_env,
            prominence=max(sd_smooth * 0.25, 1e-4),
            distance=15,
        )
        duration_sec = n / sr
        onset_rate_hz = len(peaks) / max(duration_sec, 1e-3)
        mu = float(np.mean(env20))
        sd = float(np.std(env20))
        if sd > 1e-9:
            kurtosis_val = float(np.mean(((env20 - mu) / sd) ** 4))

    if onset_rate_hz < 1.3:
        speed = "slow"
    elif onset_rate_hz <= 2.6:
        speed = "medium"
    else:
        speed = "fast"

    # Pause ratio (100ms windows below -42 dBFS)
    hop_100 = max(int(0.1 * sr), 1)
    n_100 = n // hop_100
    pause_ratio = 0.0
    if n_100 >= 2:
        env100 = np.sqrt(np.mean(mono[: n_100 * hop_100].reshape(n_100, hop_100) ** 2, axis=1) + 1e-12)
        db100 = 20.0 * np.log10(env100 + 1e-12)
        pause_ratio = float(np.mean(db100 < -42.0))

    # Wetness via 4kHz-15kHz vs 300Hz-2kHz spectral ratio + envelope kurtosis
    nperseg = min(4096, n)
    freqs, pxx = welch(mono, fs=sr, nperseg=nperseg)
    low_mask = (freqs >= 300.0) & (freqs <= 2000.0)
    wet_mask = (freqs >= 4000.0) & (freqs <= 15000.0)
    low_p = float(np.sum(pxx[low_mask])) if np.any(low_mask) else 1e-18
    wet_p = float(np.sum(pxx[wet_mask])) if np.any(wet_mask) else 0.0
    hf_wetness_db = 10.0 * math.log10((wet_p + 1e-18) / (low_p + 1e-18))

    if (hf_wetness_db >= -8.0 and kurtosis_val >= 4.0) or hf_wetness_db >= -4.5:
        wetness = "wet_intense"
    elif hf_wetness_db >= -13.0:
        wetness = "moist_rhythmic"
    else:
        wetness = "soft_breathy"

    prompt = _build_prompt(style_tags, ear_side, speed, wetness, pause_ratio)

    return {
        "ear_side": ear_side,
        "spatial_mode": ear_side,
        "asymmetric_dual": asymmetric_dual,
        "speed": speed,
        "wetness": wetness,
        "pause_ratio": round(pause_ratio, 3),
        "ild_mean_db": round(ild_mean_db, 2),
        "ild_std_db": round(ild_std_db, 2),
        "lr_corr": round(lr_corr, 4),
        "env_lr_corr": round(env_lr_corr, 4),
        "only_left_ratio": round(only_left_100, 4),
        "only_right_ratio": round(only_right_100, 4),
        "both_bal_ratio": round(both_bal_100, 4),
        "only_left_1s": round(only_left_1s, 4),
        "only_right_1s": round(only_right_1s, 4),
        "both_bal_1s": round(both_bal_1s, 4),
        "left_peak_db": round(left_peak_db, 2),
        "right_peak_db": round(right_peak_db, 2),
        "rms_db": round(rms_db, 2),
        "hf_wetness_db": round(hf_wetness_db, 2),
        "onset_rate_hz": round(onset_rate_hz, 2),
        "prompt": prompt,
    }


def _apply_edge_fade(audio: np.ndarray, sr: int, fade_ms: float = 15.0) -> np.ndarray:
    fade_len = min(int(sr * fade_ms / 1000.0), audio.shape[0] // 4)
    if fade_len <= 1:
        return audio
    out = audio.copy()
    t = np.linspace(0.0, 0.5 * math.pi, fade_len, dtype=np.float32)[:, None]
    fade_in = np.sin(t)
    fade_out = np.cos(t)
    out[:fade_len] *= fade_in
    out[-fade_len:] *= fade_out
    return out


def run_segment_tagger(
    config_path: str,
    job_name: str | list[str] | None,
    out_dir: Path,
    min_sec: float,
    max_sec: float,
    exclude_msg_ids: list[int] | None = None,
) -> dict[str, Any]:
    cfg = load_config(config_path)
    db_path = Path(cfg["storage"]["manifest_db"])
    conn = connect_db(db_path)

    query = """
        SELECT id, job_name, msg_id, orig_filename, caption_snippet, local_path
        FROM items
        WHERE local_path IS NOT NULL
          AND quality_tier NOT LIKE 'REJECT_%'
          AND quality_tier != 'ERROR'
    """
    params: list[Any] = []
    if isinstance(job_name, str):
        job_names = [j.strip() for j in job_name.split(",") if j.strip()]
    elif job_name:
        job_names = [str(j).strip() for j in job_name if str(j).strip()]
    else:
        job_names = []

    if job_names:
        placeholders = ",".join("?" for _ in job_names)
        query += f" AND job_name IN ({placeholders})"
        params.extend(job_names)
    if exclude_msg_ids:
        placeholders = ",".join("?" for _ in exclude_msg_ids)
        query += f" AND msg_id NOT IN ({placeholders})"
        params.extend([int(x) for x in exclude_msg_ids])
    query += " ORDER BY id ASC"

    rows = conn.execute(query, params).fetchall()
    conn.close()

    if not rows:
        raise RuntimeError("manifest.db 內找不到合格的本地 FLAC 音檔，請先執行 tg_fetch。")

    clips_dir = out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    for old_f in clips_dir.glob("*.flac"):
        old_f.unlink(missing_ok=True)
    meta_path = out_dir / "metadata.jsonl"

    records: list[dict[str, Any]] = []
    ear_counts: Counter[str] = Counter()
    speed_counts: Counter[str] = Counter()
    wet_counts: Counter[str] = Counter()

    for row in rows:
        src_path = Path(row["local_path"])
        if not src_path.exists():
            console.print(f"[yellow]找不到音檔，略過：{src_path}[/yellow]")
            continue

        console.print(f"切段與打標中：{src_path.name}")
        audio, sr = sf.read(str(src_path), dtype="float32", always_2d=True)
        if audio.shape[1] < 2:
            del audio
            gc.collect()
            continue

        style_tags = _extract_style_tags(row["orig_filename"] or "", row["caption_snippet"] or "")
        bounds = _find_segment_boundaries(audio, sr, min_sec, max_sec)

        for seg_idx, (s0, s1) in enumerate(bounds, start=1):
            clip = audio[s0:s1]
            info = _analyze_clip(clip, sr, style_tags)
            if info is None:
                continue

            faded = _apply_edge_fade(clip, sr, fade_ms=15.0)
            clip_name = f"{src_path.stem[:64]}_seg{seg_idx:03d}.flac"
            clip_path = clips_dir / clip_name
            sf.write(str(clip_path), faded, sr, subtype="PCM_16", format="FLAC")

            rec = {
                "file_name": f"clips/{clip_name}",
                "prompt": info["prompt"],
                "duration_sec": round((s1 - s0) / sr, 3),
                "source_file": src_path.name,
                "job_name": row["job_name"],
                "msg_id": int(row["msg_id"]),
                "source_start_sec": round(s0 / sr, 3),
                "source_end_sec": round(s1 / sr, 3),
                "ear_side": info["ear_side"],
                "spatial_mode": info["spatial_mode"],
                "asymmetric_dual": info["asymmetric_dual"],
                "speed": info["speed"],
                "wetness": info["wetness"],
                "pause_ratio": info["pause_ratio"],
                "ild_mean_db": info["ild_mean_db"],
                "ild_std_db": info["ild_std_db"],
                "lr_corr": info["lr_corr"],
                "env_lr_corr": info["env_lr_corr"],
                "only_left_ratio": info["only_left_ratio"],
                "only_right_ratio": info["only_right_ratio"],
                "both_bal_ratio": info["both_bal_ratio"],
                "only_left_1s": info["only_left_1s"],
                "only_right_1s": info["only_right_1s"],
                "both_bal_1s": info["both_bal_1s"],
                "left_peak_db": info["left_peak_db"],
                "right_peak_db": info["right_peak_db"],
                "rms_db": info["rms_db"],
                "hf_wetness_db": info["hf_wetness_db"],
                "onset_rate_hz": info["onset_rate_hz"],
                "style_tags": style_tags,
            }
            records.append(rec)

        del audio
        gc.collect()

    if len(records) >= 9:
        onset_p33, onset_p67 = np.percentile(
            [r["onset_rate_hz"] for r in records], [33.3, 66.7]
        )
        wet_p33, wet_p67 = np.percentile(
            [r["hf_wetness_db"] for r in records], [33.3, 66.7]
        )
        for rec in records:
            ov = rec["onset_rate_hz"]
            rec["speed"] = "slow" if ov <= onset_p33 else ("medium" if ov <= onset_p67 else "fast")
            wv = rec["hf_wetness_db"]
            rec["wetness"] = (
                "soft_breathy"
                if wv <= wet_p33
                else ("moist_rhythmic" if wv <= wet_p67 else "wet_intense")
            )
            rec["prompt"] = _build_prompt(
                rec["style_tags"],
                rec["ear_side"],
                rec["speed"],
                rec["wetness"],
                rec["pause_ratio"],
            )

    for rec in records:
        ear_counts[rec["ear_side"]] += 1
        speed_counts[rec["speed"]] += 1
        wet_counts[rec["wetness"]] += 1

    with meta_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    total_sec = sum(r["duration_sec"] for r in records)
    summary = Table(title=f"自動切片與聲學打標完成（共 {len(records)} 段 / {total_sec/3600:.2f} 小時）")
    summary.add_column("維度", style="bold")
    summary.add_column("分佈", style="cyan")
    summary.add_row("ear_side", ", ".join(f"{k}: {v}" for k, v in ear_counts.most_common()))
    summary.add_row("speed", ", ".join(f"{k}: {v}" for k, v in speed_counts.most_common()))
    summary.add_row("wetness", ", ".join(f"{k}: {v}" for k, v in wet_counts.most_common()))
    console.print(summary)
    console.print(f"輸出目錄：{out_dir.resolve()}")
    console.print(f"Metadata：{meta_path.resolve()}")

    return {
        "total_clips": len(records),
        "total_sec": total_sec,
        "ear_counts": dict(ear_counts),
        "speed_counts": dict(speed_counts),
        "wet_counts": dict(wet_counts),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="自動切段與雙耳物理特徵貼標（免人工聽審）")
    parser.add_argument("--config", default="config.yaml", help="YAML 設定檔路徑")
    parser.add_argument("--job", default="", help="只處理指定 job_name（可用逗號分隔多個；空字串代表全部）")
    parser.add_argument("--exclude-msg-ids", default="", help="排除指定 msg_id（逗號分隔整數）")
    parser.add_argument("--out-dir", default="data/dataset_raw", help="輸出切片與 metadata.jsonl 目錄")
    parser.add_argument("--min-sec", type=float, default=8.0, help="最短片段秒數")
    parser.add_argument("--max-sec", type=float, default=22.0, help="最長片段秒數")
    args = parser.parse_args()

    job_filter = args.job if args.job else None
    exclude_ids = [
        int(x.strip()) for x in args.exclude_msg_ids.split(",") if x.strip()
    ]
    run_segment_tagger(
        config_path=args.config,
        job_name=job_filter,
        out_dir=Path(args.out_dir),
        min_sec=args.min_sec,
        max_sec=args.max_sec,
        exclude_msg_ids=exclude_ids or None,
    )


if __name__ == "__main__":
    main()
