"""Audio probing, lossless FLAC conversion, and binaural quality auditing."""

from __future__ import annotations

import math
import re
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import welch

from .config_loader import get_ffmpeg_exe

_FFMPEG_AUDIO_RE = re.compile(
    r"Audio:\s*[^,]+,\s*(\d+)\s*Hz,\s*([^,\r\n]+)", re.IGNORECASE
)
_FFMPEG_DUR_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")


def _parse_channel_count(channel_desc: str) -> int:
    desc = channel_desc.strip().lower()
    if "mono" in desc:
        return 1
    if "stereo" in desc or "2 channels" in desc:
        return 2
    if "5.1" in desc:
        return 6
    if "7.1" in desc:
        return 8
    match = re.search(r"(\d+)\s*channels?", desc)
    if match:
        return int(match.group(1))
    return 0


def probe_audio_stream(input_path: str | Path) -> dict[str, Any]:
    """Probe sample_rate, channels, and duration_sec without decoding full file."""
    path = Path(input_path)
    try:
        info = sf.info(str(path))
        return {
            "sample_rate": int(info.samplerate),
            "channels": int(info.channels),
            "duration_sec": float(info.duration),
            "format": info.format,
        }
    except RuntimeError:
        pass

    ffmpeg_exe = get_ffmpeg_exe()
    proc = subprocess.run(
        [ffmpeg_exe, "-hide_banner", "-i", str(path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    stderr = proc.stderr or ""
    audio_match = _FFMPEG_AUDIO_RE.search(stderr)
    if not audio_match:
        raise RuntimeError(f"檔案不含可解析的音訊軌：{path.name}")

    sample_rate = int(audio_match.group(1))
    channels = _parse_channel_count(audio_match.group(2))

    dur_sec = 0.0
    dur_match = _FFMPEG_DUR_RE.search(stderr)
    if dur_match:
        h, m, s = dur_match.groups()
        dur_sec = int(h) * 3600 + int(m) * 60 + float(s)

    return {
        "sample_rate": sample_rate,
        "channels": channels,
        "duration_sec": dur_sec,
        "format": path.suffix.lstrip(".").lower(),
    }


def convert_to_standard_flac(
    input_path: str | Path,
    output_path: str | Path,
    sample_rate: int = 44100,
    compression_level: int = 6,
) -> Path:
    """Convert audio/video file to 44.1kHz 16-bit stereo lossless FLAC via FFmpeg."""
    src = Path(input_path)
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg_exe = get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-v",
        "error",
        "-i",
        str(src),
        "-vn",
        "-map",
        "0:a:0",
        "-ac",
        "2",
        "-ar",
        str(sample_rate),
        "-sample_fmt",
        "s16",
        "-c:a",
        "flac",
        "-compression_level",
        str(compression_level),
        str(dst),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0 or not dst.exists():
        raise RuntimeError(
            f"FFmpeg 轉檔失敗 ({src.name}): {proc.stderr.strip() or f'exit={proc.returncode}'}"
        )
    return dst


def audit_stereo_flac(
    flac_path: str | Path,
    cfg_audit: dict[str, Any],
) -> dict[str, Any]:
    """Stream-audit a stereo FLAC for binaural separation, panning dynamics, and bandwidth."""
    path = Path(flac_path)
    min_duration = float(cfg_audit.get("min_duration_sec", 30.0))
    mono_corr_thr = float(cfg_audit.get("mono_corr_threshold", 0.995))
    mono_sm_thr = float(cfg_audit.get("mono_side_mid_db_threshold", -30.0))
    binaural_ild_thr = float(cfg_audit.get("binaural_ild_std_threshold_db", 2.0))
    lossless_hf_thr = float(cfg_audit.get("lossless_hf_ratio_threshold_db", -45.0))

    with sf.SoundFile(str(path), mode="r") as sf_file:
        sr = int(sf_file.samplerate)
        channels = int(sf_file.channels)
        total_frames = int(len(sf_file))
        duration_sec = total_frames / sr if sr > 0 else 0.0

        if channels < 2:
            return {
                "duration_sec": duration_sec,
                "sample_rate": sr,
                "channels": channels,
                "rms_db": -120.0,
                "peak_db": -120.0,
                "lr_correlation": 1.0,
                "side_mid_db": -120.0,
                "ild_std_db": 0.0,
                "hf_16k_20k_db": -120.0,
                "quality_tier": "REJECT_mono_or_corrupt",
            }

        block_frames = max(sr * 30, 1)
        win_frames = max(sr, 1)

        n_samples = 0
        sum_l = 0.0
        sum_r = 0.0
        sum_ll = 0.0
        sum_rr = 0.0
        sum_lr = 0.0
        sum_sq_mid = 0.0
        sum_sq_side = 0.0
        max_abs = 0.0

        ild_values: list[float] = []
        psd_accum: np.ndarray | None = None
        psd_freqs: np.ndarray | None = None
        psd_chunks = 0

        for block in sf_file.blocks(blocksize=block_frames, dtype="float32", always_2d=True):
            if block.shape[0] == 0:
                continue

            left = block[:, 0].astype(np.float64, copy=False)
            right = block[:, 1].astype(np.float64, copy=False)
            n = left.shape[0]
            n_samples += n

            block_max = float(max(np.max(np.abs(left)), np.max(np.abs(right))))
            if block_max > max_abs:
                max_abs = block_max

            sum_l += float(np.sum(left))
            sum_r += float(np.sum(right))
            sum_ll += float(np.dot(left, left))
            sum_rr += float(np.dot(right, right))
            sum_lr += float(np.dot(left, right))

            mid = left + right
            side = left - right
            sum_sq_mid += float(np.dot(mid, mid))
            sum_sq_side += float(np.dot(side, side))

            # 1-second active window ILD (Interaural Level Difference)
            usable = (n // win_frames) * win_frames
            if usable > 0:
                l_wins = left[:usable].reshape(-1, win_frames)
                r_wins = right[:usable].reshape(-1, win_frames)
                l_rms = np.sqrt(np.mean(l_wins * l_wins, axis=1))
                r_rms = np.sqrt(np.mean(r_wins * r_wins, axis=1))
                win_rms = np.sqrt(0.5 * (l_rms * l_rms + r_rms * r_rms))
                active_mask = (20.0 * np.log10(win_rms + 1e-12)) > -55.0
                if np.any(active_mask):
                    ild_chunk = 20.0 * np.log10(
                        (l_rms[active_mask] + 1e-6) / (r_rms[active_mask] + 1e-6)
                    )
                    ild_values.extend(ild_chunk.tolist())

            # Welch PSD on active chunks to check 16-20kHz high-frequency integrity
            block_rms = math.sqrt(0.5 * (float(np.mean(left * left)) + float(np.mean(right * right))))
            if 20.0 * math.log10(block_rms + 1e-12) > -60.0 and n >= 1024:
                mono_mix = 0.5 * (block[:, 0] + block[:, 1])
                nperseg = min(4096, n)
                freqs, pxx = welch(mono_mix, fs=sr, nperseg=nperseg)
                if psd_accum is None:
                    psd_freqs = freqs
                    psd_accum = pxx.astype(np.float64)
                else:
                    if pxx.shape == psd_accum.shape:
                        psd_accum += pxx
                psd_chunks += 1

    if n_samples == 0 or duration_sec <= 0.0:
        return {
            "duration_sec": 0.0,
            "sample_rate": sr,
            "channels": channels,
            "rms_db": -120.0,
            "peak_db": -120.0,
            "lr_correlation": 1.0,
            "side_mid_db": -120.0,
            "ild_std_db": 0.0,
            "hf_16k_20k_db": -120.0,
            "quality_tier": "REJECT_mono_or_corrupt",
        }

    overall_rms = math.sqrt(0.5 * (sum_ll + sum_rr) / n_samples)
    rms_db = 20.0 * math.log10(overall_rms + 1e-12)
    peak_db = 20.0 * math.log10(max_abs + 1e-12)

    cov = sum_lr - (sum_l * sum_r) / n_samples
    var_l = max(sum_ll - (sum_l * sum_l) / n_samples, 0.0)
    var_r = max(sum_rr - (sum_r * sum_r) / n_samples, 0.0)
    denom = math.sqrt(var_l * var_r)
    lr_correlation = float(cov / denom) if denom > 1e-18 else 1.0
    lr_correlation = max(-1.0, min(1.0, lr_correlation))

    rms_mid = math.sqrt(sum_sq_mid / n_samples)
    rms_side = math.sqrt(sum_sq_side / n_samples)
    side_mid_db = 20.0 * math.log10((rms_side + 1e-9) / (rms_mid + 1e-9))

    ild_std_db = float(np.std(ild_values)) if len(ild_values) >= 2 else 0.0

    hf_16k_20k_db = -120.0
    if psd_accum is not None and psd_freqs is not None and psd_chunks > 0:
        avg_psd = psd_accum / psd_chunks
        mid_mask = (psd_freqs >= 1000.0) & (psd_freqs <= 8000.0)
        hf_mask = (psd_freqs >= 16000.0) & (psd_freqs <= 20000.0)
        mid_power = float(np.sum(avg_psd[mid_mask])) if np.any(mid_mask) else 0.0
        hf_power = float(np.sum(avg_psd[hf_mask])) if np.any(hf_mask) else 0.0
        if mid_power > 0.0:
            hf_16k_20k_db = 10.0 * math.log10((hf_power + 1e-18) / (mid_power + 1e-18))

    if duration_sec < min_duration:
        tier = "REJECT_too_short"
    elif overall_rms < 1e-6 or (lr_correlation >= mono_corr_thr and side_mid_db <= mono_sm_thr):
        tier = "REJECT_mono_or_corrupt"
    elif ild_std_db >= binaural_ild_thr and hf_16k_20k_db >= lossless_hf_thr:
        tier = "A_binaural_lossless"
    elif ild_std_db >= 0.8:
        tier = "B_stereo_usable"
    else:
        tier = "C_narrow_or_lossy"

    return {
        "duration_sec": round(duration_sec, 3),
        "sample_rate": sr,
        "channels": channels,
        "rms_db": round(rms_db, 2),
        "peak_db": round(peak_db, 2),
        "lr_correlation": round(lr_correlation, 5),
        "side_mid_db": round(side_mid_db, 2),
        "ild_std_db": round(ild_std_db, 3),
        "hf_16k_20k_db": round(hf_16k_20k_db, 2),
        "quality_tier": tier,
    }
