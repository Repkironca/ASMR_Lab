"""Sliding-window perceptual audio similarity & anti-plagiarism verifier (CLI + library)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from scipy.signal import resample_poly

from .config_loader import get_ffmpeg_exe

console = Console()

TARGET_SR = 16000
N_FFT = 1024
HOP_LEN = 1024
FPS = TARGET_SR / HOP_LEN  # 15.625 Hz (64 ms/frame)
N_MELS = 33

SUPPORTED_MEDIA_EXTS: set[str] = {
    ".flac",
    ".wav",
    ".ogg",
    ".opus",
    ".mp3",
    ".m4a",
    ".aac",
    ".wma",
    ".mp4",
    ".mkv",
    ".mov",
    ".webm",
}
_SOUNDFILE_DIRECT_EXTS: set[str] = {".flac", ".wav", ".ogg"}


def load_mono_16k(path: str | Path) -> tuple[np.ndarray, float]:
    """Load any audio/video file as polarity-invariant 16kHz float32 mono array + original duration."""
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"找不到音訊檔案：{src}")

    if src.suffix.lower() in _SOUNDFILE_DIRECT_EXTS:
        try:
            info = sf.info(str(src))
            sr_in = int(info.samplerate)
            orig_dur = float(info.duration)
            g = math.gcd(TARGET_SR, sr_in)
            up, down = TARGET_SR // g, sr_in // g
            chunks: list[np.ndarray] = []
            with sf.SoundFile(str(src), mode="r") as f:
                block_frames = max(sr_in * 60, 1)
                for blk in f.blocks(blocksize=block_frames, dtype="float32", always_2d=True):
                    mono = np.mean(blk, axis=1) if blk.shape[1] > 1 else blk[:, 0]
                    if up != down:
                        mono = resample_poly(mono, up, down).astype(np.float32)
                    chunks.append(mono)
            arr = np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(0, dtype=np.float32)
            return arr, orig_dur
        except Exception:
            pass

    ffmpeg_exe = get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-v",
        "error",
        "-i",
        str(src),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(TARGET_SR),
        "-f",
        "f32le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0 or not proc.stdout:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"FFmpeg 解碼失敗 ({src.name})：{err or f'exit={proc.returncode}'}")
    n_usable = (len(proc.stdout) // 4) * 4
    arr = np.frombuffer(proc.stdout[:n_usable], dtype=np.float32).copy()
    return arr, float(len(arr)) / float(TARGET_SR)


def _build_mel_filterbank(
    sr: int = TARGET_SR,
    n_fft: int = N_FFT,
    n_mels: int = N_MELS,
    fmin: float = 60.0,
    fmax: float = 7500.0,
) -> np.ndarray:
    """Create triangular Mel filterbank matrix of shape (n_mels, n_fft // 2 + 1)."""
    hz_to_mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    mel_to_hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    mel_pts = np.linspace(hz_to_mel(fmin), hz_to_mel(min(fmax, 0.49 * sr)), n_mels + 2)
    hz_pts = mel_to_hz(mel_pts)
    bins = np.floor((n_fft + 1) * hz_pts / sr).astype(int)

    n_freqs = n_fft // 2 + 1
    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(1, n_mels + 1):
        b_left, b_mid, b_right = bins[m - 1], bins[m], bins[m + 1]
        if b_mid <= b_left:
            b_mid = b_left + 1
        if b_right <= b_mid:
            b_right = b_mid + 1
        for k in range(max(0, b_left), min(b_mid, n_freqs)):
            fb[m - 1, k] = (k - b_left) / float(b_mid - b_left)
        for k in range(max(0, b_mid), min(b_right, n_freqs)):
            fb[m - 1, k] = (b_right - k) / float(b_right - b_mid)
    return fb


_MEL_FB = _build_mel_filterbank()
_HANN_WIN = np.hanning(N_FFT).astype(np.float32)[None, :]


def extract_features(mono_16k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract 32-bit bipolar spectral difference hash & aligned 32-band Log-Mel matrix."""
    n_frames = len(mono_16k) // HOP_LEN
    if n_frames < 3:
        return np.zeros((0, 32), dtype=np.float32), np.zeros((0, 32), dtype=np.float32)

    frames = mono_16k[: n_frames * HOP_LEN].reshape(n_frames, HOP_LEN)
    frame_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    spec = np.fft.rfft(frames * _HANN_WIN, n=N_FFT, axis=1)
    pow_spec = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)

    mel_pow = pow_spec @ _MEL_FB.T  # (T, 33)
    log_mel = np.log(mel_pow + 1e-10).astype(np.float32)

    # Classic Chromaprint/Philips time-frequency energy difference hash (gain & polarity invariant)
    df = log_mel[:, 1:] - log_mel[:, :-1]       # (T, 32)
    dtf = df[1:, :] - df[:-1, :]                # (T - 1, 32)
    bits = np.where(dtf > 0.0, 1.0, -1.0).astype(np.float32)

    # Mask digital silence (< -100 dBFS) to 0 so zero-padding never produces fake 100% matches
    silent = (frame_rms[:-1] < 1e-5) | (frame_rms[1:] < 1e-5)
    if np.any(silent):
        bits[silent] = 0.0

    mel_aligned = log_mel[1:, :32].astype(np.float32)
    return bits, mel_aligned


def expand_ref_paths(refs: list[str | Path], exclude_path: Path | None = None) -> list[Path]:
    """Expand file/directory inputs into deduplicated sorted media file paths."""
    seen: set[Path] = set()
    out: list[Path] = []
    ex_resolved = exclude_path.resolve() if exclude_path is not None else None
    for item in refs:
        p = Path(item)
        if not p.exists():
            raise FileNotFoundError(f"找不到參考路徑：{p}")
        cands = [p] if p.is_file() else sorted(
            f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in SUPPORTED_MEDIA_EXTS
        )
        for c in cands:
            cr = c.resolve()
            if ex_resolved is not None and cr == ex_resolved:
                continue
            if cr not in seen:
                seen.add(cr)
                out.append(cr)
    return out


def _mel_ncc_pct(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a - np.mean(a)
    b0 = b - np.mean(b)
    denom = math.sqrt(float(np.sum(a0 * a0)) * float(np.sum(b0 * b0)))
    if denom <= 1e-12:
        return 0.0
    return float(max(0.0, min(1.0, float(np.sum(a0 * b0)) / denom))) * 100.0


def _frame_hit_pct(b_a: np.ndarray, b_b: np.ndarray) -> float:
    # >= 26 of 32 bits match (Hamming distance <= 6)
    active = (b_a != 0.0) & (b_b != 0.0)
    agree_per_frame = np.sum((b_a * b_b > 0.0) & active, axis=1)
    return float(np.mean(agree_per_frame >= 26)) * 100.0


def _pcm_sha256(mono_16k: np.ndarray, f_start: int, f_len: int) -> str | None:
    s0 = f_start * HOP_LEN
    s1 = min(len(mono_16k), (f_start + f_len) * HOP_LEN)
    if s1 <= s0:
        return None
    q = np.clip(mono_16k[s0:s1] * 32767.0, -32768.0, 32767.0).astype(np.int16)
    return hashlib.sha256(q.tobytes()).hexdigest()


def _verdict_label(overall_pct: float, peak_hash_pct: float, flagged_cov_pct: float) -> str:
    if flagged_cov_pct >= 10.0 or peak_hash_pct >= 65.0 or overall_pct >= 45.0:
        return "COPY_DETECTED"
    if flagged_cov_pct > 0.0 or peak_hash_pct >= 45.0 or overall_pct >= 30.0:
        return "MODERATE_OVERLAP"
    return "SAFE_ORIGINAL"


def compare_target_against_refs(
    target_path: str | Path,
    ref_paths: list[str | Path],
    window_pct: float = 2.0,
    hop_ratio: float = 0.5,
    copy_hash_thr: float = 45.0,
    copy_mel_thr: float = 65.0,
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Compare target audio against reference files using batched FFT sliding-window hash + Mel NCC."""
    target_p = Path(target_path).resolve()
    refs_expanded = expand_ref_paths(ref_paths, exclude_path=target_p)
    if not refs_expanded:
        raise RuntimeError("找不到任何可用的參考音訊或影片檔案。")

    if progress_cb:
        progress_cb(2.0, f"載入與擷取目標指紋：{target_p.name}")

    t_mono, t_dur = load_mono_16k(target_p)
    bits_t, mel_t = extract_features(t_mono)
    n_t = len(bits_t)
    if n_t < 8:
        raise RuntimeError(f"目標音訊過短，無法提取指紋：{target_p.name}")

    # Sliding window size computed as percentage of target file duration
    win_pct_clamped = max(0.2, min(100.0, float(window_pct)))
    win_sec_req = t_dur * (win_pct_clamped / 100.0)
    win_sec_eff = max(1.0, min(t_dur, win_sec_req))
    W = max(8, min(n_t, int(round(win_sec_eff * FPS))))
    step_frames = max(1, int(round(W * max(0.05, min(1.0, float(hop_ratio))))))

    w_starts = list(range(0, max(1, n_t - W + 1), step_frames))
    if w_starts[-1] + W < n_t:
        w_starts.append(n_t - W)
    n_win = len(w_starts)

    # Track best match across all references for every target window
    best_wins: list[dict[str, Any]] = [
        {
            "window_idx": i,
            "target_start_sec": round(w0 / FPS, 2),
            "target_end_sec": round((w0 + W) / FPS, 2),
            "best_ref": "",
            "best_ref_path": "",
            "ref_start_sec": 0.0,
            "ref_end_sec": 0.0,
            "bit_agree_pct": 0.0,
            "hash_sim_pct": 0.0,
            "frame_hit_pct": 0.0,
            "mel_sim_pct": 0.0,
            "exact_pcm_match": False,
            "flagged": False,
            "_raw_w0": w0,
            "_raw_r0": 0,
            "_raw_weff": W,
        }
        for i, w0 in enumerate(w_starts)
    ]

    per_ref_summary: list[dict[str, Any]] = []
    batch_sz = 32
    t_full_fft_n = 1 << (n_t + min(W, 256) - 1).bit_length()
    t_bits_fft_cache: dict[int, np.ndarray] = {}

    for r_idx, r_path in enumerate(refs_expanded, start=1):
        if progress_cb:
            pct = 5.0 + 90.0 * (r_idx - 1) / float(len(refs_expanded))
            progress_cb(pct, f"比對參考檔 ({r_idx}/{len(refs_expanded)})：{r_path.name}")

        try:
            r_mono, r_dur = load_mono_16k(r_path)
            bits_r, mel_r = extract_features(r_mono)
        except Exception as exc:
            per_ref_summary.append(
                {
                    "ref_name": r_path.name,
                    "ref_path": str(r_path),
                    "duration_sec": 0.0,
                    "peak_hash_sim_pct": 0.0,
                    "mean_hash_sim_pct": 0.0,
                    "peak_mel_sim_pct": 0.0,
                    "flagged_windows": 0,
                    "status": f"ERROR: {exc}",
                }
            )
            continue

        n_r = len(bits_r)
        if n_r < 8:
            continue

        ref_hash_scores: list[float] = []
        ref_mel_scores: list[float] = []
        ref_flagged = 0
        ref_peak_start = 0.0
        ref_peak_target = 0.0
        ref_best_hash = -1.0

        if n_r >= W:
            # Standard fast path: target windows W <= reference length n_r
            n_fft_conv = 1 << (n_r + W - 1).bit_length()
            r_fft = np.fft.rfft(bits_r, n=n_fft_conv, axis=0)  # (F, 32)
            denom = 2.0 * float(W) * 32.0

            for b0 in range(0, n_win, batch_sz):
                b_indices = list(range(b0, min(n_win, b0 + batch_sz)))
                win_stack = np.stack([bits_t[w_starts[k] : w_starts[k] + W][::-1] for k in b_indices], axis=0)
                w_fft = np.fft.rfft(win_stack, n=n_fft_conv, axis=1)  # (B, F, 32)
                cross = np.sum(w_fft * r_fft[None, :, :], axis=2)      # (B, F)
                corr = np.fft.irfft(cross, n=n_fft_conv, axis=1)[:, W - 1 : n_r]

                for bi, k in enumerate(b_indices):
                    w0 = w_starts[k]
                    best_r0 = int(np.argmax(corr[bi]))
                    dot_val = float(corr[bi, best_r0])
                    bit_agree = max(0.0, min(1.0, 0.5 + dot_val / denom))
                    hash_sim = max(0.0, (bit_agree - 0.50) / 0.50) * 100.0
                    mel_sim = _mel_ncc_pct(mel_t[w0 : w0 + W], mel_r[best_r0 : best_r0 + W])
                    f_hit = _frame_hit_pct(bits_t[w0 : w0 + W], bits_r[best_r0 : best_r0 + W])
                    is_flagged = (hash_sim >= copy_hash_thr and mel_sim >= copy_mel_thr) or hash_sim >= 55.0

                    ref_hash_scores.append(hash_sim)
                    ref_mel_scores.append(mel_sim)
                    if is_flagged:
                        ref_flagged += 1
                    if hash_sim > ref_best_hash:
                        ref_best_hash = hash_sim
                        ref_peak_start = best_r0 / FPS
                        ref_peak_target = w0 / FPS

                    bw = best_wins[k]
                    if hash_sim > bw["hash_sim_pct"] or (
                        abs(hash_sim - bw["hash_sim_pct"]) < 1e-6 and mel_sim > bw["mel_sim_pct"]
                    ):
                        pcm_exact = False
                        if hash_sim >= 90.0:
                            pcm_exact = _pcm_sha256(t_mono, w0, W) == _pcm_sha256(r_mono, best_r0, W)
                        bw.update(
                            {
                                "best_ref": r_path.name,
                                "best_ref_path": str(r_path),
                                "ref_start_sec": round(best_r0 / FPS, 2),
                                "ref_end_sec": round((best_r0 + W) / FPS, 2),
                                "bit_agree_pct": round(bit_agree * 100.0, 2),
                                "hash_sim_pct": round(hash_sim, 2),
                                "frame_hit_pct": round(f_hit, 2),
                                "mel_sim_pct": round(mel_sim, 2),
                                "exact_pcm_match": pcm_exact,
                                "flagged": is_flagged,
                                "_raw_r0": best_r0,
                                "_raw_weff": W,
                            }
                        )
        else:
            # Short reference clip (n_r < W): slide the short reference across the target
            n_fft_conv = max(t_full_fft_n, 1 << (n_t + n_r - 1).bit_length())
            if n_fft_conv not in t_bits_fft_cache:
                t_bits_fft_cache[n_fft_conv] = np.fft.rfft(bits_t, n=n_fft_conv, axis=0)
            t_fft = t_bits_fft_cache[n_fft_conv]
            r_rev_fft = np.fft.rfft(bits_r[::-1], n=n_fft_conv, axis=0)
            corr_t = np.fft.irfft(np.sum(t_fft * r_rev_fft, axis=1), n=n_fft_conv)[n_r - 1 : n_t]
            denom_s = 2.0 * float(n_r) * 32.0
            best_t0 = int(np.argmax(corr_t))
            dot_val = float(corr_t[best_t0])
            bit_agree = max(0.0, min(1.0, 0.5 + dot_val / denom_s))
            hash_sim = max(0.0, (bit_agree - 0.50) / 0.50) * 100.0
            mel_sim = _mel_ncc_pct(mel_t[best_t0 : best_t0 + n_r], mel_r)
            f_hit = _frame_hit_pct(bits_t[best_t0 : best_t0 + n_r], bits_r)
            is_flagged = (hash_sim >= copy_hash_thr and mel_sim >= copy_mel_thr) or hash_sim >= 55.0

            ref_hash_scores.append(hash_sim)
            ref_mel_scores.append(mel_sim)
            if is_flagged:
                ref_flagged = 1
            ref_best_hash = hash_sim
            ref_peak_start = 0.0
            ref_peak_target = best_t0 / FPS

            # Map onto closest target window containing best_t0
            k_best = min(range(n_win), key=lambda ki: abs(w_starts[ki] - best_t0))
            bw = best_wins[k_best]
            if hash_sim > bw["hash_sim_pct"]:
                bw.update(
                    {
                        "best_ref": r_path.name,
                        "best_ref_path": str(r_path),
                        "ref_start_sec": 0.0,
                        "ref_end_sec": round(n_r / FPS, 2),
                        "bit_agree_pct": round(bit_agree * 100.0, 2),
                        "hash_sim_pct": round(hash_sim, 2),
                        "frame_hit_pct": round(f_hit, 2),
                        "mel_sim_pct": round(mel_sim, 2),
                        "exact_pcm_match": False,
                        "flagged": is_flagged,
                        "_raw_r0": 0,
                        "_raw_weff": n_r,
                    }
                )

        per_ref_summary.append(
            {
                "ref_name": r_path.name,
                "ref_path": str(r_path),
                "duration_sec": round(r_dur, 2),
                "peak_hash_sim_pct": round(max(ref_hash_scores, default=0.0), 2),
                "mean_hash_sim_pct": round(float(np.mean(ref_hash_scores)) if ref_hash_scores else 0.0, 2),
                "peak_mel_sim_pct": round(max(ref_mel_scores, default=0.0), 2),
                "flagged_windows": ref_flagged,
                "peak_target_sec": round(ref_peak_target, 2),
                "peak_ref_sec": round(ref_peak_start, 2),
                "status": "OK",
            }
        )

    per_ref_summary.sort(key=lambda r: (r["peak_hash_sim_pct"], r["peak_mel_sim_pct"]), reverse=True)

    timeline = []
    for bw in best_wins:
        clean_row = {k: v for k, v in bw.items() if not k.startswith("_")}
        timeline.append(clean_row)

    mean_hash_pct = round(float(np.mean([w["hash_sim_pct"] for w in timeline])), 2)
    peak_hash_pct = round(max(w["hash_sim_pct"] for w in timeline), 2)
    peak_bit_agree_pct = round(max(w["bit_agree_pct"] for w in timeline), 2)
    peak_mel_pct = round(max(w["mel_sim_pct"] for w in timeline), 2)
    peak_frame_hit_pct = round(max(w["frame_hit_pct"] for w in timeline), 2)
    flagged_cov_pct = round(100.0 * sum(1 for w in timeline if w["flagged"]) / float(len(timeline)), 2)
    overall_sim_pct = round(0.65 * mean_hash_pct + 0.35 * flagged_cov_pct, 2)
    verdict = _verdict_label(overall_sim_pct, peak_hash_pct, flagged_cov_pct)

    top_matches = sorted(timeline, key=lambda w: (w["hash_sim_pct"], w["mel_sim_pct"]), reverse=True)[:15]

    if progress_cb:
        progress_cb(100.0, "指紋滑窗比對完成")

    return {
        "target_name": target_p.name,
        "target_path": str(target_p),
        "target_duration_sec": round(t_dur, 2),
        "window_pct": round(win_pct_clamped, 3),
        "window_sec": round(W / FPS, 2),
        "hop_sec": round(step_frames / FPS, 2),
        "window_count": n_win,
        "ref_count": len(per_ref_summary),
        "copy_hash_thr_pct": copy_hash_thr,
        "copy_mel_thr_pct": copy_mel_thr,
        "overall_similarity_pct": overall_sim_pct,
        "mean_hash_sim_pct": mean_hash_pct,
        "peak_hash_sim_pct": peak_hash_pct,
        "peak_bit_agree_pct": peak_bit_agree_pct,
        "peak_frame_hit_pct": peak_frame_hit_pct,
        "peak_mel_sim_pct": peak_mel_pct,
        "flagged_coverage_pct": flagged_cov_pct,
        "verdict": verdict,
        "per_ref_summary": per_ref_summary,
        "top_matches": top_matches,
        "timeline": timeline,
    }


def _fmt_mmss(sec: float) -> str:
    s = max(0, int(round(sec)))
    return f"{s // 60:02d}:{s % 60:02d}"


def main() -> None:
    parser = argparse.ArgumentParser(description="ASMR_Lab 滑窗聲學指紋相似度 / 抄襲檢驗器 CLI")
    parser.add_argument("--target", required=True, help="待檢驗的產出音檔路徑")
    parser.add_argument(
        "--ref",
        action="append",
        required=True,
        help="Training Data 檔案或資料夾（可重複傳入多次）",
    )
    parser.add_argument(
        "--window-pct",
        type=float,
        default=2.0,
        help="滑窗大小佔目標檔案總長度的百分比 (%%)，預設 2.0%%",
    )
    parser.add_argument(
        "--hop-ratio",
        type=float,
        default=0.5,
        help="滑窗步進比例（0.5 = 50%% 重疊），預設 0.5",
    )
    parser.add_argument("--copy-hash-thr", type=float, default=45.0, help="高疑慮 Hash 門檻 (%%)")
    parser.add_argument("--copy-mel-thr", type=float, default=65.0, help="高疑慮 Mel 結構門檻 (%%)")
    parser.add_argument("--top-k", type=int, default=10, help="顯示前 K 個最高相似時段")
    parser.add_argument("--json-out", default=None, help="輸出完整比對報告 JSON 路徑")
    args = parser.parse_args()

    res = compare_target_against_refs(
        target_path=args.target,
        ref_paths=args.ref,
        window_pct=args.window_pct,
        hop_ratio=args.hop_ratio,
        copy_hash_thr=args.copy_hash_thr,
        copy_mel_thr=args.copy_mel_thr,
    )

    color = {"SAFE_ORIGINAL": "green", "MODERATE_OVERLAP": "yellow", "COPY_DETECTED": "red"}[res["verdict"]]
    summary_text = (
        f"[bold]目標音檔：[/bold]{res['target_name']} ({res['target_duration_sec']}s)\n"
        f"[bold]滑窗設定：[/bold]{res['window_pct']}% (= {res['window_sec']}s) | 步進 {res['hop_sec']}s | 共 {res['window_count']} 窗 vs {res['ref_count']} 筆參考音訊\n"
        f"[bold]綜合抄襲風險相似度：[/bold][bold {color}]{res['overall_similarity_pct']:.2f}%[/bold {color}]   "
        f"[bold]判定：[/bold][bold {color}]{res['verdict']}[/bold {color}]\n"
        f"• 平均窗口 Hash 相似度：{res['mean_hash_sim_pct']:.2f}%   "
        f"• 單窗最高 Hash 相似度：{res['peak_hash_sim_pct']:.2f}% (位元一致 {res['peak_bit_agree_pct']:.2f}%)\n"
        f"• 單窗最高 2D Mel 結構相關：{res['peak_mel_sim_pct']:.2f}%   "
        f"• 單窗最高幀精準命中(>=26/32b)：{res['peak_frame_hit_pct']:.2f}%   "
        f"• 超標片段覆蓋率：{res['flagged_coverage_pct']:.2f}%"
    )
    console.print(Panel(summary_text, title="ASMR_Lab 滑窗指紋抄襲檢驗報告", border_style=color))

    ref_tbl = Table(title="各參考資料最高相似度排行 (Top 10)")
    ref_tbl.add_column("參考檔名", style="cyan")
    ref_tbl.add_column("時長(s)", justify="right")
    ref_tbl.add_column("最高 Hash%", justify="right", style="bold")
    ref_tbl.add_column("平均 Hash%", justify="right")
    ref_tbl.add_column("最高 Mel%", justify="right")
    ref_tbl.add_column("超標窗數", justify="right")
    for row in res["per_ref_summary"][:10]:
        ref_tbl.add_row(
            row["ref_name"][:48],
            f"{row['duration_sec']:.1f}",
            f"{row['peak_hash_sim_pct']:.2f}%",
            f"{row['mean_hash_sim_pct']:.2f}%",
            f"{row['peak_mel_sim_pct']:.2f}%",
            str(row["flagged_windows"]),
        )
    console.print(ref_tbl)

    win_tbl = Table(title=f"最高相似滑窗時段 Top {args.top_k}")
    win_tbl.add_column("目標時段", style="green")
    win_tbl.add_column("對應參考檔", style="cyan")
    win_tbl.add_column("參考時段")
    win_tbl.add_column("Hash%", justify="right", style="bold")
    win_tbl.add_column("位元%", justify="right")
    win_tbl.add_column("Mel%", justify="right")
    win_tbl.add_column("疑慮", justify="center")
    for w in res["top_matches"][: args.top_k]:
        win_tbl.add_row(
            f"{_fmt_mmss(w['target_start_sec'])}–{_fmt_mmss(w['target_end_sec'])}",
            w["best_ref"][:38],
            f"{_fmt_mmss(w['ref_start_sec'])}–{_fmt_mmss(w['ref_end_sec'])}",
            f"{w['hash_sim_pct']:.2f}%",
            f"{w['bit_agree_pct']:.2f}%",
            f"{w['mel_sim_pct']:.2f}%",
            "[red]HIGH[/red]" if w["flagged"] else "[green]OK[/green]",
        )
    console.print(win_tbl)

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        console.print(f"[green]完整 JSON 報告已儲存至：{out_p.resolve()}[/green]")


if __name__ == "__main__":
    main()
