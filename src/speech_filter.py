"""Zero-PyTorch Silero VAD speech filter for purifying No-Talking ASMR datasets."""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from rich.console import Console
from rich.table import Table
from scipy.signal import resample_poly
from silero_vad_lite import SileroVAD

console = Console()


def _run_channel_vad(vad: SileroVAD, signal_16k: np.ndarray) -> np.ndarray:
    """Run Silero VAD frame-by-frame on a 16kHz float32 mono signal."""
    win = int(vad.window_size_samples)  # 512 samples = 32ms at 16kHz
    n_frames = len(signal_16k) // win
    if n_frames == 0:
        return np.zeros(0, dtype=np.float32)

    vad.reset()
    probs = np.empty(n_frames, dtype=np.float32)
    chunk_buf = np.empty(win, dtype=np.float32)
    chunk_view = memoryview(chunk_buf.data)
    for i in range(n_frames):
        np.copyto(chunk_buf, signal_16k[i * win : (i + 1) * win])
        probs[i] = float(vad.process(chunk_view))
    return probs


def _compute_noise_floor_db(audio: np.ndarray, sr: int) -> float:
    """Estimate clip noise floor as 10th percentile of 100ms RMS energy (dBFS)."""
    hop = max(sr // 10, 1)
    n_win = audio.shape[0] // hop
    if n_win == 0:
        rms = float(np.sqrt(np.mean(audio * audio) + 1e-12))
        return round(20.0 * float(np.log10(rms + 1e-12)), 2)
    frames = audio[: n_win * hop].reshape(n_win, hop, audio.shape[1])
    rms_win = np.sqrt(np.mean(frames * frames, axis=(1, 2)) + 1e-12)
    db_win = 20.0 * np.log10(rms_win + 1e-12)
    return round(float(np.percentile(db_win, 10)), 2)


def _score_audio_array_speech(
    vad: SileroVAD,
    audio: np.ndarray,
    sr: int,
    prob_thr: float,
) -> dict[str, Any]:
    """Compute per-ear Silero VAD speech metrics and mic noise floor from an in-memory stereo/mono array."""
    noise_floor_db = _compute_noise_floor_db(audio, sr)
    clean_mic = bool(noise_floor_db <= -53.0)

    channels = [audio[:, 0]]
    if audio.shape[1] >= 2:
        channels.append(audio[:, 1])

    per_channel_probs: list[np.ndarray] = []
    for sig in channels:
        if sr == 44100:
            sig_16k = resample_poly(sig, 160, 441)
        elif sr != 16000:
            sig_16k = resample_poly(sig, 16000, sr)
        else:
            sig_16k = sig
        sig_16k = np.ascontiguousarray(np.clip(sig_16k, -1.0, 1.0), dtype=np.float32)
        p = _run_channel_vad(vad, sig_16k)
        if p.size > 0:
            per_channel_probs.append(p)

    if not per_channel_probs:
        return {
            "max_speech_prob": 0.0,
            "speech_ratio": 0.0,
            "max_contiguous_speech_ms": 0.0,
            "noise_floor_db": noise_floor_db,
            "clean_mic": clean_mic,
            "vad_left_ratio": 0.0,
            "vad_right_ratio": 0.0,
            "vad_left_max": 0.0,
            "vad_right_max": 0.0,
            "vad_vocal_side": "none",
        }

    frame_ms = (int(vad.window_size_samples) / 16000.0) * 1000.0
    p_l = per_channel_probs[0]
    p_r = per_channel_probs[1] if len(per_channel_probs) >= 2 else p_l
    arr = np.maximum(p_l, p_r)

    cur_run = 0
    max_run = 0
    for p in arr:
        if p >= prob_thr:
            cur_run += 1
            if cur_run > max_run:
                max_run = cur_run
        else:
            cur_run = 0

    vad_left_ratio = round(float(np.mean(p_l >= prob_thr)), 4)
    vad_right_ratio = round(float(np.mean(p_r >= prob_thr)), 4)
    vad_left_max = round(float(np.max(p_l)), 4)
    vad_right_max = round(float(np.max(p_r)), 4)

    if len(per_channel_probs) == 1:
        vad_vocal_side = "both" if (vad_left_ratio >= 0.02 or vad_left_max >= 0.50) else "none"
    elif (vad_left_ratio >= 0.02 and vad_right_ratio >= 0.02) or (
        vad_left_max >= 0.50
        and vad_right_max >= 0.50
        and vad_left_ratio <= 2.5 * max(vad_right_ratio, 1e-4)
        and vad_right_ratio <= 2.5 * max(vad_left_ratio, 1e-4)
    ):
        if vad_left_ratio >= 2.5 * max(vad_right_ratio, 1e-4) and vad_right_ratio < 0.05:
            vad_vocal_side = "left"
        elif vad_right_ratio >= 2.5 * max(vad_left_ratio, 1e-4) and vad_left_ratio < 0.05:
            vad_vocal_side = "right"
        else:
            vad_vocal_side = "both"
    elif vad_left_ratio >= 0.02 or (vad_left_max >= 0.50 and vad_left_ratio >= 2.5 * max(vad_right_ratio, 1e-4)):
        vad_vocal_side = "left"
    elif vad_right_ratio >= 0.02 or (vad_right_max >= 0.50 and vad_right_ratio >= 2.5 * max(vad_left_ratio, 1e-4)):
        vad_vocal_side = "right"
    else:
        vad_vocal_side = "none"

    return {
        "max_speech_prob": round(float(np.max(arr)), 4),
        "speech_ratio": round(float(np.mean(arr >= prob_thr)), 4),
        "max_contiguous_speech_ms": round(max_run * frame_ms, 1),
        "noise_floor_db": noise_floor_db,
        "clean_mic": clean_mic,
        "vad_left_ratio": vad_left_ratio,
        "vad_right_ratio": vad_right_ratio,
        "vad_left_max": vad_left_max,
        "vad_right_max": vad_right_max,
        "vad_vocal_side": vad_vocal_side,
    }


def _score_clip_speech(
    vad: SileroVAD,
    flac_path: Path,
    prob_thr: float,
) -> dict[str, Any]:
    """Compute per-ear Silero VAD speech metrics and mic noise floor."""
    audio, sr = sf.read(str(flac_path), dtype="float32", always_2d=True)
    return _score_audio_array_speech(vad, audio, sr, prob_thr=prob_thr)


_WHISPER_BOILERPLATE: tuple[str, ...] = (
    "字幕志愿者",
    "李宗盛",
    "杨茜茜",
    "楊茜茜",
    "请不吝点赞",
    "明镜与点点",
    "明镜需要您的支持",
    "欢迎订阅明镜",
    "优优独播剧场",
    "YoYo Television",
    "中文字幕提供",
    "中文字幕",
    "Amara",
    "谢谢观看",
    "謝謝觀看",
    "感谢观看",
    "ご視聴ありがとうございました",
    "ご視聴ありがとう",
    "チャンネル登録",
    "高評価",
    "字幕作成",
    "最後までご視聴",
    "시청해 주셔서 감사합니다",
    "구독과 좋아요",
    "한글자막",
    "자막 제공",
    "MBC 뉴스",
)


def _is_whisper_real_speech(
    w_rec: dict[str, Any] | None,
    source_start_sec: float = 999.0,
) -> tuple[str, str]:
    """Return (reason_tag, transcribed_text) filtering Whisper silence hallucinations."""
    if not w_rec:
        return "", ""
    is_intro = source_start_sec < 35.0
    max_nsp = 0.85 if is_intro else 0.75
    min_lp = -1.35 if is_intro else -1.25
    for seg in w_rec.get("segments", []):
        txt = str(seg.get("text", "")).strip()
        if len(txt) < 2:
            continue
        if any(b in txt for b in _WHISPER_BOILERPLATE):
            continue
        lp = float(seg.get("avg_logprob", -5.0))
        cr = float(seg.get("compression_ratio", 1.0))
        nsp = float(seg.get("no_speech_prob", 1.0))
        if nsp >= max_nsp or lp < min_lp or cr >= 1.9:
            continue
        clean_chars = re.sub(r"[\s\W_]+", "", txt)
        if len(clean_chars) < 2:
            continue
        if len(clean_chars) >= 4 and len(set(clean_chars)) <= 3:
            continue
        reason_tag = "whisper_intro" if is_intro else "whisper"
        return reason_tag, str(w_rec.get("text", txt)).strip()
    return "", ""


def run_speech_filter(
    in_dir: Path,
    out_clean: Path,
    out_speech: Path,
    prob_thr: float = 0.40,
    min_speech_ms: float = 250.0,
    max_speech_ratio: float = 0.02,
    whisper_audit_path: Path | None = None,
) -> dict[str, Any]:
    """Filter speech-containing clips out of an ASMR dataset directory."""
    meta_in = in_dir / "metadata.jsonl"
    if not meta_in.exists():
        raise FileNotFoundError(f"找不到輸入 metadata.jsonl：{meta_in}")

    records = [
        json.loads(line)
        for line in meta_in.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    whisper_map: dict[str, dict[str, Any]] = {}
    if whisper_audit_path is not None and whisper_audit_path.exists():
        for line in whisper_audit_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            w_row = json.loads(line)
            whisper_map[w_row["file_name"]] = w_row

    clean_clips_dir = out_clean / "clips"
    speech_clips_dir = out_speech / "clips"
    clean_clips_dir.mkdir(parents=True, exist_ok=True)
    speech_clips_dir.mkdir(parents=True, exist_ok=True)

    # Clear previous output clips to avoid stale leftovers on re-runs
    for d in (clean_clips_dir, speech_clips_dir):
        for old_f in d.glob("*.flac"):
            old_f.unlink(missing_ok=True)

    vad = SileroVAD(16000)
    clean_records: list[dict[str, Any]] = []
    speech_records: list[dict[str, Any]] = []

    for rec in records:
        clip_src = in_dir / rec["file_name"]
        if not clip_src.exists():
            continue

        metrics = _score_clip_speech(vad, clip_src, prob_thr=prob_thr)
        silero_hit = (
            metrics["speech_ratio"] >= max_speech_ratio
            or metrics["max_contiguous_speech_ms"] >= min_speech_ms
        ) and metrics["max_speech_prob"] >= 0.50

        w_rec = whisper_map.get(rec["file_name"])
        whisper_tag, whisper_text = _is_whisper_real_speech(
            w_rec, source_start_sec=float(rec.get("source_start_sec", 999.0))
        )

        reasons: list[str] = []
        if silero_hit:
            reasons.append("silero")
        if whisper_tag:
            reasons.append(whisper_tag)

        enriched = {
            **rec,
            **metrics,
            "speech_reason": "+".join(reasons) if reasons else "clean",
            "whisper_text": whisper_text or (w_rec.get("text", "") if w_rec else ""),
        }

        if reasons:
            shutil.copy2(clip_src, speech_clips_dir / clip_src.name)
            speech_records.append(enriched)
        else:
            shutil.copy2(clip_src, clean_clips_dir / clip_src.name)
            clean_records.append(enriched)

    (out_clean / "metadata.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in clean_records),
        encoding="utf-8",
    )
    (out_speech / "speech_flagged.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in speech_records),
        encoding="utf-8",
    )

    clean_hours = sum(r.get("duration_sec", 0.0) for r in clean_records) / 3600.0
    speech_hours = sum(r.get("duration_sec", 0.0) for r in speech_records) / 3600.0

    summary = Table(title="Silero VAD + Whisper 去人聲清洗摘要")
    summary.add_column("類別", style="bold")
    summary.add_column("片段數", justify="right", style="cyan")
    summary.add_column("時長 (小時)", justify="right", style="green")
    summary.add_row("掃描總片段", str(len(clean_records) + len(speech_records)), f"{clean_hours + speech_hours:.2f}")
    summary.add_row("保留純淨 No-Talking", str(len(clean_records)), f"{clean_hours:.2f}")
    summary.add_row("隔離含人聲/耳語片段", str(len(speech_records)), f"{speech_hours:.2f}")
    console.print(summary)

    flag_table = Table(title=f"已隔離含人聲/耳語片段清單（共 {len(speech_records)} 段）")
    flag_table.add_column("偵測器", style="bold red")
    flag_table.add_column("檔名", style="cyan")
    flag_table.add_column("語音佔比", justify="right")
    flag_table.add_column("Whisper 聽寫內容")
    for r in speech_records:
        flag_table.add_row(
            r["speech_reason"],
            Path(r["file_name"]).name[:46],
            f"{r['speech_ratio'] * 100:.1f}%",
            str(r.get("whisper_text", ""))[:52],
        )
    console.print(flag_table)

    return {
        "total": len(clean_records) + len(speech_records),
        "clean_count": len(clean_records),
        "speech_count": len(speech_records),
        "clean_hours": clean_hours,
        "speech_hours": speech_hours,
        "speech_records": speech_records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="使用輕量 Silero VAD 過濾混入人聲的 ASMR 切片")
    parser.add_argument("--in-dir", default="data/dataset_raw", help="輸入資料集目錄")
    parser.add_argument("--out-clean", default="data/dataset_clean", help="純淨無語音輸出目錄")
    parser.add_argument("--out-speech", default="data/dataset_speech", help="隔離含人聲片段輸出目錄")
    parser.add_argument("--prob-thr", type=float, default=0.40, help="單幀語音機率門檻")
    parser.add_argument("--min-speech-ms", type=float, default=250.0, help="連續語音最短門檻 (ms)")
    parser.add_argument("--max-speech-ratio", type=float, default=0.02, help="語音佔比門檻")
    parser.add_argument(
        "--whisper-audit",
        default="data/whisper_audit.jsonl",
        help="Whisper 聽寫報告路徑（若存在會自動合併過濾耳語人聲）",
    )
    args = parser.parse_args()

    run_speech_filter(
        in_dir=Path(args.in_dir),
        out_clean=Path(args.out_clean),
        out_speech=Path(args.out_speech),
        prob_thr=args.prob_thr,
        min_speech_ms=args.min_speech_ms,
        max_speech_ratio=args.max_speech_ratio,
        whisper_audit_path=Path(args.whisper_audit) if args.whisper_audit else None,
    )


if __name__ == "__main__":
    main()
