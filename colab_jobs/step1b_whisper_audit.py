"""Headless Colab GPU script: Whisper large-v3-turbo whisper-sensitive speech audit."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import whisper
from scipy.signal import resample_poly


def _prepare_binaural_whisper_audio(flac_path: Path) -> np.ndarray:
    """Load 16kHz mono directly or resample L/R separately to 16kHz and peak-normalize."""
    audio, sr = sf.read(str(flac_path), dtype="float32", always_2d=True)
    if sr == 16000 and audio.shape[1] == 1:
        return np.clip(audio[:, 0], -1.0, 1.0).astype(np.float32)

    chs = [audio[:, 0]]
    if audio.shape[1] >= 2:
        chs.append(audio[:, 1])

    norm_chs: list[np.ndarray] = []
    for ch in chs:
        if sr == 44100:
            ch_16k = resample_poly(ch, 160, 441).astype(np.float32)
        elif sr != 16000:
            ch_16k = resample_poly(ch, 16000, sr).astype(np.float32)
        else:
            ch_16k = ch.astype(np.float32, copy=True)

        rms = math.sqrt(float(np.mean(ch_16k * ch_16k)) + 1e-12)
        if rms > 5e-4:
            peak = float(np.max(np.abs(ch_16k)))
            ch_16k = ch_16k / max(peak, 1e-4) * 0.75
        norm_chs.append(ch_16k)

    if len(norm_chs) >= 2:
        mix = 0.5 * (norm_chs[0] + norm_chs[1])
    else:
        mix = norm_chs[0]
    return np.clip(mix, -1.0, 1.0).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Whisper turbo audit for whispered speech in ASMR clips")
    parser.add_argument(
        "--clips-dir",
        default=os.environ.get("ASMR_CLIPS_DIR", "/content/dataset_raw/clips"),
    )
    parser.add_argument(
        "--metadata",
        default=os.environ.get("ASMR_METADATA_PATH", "/content/dataset_raw/metadata.jsonl"),
    )
    parser.add_argument(
        "--out-file",
        default=os.environ.get("ASMR_WHISPER_OUT", "/content/whisper_out/whisper_audit.jsonl"),
    )
    args, _ = parser.parse_known_args()

    clips_dir = Path(args.clips_dir)
    meta_path = Path(args.metadata)
    out_file = Path(args.out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    records = [
        json.loads(line)
        for line in meta_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading Whisper turbo on {device} for {len(records)} clips...")
    model = whisper.load_model("turbo", device=device)

    out_rows: list[str] = []
    watch_targets = ("趣声调音测试_seg001", "女仆系列：由_seg028")

    for idx, rec in enumerate(records, start=1):
        fname = Path(rec.get("pack_file") or rec["file_name"]).name
        clip_path = clips_dir / fname
        if not clip_path.exists():
            continue

        audio_16k = _prepare_binaural_whisper_audio(clip_path)
        res = model.transcribe(
            audio_16k,
            language="zh",
            fp16=(device == "cuda"),
            temperature=0.0,
            beam_size=2,
            condition_on_previous_text=False,
            no_speech_threshold=0.75,
            logprob_threshold=-1.2,
            verbose=False,
        )

        segments = [
            {
                "start": round(float(s.get("start", 0.0)), 2),
                "end": round(float(s.get("end", 0.0)), 2),
                "text": str(s.get("text", "")).strip(),
                "no_speech_prob": round(float(s.get("no_speech_prob", 1.0)), 4),
                "avg_logprob": round(float(s.get("avg_logprob", -5.0)), 4),
                "compression_ratio": round(float(s.get("compression_ratio", 0.0)), 3),
            }
            for s in res.get("segments", [])
        ]

        min_nsp = min((s["no_speech_prob"] for s in segments), default=1.0)
        max_lp = max((s["avg_logprob"] for s in segments), default=-5.0)
        full_text = str(res.get("text", "")).strip()

        row: dict[str, Any] = {
            "file_name": rec["file_name"],
            "source_file": rec.get("source_file", ""),
            "text": full_text,
            "segments": segments,
            "min_no_speech_prob": round(min_nsp, 4),
            "max_avg_logprob": round(max_lp, 4),
        }
        out_rows.append(json.dumps(row, ensure_ascii=False))

        if any(wt in fname for wt in watch_targets):
            print(f"[WATCH_TARGET] {fname} -> text={full_text!r} | segments={segments}")

        if idx % 25 == 0 or idx == len(records):
            print(f"Whisper audit progress: {idx}/{len(records)}")

    out_file.write_text("\n".join(out_rows) + "\n", encoding="utf-8")
    print(f"Saved {len(out_rows)} Whisper audit rows to {out_file}")


if __name__ == "__main__":
    main()
