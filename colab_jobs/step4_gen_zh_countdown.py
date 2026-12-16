"""Headless Colab GPU script: Synthesize escalating Chinese whisper lines with Qwen3-TTS."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from scipy.signal import butter, resample_poly, sosfiltfilt, welch


def _trim_silence(wav: np.ndarray, sr: int, thresh_db: float = -46.0, pad_ms: float = 45.0) -> np.ndarray:
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    hop = max(int(0.01 * sr), 1)
    n_win = len(wav) // hop
    if n_win < 2:
        return wav.astype(np.float32)
    frames = wav[: n_win * hop].reshape(n_win, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    db = 20.0 * np.log10(rms + 1e-12)
    active = np.where(db > thresh_db)[0]
    if active.size == 0:
        return wav.astype(np.float32)
    pad = int(round(pad_ms * sr / 1000.0))
    s0 = max(0, int(active[0] * hop) - pad)
    s1 = min(len(wav), int((active[-1] + 1) * hop) + pad)
    return wav[s0:s1].astype(np.float32)


def _measure_whisper_acoustics(wav: np.ndarray, sr: int) -> dict[str, float]:
    n = len(wav)
    dur = n / max(sr, 1)
    rms_db = 20.0 * math.log10(math.sqrt(float(np.mean(wav * wav)) + 1e-12) + 1e-12)

    # 120-3500 Hz speech-band harmonicity: lower voicing -> breathier unvoiced whisper!
    hi_hz = min(3500.0, 0.45 * sr)
    sos = butter(4, [120.0 / (0.5 * sr), hi_hz / (0.5 * sr)], btype="bandpass", output="sos")
    bp = sosfiltfilt(sos, wav.astype(np.float64)) if n > 64 else wav.astype(np.float64)
    g = math.gcd(16000, sr)
    bp16 = resample_poly(bp, 16000 // g, sr // g) if sr != 16000 else bp
    win, hop = 640, 320
    voicing_ratio = 0.0
    if len(bp16) >= win:
        frames = np.lib.stride_tricks.sliding_window_view(bp16, win)[::hop]
        rms_all = math.sqrt(float(np.mean(bp16 * bp16)) + 1e-12)
        f_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
        act = frames[f_rms >= max(rms_all * 0.25, 1e-4)]
        if act.shape[0] > 0:
            act = act - np.mean(act, axis=1, keepdims=True)
            spec = np.fft.rfft(act, n=2048, axis=1)
            ac = np.fft.irfft(spec.real * spec.real + spec.imag * spec.imag, n=2048, axis=1)
            ac_norm = ac[:, :win] / np.maximum(ac[:, 0:1], 1e-12)
            pks = np.max(ac_norm[:, 35:161], axis=1)
            voicing_ratio = float(np.mean(pks >= 0.45))

    freqs, pxx = welch(wav.astype(np.float64), fs=sr, nperseg=min(2048, max(n, 128)))
    body_p = float(np.sum(pxx[(freqs >= 200.0) & (freqs <= 2000.0)])) + 1e-18
    air_p = float(np.sum(pxx[(freqs >= 4000.0) & (freqs <= 11000.0)])) + 1e-18
    breath_air_db = 10.0 * math.log10(air_p / body_p)

    return {
        "duration_sec": round(dur, 3),
        "rms_db": round(rms_db, 2),
        "voicing_ratio": round(voicing_ratio, 4),
        "breath_air_db": round(breath_air_db, 2),
    }


def _load_qwen_tts(model_id: str, device: str):
    from qwen_tts import Qwen3TTSModel

    major = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 7
    pref_dtype = torch.bfloat16 if major >= 8 else torch.float16
    attempts = [
        {"device_map": device, "dtype": pref_dtype, "attn_implementation": "sdpa"},
        {"device_map": device, "torch_dtype": pref_dtype, "attn_implementation": "sdpa"},
        {"device_map": device, "dtype": pref_dtype},
        {"device_map": device, "torch_dtype": torch.float16},
    ]
    last_err: Exception | None = None
    for kw in attempts:
        try:
            print(f"Loading {model_id} with {kw}...")
            return Qwen3TTSModel.from_pretrained(model_id, **kw)
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Failed loading Qwen3TTSModel: {last_err}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthesize Chinese whisper countdown lines with Qwen3-TTS")
    parser.add_argument("--script-json", default="/content/countdown_script.json")
    parser.add_argument("--out-dir", default="/content/countdown_voices")
    parser.add_argument("--model-id", default=os.environ.get("ASMR_TTS_MODEL", "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"))
    parser.add_argument("--takes", type=int, default=2)
    args, _ = parser.parse_known_args()

    script = json.loads(Path(args.script_json).read_text(encoding="utf-8"))
    speaker = str(script.get("speaker", "Serena"))
    language = str(script.get("language", "Chinese"))
    lines = script["lines"]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = _load_qwen_tts(args.model_id, device)

    report_lines: list[dict[str, Any]] = []
    for idx, line in enumerate(lines, start=1):
        lid = line["id"]
        best_score = -1e9
        best_wav: np.ndarray | None = None
        best_sr = 24000
        best_metrics: dict[str, float] = {}
        takes_info: list[dict[str, float]] = []

        for t_idx in range(args.takes):
            seed_val = 2026 + idx * 100 + t_idx * 17
            torch.manual_seed(seed_val)
            random.seed(seed_val)
            np.random.seed(seed_val)

            wavs, sr = model.generate_custom_voice(
                text=line["text"],
                language=language,
                speaker=speaker,
                instruct=line["instruct"],
            )
            arr = np.asarray(wavs[0], dtype=np.float32).squeeze()
            trimmed = _trim_silence(arr, int(sr))
            metrics = _measure_whisper_acoustics(trimmed, int(sr))
            takes_info.append(metrics)

            # Prefer natural whisper duration 1.0..4.5s, lower voicing_ratio, higher breath_air_db
            dur = metrics["duration_sec"]
            dur_pen = 0.0 if (0.9 <= dur <= 4.5) else (-2.0 * abs(dur - 2.6))
            score = (-1.5 * metrics["voicing_ratio"]) + (0.08 * metrics["breath_air_db"]) + dur_pen
            if score > best_score or best_wav is None:
                best_score = score
                best_wav = trimmed
                best_sr = int(sr)
                best_metrics = metrics

        out_wav_path = out_dir / f"{lid}.wav"
        sf.write(str(out_wav_path), best_wav, best_sr, subtype="PCM_16")
        print(
            f"  [{idx}/{len(lines)}] {lid} ({line['ear']} @ {line['target_sec']}s) -> "
            f"dur={best_metrics['duration_sec']:.2f}s voicing={best_metrics['voicing_ratio']:.3f} air={best_metrics['breath_air_db']:+.1f}dB"
        )
        report_lines.append(
            {
                "id": lid,
                "count": line["count"],
                "target_sec": line["target_sec"],
                "ear": line["ear"],
                "duck_db": line["duck_db"],
                "sample_rate": best_sr,
                "chosen_metrics": best_metrics,
                "all_takes": takes_info,
            }
        )

    summary = {
        "model_id": args.model_id,
        "speaker": speaker,
        "language": language,
        "lines": report_lines,
    }
    (out_dir / "countdown_voice_report.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"DONE! Generated {len(report_lines)} countdown whisper lines -> {out_dir}")


if __name__ == "__main__":
    main()
