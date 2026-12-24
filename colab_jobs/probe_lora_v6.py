"""Fast inference-only CFG sweep probe on trained LoRA v6 weights (no retraining)."""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from diffusers import StableAudioPipeline
from huggingface_hub import login
from peft import PeftModel
from scipy.signal import welch

import step2_train_v3_and_gen20min as s2

_P6_DEEP_L = (
    "binaural extreme deep ear canal licking and heavy tongue suction, "
    "muffled bass ear pressure penetrating deep inside ear hole, "
    "thick wet churning, left ear only, intense erotic"
)
_P6_DEEP_R = (
    "binaural extreme deep ear canal licking and heavy tongue suction, "
    "muffled bass ear pressure penetrating deep inside ear hole, "
    "thick wet churning, right ear only, intense erotic"
)
_NEG_DEEP_CLEAN = (
    "clipping, distortion, loud rumble, roaring wind, blowing air, thunder, "
    "airplane, engine, static, white noise, explosion, human speech, talking, "
    "whispering words, voice, moaning, humming, singing, tapping, knocking, "
    "ear picking, music, BGM"
)


def _measure(wav: np.ndarray, sr: int, side: str) -> dict[str, Any]:
    m = s2._compute_chunk_metrics(wav, sr)
    peak = float(np.max(np.abs(wav)))
    peak_db = 20.0 * math.log10(max(peak, 1e-9))
    dom = wav[:, 0].astype(np.float64) if side == "L" else wav[:, 1].astype(np.float64)
    if side == "L" and m["left_db"] < m["right_db"]:
        dom = wav[:, 1].astype(np.float64)
    elif side == "R" and m["right_db"] < m["left_db"]:
        dom = wav[:, 0].astype(np.float64)
    freqs, pxx = welch(dom, fs=sr, nperseg=min(4096, max(len(dom), 256)))
    e_tot = float(np.sum(pxx)) + 1e-18
    e_sub120 = float(np.sum(pxx[freqs < 120.0]))
    e_sub200 = float(np.sum(pxx[(freqs >= 20.0) & (freqs < 200.0)])) + 1e-18
    e_mid = float(np.sum(pxx[(freqs >= 300.0) & (freqs < 2000.0)])) + 1e-18
    e_sal = float(np.sum(pxx[(freqs >= 2000.0) & (freqs <= 8000.0)])) + 1e-18
    e_band = float(np.sum(pxx[(freqs >= 300.0) & (freqs <= 8000.0)]))
    df_hz = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 1.0
    mid_rms = math.sqrt(max(e_band * df_hz, 1e-18))
    return {
        "rms_db": round(float(m["rms_db"]), 2),
        "peak_db": round(peak_db, 2),
        "left_db": round(float(m["left_db"]), 2),
        "right_db": round(float(m["right_db"]), 2),
        "ild_mean_db": round(float(m["ild_mean_db"]), 2),
        "lr_corr": round(float(m["lr_corr"]), 4),
        "sub_pressure_db": round(10.0 * math.log10(e_sub200 / e_mid), 2),
        "sub120_ratio": round(e_sub120 / e_tot, 4),
        "mid_rms_db": round(20.0 * math.log10(max(mid_rms, 1e-9)), 2),
        "saliva_rel_db": round(10.0 * math.log10(e_sal / e_mid), 2),
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--lora-dir", default="/content/lora_ema")
    parser.add_argument("--out-dir", default="/content/probe_out")
    parser.add_argument("--hf-token", default="")
    parser.add_argument("--infer-steps", type=int, default=50)
    args = parser.parse_args()

    if args.hf_token:
        login(token=args.hf_token)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    is_ampere = device == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8
    amp_dtype = torch.bfloat16 if is_ampere else (torch.float16 if device == "cuda" else torch.float32)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pipe = StableAudioPipeline.from_pretrained("stabilityai/stable-audio-open-1.0", torch_dtype=torch.float32)
    sr = int(pipe.vae.config.sampling_rate)
    hop = int(pipe.vae.hop_length)
    stride_f, overlap_f = 824, 64
    total_f = stride_f + overlap_f
    audio_end = float(total_f * hop) / float(sr)

    tr = PeftModel.from_pretrained(pipe.transformer, args.lora_dir)
    tr.to(device=device, dtype=amp_dtype).eval()
    pipe.transformer = tr

    # Encode natively via s2._preencode_prompts with clean anti-roar negative prompt
    enc = s2._preencode_prompts(pipe, [_P6_DEEP_L, _P6_DEEP_R], _NEG_DEEP_CLEAN, audio_end, 3.0, device)
    pipe.text_encoder = None
    pipe.projection_model = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    pipe.vae.to(device=device, dtype=torch.float32).eval()

    cases = [
        ("probe_L_cfg20.flac", _P6_DEEP_L, "L", 2.0, 6101),
        ("probe_L_cfg30.flac", _P6_DEEP_L, "L", 3.0, 6102),
        ("probe_L_cfg40.flac", _P6_DEEP_L, "L", 4.0, 6103),
        ("probe_L_cfg50.flac", _P6_DEEP_L, "L", 5.0, 6104),
        ("probe_R_cfg25.flac", _P6_DEEP_R, "R", 2.5, 6201),
        ("probe_R_cfg35.flac", _P6_DEEP_R, "R", 3.5, 6202),
    ]

    results: list[dict[str, Any]] = []
    for fname, prompt, side, cfg, seed in cases:
        t_cpu, d_cpu = enc[prompt]
        wav, _ = s2._generate_chunk(
            pipe, t_cpu, d_cpu, total_f, overlap_f,
            z_prefix=None,
            seed=seed,
            num_inference_steps=args.infer_steps,
            guidance_scale=cfg,
            device=device,
            amp_dtype=amp_dtype,
        )
        wav = s2._align_polarity(wav, side)
        # Safe peak scaling for FLAC write without altering underlying measurement
        m = _measure(wav, sr, side)
        wav_save = np.clip(wav, -0.99, 0.99).astype(np.float32)
        sf.write(str(out_dir / fname), wav_save, sr, subtype="PCM_16", format="FLAC")
        row = {"file": fname, "side": side, "cfg": cfg, "seed": seed, **m}
        results.append(row)
        print(
            f"[PROBE] {fname} cfg={cfg} rms={m['rms_db']:.1f}dB pk={m['peak_db']:.1f}dB "
            f"subP={m['sub_pressure_db']:+.1f}dB sub120={m['sub120_ratio']:.3f} "
            f"mid={m['mid_rms_db']:.1f}dB sal={m['saliva_rel_db']:+.1f}dB ILD={m['ild_mean_db']:+.1f}dB"
        )

    (out_dir / "probe_metrics.json").write_text(
        json.dumps({"amp_dtype": str(amp_dtype), "neg_prompt": _NEG_DEEP_CLEAN, "results": results}, indent=2),
        encoding="utf-8",
    )
    print("PROBE_DONE_OK")


if __name__ == "__main__":
    main()
