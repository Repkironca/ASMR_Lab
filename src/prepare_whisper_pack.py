"""Prepare lightweight 16kHz mono FLAC pack for fast Colab Whisper speech audit."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf
from rich.console import Console
from scipy.signal import resample_poly

console = Console()


def _to_16k_binaural_mono(flac_path: Path) -> np.ndarray:
    """Resample L/R independently to 16kHz and peak-normalize each ear before mixing."""
    audio, sr = sf.read(str(flac_path), dtype="float32", always_2d=True)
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

    mix = 0.5 * (norm_chs[0] + norm_chs[1]) if len(norm_chs) >= 2 else norm_chs[0]
    return np.clip(mix, -1.0, 1.0).astype(np.float32)


def prepare_whisper_pack(in_dir: Path, out_dir: Path) -> int:
    meta_in = in_dir / "metadata.jsonl"
    if not meta_in.exists():
        raise FileNotFoundError(f"找不到輸入 metadata.jsonl：{meta_in}")

    records = [
        json.loads(line)
        for line in meta_in.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    clips_out = out_dir / "clips"
    clips_out.mkdir(parents=True, exist_ok=True)
    for pattern in ("*.flac", "*.ogg"):
        for old_f in clips_out.glob(pattern):
            old_f.unlink(missing_ok=True)

    kept_rows: list[str] = []
    for idx, rec in enumerate(records, start=1):
        src_clip = in_dir / rec["file_name"]
        if not src_clip.exists():
            continue
        mono_16k = _to_16k_binaural_mono(src_clip)
        pack_name = f"{src_clip.stem}.ogg"
        dst_clip = clips_out / pack_name
        sf.write(str(dst_clip), mono_16k, 16000, format="OGG", subtype="VORBIS")
        kept_rows.append(
            json.dumps(
                {
                    "file_name": rec["file_name"],
                    "pack_file": f"clips/{pack_name}",
                    "source_file": rec.get("source_file", ""),
                    "source_start_sec": rec.get("source_start_sec", 0.0),
                },
                ensure_ascii=False,
            )
        )
        if idx % 100 == 0 or idx == len(records):
            console.print(f"16kHz 打包進度：{idx}/{len(records)}")

    (out_dir / "metadata.jsonl").write_text(
        "\n".join(kept_rows) + ("\n" if kept_rows else ""), encoding="utf-8"
    )
    total_mb = sum(p.stat().st_size for p in clips_out.glob("*.ogg")) / (1024**2)
    console.print(
        f"[green]Whisper 16kHz OGG 輕量包完成：{len(kept_rows)} 段，共 {total_mb:.1f} MB -> {out_dir.resolve()}[/green]"
    )
    return len(kept_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="打包 16kHz 單聲道 FLAC 以加速 Colab Whisper 掃描")
    parser.add_argument("--in-dir", default="data/dataset_v2_raw")
    parser.add_argument("--out-dir", default="data/tmp/whisper_pack_16k")
    args = parser.parse_args()
    prepare_whisper_pack(Path(args.in_dir), Path(args.out_dir))


if __name__ == "__main__":
    main()
