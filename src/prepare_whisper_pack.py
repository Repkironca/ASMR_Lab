"""Prepare lightweight 16kHz mono OPUS OGG pack for fast Colab Whisper CJK speech audit."""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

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


def _pack_single_record(task: tuple[dict[str, Any], str, str]) -> str | None:
    rec, clips_root_str, clips_out_str = task
    clips_root = Path(clips_root_str)
    clips_out = Path(clips_out_str)
    src_clip = clips_root / rec["file_name"]
    if not src_clip.exists():
        src_clip = clips_root / Path(rec["file_name"]).name
    if not src_clip.exists():
        src_clip = clips_root.parent / rec["file_name"]
    if not src_clip.exists():
        return None
    mono_16k = _to_16k_binaural_mono(src_clip)
    pack_name = f"{src_clip.stem}.ogg"
    dst_clip = clips_out / pack_name
    sf.write(str(dst_clip), mono_16k, 16000, format="OGG", subtype="OPUS")
    return json.dumps(
        {
            "file_name": rec["file_name"],
            "pack_file": f"clips/{pack_name}",
            "source_file": rec.get("source_file", ""),
            "source_start_sec": rec.get("source_start_sec", 0.0),
            "round_id": rec.get("round_id", ""),
            "cluster_id": rec.get("cluster_id", ""),
        },
        ensure_ascii=False,
    )


def _write_whisper_pack(records: list[dict[str, Any]], clips_root: Path, out_dir: Path, workers: int = 4) -> int:
    clips_out = out_dir / "clips"
    clips_out.mkdir(parents=True, exist_ok=True)
    for pattern in ("*.flac", "*.ogg"):
        for old_f in clips_out.glob(pattern):
            old_f.unlink(missing_ok=True)

    tasks = [(rec, str(clips_root), str(clips_out)) for rec in records]
    kept_rows: list[str] = []
    if workers <= 1:
        for idx, t in enumerate(tasks, start=1):
            row = _pack_single_record(t)
            if row is not None:
                kept_rows.append(row)
            if idx % 100 == 0 or idx == len(tasks):
                console.print(f"16kHz 打包進度：{idx}/{len(tasks)}")
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for idx, row in enumerate(pool.map(_pack_single_record, tasks, chunksize=16), start=1):
                if row is not None:
                    kept_rows.append(row)
                if idx % 100 == 0 or idx == len(tasks):
                    console.print(f"16kHz 打包進度 ({workers} workers)：{idx}/{len(tasks)}")

    (out_dir / "metadata.jsonl").write_text(
        "\n".join(kept_rows) + ("\n" if kept_rows else ""), encoding="utf-8"
    )
    total_mb = sum(p.stat().st_size for p in clips_out.glob("*.ogg")) / (1024**2)
    console.print(
        f"[green]Whisper 16kHz OGG/OPUS 輕量包完成：{len(kept_rows)} 段，共 {total_mb:.1f} MB -> {out_dir.resolve()}[/green]"
    )
    return len(kept_rows)


def prepare_whisper_pack(in_dir: Path, out_dir: Path, workers: int = 4) -> int:
    meta_in = in_dir / "metadata.jsonl"
    if not meta_in.exists():
        raise FileNotFoundError(f"找不到輸入 metadata.jsonl：{meta_in}")
    records = [
        json.loads(line)
        for line in meta_in.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return _write_whisper_pack(records, in_dir / "clips", out_dir, workers=workers)


def prepare_whisper_pack_from_unified(
    unified_index: Path,
    clips_dir: Path,
    out_dir: Path,
    round_id: str = "round_2",
    min_no_speech_pct: float = 35.0,
    max_normal_speech_pct: float = 30.0,
    workers: int = 4,
) -> int:
    if not unified_index.exists():
        raise FileNotFoundError(f"找不到統一索引：{unified_index}")
    all_rows = [
        json.loads(line)
        for line in unified_index.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    selected = [
        r
        for r in all_rows
        if (not round_id or r.get("round_id") == round_id)
        and float((r.get("pred_vocals") or {}).get("無說話", 0.0)) >= min_no_speech_pct
        and float((r.get("pred_vocals") or {}).get("正常說話", 0.0)) < max_normal_speech_pct
    ]
    console.print(
        f"從 {unified_index.name} 篩選 {round_id or 'all'} 候選池："
        f"{len(selected)} 段（無說話>={min_no_speech_pct}%, 正常說話<{max_normal_speech_pct}%）"
    )
    return _write_whisper_pack(selected, clips_dir, out_dir, workers=workers)


def main() -> None:
    parser = argparse.ArgumentParser(description="打包 16kHz 單聲道輕量包以加速 Colab Whisper 多語精篩")
    parser.add_argument("--in-dir", default="data/dataset_v2_raw", help="舊版切片資料夾模式")
    parser.add_argument("--unified-index", default="", help="讀取 unified_master_index.jsonl 篩選打包")
    parser.add_argument("--round-id", default="round_2")
    parser.add_argument("--clips-dir", default="data/master_library/round2/raw_clips")
    parser.add_argument("--min-no-speech-pct", type=float, default=35.0)
    parser.add_argument("--max-normal-speech-pct", type=float, default=30.0)
    parser.add_argument("--out-dir", default="data/tmp/whisper_pack_16k")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.unified_index:
        prepare_whisper_pack_from_unified(
            unified_index=Path(args.unified_index),
            clips_dir=Path(args.clips_dir),
            out_dir=Path(args.out_dir),
            round_id=args.round_id,
            min_no_speech_pct=args.min_no_speech_pct,
            max_normal_speech_pct=args.max_normal_speech_pct,
            workers=args.workers,
        )
    else:
        prepare_whisper_pack(Path(args.in_dir), Path(args.out_dir), workers=args.workers)


if __name__ == "__main__":
    main()
