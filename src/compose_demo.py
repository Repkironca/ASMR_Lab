"""Compose a controllable, non-repeating binaural ASMR demo from segmented clips."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import yaml
from rich.console import Console
from rich.table import Table

from .audio_audit import audit_stereo_flac
from .config_loader import load_config

console = Console()


def _as_list(val: Any) -> list[str]:
    if val is None:
        return []
    if isinstance(val, list):
        return [str(v) for v in val]
    return [str(val)]


def _load_metadata(meta_path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with meta_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def _synthesize_room_tone_bed(
    total_samples: int,
    sr: int,
    target_db: float,
    rng: random.Random,
) -> np.ndarray:
    """Create a subtle, warm low-passed studio room-air bed free of 1-6kHz hiss."""
    nperseg = 2048
    freqs = np.linspace(0.0, sr / 2.0, nperseg // 2 + 1)
    # Warm pink-brown rolloff with steep 800Hz low-pass so bed never introduces mid/high hiss
    amp_curve = (1.0 / np.maximum(freqs, 30.0) ** 0.85) / (1.0 + (freqs / 800.0) ** 2)

    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    bed = np.zeros((total_samples, 2), dtype=np.float32)

    chunk_len = 65536
    freq_grid = np.linspace(0.0, 1.0, len(amp_curve))
    shared_white = np_rng.normal(0.0, 1.0, size=total_samples).astype(np.float32)
    for ch in range(2):
        indep = np_rng.normal(0.0, 1.0, size=total_samples).astype(np.float32)
        white = 0.85 * shared_white + 0.35 * indep
        out_ch = np.zeros(total_samples, dtype=np.float32)
        pos = 0
        while pos < total_samples:
            end = min(pos + chunk_len, total_samples)
            seg = white[pos:end]
            spec = np.fft.rfft(seg)
            target_grid = np.linspace(0.0, 1.0, spec.shape[0])
            shaped = spec * np.interp(target_grid, freq_grid, amp_curve)
            out_ch[pos:end] = np.fft.irfft(shaped, n=len(seg)).astype(np.float32)
            pos = end
        bed[:, ch] = out_ch

    cur_rms = math.sqrt(float(np.mean(bed * bed)) + 1e-12)
    target_amp = 10.0 ** (target_db / 20.0)
    bed *= float(target_amp / max(cur_rms, 1e-12))
    return bed


def _estimate_clip_noise_floor_db(audio: np.ndarray, sr: int) -> float:
    hop = max(sr // 10, 1)
    n_win = audio.shape[0] // hop
    if n_win == 0:
        rms = math.sqrt(float(np.mean(audio * audio)) + 1e-12)
        return 20.0 * math.log10(rms + 1e-12)
    frames = audio[: n_win * hop].reshape(n_win, hop, audio.shape[1])
    rms_win = np.sqrt(np.mean(frames * frames, axis=(1, 2)) + 1e-12)
    return float(np.percentile(20.0 * np.log10(rms_win + 1e-12), 10))


def _score_candidate(
    rec: dict[str, Any],
    scene: dict[str, Any],
    source_use_counts: dict[str, int],
    allow_mirror: bool = False,
) -> tuple[float, bool]:
    """Score clip match for scene; returns (score, mirror_lr)."""
    desired_ears = set(_as_list(scene.get("ear_side")))
    desired_speeds = set(_as_list(scene.get("speed")))
    desired_wet = set(_as_list(scene.get("wetness")))
    prefer_tags = set(t.lower() for t in _as_list(scene.get("prefer_tags")))

    clip_ear = rec.get("ear_side", "")
    mirror_lr = False
    score = 0.0

    if not desired_ears or clip_ear in desired_ears:
        score += 40.0
    elif allow_mirror and (
        ("left_ear" in desired_ears and clip_ear == "right_ear")
        or ("right_ear" in desired_ears and clip_ear == "left_ear")
    ):
        score += 32.0
        mirror_lr = True
    elif "alternating_binaural" in desired_ears and rec.get("ild_std_db", 0.0) >= 2.5:
        score += 18.0
    elif "center_binaural" in desired_ears and abs(rec.get("ild_mean_db", 0.0)) < 4.5:
        score += 15.0

    if not desired_speeds or rec.get("speed") in desired_speeds:
        score += 22.0
    if not desired_wet or rec.get("wetness") in desired_wet:
        score += 22.0

    clip_tags = set(str(t).lower() for t in rec.get("style_tags", []))
    if prefer_tags and (clip_tags & prefer_tags):
        score += 8.0 * len(clip_tags & prefer_tags)

    # Encourage clean low-noise microphones and cross-video diversity
    nf_db = float(rec.get("noise_floor_db", -60.0))
    if nf_db > -53.0:
        score -= 4.0 * (nf_db + 53.0)

    src_uses = source_use_counts.get(rec.get("source_file", ""), 0)
    score -= 3.5 * src_uses
    return score, mirror_lr


def compose_demo(
    metadata_path: Path,
    blueprint_path: Path,
    out_path: Path,
    seed: int = 42,
) -> dict[str, Any]:
    rng = random.Random(seed)
    records = _load_metadata(metadata_path)
    if not records:
        raise RuntimeError(f"metadata.jsonl 為空：{metadata_path}")

    with blueprint_path.open("r", encoding="utf-8") as f:
        bp = yaml.safe_load(f)

    dataset_root = metadata_path.parent
    crossfade_sec = float(bp.get("crossfade_sec", 1.0))
    base_pause_sec = float(bp.get("pause_between_clips_sec", 0.35))
    room_tone_db = float(bp.get("room_tone_db", -68.0))
    max_output_nf_db = float(bp.get("max_output_noise_floor_db", -54.0))
    peak_limit_db = float(bp.get("peak_limit_db", -1.0))
    scenes = list(bp.get("scenes") or [])

    used_files: set[str] = set()
    source_use_counts: dict[str, int] = {}
    planned_clips: list[dict[str, Any]] = []

    for scene_idx, scene in enumerate(scenes):
        target_dur = float(scene.get("target_duration_sec", 30.0))
        accum_dur = 0.0
        scene_items: list[dict[str, Any]] = []

        while accum_dur < target_dur - 1.5:
            available = [r for r in records if r["file_name"] not in used_files]
            if not available:
                break

            scored: list[tuple[float, bool, float, dict[str, Any]]] = []
            for rec in available:
                sc, mirror = _score_candidate(
                    rec, scene, source_use_counts, allow_mirror=True
                )
                scored.append((sc, mirror, rng.random(), rec))
            scored.sort(key=lambda x: (x[0], x[2]), reverse=True)

            best_score, mirror_lr, _, chosen = scored[0]
            used_files.add(chosen["file_name"])
            src_name = chosen.get("source_file", "")
            source_use_counts[src_name] = source_use_counts.get(src_name, 0) + 1

            clip_path = dataset_root / chosen["file_name"]
            audio, sr = sf.read(str(clip_path), dtype="float32", always_2d=True)
            if mirror_lr:
                audio = audio[:, [1, 0]].copy()

            # Loudness match toward scene target_dbfs without amplifying mic noise floor above max_output_nf_db
            cur_rms = math.sqrt(float(np.mean(audio * audio)) + 1e-12)
            cur_db = 20.0 * math.log10(cur_rms + 1e-12)
            clip_nf_db = chosen.get("noise_floor_db")
            if clip_nf_db is None:
                clip_nf_db = _estimate_clip_noise_floor_db(audio, sr)
            else:
                clip_nf_db = float(clip_nf_db)
            max_up_gain = max(-6.0, min(6.0, max_output_nf_db - clip_nf_db))
            target_db = float(scene.get("target_dbfs", -21.0))
            gain_db = max(-8.0, min(max_up_gain, target_db - cur_db))
            audio = audio * float(10.0 ** (gain_db / 20.0))

            scene_items.append(
                {
                    "scene_idx": scene_idx,
                    "scene_name": scene.get("name", f"scene_{scene_idx+1}"),
                    "scene_label": scene.get("label", ""),
                    "extra_pause_sec": float(scene.get("extra_pause_sec", 0.0)),
                    "record": chosen,
                    "audio": audio,
                    "sr": sr,
                    "mirror_lr": mirror_lr,
                    "gain_db": round(gain_db, 2),
                    "score": round(best_score, 1),
                }
            )
            eff_dur = audio.shape[0] / sr
            if len(scene_items) > 1:
                eff_dur -= min(crossfade_sec, eff_dur * 0.25)
            accum_dur += eff_dur

        planned_clips.extend(scene_items)

    if not planned_clips:
        raise RuntimeError("無法從目前片段組裝 Demo，請確認資料集片段數量。")

    sr = int(planned_clips[0]["sr"])
    xfade_samp = max(int(crossfade_sec * sr), 1)
    edge_fade_samp = max(int(0.2 * sr), 1)

    # Pre-calculate exact timeline placements
    placements: list[tuple[int, int, dict[str, Any]]] = []
    cursor = int(0.4 * sr)  # brief initial room-tone breath

    prev_scene_idx: int | None = None
    for item in planned_clips:
        audio = item["audio"]
        n_samp = audio.shape[0]
        if prev_scene_idx is None:
            start_samp = cursor
            # Soft fade-in at very start of track
            f_in = min(edge_fade_samp, n_samp // 4)
            if f_in > 1:
                t = np.linspace(0.0, 0.5 * math.pi, f_in, dtype=np.float32)[:, None]
                audio[:f_in] *= np.sin(t)
        elif item["scene_idx"] != prev_scene_idx:
            # Scene transition: micro natural breathing gap over continuous room-tone bed
            gap_sec = base_pause_sec + item["extra_pause_sec"]
            gap_samp = int(max(gap_sec, 0.2) * sr)
            # Soft fade out previous end and fade in new scene start
            prev_start, prev_end, prev_item = placements[-1]
            prev_audio = prev_item["audio"]
            pf = min(edge_fade_samp, prev_audio.shape[0] // 4)
            if pf > 1:
                t_out = np.linspace(0.0, 0.5 * math.pi, pf, dtype=np.float32)[:, None]
                prev_audio[-pf:] *= np.cos(t_out)

            start_samp = cursor + gap_samp
            nf = min(edge_fade_samp, n_samp // 4)
            if nf > 1:
                t_in = np.linspace(0.0, 0.5 * math.pi, nf, dtype=np.float32)[:, None]
                audio[:nf] *= np.sin(t_in)
        else:
            # Same scene: equal-power cosine crossfade
            prev_start, prev_end, prev_item = placements[-1]
            prev_audio = prev_item["audio"]
            ov = min(xfade_samp, prev_audio.shape[0] // 3, n_samp // 3)
            if ov > 1:
                t = np.linspace(0.0, 0.5 * math.pi, ov, dtype=np.float32)[:, None]
                prev_audio[-ov:] *= np.cos(t)
                audio[:ov] *= np.sin(t)
            start_samp = prev_end - ov

        end_samp = start_samp + n_samp
        placements.append((start_samp, end_samp, item))
        cursor = end_samp
        prev_scene_idx = item["scene_idx"]

    # Soft fade-out on very last clip
    last_audio = placements[-1][2]["audio"]
    lf = min(int(0.8 * sr), last_audio.shape[0] // 3)
    if lf > 1:
        t_last = np.linspace(0.0, 0.5 * math.pi, lf, dtype=np.float32)[:, None]
        last_audio[-lf:] *= np.cos(t_last)

    total_samples = max(end for _, end, _ in placements) + int(0.8 * sr)
    mix = _synthesize_room_tone_bed(total_samples, sr, room_tone_db, rng)

    for s0, s1, item in placements:
        mix[s0:s1] += item["audio"]

    # Soft tanh peak limiter so transients never digitally clip
    limit_amp = 10.0 ** (peak_limit_db / 20.0)
    max_val = float(np.max(np.abs(mix)))
    if max_val > limit_amp:
        mix = limit_amp * np.tanh(mix / limit_amp)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), mix, sr, subtype="PCM_16", format="FLAC")

    # Write detailed human-readable timeline log
    timeline_path = out_path.with_name(f"{out_path.stem}_timeline.txt")
    lines = [
        f"Demo: {bp.get('title', out_path.stem)}",
        f"Output: {out_path}",
        f"Total Duration: {total_samples / sr:.2f} s ({total_samples / sr / 60:.2f} min)",
        f"Total Clips Used (0 repeated): {len(placements)}",
        "-" * 96,
    ]
    for idx, (s0, s1, item) in enumerate(placements, start=1):
        rec = item["record"]
        t0_str = f"{int(s0 // sr // 60):02d}:{(s0 / sr) % 60:05.2f}"
        t1_str = f"{int(s1 // sr // 60):02d}:{(s1 / sr) % 60:05.2f}"
        swap_tag = " [MIRROR L<->R]" if item["mirror_lr"] else ""
        lines.append(
            f"{idx:02d}. [{t0_str} -> {t1_str}] {item['scene_label']} ({item['scene_name']}) | "
            f"{rec['file_name']}{swap_tag} | ear={rec['ear_side']} speed={rec['speed']} wet={rec['wetness']} "
            f"ILD={rec['ild_mean_db']}dB gain={item['gain_db']:+.1f}dB"
        )
    timeline_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cfg = load_config("config.yaml")
    audit = audit_stereo_flac(out_path, cfg.get("audio_audit", {}))

    table = Table(title="Demo 合成完成與雙耳驗收指標")
    table.add_column("指標", style="bold")
    table.add_column("數值", style="cyan")
    table.add_row("輸出音檔", str(out_path))
    table.add_row("時間軸文件", str(timeline_path))
    table.add_row("總時長", f"{audit['duration_sec']:.1f} 秒 ({audit['duration_sec']/60:.2f} 分)")
    table.add_row("使用不重複片段數", str(len(placements)))
    table.add_row("品質分級", str(audit["quality_tier"]))
    table.add_row("雙耳 ILD 標準差", f"{audit['ild_std_db']} dB")
    table.add_row("左右相關係數", str(audit["lr_correlation"]))
    table.add_row("16–20kHz 高頻保留", f"{audit['hf_16k_20k_db']} dB")
    console.print(table)

    return {
        "out_path": str(out_path),
        "timeline_path": str(timeline_path),
        "clips_used": len(placements),
        "audit": audit,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="依腳本藍圖合成無循環、帶底噪鋪底的雙耳 Demo")
    parser.add_argument("--metadata", default="data/dataset_raw/metadata.jsonl", help="metadata.jsonl 路徑")
    parser.add_argument("--blueprint", default="blueprints/demo_3min.example.yaml", help="腳本藍圖 YAML")
    parser.add_argument("--out", default="data/demos/demo_3min.flac", help="輸出 FLAC 路徑")
    parser.add_argument("--seed", type=int, default=42, help="隨機種子")
    args = parser.parse_args()

    compose_demo(
        metadata_path=Path(args.metadata),
        blueprint_path=Path(args.blueprint),
        out_path=Path(args.out),
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
