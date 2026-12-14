"""Build high-cleanliness, long-context, and dual-ear training dataset (dataset_v2_train)."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from rich.console import Console
from rich.table import Table

from .config_loader import load_config
from .db import connect_db
from .segment_tagger import _analyze_clip, _apply_edge_fade, _build_prompt
from .speech_filter import _compute_noise_floor_db

console = Console()


def _bg_cleanliness_tag(noise_floor_db: float) -> str:
    if noise_floor_db <= -55.0:
        return "ultra clean silent background"
    if noise_floor_db <= -49.0:
        return "clean quiet studio room"
    return "subtle analog room tone"


def _compute_lr_corr(audio: np.ndarray) -> float:
    left = audio[:, 0].astype(np.float64, copy=False)
    right = audio[:, 1].astype(np.float64, copy=False)
    l_c = left - np.mean(left)
    r_c = right - np.mean(right)
    denom = math.sqrt(float(np.dot(l_c, l_c)) * float(np.dot(r_c, r_c)))
    if denom <= 1e-18:
        return 1.0
    return float(max(-1.0, min(1.0, np.dot(l_c, r_c) / denom)))


def _concat_clips_smooth(paths: list[Path], sr_expected: int = 44100) -> tuple[np.ndarray, int]:
    """Concatenate adjacent clips with gentle 15ms cross-fades as fallback."""
    chunks: list[np.ndarray] = []
    sr_out = sr_expected
    for p in paths:
        arr, sr = sf.read(str(p), dtype="float32", always_2d=True)
        sr_out = sr
        chunks.append(arr)
    if len(chunks) == 1:
        return chunks[0], sr_out
    fade = min(int(0.015 * sr_out), min(c.shape[0] for c in chunks) // 4)
    out = chunks[0]
    for nxt in chunks[1:]:
        if fade > 1:
            t = np.linspace(0.0, 0.5 * math.pi, fade, dtype=np.float32)[:, None]
            mid = out[-fade:] * np.cos(t) + nxt[:fade] * np.sin(t)
            out = np.concatenate([out[:-fade], mid, nxt[fade:]], axis=0)
        else:
            out = np.concatenate([out, nxt], axis=0)
    return out, sr_out


def _load_source_path_map(config_path: str) -> dict[str, Path]:
    cfg = load_config(config_path)
    db_path = Path(cfg["storage"]["manifest_db"])
    if not db_path.exists():
        return {}
    conn = connect_db(db_path)
    rows = conn.execute(
        "SELECT local_path FROM items WHERE local_path IS NOT NULL AND quality_tier NOT LIKE 'REJECT_%'"
    ).fetchall()
    conn.close()
    mapping: dict[str, Path] = {}
    for row in rows:
        p = Path(row["local_path"])
        if p.exists():
            mapping[p.name] = p
    return mapping


def _measure_source_noise_floors(source_map: dict[str, Path], active_sources: set[str]) -> dict[str, float]:
    """Measure true mic preamp noise floor (5th percentile of active non-zero 100ms RMS) per source file."""
    floors: dict[str, float] = {}
    for src_name in sorted(active_sources):
        p = source_map.get(src_name)
        if p is None or not p.exists():
            continue
        vals: list[np.ndarray] = []
        with sf.SoundFile(str(p), "r") as f:
            sr = f.samplerate
            hop = max(sr // 10, 1)
            for blk in f.blocks(blocksize=sr * 30, dtype="float32", always_2d=True):
                n = (blk.shape[0] // hop) * hop
                if n <= 0:
                    continue
                w = blk[:n].reshape(-1, hop, blk.shape[1])
                rms = np.sqrt(np.mean(w * w, axis=(1, 2)) + 1e-12)
                vals.append(20.0 * np.log10(rms + 1e-12))
        if vals:
            all_db = np.concatenate(vals)
            nz = all_db[all_db > -95.0]
            if nz.size > 0:
                floors[src_name] = round(float(np.percentile(nz, 5)), 2)
    return floors


def _slice_contiguous_group(
    group: list[dict[str, Any]],
    in_dir: Path,
    source_map: dict[str, Path],
) -> tuple[np.ndarray, int]:
    if len(group) == 1:
        arr, sr = sf.read(str(in_dir / group[0]["file_name"]), dtype="float32", always_2d=True)
        return arr, sr

    src_name = group[0].get("source_file", "")
    src_path = source_map.get(src_name)
    s0_sec = float(group[0]["source_start_sec"])
    s1_sec = float(group[-1]["source_end_sec"])
    if src_path is not None and src_path.exists():
        info = sf.info(str(src_path))
        sr = int(info.samplerate)
        start_idx = max(0, int(round(s0_sec * sr)))
        stop_idx = min(int(info.frames), int(round(s1_sec * sr)))
        if stop_idx - start_idx >= sr:
            arr, sr_read = sf.read(
                str(src_path), start=start_idx, stop=stop_idx, dtype="float32", always_2d=True
            )
            return _apply_edge_fade(arr, sr_read, fade_ms=15.0), sr_read

    paths = [in_dir / g["file_name"] for g in group]
    return _concat_clips_smooth(paths)


def _group_compatible(current: list[dict[str, Any]], nxt: dict[str, Any]) -> bool:
    sides = {c["ear_side"] for c in current} | {nxt["ear_side"]}
    if len(sides) == 1:
        return True
    # Only mix left + right directly; avoid muddying center_binaural with sided clips
    if sides <= {"left_ear", "right_ear", "alternating_binaural"}:
        return True
    return False


def build_training_dataset(
    in_dir: Path,
    out_dir: Path,
    config_path: str = "config.yaml",
    max_noise_floor_db: float = -44.0,
    min_long_sec: float = 28.0,
    max_long_sec: float = 45.5,
    target_dual_pairs: int = 230,
    seed: int = 42,
) -> dict[str, Any]:
    meta_in = in_dir / "metadata.jsonl"
    if not meta_in.exists():
        raise FileNotFoundError(f"找不到輸入 metadata.jsonl：{meta_in}")

    raw_records = [
        json.loads(line)
        for line in meta_in.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    source_map = _load_source_path_map(config_path)
    active_sources = {r["source_file"] for r in raw_records if "source_file" in r}
    source_floors = _measure_source_noise_floors(source_map, active_sources)

    # Filter ONLY genuine high-hiss videos (source p5 > max_noise_floor_db) or paused clips with noisy floor;
    # do NOT punish continuous non-stop intense licking clips recorded on clean studio mics!
    kept_clean: list[dict[str, Any]] = []
    for r in raw_records:
        if not (in_dir / r["file_name"]).exists():
            continue
        clip_nf = float(r.get("noise_floor_db", -40.0))
        src_nf = source_floors.get(r["source_file"])
        pause_r = float(r.get("pause_ratio", 0.0))
        if src_nf is not None:
            if src_nf > max_noise_floor_db:
                continue
            if pause_r >= 0.35 and clip_nf > max_noise_floor_db:
                continue
            eff_nf = round(min(clip_nf, src_nf) if pause_r < 0.35 else (0.5 * clip_nf + 0.5 * src_nf), 2)
        else:
            if clip_nf > max_noise_floor_db:
                continue
            eff_nf = clip_nf
        kept_clean.append({**r, "true_noise_floor_db": eff_nf})

    dropped_hiss = len(raw_records) - len(kept_clean)
    console.print(
        f"載入乾淨語音淨化切片 {len(raw_records)} 段（剔除真實高底噪異常 > {max_noise_floor_db} dB 共 {dropped_hiss} 段，保留 {len(kept_clean)} 段）"
    )

    clips_out = out_dir / "clips"
    clips_out.mkdir(parents=True, exist_ok=True)
    for old_f in clips_out.glob("*.flac"):
        old_f.unlink(missing_ok=True)

    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in kept_clean:
        by_source[rec["source_file"]].append(rec)

    base_items: list[tuple[np.ndarray, int, dict[str, Any], str]] = []
    long_window_count = 0

    for src_file, clips in sorted(by_source.items()):
        clips.sort(key=lambda r: float(r["source_start_sec"]))
        # Partition into physically contiguous speech-free runs
        runs: list[list[dict[str, Any]]] = []
        for rec in clips:
            if not runs:
                runs.append([rec])
            else:
                prev = runs[-1][-1]
                gap = abs(float(rec["source_start_sec"]) - float(prev["source_end_sec"]))
                if gap <= 0.15:
                    runs[-1].append(rec)
                else:
                    runs.append([rec])

        win_counter = 0
        for run in runs:
            i = 0
            while i < len(run):
                # Try merging consecutive segments up to max_long_sec
                cur_group = [run[i]]
                cur_dur = float(run[i]["duration_sec"])
                j = i + 1
                while j < len(run):
                    cand = run[j]
                    nxt_dur = cur_dur + float(cand["duration_sec"])
                    if nxt_dur > max_long_sec:
                        break
                    if not _group_compatible(cur_group, cand):
                        break
                    cur_group.append(cand)
                    cur_dur = nxt_dur
                    j += 1

                # If multi-clip merge did not hit min_long_sec or is same-sided fallback,
                # test if merged acoustic ear_side stays coherent (e.g., not diluted L+R -> center)
                merged_accepted = False
                if len(cur_group) >= 2 and cur_dur >= min_long_sec:
                    audio, sr = _slice_contiguous_group(cur_group, in_dir, source_map)
                    style_tags: list[str] = []
                    for g in cur_group:
                        for t in g.get("style_tags", ["ear licking"]):
                            if t not in style_tags:
                                style_tags.append(t)
                    info = _analyze_clip(audio, sr, style_tags)
                    sides_in = {g["ear_side"] for g in cur_group}
                    if info is not None and (
                        len(sides_in) == 1
                        or info["ear_side"] == "alternating_binaural"
                    ):
                        win_counter += 1
                        long_window_count += 1
                        src_nf = source_floors.get(src_file)
                        clip_nf = _compute_noise_floor_db(audio, sr)
                        nf_db = (
                            round(min(clip_nf, src_nf) if info["pause_ratio"] < 0.35 else (0.5 * clip_nf + 0.5 * src_nf), 2)
                            if src_nf is not None
                            else clip_nf
                        )
                        out_name = f"{Path(src_file).stem[:54]}_w{win_counter:03d}_long.flac"
                        merged_rec = {
                            "file_name": f"clips/{out_name}",
                            "prompt": info["prompt"],
                            "duration_sec": round(audio.shape[0] / sr, 3),
                            "source_file": src_file,
                            "job_name": cur_group[0].get("job_name", ""),
                            "msg_id": cur_group[0].get("msg_id", 0),
                            "source_start_sec": cur_group[0]["source_start_sec"],
                            "source_end_sec": cur_group[-1]["source_end_sec"],
                            "ear_side": info["ear_side"],
                            "speed": info["speed"],
                            "wetness": info["wetness"],
                            "pause_ratio": info["pause_ratio"],
                            "ild_mean_db": info["ild_mean_db"],
                            "ild_std_db": info["ild_std_db"],
                            "rms_db": info["rms_db"],
                            "hf_wetness_db": info["hf_wetness_db"],
                            "onset_rate_hz": info["onset_rate_hz"],
                            "style_tags": style_tags,
                            "noise_floor_db": nf_db,
                            "clean_mic": bool(nf_db <= -53.0),
                            "bg_tag": _bg_cleanliness_tag(nf_db),
                            "window_kind": "long_contiguous",
                        }
                        base_items.append((audio, sr, merged_rec, out_name))
                        merged_accepted = True
                        i = j

                if not merged_accepted:
                    # Emit run[i] as a standalone verified clip and advance by 1
                    rec = run[i]
                    src_clip_path = in_dir / rec["file_name"]
                    audio, sr = sf.read(str(src_clip_path), dtype="float32", always_2d=True)
                    nf_db = float(rec.get("true_noise_floor_db", rec.get("noise_floor_db", _compute_noise_floor_db(audio, sr))))
                    out_name = src_clip_path.name
                    standalone_rec = {
                        **rec,
                        "file_name": f"clips/{out_name}",
                        "noise_floor_db": nf_db,
                        "clean_mic": bool(nf_db <= -53.0),
                        "bg_tag": _bg_cleanliness_tag(nf_db),
                        "window_kind": "standalone",
                    }
                    base_items.append((audio, sr, standalone_rec, out_name))
                    i += 1

    # Recompute dataset-relative speed & wetness tertiles across all base clips
    if len(base_items) >= 9:
        onset_p33, onset_p67 = np.percentile(
            [item[2]["onset_rate_hz"] for item in base_items], [33.3, 66.7]
        )
        wet_p33, wet_p67 = np.percentile(
            [item[2]["hf_wetness_db"] for item in base_items], [33.3, 66.7]
        )
        for _, _, rec, _ in base_items:
            ov = rec["onset_rate_hz"]
            rec["speed"] = "slow" if ov <= onset_p33 else ("medium" if ov <= onset_p67 else "fast")
            wv = rec["hf_wetness_db"]
            rec["wetness"] = (
                "soft_breathy"
                if wv <= wet_p33
                else ("moist_rhythmic" if wv <= wet_p67 else "wet_intense")
            )
            base_prompt = _build_prompt(
                rec["style_tags"],
                rec["ear_side"],
                rec["speed"],
                rec["wetness"],
                rec["pause_ratio"],
            )
            rec["prompt"] = f"{base_prompt}, {rec['bg_tag']}"
    else:
        for _, _, rec, _ in base_items:
            rec["prompt"] = f"{rec['prompt']}, {rec['bg_tag']}"

    # Persist base clips
    final_records: list[dict[str, Any]] = []
    for audio, sr, rec, out_name in base_items:
        sf.write(str(clips_out / out_name), audio, sr, subtype="PCM_16", format="FLAC")
        final_records.append(rec)

    # Synthesize balanced native `both_ears_simultaneous` training pairs
    rng = random.Random(seed)
    left_pool = [
        item
        for item in base_items
        if item[2]["ear_side"] == "left_ear"
        and float(item[2]["ild_mean_db"]) >= 8.0
        and float(item[2]["noise_floor_db"]) <= -51.0
    ]
    right_pool = [
        item
        for item in base_items
        if item[2]["ear_side"] == "right_ear"
        and float(item[2]["ild_mean_db"]) <= -8.0
        and float(item[2]["noise_floor_db"]) <= -51.0
    ]

    dual_count = 0
    if left_pool and right_pool and target_dual_pairs > 0:
        # Build candidate pairings prioritized by matching (speed, wetness) + different source + balanced RMS
        exact_cands: list[tuple[Any, Any]] = []
        relaxed_cands: list[tuple[Any, Any]] = []
        for l_item in left_pool:
            l_rec = l_item[2]
            for r_item in right_pool:
                r_rec = r_item[2]
                min_dur = min(float(l_rec["duration_sec"]), float(r_rec["duration_sec"]))
                if min_dur < 12.0:
                    continue
                if abs(float(l_rec["rms_db"]) - float(r_rec["rms_db"])) > 5.5:
                    continue
                if l_rec["wetness"] == r_rec["wetness"] and l_rec["speed"] == r_rec["speed"]:
                    exact_cands.append((l_item, r_item))
                elif l_rec["wetness"] == r_rec["wetness"]:
                    relaxed_cands.append((l_item, r_item))

        rng.shuffle(exact_cands)
        rng.shuffle(relaxed_cands)
        # Prefer cross-source pairs first for richer uncorrelated textures
        exact_cands.sort(key=lambda pair: 0 if pair[0][2]["source_file"] != pair[1][2]["source_file"] else 1)
        relaxed_cands.sort(key=lambda pair: 0 if pair[0][2]["source_file"] != pair[1][2]["source_file"] else 1)

        usage_counts: Counter[str] = Counter()
        tier_targets = Counter()
        wet_phrase_map = {
            "wet_intense": "wet intense saliva texture",
            "moist_rhythmic": "moist rhythmic texture",
            "soft_breathy": "soft breathy texture",
        }

        for l_item, r_item in exact_cands + relaxed_cands:
            if dual_count >= target_dual_pairs:
                break
            l_audio, l_sr, l_rec, l_name = l_item
            r_audio, r_sr, r_rec, r_name = r_item
            if l_sr != r_sr:
                continue
            if usage_counts[l_name] >= 4 or usage_counts[r_name] >= 4:
                continue

            # Aim for balanced soft/moist/wet counts in dual pairs
            bucket_key = (l_rec["speed"], l_rec["wetness"])
            max_per_bucket = max(target_dual_pairs // 6, 30)
            if tier_targets[bucket_key] >= max_per_bucket and len(exact_cands) > target_dual_pairs:
                continue

            n_samples = min(l_audio.shape[0], r_audio.shape[0], int(44.0 * l_sr))
            l_seg = l_audio[:n_samples].astype(np.float32)
            r_seg = r_audio[:n_samples].astype(np.float32)

            # Gentle +/-2.5dB gain trim toward midpoint so neither ear dominates
            rms_diff_db = float(l_rec["rms_db"]) - float(r_rec["rms_db"])
            trim_db = max(-2.5, min(2.5, 0.5 * rms_diff_db))
            g_l = 0.72 * (10.0 ** (-trim_db / 20.0))
            g_r = 0.72 * (10.0 ** (trim_db / 20.0))

            mix = g_l * l_seg + g_r * r_seg
            peak = float(np.max(np.abs(mix)))
            if peak > 0.92:
                mix *= 0.92 / peak
            mix = _apply_edge_fade(mix.astype(np.float32), l_sr, fade_ms=15.0)

            style_tags: list[str] = []
            for t in l_rec.get("style_tags", []) + r_rec.get("style_tags", []):
                if t not in style_tags:
                    style_tags.append(t)
            if not style_tags:
                style_tags = ["ear licking"]

            info = _analyze_clip(mix, l_sr, style_tags)
            if info is None:
                continue
            lr_corr = _compute_lr_corr(mix)
            if abs(info["ild_mean_db"]) >= 3.5 or abs(lr_corr) >= 0.30:
                continue

            nf_l = float(l_rec["noise_floor_db"])
            nf_r = float(r_rec["noise_floor_db"])
            nf_db = round(
                10.0 * math.log10((g_l**2) * (10.0 ** (nf_l / 10.0)) + (g_r**2) * (10.0 ** (nf_r / 10.0)) + 1e-18),
                2,
            )
            if nf_db > max_noise_floor_db:
                continue

            dual_count += 1
            usage_counts[l_name] += 1
            usage_counts[r_name] += 1
            tier_targets[bucket_key] += 1

            bg_tag = _bg_cleanliness_tag(nf_db)
            speed_tag = l_rec["speed"]
            wet_tag = l_rec["wetness"]
            pause_phrase = (
                "with natural breathing pauses"
                if 0.08 <= info["pause_ratio"] <= 0.55
                else "continuous steady flow"
            )
            prompt = (
                f"binaural close-up ASMR, {', '.join(style_tags)}, "
                f"both ears simultaneously, dual binaural licking, "
                f"{speed_tag} pace, {wet_phrase_map[wet_tag]}, {pause_phrase}, {bg_tag}"
            )
            out_name = f"dual_pair_{dual_count:04d}_{speed_tag}_{wet_tag}.flac"
            sf.write(str(clips_out / out_name), mix, l_sr, subtype="PCM_16", format="FLAC")
            final_records.append(
                {
                    "file_name": f"clips/{out_name}",
                    "prompt": prompt,
                    "duration_sec": round(mix.shape[0] / l_sr, 3),
                    "source_file": f"{l_rec['source_file']} + {r_rec['source_file']}",
                    "job_name": "dual_synthetic_pair",
                    "msg_id": 0,
                    "source_start_sec": 0.0,
                    "source_end_sec": round(mix.shape[0] / l_sr, 3),
                    "ear_side": "both_ears_simultaneous",
                    "speed": speed_tag,
                    "wetness": wet_tag,
                    "pause_ratio": info["pause_ratio"],
                    "ild_mean_db": info["ild_mean_db"],
                    "ild_std_db": info["ild_std_db"],
                    "rms_db": info["rms_db"],
                    "hf_wetness_db": info["hf_wetness_db"],
                    "onset_rate_hz": info["onset_rate_hz"],
                    "lr_correlation": round(lr_corr, 4),
                    "style_tags": style_tags,
                    "noise_floor_db": nf_db,
                    "clean_mic": bool(nf_db <= -53.0),
                    "bg_tag": bg_tag,
                    "window_kind": "dual_pair",
                }
            )

    meta_out = out_dir / "metadata.jsonl"
    meta_out.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in final_records),
        encoding="utf-8",
    )

    ear_c = Counter(r["ear_side"] for r in final_records)
    spd_c = Counter(r["speed"] for r in final_records)
    wet_c = Counter(r["wetness"] for r in final_records)
    bg_c = Counter(r["bg_tag"] for r in final_records)
    dur_short = sum(1 for r in final_records if float(r["duration_sec"]) < 25.0)
    dur_long = sum(1 for r in final_records if float(r["duration_sec"]) >= 25.0)
    total_hours = sum(float(r["duration_sec"]) for r in final_records) / 3600.0

    table = Table(title=f"訓練資料集建置完成（{len(final_records)} 段 / {total_hours:.2f} 小時）")
    table.add_column("維度", style="bold")
    table.add_column("分佈", style="cyan")
    table.add_row("ear_side", ", ".join(f"{k}: {v}" for k, v in ear_c.most_common()))
    table.add_row("speed", ", ".join(f"{k}: {v}" for k, v in spd_c.most_common()))
    table.add_row("wetness", ", ".join(f"{k}: {v}" for k, v in wet_c.most_common()))
    table.add_row("background", ", ".join(f"{k}: {v}" for k, v in bg_c.most_common()))
    table.add_row("duration_bins", f"<25s: {dur_short} | 25~46s: {dur_long} (無剪接長窗: {long_window_count}, 雙耳配對: {dual_count})")
    console.print(table)

    return {
        "total_clips": len(final_records),
        "total_hours": round(total_hours, 3),
        "long_windows": long_window_count,
        "dual_pairs": dual_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="建置高淨度長窗 + 雙耳同時訓練資料集 (dataset_v2_train)")
    parser.add_argument("--in-dir", default="data/dataset_v2_clean")
    parser.add_argument("--out-dir", default="data/dataset_v2_train")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--max-noise-floor-db", type=float, default=-44.0)
    parser.add_argument("--target-dual-pairs", type=int, default=230)
    args = parser.parse_args()

    build_training_dataset(
        in_dir=Path(args.in_dir),
        out_dir=Path(args.out_dir),
        config_path=args.config,
        max_noise_floor_db=args.max_noise_floor_db,
        target_dual_pairs=args.target_dual_pairs,
    )


if __name__ == "__main__":
    main()
