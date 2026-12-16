"""Merge CJK Whisper audit and build pure multi-creator ear-licking dataset (v3)."""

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
from scipy.signal import welch

from .dataset_builder import (
    _bg_cleanliness_tag,
    _compute_lr_corr,
    _load_source_path_map,
    _measure_source_noise_floors,
)
from .segment_tagger import _analyze_clip, _apply_edge_fade
from .speech_filter import _compute_noise_floor_db, _is_whisper_real_speech

console = Console()


def _atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )
    tmp.replace(path)


def run_merge_whisper(
    audit_jsonl: Path,
    round_feats_jsonl: Path,
    unified_index_jsonl: Path,
) -> dict[str, Any]:
    """Merge CJK Whisper audit results non-destructively into Round 2 features and unified index."""
    if not audit_jsonl.exists():
        raise FileNotFoundError(f"找不到 Whisper 精篩結果：{audit_jsonl}")

    audit_map: dict[str, dict[str, Any]] = {}
    for line in audit_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        fn = row.get("file_name")
        if fn:
            audit_map[fn] = row

    lang_flagged: Counter[str] = Counter()
    cluster_flagged: Counter[str] = Counter()
    job_flagged: Counter[str] = Counter()
    samples_preview: list[tuple[str, str, str]] = []
    audited_in_unified = 0
    flagged_in_unified = 0

    def _apply_to_rows(rows: list[dict[str, Any]], collect_stats: bool) -> list[dict[str, Any]]:
        nonlocal audited_in_unified, flagged_in_unified
        out: list[dict[str, Any]] = []
        for rec in rows:
            fn = rec.get("file_name", "")
            w_rec = audit_map.get(fn)
            if w_rec is None:
                out.append(rec)
                continue
            r0 = float(rec.get("source_start_sec", 999.0))
            w_tag, w_txt = _is_whisper_real_speech(w_rec, source_start_sec=r0)
            det_lang = str(w_rec.get("detected_language", "")).strip()
            updated = {
                **rec,
                "whisper_audited": True,
                "whisper_flagged": bool(w_tag),
                "whisper_tag": w_tag or "",
                "whisper_text": w_txt,
                "whisper_lang": det_lang,
            }
            if collect_stats:
                audited_in_unified += 1
                if w_tag:
                    flagged_in_unified += 1
                    lang_flagged[det_lang or "unknown"] += 1
                    cluster_flagged[str(rec.get("cluster_id") or "unclustered")] += 1
                    job_flagged[str(rec.get("job_name") or "unknown")] += 1
                    if len(samples_preview) < 12:
                        samples_preview.append(
                            (str(rec.get("cluster_id", "")), det_lang, w_txt[:60])
                        )
            out.append(updated)
        return out

    if round_feats_jsonl.exists():
        rf_rows = [
            json.loads(l)
            for l in round_feats_jsonl.read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        _atomic_write_jsonl(round_feats_jsonl, _apply_to_rows(rf_rows, collect_stats=False))

    uni_rows = [
        json.loads(l)
        for l in unified_index_jsonl.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    _atomic_write_jsonl(unified_index_jsonl, _apply_to_rows(uni_rows, collect_stats=True))

    pct = 100.0 * flagged_in_unified / max(audited_in_unified, 1)
    tbl = Table(
        title=f"Round 2 中日韓 Whisper 精篩合併完成（掃描 {audited_in_unified} 段，攔截含人聲/耳語 {flagged_in_unified} 段 = {pct:.1f}%）"
    )
    tbl.add_column("統計維度", style="bold")
    tbl.add_column("分佈", style="cyan")
    tbl.add_row("語言分佈", " ｜ ".join(f"{k}: {v}" for k, v in lang_flagged.most_common()) or "0")
    tbl.add_row("群組分佈", " ｜ ".join(f"{k}: {v}" for k, v in cluster_flagged.most_common(8)) or "0")
    tbl.add_row("來源池分佈", " ｜ ".join(f"{k}: {v}" for k, v in job_flagged.most_common()) or "0")
    console.print(tbl)

    if samples_preview:
        console.print("[yellow]部分攔截片段範例（群組 / 偵測語言 / 聽寫內容）：[/yellow]")
        for cid, lg, txt in samples_preview:
            console.print(f"  - [{cid}] ({lg}) {txt}")

    return {
        "audited_clips": audited_in_unified,
        "flagged_clips": flagged_in_unified,
        "flagged_pct": round(pct, 2),
        "lang_counts": dict(lang_flagged),
        "cluster_counts": dict(cluster_flagged),
        "job_counts": dict(job_flagged),
    }


def _resolve_clip_path(rec: dict[str, Any], r1_dir: Path, r2_dir: Path) -> Path | None:
    fn = rec["file_name"]
    base = r2_dir if rec.get("round_id") == "round_2" else r1_dir
    for cand in (
        base / fn,
        base / Path(fn).name,
        r1_dir / fn,
        r2_dir / fn,
        r1_dir / Path(fn).name,
        r2_dir / Path(fn).name,
    ):
        if cand.exists():
            return cand
    return None


def _compute_sub_pressure_db(audio: np.ndarray, sr: int) -> float:
    mono = 0.5 * (audio[:, 0].astype(np.float64) + audio[:, 1].astype(np.float64))
    nperseg = min(4096, max(mono.shape[0], 256))
    freqs, pxx = welch(mono, fs=sr, nperseg=nperseg)
    ref_p = float(np.sum(pxx[(freqs >= 300.0) & (freqs <= 2000.0)])) + 1e-18
    sub_p = float(np.sum(pxx[(freqs >= 20.0) & (freqs < 200.0)])) + 1e-18
    return round(10.0 * math.log10(sub_p / ref_p), 2)


def _group_compatible_v3(current: list[dict[str, Any]], nxt: dict[str, Any]) -> bool:
    s_cur = [c.get("spatial_mode") or c["ear_side"] for c in current]
    s_nxt = nxt.get("spatial_mode") or nxt["ear_side"]
    sides = set(s_cur) | {s_nxt}
    if len(sides) == 1:
        return True
    if sides <= {"left_ear", "right_ear", "alternating_binaural"}:
        return True
    return False


def _slice_contiguous_v3(
    group: list[dict[str, Any]],
    source_map: dict[str, Path],
    r1_dir: Path,
    r2_dir: Path,
) -> tuple[np.ndarray, int]:
    if len(group) == 1:
        p = _resolve_clip_path(group[0], r1_dir, r2_dir)
        if p is None:
            raise FileNotFoundError(f"找不到切片：{group[0]['file_name']}")
        arr, sr = sf.read(str(p), dtype="float32", always_2d=True)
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

    chunks: list[np.ndarray] = []
    sr_out = 44100
    for g in group:
        p = _resolve_clip_path(g, r1_dir, r2_dir)
        if p is None:
            continue
        arr, sr_out = sf.read(str(p), dtype="float32", always_2d=True)
        chunks.append(arr)
    return np.concatenate(chunks, axis=0), sr_out


def _merge_mean_dicts(dicts: list[dict[str, float]]) -> dict[str, float]:
    keys: set[str] = set()
    for d in dicts:
        keys.update(d.keys())
    n = max(len(dicts), 1)
    return {k: round(sum(float(d.get(k, 0.0)) for d in dicts) / n, 1) for k in keys}


def _select_sensuality_tier(
    sub_pressure_db: float,
    pred_actions: dict[str, float],
    pred_attributes: dict[str, float],
    wetness: str,
) -> tuple[str, str]:
    deep = float(pred_attributes.get("深舔", 0.0))
    strong_deep = float(pred_attributes.get("強深舔", 0.0))
    med_fast = float(pred_attributes.get("中高速", 0.0))
    high_pres = float(pred_attributes.get("高耳壓", 0.0))
    light = float(pred_attributes.get("輕舔", 0.0))
    shallow = float(pred_attributes.get("淺舔", 0.0))
    suck = float(pred_actions.get("吮吸", 0.0))
    tease = float(pred_attributes.get("挑逗", 0.0))

    if (
        sub_pressure_db <= 6.5
        and (light >= 35.0 or shallow >= 35.0)
        and deep < 35.0
        and strong_deep < 25.0
    ):
        return (
            "non_erotic_gentle",
            "gentle light delicate ear licking, low ear pressure, soft soothing non-erotic",
        )
    if deep >= 40.0 or strong_deep >= 40.0 or med_fast >= 40.0 or high_pres >= 40.0:
        return (
            "deep_sensual",
            "intense deep enveloping wet ear licking and suction, rich high ear pressure, sensual erotic climax",
        )
    if suck >= 30.0 or tease >= 30.0 or (wetness == "moist_rhythmic" and sub_pressure_db <= 9.5):
        return (
            "teasing_moist",
            "teasing tongue tip ear licking and light sucking, balanced warm ear pressure",
        )
    return (
        "steady_moist",
        "moist rhythmic close-up ear licking, balanced warm ear pressure",
    )


def _format_v3_prompt(
    sensuality_phrase: str,
    ear_side: str,
    speed: str,
    wetness: str,
    pause_ratio: float,
    bg_tag: str,
) -> str:
    ear_phrase = {
        "left_ear": "left ear dominant",
        "right_ear": "right ear dominant",
        "alternating_binaural": "alternating left and right ears",
        "simultaneous_binaural": "both ears simultaneously, dual binaural licking",
        "both_ears_simultaneous": "both ears simultaneously, dual binaural licking",
        "center_binaural": "centered binaural close-up",
    }.get(ear_side, "binaural close-up")
    wet_phrase = {
        "wet_intense": "wet intense saliva texture",
        "moist_rhythmic": "moist rhythmic texture",
        "soft_breathy": "soft breathy texture",
    }[wetness]
    pause_phrase = (
        "with natural breathing pauses"
        if 0.08 <= pause_ratio <= 0.55
        else "continuous steady flow"
    )
    return (
        f"binaural close-up ASMR, {sensuality_phrase}, {ear_phrase}, "
        f"{speed} pace, {wet_phrase}, {pause_phrase}, {bg_tag}"
    )


def run_build_lick_v3(
    unified_index: Path,
    r1_clips_dir: Path,
    r2_clips_dir: Path,
    out_dir: Path,
    config_path: str = "config.yaml",
    max_noise_floor_db: float = -44.0,
    min_long_sec: float = 28.0,
    max_long_sec: float = 45.5,
    target_dual_pairs: int = 180,
    seed: int = 42,
) -> dict[str, Any]:
    """Assemble strictly speech-free, ear-cleaning-free multi-creator dataset_v3_lick_train."""
    if not unified_index.exists():
        raise FileNotFoundError(f"找不到統一索引：{unified_index}")

    all_rows = [
        json.loads(l)
        for l in unified_index.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]

    source_map = _load_source_path_map(config_path)
    active_sources = {str(r.get("source_file", "")) for r in all_rows if r.get("source_file")}
    source_floors = _measure_source_noise_floors(source_map, active_sources)

    drop_reasons: Counter[str] = Counter()
    kept_raw: list[dict[str, Any]] = []

    for r in all_rows:
        if r.get("whisper_flagged"):
            drop_reasons["whisper_speech"] += 1
            continue
        if (
            float(r.get("vad_speech_ratio", 0.0)) >= 0.015
            or float(r.get("vad_max_contiguous_ms", 0.0)) >= 220.0
        ):
            drop_reasons["vad_speech"] += 1
            continue

        pv = r.get("pred_vocals") or {}
        if float(pv.get("正常說話", 0.0)) >= 10.0:
            drop_reasons["pred_normal_speech"] += 1
            continue
        if float(pv.get("耳語", 0.0)) >= 30.0:
            drop_reasons["pred_whisper"] += 1
            continue
        if float(pv.get("喘息／嬌喘", 0.0)) >= 35.0:
            drop_reasons["pred_moan"] += 1
            continue

        pa = r.get("pred_actions") or {}
        if float(pa.get("舔耳", 0.0)) < 50.0 and float(pa.get("口水舔麥", 0.0)) < 55.0:
            drop_reasons["not_ear_licking"] += 1
            continue
        if (
            float(pa.get("掏耳", 0.0)) >= 30.0
            or float(pa.get("棉花棒", 0.0)) >= 25.0
            or float(pa.get("揉耳朵", 0.0)) >= 25.0
            or float(pa.get("心音", 0.0)) >= 25.0
        ):
            drop_reasons["non_lick_prop_leak"] += 1
            continue

        src_nf = source_floors.get(str(r.get("source_file", "")))
        clip_nf = float(r.get("noise_floor_db", -40.0))
        pause_r = float(r.get("pause_ratio", 0.0))
        if src_nf is not None:
            if src_nf > max_noise_floor_db:
                drop_reasons["high_source_hiss"] += 1
                continue
            if pause_r >= 0.35 and clip_nf > max_noise_floor_db:
                drop_reasons["high_clip_hiss"] += 1
                continue
            eff_nf = round(
                min(clip_nf, src_nf) if pause_r < 0.35 else (0.5 * clip_nf + 0.5 * src_nf),
                2,
            )
        else:
            if clip_nf > max_noise_floor_db:
                drop_reasons["high_clip_hiss"] += 1
                continue
            eff_nf = clip_nf

        clip_path = _resolve_clip_path(r, r1_clips_dir, r2_clips_dir)
        if clip_path is None:
            drop_reasons["missing_file"] += 1
            continue

        kept_raw.append({**r, "true_noise_floor_db": eff_nf})

    console.print(
        f"純舔耳 v3 候選過濾：{len(all_rows)} -> 通過 [bold green]{len(kept_raw)}[/bold green] 段"
        f"（剔除明細：{dict(drop_reasons.most_common())}）"
    )
    if not kept_raw:
        raise RuntimeError("無符合條件的純舔耳片段！")

    clips_out = out_dir / "clips"
    clips_out.mkdir(parents=True, exist_ok=True)
    for old_f in clips_out.glob("*.flac"):
        old_f.unlink(missing_ok=True)

    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in kept_raw:
        by_source[str(rec.get("source_file", ""))].append(rec)

    base_items: list[tuple[np.ndarray, int, dict[str, Any], str]] = []
    long_window_count = 0

    for src_file, clips in sorted(by_source.items()):
        clips.sort(key=lambda r: float(r["source_start_sec"]))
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
                cur_group = [run[i]]
                cur_dur = float(run[i]["duration_sec"])
                j = i + 1
                while j < len(run):
                    cand = run[j]
                    nxt_dur = cur_dur + float(cand["duration_sec"])
                    if nxt_dur > max_long_sec:
                        break
                    if not _group_compatible_v3(cur_group, cand):
                        break
                    cur_group.append(cand)
                    cur_dur = nxt_dur
                    j += 1

                merged_accepted = False
                if len(cur_group) >= 2 and cur_dur >= min_long_sec:
                    audio, sr = _slice_contiguous_v3(cur_group, source_map, r1_clips_dir, r2_clips_dir)
                    info = _analyze_clip(audio, sr, ["ear licking"])
                    sides_in = {g.get("spatial_mode") or g["ear_side"] for g in cur_group}
                    if info is not None and (
                        len(sides_in) == 1
                        or info["ear_side"] in ("alternating_binaural", "simultaneous_binaural")
                    ):
                        win_counter += 1
                        long_window_count += 1
                        src_nf = source_floors.get(src_file)
                        clip_nf = _compute_noise_floor_db(audio, sr)
                        nf_db = (
                            round(
                                min(clip_nf, src_nf)
                                if info["pause_ratio"] < 0.35
                                else (0.5 * clip_nf + 0.5 * src_nf),
                                2,
                            )
                            if src_nf is not None
                            else clip_nf
                        )
                        sub_db = _compute_sub_pressure_db(audio, sr)
                        m_act = _merge_mean_dicts([g.get("pred_actions") or {} for g in cur_group])
                        m_attr = _merge_mean_dicts([g.get("pred_attributes") or {} for g in cur_group])
                        out_name = f"v3_{Path(src_file).stem[:48]}_w{win_counter:03d}_long.flac"
                        base_items.append(
                            (
                                audio,
                                sr,
                                {
                                    "file_name": f"clips/{out_name}",
                                    "duration_sec": round(audio.shape[0] / sr, 3),
                                    "source_file": src_file,
                                    "round_id": cur_group[0].get("round_id", ""),
                                    "job_name": cur_group[0].get("job_name", ""),
                                    "msg_id": cur_group[0].get("msg_id", 0),
                                    "source_start_sec": cur_group[0]["source_start_sec"],
                                    "source_end_sec": cur_group[-1]["source_end_sec"],
                                    "ear_side": info["ear_side"],
                                    "spatial_mode": info["spatial_mode"],
                                    "speed": info["speed"],
                                    "wetness": info["wetness"],
                                    "pause_ratio": info["pause_ratio"],
                                    "ild_mean_db": info["ild_mean_db"],
                                    "ild_std_db": info["ild_std_db"],
                                    "lr_corr": info["lr_corr"],
                                    "rms_db": info["rms_db"],
                                    "hf_wetness_db": info["hf_wetness_db"],
                                    "sub_pressure_db": sub_db,
                                    "onset_rate_hz": info["onset_rate_hz"],
                                    "pred_actions": m_act,
                                    "pred_attributes": m_attr,
                                    "noise_floor_db": nf_db,
                                    "clean_mic": bool(nf_db <= -53.0),
                                    "bg_tag": _bg_cleanliness_tag(nf_db),
                                    "window_kind": "long_contiguous",
                                },
                                out_name,
                            )
                        )
                        merged_accepted = True
                        i = j

                if not merged_accepted:
                    rec = run[i]
                    src_p = _resolve_clip_path(rec, r1_clips_dir, r2_clips_dir)
                    audio, sr = sf.read(str(src_p), dtype="float32", always_2d=True)
                    nf_db = float(rec.get("true_noise_floor_db", rec.get("noise_floor_db", _compute_noise_floor_db(audio, sr))))
                    sub_db = float(rec.get("sub_pressure_db", _compute_sub_pressure_db(audio, sr)))
                    out_name = f"v3_{src_p.name}"
                    sp_mode = rec.get("spatial_mode") or rec.get("ear_side", "left_ear")
                    base_items.append(
                        (
                            audio,
                            sr,
                            {
                                **rec,
                                "file_name": f"clips/{out_name}",
                                "ear_side": sp_mode,
                                "spatial_mode": sp_mode,
                                "sub_pressure_db": sub_db,
                                "noise_floor_db": nf_db,
                                "clean_mic": bool(nf_db <= -53.0),
                                "bg_tag": _bg_cleanliness_tag(nf_db),
                                "window_kind": "standalone",
                            },
                            out_name,
                        )
                    )
                    i += 1

    # Recompute dataset-relative tertiles across all base items & assign coupled sensuality prompts
    if len(base_items) >= 9:
        onset_p33, onset_p67 = np.percentile([it[2]["onset_rate_hz"] for it in base_items], [33.3, 66.7])
        wet_p33, wet_p67 = np.percentile([it[2]["hf_wetness_db"] for it in base_items], [33.3, 66.7])
        for _, _, rec, _ in base_items:
            ov = rec["onset_rate_hz"]
            rec["speed"] = "slow" if ov <= onset_p33 else ("medium" if ov <= onset_p67 else "fast")
            wv = rec["hf_wetness_db"]
            rec["wetness"] = (
                "soft_breathy" if wv <= wet_p33 else ("moist_rhythmic" if wv <= wet_p67 else "wet_intense")
            )

    for _, _, rec, _ in base_items:
        tier_id, sens_phrase = _select_sensuality_tier(
            float(rec["sub_pressure_db"]),
            rec.get("pred_actions") or {},
            rec.get("pred_attributes") or {},
            rec["wetness"],
        )
        rec["sensuality_tier"] = tier_id
        rec["sensuality_phrase"] = sens_phrase
        rec["prompt"] = _format_v3_prompt(
            sens_phrase,
            rec["ear_side"],
            rec["speed"],
            rec["wetness"],
            float(rec["pause_ratio"]),
            rec["bg_tag"],
        )

    final_records: list[dict[str, Any]] = []
    for audio, sr, rec, out_name in base_items:
        sf.write(str(clips_out / out_name), audio, sr, subtype="PCM_16", format="FLAC")
        final_records.append(rec)

    # Synthesize balanced cross-creator `both_ears_simultaneous` pairs in addition to native simultaneous clips
    rng = random.Random(seed)
    left_pool = [
        it
        for it in base_items
        if it[2]["ear_side"] == "left_ear"
        and float(it[2]["ild_mean_db"]) >= 7.5
        and float(it[2]["noise_floor_db"]) <= -49.0
    ]
    right_pool = [
        it
        for it in base_items
        if it[2]["ear_side"] == "right_ear"
        and float(it[2]["ild_mean_db"]) <= -7.5
        and float(it[2]["noise_floor_db"]) <= -49.0
    ]

    dual_count = 0
    if left_pool and right_pool and target_dual_pairs > 0:
        exact_cands: list[tuple[Any, Any]] = []
        relaxed_cands: list[tuple[Any, Any]] = []
        for l_it in left_pool:
            lr = l_it[2]
            for r_it in right_pool:
                rr = r_it[2]
                if min(float(lr["duration_sec"]), float(rr["duration_sec"])) < 12.0:
                    continue
                if abs(float(lr["rms_db"]) - float(rr["rms_db"])) > 5.5:
                    continue
                if lr["sensuality_tier"] == rr["sensuality_tier"] and lr["wetness"] == rr["wetness"]:
                    exact_cands.append((l_it, r_it))
                elif lr["wetness"] == rr["wetness"]:
                    relaxed_cands.append((l_it, r_it))

        rng.shuffle(exact_cands)
        rng.shuffle(relaxed_cands)
        exact_cands.sort(key=lambda pair: 0 if pair[0][2]["source_file"] != pair[1][2]["source_file"] else 1)
        relaxed_cands.sort(key=lambda pair: 0 if pair[0][2]["source_file"] != pair[1][2]["source_file"] else 1)

        usage_counts: Counter[str] = Counter()
        tier_targets: Counter[str] = Counter()
        max_per_tier = max(target_dual_pairs // 3, 45)

        for l_it, r_it in exact_cands + relaxed_cands:
            if dual_count >= target_dual_pairs:
                break
            l_audio, l_sr, l_rec, l_name = l_it
            r_audio, r_sr, r_rec, r_name = r_it
            if l_sr != r_sr:
                continue
            if usage_counts[l_name] >= 4 or usage_counts[r_name] >= 4:
                continue
            t_key = l_rec["sensuality_tier"]
            if tier_targets[t_key] >= max_per_tier and len(exact_cands) > target_dual_pairs:
                continue

            n_samples = min(l_audio.shape[0], r_audio.shape[0], int(44.0 * l_sr))
            l_seg = l_audio[:n_samples].astype(np.float32)
            r_seg = r_audio[:n_samples].astype(np.float32)

            rms_diff_db = float(l_rec["rms_db"]) - float(r_rec["rms_db"])
            trim_db = max(-2.5, min(2.5, 0.5 * rms_diff_db))
            g_l = 0.72 * (10.0 ** (-trim_db / 20.0))
            g_r = 0.72 * (10.0 ** (trim_db / 20.0))

            mix = g_l * l_seg + g_r * r_seg
            peak = float(np.max(np.abs(mix)))
            if peak > 0.92:
                mix *= 0.92 / peak
            mix = _apply_edge_fade(mix.astype(np.float32), l_sr, fade_ms=15.0)

            info = _analyze_clip(mix, l_sr, ["ear licking"])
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
            tier_targets[t_key] += 1

            bg_tag = _bg_cleanliness_tag(nf_db)
            prompt = _format_v3_prompt(
                l_rec["sensuality_phrase"],
                "both_ears_simultaneous",
                l_rec["speed"],
                l_rec["wetness"],
                info["pause_ratio"],
                bg_tag,
            )
            out_name = f"v3_dual_{dual_count:04d}_{t_key}.flac"
            sf.write(str(clips_out / out_name), mix, l_sr, subtype="PCM_16", format="FLAC")
            final_records.append(
                {
                    "file_name": f"clips/{out_name}",
                    "prompt": prompt,
                    "duration_sec": round(mix.shape[0] / l_sr, 3),
                    "source_file": f"{l_rec['source_file']} + {r_rec['source_file']}",
                    "round_id": "dual_synthetic_v3",
                    "job_name": "dual_synthetic_v3",
                    "msg_id": 0,
                    "source_start_sec": 0.0,
                    "source_end_sec": round(mix.shape[0] / l_sr, 3),
                    "ear_side": "both_ears_simultaneous",
                    "spatial_mode": "simultaneous_binaural",
                    "speed": l_rec["speed"],
                    "wetness": l_rec["wetness"],
                    "sensuality_tier": t_key,
                    "sensuality_phrase": l_rec["sensuality_phrase"],
                    "pause_ratio": info["pause_ratio"],
                    "ild_mean_db": info["ild_mean_db"],
                    "ild_std_db": info["ild_std_db"],
                    "lr_corr": round(lr_corr, 4),
                    "rms_db": info["rms_db"],
                    "hf_wetness_db": info["hf_wetness_db"],
                    "sub_pressure_db": _compute_sub_pressure_db(mix, l_sr),
                    "onset_rate_hz": info["onset_rate_hz"],
                    "noise_floor_db": nf_db,
                    "clean_mic": bool(nf_db <= -53.0),
                    "bg_tag": bg_tag,
                    "window_kind": "dual_pair",
                }
            )

    (out_dir / "metadata.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in final_records),
        encoding="utf-8",
    )

    total_hours = sum(float(r["duration_sec"]) for r in final_records) / 3600.0
    ear_c = Counter(r["ear_side"] for r in final_records)
    sens_c = Counter(r["sensuality_tier"] for r in final_records)
    spd_c = Counter(r["speed"] for r in final_records)
    wet_c = Counter(r["wetness"] for r in final_records)
    wk_c = Counter(r["window_kind"] for r in final_records)
    rnd_c = Counter(r.get("round_id", "") for r in final_records)

    tbl = Table(title=f"純舔耳 v3 訓練資料集建置完成：{len(final_records)} 段 / {total_hours:.2f} 小時")
    tbl.add_column("維度", style="bold")
    tbl.add_column("分佈", style="cyan")
    tbl.add_row("round_id", ", ".join(f"{k}: {v}" for k, v in rnd_c.most_common()))
    tbl.add_row("window_kind", ", ".join(f"{k}: {v}" for k, v in wk_c.most_common()))
    tbl.add_row("ear_side", ", ".join(f"{k}: {v}" for k, v in ear_c.most_common()))
    tbl.add_row("sensuality_tier", ", ".join(f"{k}: {v}" for k, v in sens_c.most_common()))
    tbl.add_row("speed", ", ".join(f"{k}: {v}" for k, v in spd_c.most_common()))
    tbl.add_row("wetness", ", ".join(f"{k}: {v}" for k, v in wet_c.most_common()))
    console.print(tbl)

    return {
        "total_clips": len(final_records),
        "total_hours": round(total_hours, 3),
        "long_windows": long_window_count,
        "dual_pairs": dual_count,
        "sensuality_counts": dict(sens_c),
        "ear_counts": dict(ear_c),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="合併 CJK Whisper 精篩與組裝純舔耳 v3 訓練資料集")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_m = sub.add_parser("merge-whisper", help="非破壞性合併 CJK Whisper 精篩結果")
    p_m.add_argument("--audit-jsonl", default="data/whisper_audit_r2_cjk.jsonl")
    p_m.add_argument("--round-feats", default="data/master_library/round2/acoustic_features.jsonl")
    p_m.add_argument("--unified-index", default="data/master_library/unified_master_index.jsonl")

    p_b = sub.add_parser("build-lick-v3", help="建置高純度跨創作者多等級舔耳訓練集 dataset_v3_lick_train")
    p_b.add_argument("--unified-index", default="data/master_library/unified_master_index.jsonl")
    p_b.add_argument("--r1-clips", default="data/master_library/raw_clips")
    p_b.add_argument("--r2-clips", default="data/master_library/round2/raw_clips")
    p_b.add_argument("--out-dir", default="data/dataset_v3_lick_train")
    p_b.add_argument("--config", default="config.yaml")
    p_b.add_argument("--max-noise-floor-db", type=float, default=-44.0)
    p_b.add_argument("--target-dual-pairs", type=int, default=180)

    args = parser.parse_args()
    if args.cmd == "merge-whisper":
        run_merge_whisper(
            audit_jsonl=Path(args.audit_jsonl),
            round_feats_jsonl=Path(args.round_feats),
            unified_index_jsonl=Path(args.unified_index),
        )
    elif args.cmd == "build-lick-v3":
        run_build_lick_v3(
            unified_index=Path(args.unified_index),
            r1_clips_dir=Path(args.r1_clips),
            r2_clips_dir=Path(args.r2_clips),
            out_dir=Path(args.out_dir),
            config_path=args.config,
            max_noise_floor_db=args.max_noise_floor_db,
            target_dual_pairs=args.target_dual_pairs,
        )


if __name__ == "__main__":
    main()
