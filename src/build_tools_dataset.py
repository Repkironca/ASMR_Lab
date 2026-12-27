"""Build clean, uncontaminated specialist tools dataset (rapid ear rubbing + single-ear cotton swab)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from rich.console import Console
from scipy.signal import butter, sosfiltfilt

from .analyze_style_refs import apply_hpf, extended_style_metrics
from .build_style_A_dataset import audit_zero_speech_two_stage
from .build_v7_pure_deep10 import _iter_span_windows_sequential, _resample_44k, _resolve_entry_path
from .segment_tagger import _apply_edge_fade
from .speech_filter import _compute_noise_floor_db

console = Console()

TOOL_PROMPTS: dict[tuple[str, str], str] = {
    ("rapid_ear_rub", "dual"): (
        "tool_rapid_rub binaural close-up ASMR, fast rhythmic energetic ear rubbing "
        "and brisk binaural ear massage friction, both ears simultaneously"
    ),
    ("rapid_ear_rub", "left_ear"): (
        "tool_rapid_rub binaural close-up ASMR, fast rhythmic energetic ear rubbing "
        "and brisk ear massage friction, left ear only"
    ),
    ("rapid_ear_rub", "right_ear"): (
        "tool_rapid_rub binaural close-up ASMR, fast rhythmic energetic ear rubbing "
        "and brisk ear massage friction, right ear only"
    ),
    ("cotton_swab", "left_ear"): (
        "tool_cotton_swab binaural close-up ASMR, gentle dry fluffy cotton swab ear cleaning "
        "brushing inside ear canal, left ear only"
    ),
    ("cotton_swab", "right_ear"): (
        "tool_cotton_swab binaural close-up ASMR, gentle dry fluffy cotton swab ear cleaning "
        "brushing inside ear canal, right ear only"
    ),
}


def _soft_normalize_broadband(
    arr_hp: np.ndarray,
    sr: int,
    ear_side: str,
    target_rms_db: float,
    f_lo: float = 60.0,
    f_hi: float = 6000.0,
    knee: float = 0.80,
    ceil: float = 0.95,
) -> np.ndarray:
    """Normalize stereo HPF'd clip using 60-6000 Hz RMS (appropriate for dry/friction tools)."""
    y = arr_hp.astype(np.float64, copy=True)
    sos = butter(4, [float(f_lo), min(float(f_hi), 0.48 * sr)], btype="bandpass", fs=sr, output="sos")
    cl = sosfiltfilt(sos, y[:, 0])
    cr = sosfiltfilt(sos, y[:, 1])
    l_rms = math.sqrt(float(np.mean(cl * cl)) + 1e-12)
    r_rms = math.sqrt(float(np.mean(cr * cr)) + 1e-12)
    ref_rms = math.sqrt(0.5 * (l_rms * l_rms + r_rms * r_rms)) if ear_side == "dual" else max(l_rms, r_rms)
    target_lin = 10.0 ** (target_rms_db / 20.0)
    gain = min(10.0 ** (16.0 / 20.0), max(10.0 ** (-16.0 / 20.0), target_lin / max(ref_rms, 1e-9)))
    y *= gain

    pk = np.maximum(np.abs(y[:, 0]), np.abs(y[:, 1]))
    over = pk > knee
    if np.any(over):
        hr = ceil - knee
        tgt = knee + hr * np.tanh((pk[over] - knee) / max(hr, 1e-6))
        g = np.ones(y.shape[0], dtype=np.float64)
        g[over] = tgt / np.maximum(pk[over], 1e-9)
        y *= g[:, None]
    return np.clip(y, -ceil, ceil).astype(np.float32)


def _crossfade_concat(segments: list[np.ndarray], sr: int, fade_ms: float = 180.0, target_sec: float = 38.0) -> np.ndarray:
    if not segments:
        return np.zeros((0, 2), dtype=np.float32)
    xf = max(16, int(round(fade_ms * 0.001 * sr)))
    out = segments[0].astype(np.float32, copy=True)
    for nxt in segments[1:]:
        n_xf = min(xf, out.shape[0] // 4, nxt.shape[0] // 4)
        if n_xf <= 1:
            out = np.concatenate([out, nxt], axis=0)
        else:
            theta = np.linspace(0.0, 0.5 * math.pi, n_xf, dtype=np.float32)[:, None]
            blend = out[-n_xf:] * np.cos(theta) + nxt[:n_xf] * np.sin(theta)
            out = np.concatenate([out[:-n_xf], blend, nxt[n_xf:]], axis=0)
    target_n = int(round(target_sec * sr))
    if out.shape[0] > target_n:
        out = out[:target_n]
    return out


def _make_room_floor(n_samples: int, sr: int, level_db: float, rng: np.random.Generator) -> np.ndarray:
    noise = rng.standard_normal(n_samples).astype(np.float64)
    sos = butter(3, [80.0, min(6000.0, 0.45 * sr)], btype="bandpass", fs=sr, output="sos")
    filt = sosfiltfilt(sos, noise)
    rms = math.sqrt(float(np.mean(filt * filt)) + 1e-12)
    target = 10.0 ** (level_db / 20.0)
    return (filt * (target / max(rms, 1e-9))).astype(np.float32)


def _resolve_clip_path(rel_name: str, roots: list[Path]) -> Path | None:
    for rt in roots:
        cand = rt / rel_name
        if cand.exists():
            return cand
    return None


def _audit_zero_speech_all_ch(
    items: list[tuple[np.ndarray, int, dict[str, Any]]],
    model_name: str = "large-v3-turbo",
) -> tuple[list[tuple[np.ndarray, int, dict[str, Any]]], int]:
    """Strict Whisper zero-speech check on left, right, and stereo mix channels."""
    from .transcribe_asmr import _condition_for_whisper, load_whisper_model

    model, info = load_whisper_model(model_name=model_name, device="auto", compute_type="auto")
    console.print(f"[cyan]Tools Whisper 零人聲稽核（{len(items)} 段，後端 {info}）...[/cyan]")

    clean: list[tuple[np.ndarray, int, dict[str, Any]]] = []
    dropped = 0
    en_breath = {"oh", "ah", "uh", "um", "mm", "hmm", "aah", "ooh", "shh", "hh", "ha", "haa"}

    for idx, (arr, sr, rec) in enumerate(items, start=1):
        l_ch = arr[:, 0]
        r_ch = arr[:, 1]
        l_rms = float(np.sqrt(np.mean(l_ch * l_ch) + 1e-12))
        r_rms = float(np.sqrt(np.mean(r_ch * r_ch) + 1e-12))
        probes: list[np.ndarray] = []
        if rec.get("ear_side") == "left_ear":
            probes.append(l_ch)
            if r_rms > 10.0 ** (-42.0 / 20.0):
                probes.append(r_ch)
        elif rec.get("ear_side") == "right_ear":
            probes.append(r_ch)
            if l_rms > 10.0 ** (-42.0 / 20.0):
                probes.append(l_ch)
        else:
            probes.extend([l_ch, r_ch, 0.5 * (l_ch + r_ch)])

        has_speech = False
        reason = ""
        for ch in probes:
            sig_16 = resample_poly(ch, 160, 441).astype(np.float32) if sr == 44100 else ch.astype(np.float32)
            sub_spans = [sig_16[: 30 * 16000]]
            if len(sig_16) > 32 * 16000:
                sub_spans.append(sig_16[-16 * 16000 :])
            for sub in sub_spans:
                sub_c = _condition_for_whisper(sub, 16000)
                it, _ = model.transcribe(
                    sub_c,
                    language=None,
                    beam_size=1,
                    temperature=0.0,
                    condition_on_previous_text=False,
                    vad_filter=False,
                    no_speech_threshold=0.72,
                    log_prob_threshold=-1.05,
                )
                for seg in it:
                    txt = str(getattr(seg, "text", "") or "").strip()
                    nsp = float(getattr(seg, "no_speech_prob", 1.0))
                    lp = float(getattr(seg, "avg_logprob", -5.0))
                    cr = float(getattr(seg, "compression_ratio", 1.0))
                    if not txt or len(txt) < 2:
                        continue
                    if any(b.lower() in txt.lower() for b in _WHISPER_BOILERPLATE):
                        continue
                    if cr >= 2.0 or nsp >= 0.72 or lp < -1.05:
                        continue
                    clean_w = "".join(c for c in txt if c.isalnum())
                    if len(clean_w) < 2:
                        continue
                    if len(clean_w) >= 4 and len(set(clean_w)) <= 3:
                        continue
                    if txt.lower().strip(" .!,?~") in en_breath:
                        continue
                    has_speech = True
                    reason = txt[:40]
                    break
                if has_speech:
                    break
            if has_speech:
                break

        if has_speech:
            dropped += 1
            rec["drop_reason"] = reason
        else:
            clean.append((arr, sr, rec))
        if idx % 20 == 0 or idx == len(items):
            console.print(f"  稽核進度 {idx}/{len(items)} | 通過={len(clean)} | 剔除含語音={dropped}")
    return clean, dropped


def _collect_audio_chapters(
    entry: dict[str, Any],
    rng: random.Random,
) -> list[tuple[np.ndarray, int, dict[str, Any]]]:
    audio_path = _resolve_entry_path(str(entry["path"]))
    if not audio_path.exists():
        console.print(f"[red]找不到來源音檔：{entry['path']}[/red]")
        return []
    info = sf.info(str(audio_path))
    if info.channels < 2:
        return []
    sr = int(info.samplerate)
    role = str(entry["role"])
    tag = str(entry.get("tag", "src"))
    win_sec = float(entry.get("win_sec", 38.0))
    stride_sec = float(entry.get("stride_sec", 12.0))
    max_wins = int(entry.get("max_windows", 40))
    target_rms_db = float(entry.get("target_rms_db", -20.0))
    min_active = float(entry.get("min_active_frac", 0.50))
    min_flatness = float(entry.get("min_spec_flatness", 0.0))
    max_ild_dual = float(entry.get("max_ild_dual_db", 6.0))
    allow_single = bool(entry.get("allow_single_ear", False))
    min_single_ild = float(entry.get("min_single_ild_db", 8.0))
    hpf_hz = float(entry.get("hpf_hz", 48.0))
    pad_short_chapters = bool(entry.get("pad_short_chapters", False))
    chapters = entry.get("chapters")

    # If a chapter is slightly shorter than win_sec, allow reading full chapter and lightly ignoring
    kept: list[tuple[np.ndarray, int, dict[str, Any]]] = []
    scanned = 0
    for t0, seg_raw in _iter_span_windows_sequential(audio_path, sr, chapters, float(info.duration), win_sec, stride_sec):
        scanned += 1
        seg_44, use_sr = _resample_44k(seg_raw, sr)
        m_pre = extended_style_metrics(seg_44, use_sr, hpf_hz=hpf_hz)
        if m_pre["active_frac"] < min_active:
            continue
        if m_pre["spec_flatness_1k_8k"] < min_flatness:
            continue
        if m_pre["rms_db"] < float(entry.get("min_rms_db", -46.0)):
            continue

        abs_ild = abs(m_pre["ild_db"])
        if role == "rapid_ear_rub":
            if abs_ild <= max_ild_dual and m_pre["left_db"] >= -45.0 and m_pre["right_db"] >= -45.0:
                ear_side = "dual"
            elif allow_single and abs_ild >= min_single_ild:
                ear_side = "left_ear" if m_pre["ild_db"] > 0 else "right_ear"
            else:
                continue
        else:
            if abs_ild < min_single_ild:
                continue
            ear_side = "left_ear" if m_pre["ild_db"] > 0 else "right_ear"

        y_hp = apply_hpf(seg_44, use_sr, cutoff_hz=hpf_hz, order=4)
        y_norm = _soft_normalize_broadband(y_hp, use_sr, ear_side, target_rms_db=target_rms_db)
        y_norm = _apply_edge_fade(y_norm, use_sr, fade_ms=25.0)
        m_post = extended_style_metrics(y_norm, use_sr, hpf_hz=hpf_hz)
        h = hashlib.sha1(f"{audio_path.as_posix()}_{t0:.1f}_{role}".encode("utf-8")).hexdigest()[:8]
        out_name = f"tool_{role}_{ear_side}_{tag}_{h}.flac"
        rec: dict[str, Any] = {
            "file_name": f"clips/{out_name}",
            "role": role,
            "ear_side": ear_side,
            "source_tag": tag,
            "source_lang": entry.get("language"),
            "source_file": audio_path.name,
            "source_start_sec": round(float(t0), 2),
            "duration_sec": round(y_norm.shape[0] / use_sr, 3),
            "prompt": TOOL_PROMPTS[(role, ear_side)],
            "noise_floor_db": _compute_noise_floor_db(y_norm, use_sr),
            **m_post,
        }
        kept.append((y_norm, use_sr, rec))

    if pad_short_chapters and chapters and len(kept) < max_wins:
        # Unused placeholder flag for future extension
        pass

    rng.shuffle(kept)
    kept = kept[:max_wins]
    console.print(f"  [{tag} | {role}] 掃描 {scanned} 段 -> 保留 {len(kept)} 段")
    return kept


def _collect_master_index_stitch(
    entry: dict[str, Any],
    rng: random.Random,
    np_rng: np.random.Generator,
) -> list[tuple[np.ndarray, int, dict[str, Any]]]:
    idx_path = Path(entry["index_path"])
    roots = [Path(p) for p in entry.get("clip_roots", [])]
    clusters = set(entry.get("cluster_ids", []))
    role = str(entry["role"])
    tag = str(entry.get("tag", role))
    target_sec = float(entry.get("target_sec", 38.0))
    max_wins = int(entry.get("max_windows", 40))
    target_rms_db = float(entry.get("target_rms_db", -20.0 if role == "rapid_ear_rub" else -24.5))
    allow_asym_recovery = bool(entry.get("allow_asym_recovery", False))
    max_clean_vad = float(entry.get("max_clean_vad", 0.02))
    min_single_ild = float(entry.get("min_single_ild_db", 8.0))
    max_dual_ild = float(entry.get("max_dual_ild_db", 6.5))
    hpf_hz = float(entry.get("hpf_hz", 48.0))
    room_floor_db = float(entry.get("muted_room_floor_db", -58.0))
    fade_ms = float(entry.get("stitch_fade_ms", 180.0))

    rows = [json.loads(l) for l in idx_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    buckets: dict[tuple[str, str], list[tuple[Path, dict[str, Any], str]]] = defaultdict(list)

    for r in rows:
        if r.get("cluster_id") not in clusters:
            continue
        p = _resolve_clip_path(str(r.get("file_name", "")), roots)
        if p is None:
            continue
        vs = str(r.get("vocal_side", "both"))
        wflag = bool(r.get("whisper_flagged", False))
        src_key = str(r.get("source_file", "unknown"))

        if role == "rapid_ear_rub":
            if vs != "none" or wflag:
                continue
            if abs(float(r.get("ild_mean_db", 99.0))) > max_dual_ild:
                continue
            buckets[(src_key, "dual")].append((p, r, "native"))
        else:  # cotton_swab (single ear only!)
            if vs == "none" and not wflag:
                ild = float(r.get("ild_mean_db", 0.0))
                if abs(ild) < min_single_ild:
                    continue
                side = "left_ear" if ild > 0 else "right_ear"
                buckets[(src_key, side)].append((p, r, "native"))
            elif allow_asym_recovery and vs in ("left", "right"):
                clean_side_key = "right" if vs == "left" else "left"
                vad_clean = float(r.get(f"vad_{clean_side_key}_ratio", 1.0))
                if vad_clean > max_clean_vad:
                    continue
                # Ensure the clean ear actually contains audible swab energy
                clean_pk = float(r.get(f"{clean_side_key}_peak_db", -99.0))
                if clean_pk < -42.0:
                    continue
                ear_side = f"{clean_side_key}_ear"
                buckets[(src_key, ear_side)].append((p, r, f"asym_{clean_side_key}"))

    kept: list[tuple[np.ndarray, int, dict[str, Any]]] = []
    # Build stitched clips per (source, ear_side) bucket
    bucket_keys = sorted(buckets.keys())
    rng.shuffle(bucket_keys)

    def _build_from_list(cands: list[tuple[Path, dict[str, Any], str]], ear_side: str, src_key: str) -> list[tuple[np.ndarray, int, dict[str, Any]]]:
        # Sort by source_start_sec for natural continuity, then group chunks cleanly
        cands_sorted = sorted(cands, key=lambda x: float(x[1].get("source_start_sec", 0.0)))
        out_here: list[tuple[np.ndarray, int, dict[str, Any]]] = []
        used: list[tuple[Path, dict[str, Any], str]] = []
        total_dur = 0.0
        for item in cands_sorted:
            used.append(item)
            total_dur += float(item[1].get("duration_sec", 12.0))
            if total_dur >= target_sec + 1.5 or (len(used) >= 4 and total_dur >= target_sec - 2.0):
                segs: list[np.ndarray] = []
                sr_use = 44100
                for cp, cr, mode in used:
                    arr, sr = sf.read(str(cp), dtype="float32", always_2d=True)
                    if arr.shape[1] < 2:
                        continue
                    arr, sr_use = _resample_44k(arr[:, :2], sr)
                    arr_hp = apply_hpf(arr, sr_use, cutoff_hz=hpf_hz, order=4).astype(np.float32)
                    if mode == "asym_left":
                        fl = _make_room_floor(arr_hp.shape[0], sr_use, room_floor_db, np_rng)
                        arr_hp = np.stack([arr_hp[:, 0], fl], axis=1)
                    elif mode == "asym_right":
                        fl = _make_room_floor(arr_hp.shape[0], sr_use, room_floor_db, np_rng)
                        arr_hp = np.stack([fl, arr_hp[:, 1]], axis=1)
                    segs.append(arr_hp)
                if segs:
                    stitched = _crossfade_concat(segs, sr_use, fade_ms=fade_ms, target_sec=target_sec)
                    if stitched.shape[0] >= int((target_sec - 6.0) * sr_use):
                        m_pre = extended_style_metrics(stitched, sr_use, hpf_hz=hpf_hz)
                        ok_spatial = (
                            (role == "rapid_ear_rub" and abs(m_pre["ild_db"]) <= max_dual_ild + 1.0)
                            or (role == "cotton_swab" and abs(m_pre["ild_db"]) >= 10.0)
                        )
                        min_act = 0.35 if role == "rapid_ear_rub" else 0.08
                        if ok_spatial and m_pre["active_frac"] >= min_act:
                            y_norm = _soft_normalize_broadband(stitched, sr_use, ear_side, target_rms_db=target_rms_db)
                            y_norm = _apply_edge_fade(y_norm, sr_use, fade_ms=25.0)
                            m_post = extended_style_metrics(y_norm, sr_use, hpf_hz=hpf_hz)
                            # Re-verify ear_side polarity after normalization
                            actual_side = ear_side
                            if role == "cotton_swab":
                                actual_side = "left_ear" if m_post["ild_db"] > 0 else "right_ear"
                            modes_used = sorted({u[2] for u in used})
                            h_in = f"{src_key}_{used[0][0].name}_{role}_{actual_side}"
                            h = hashlib.sha1(h_in.encode("utf-8")).hexdigest()[:8]
                            out_name = f"tool_{role}_{actual_side}_{tag}_{h}.flac"
                            rec: dict[str, Any] = {
                                "file_name": f"clips/{out_name}",
                                "role": role,
                                "ear_side": actual_side,
                                "source_tag": tag,
                                "source_lang": entry.get("language"),
                                "source_file": src_key,
                                "source_start_sec": round(float(used[0][1].get("source_start_sec", 0.0)), 2),
                                "stitched_count": len(used),
                                "recovery_modes": modes_used,
                                "duration_sec": round(y_norm.shape[0] / sr_use, 3),
                                "prompt": TOOL_PROMPTS[(role, actual_side)],
                                "noise_floor_db": _compute_noise_floor_db(y_norm, sr_use),
                                **m_post,
                            }
                            out_here.append((y_norm, sr_use, rec))
                used = []
                total_dur = 0.0
        return out_here

    for sk, side in bucket_keys:
        kept.extend(_build_from_list(buckets[(sk, side)], side, sk))

    # Balance left/right if cotton_swab
    if role == "cotton_swab":
        ls = [x for x in kept if x[2]["ear_side"] == "left_ear"]
        rs = [x for x in kept if x[2]["ear_side"] == "right_ear"]
        rng.shuffle(ls)
        rng.shuffle(rs)
        merged: list[tuple[np.ndarray, int, dict[str, Any]]] = []
        li = ri = 0
        while len(merged) < max_wins and (li < len(ls) or ri < len(rs)):
            if li < len(ls):
                merged.append(ls[li]); li += 1
            if len(merged) < max_wins and ri < len(rs):
                merged.append(rs[ri]); ri += 1
        kept = merged
    else:
        rng.shuffle(kept)
        kept = kept[:max_wins]

    console.print(
        f"  [{tag} | {role}] master_index 拼接完成：保留 {len(kept)} 段 "
        f"(ear={dict(Counter(x[2]['ear_side'] for x in kept))})"
    )
    return kept


def build_tools_dataset(
    spec_json: Path,
    out_dir: Path,
    audit_speech: bool = True,
    whisper_model: str = "large-v3-turbo",
    seed: int = 42,
) -> dict[str, Any]:
    spec = json.loads(spec_json.read_text(encoding="utf-8"))
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    clips_dir = out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    for old in clips_dir.glob("*.flac"):
        old.unlink(missing_ok=True)

    all_items: list[tuple[np.ndarray, int, dict[str, Any]]] = []
    for entry in spec.get("sources", []):
        kind = str(entry.get("kind", "audio_chapters"))
        if kind == "audio_chapters":
            all_items.extend(_collect_audio_chapters(entry, rng))
        elif kind == "master_index_stitch":
            all_items.extend(_collect_master_index_stitch(entry, rng, np_rng))
        else:
            raise ValueError(f"Unknown tool source kind: {kind}")

    dropped_speech = 0
    if audit_speech and all_items:
        all_items, dropped_speech = audit_zero_speech_two_stage(all_items, model_name=whisper_model, label="Tools")

    # Cap per role after Whisper audit if requested
    role_caps = spec.get("role_caps", {})
    if role_caps:
        by_role: dict[str, list[tuple[np.ndarray, int, dict[str, Any]]]] = defaultdict(list)
        for it in all_items:
            by_role[it[2]["role"]].append(it)
        capped: list[tuple[np.ndarray, int, dict[str, Any]]] = []
        for rname, lst in by_role.items():
            cap = int(role_caps.get(rname, len(lst)))
            rng.shuffle(lst)
            capped.extend(lst[:cap])
        all_items = capped

    lines: list[str] = []
    for arr, sr, rec in all_items:
        sf.write(str(out_dir / rec["file_name"]), arr, sr, subtype="PCM_16", format="FLAC")
        lines.append(json.dumps(rec, ensure_ascii=False))
    (out_dir / "metadata.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    recs = [r for _, _, r in all_items]
    summary: dict[str, Any] = {
        "total_clips": len(recs),
        "total_hours": round(sum(r["duration_sec"] for r in recs) / 3600.0, 3),
        "dropped_whisper_speech": dropped_speech,
        "role_counts": dict(Counter(r["role"] for r in recs)),
        "ear_counts": dict(Counter(r["ear_side"] for r in recs)),
        "source_counts": dict(Counter(r["source_tag"] for r in recs)),
        "unique_prompts": len({r["prompt"] for r in recs}),
        "prompts": sorted({r["prompt"] for r in recs}),
    }
    (out_dir / "tools_v1_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    console.print(f"[green]Tools 資料集完成：{json.dumps(summary, ensure_ascii=False, indent=2)}[/green]")
    return summary


def purify_existing_tools(
    spec_json: Path,
    out_dir: Path,
    whisper_model: str = "large-v3-turbo",
) -> dict[str, Any]:
    """Re-audit existing tools dataset clips in-place with updated 2-stage unvoiced-whisper purifier."""
    spec = json.loads(spec_json.read_text(encoding="utf-8"))
    tag_lang = {str(e.get("tag", "")): e.get("language") for e in spec.get("sources", [])}
    meta_path = out_dir / "metadata.jsonl"
    old_records = [json.loads(l) for l in meta_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    items: list[tuple[np.ndarray, int, dict[str, Any]]] = []
    for rec in old_records:
        fp = out_dir / rec["file_name"]
        if not fp.exists():
            continue
        if rec.get("source_tag") in tag_lang:
            rec["source_lang"] = tag_lang[rec["source_tag"]]
        arr, sr = sf.read(str(fp), dtype="float32", always_2d=True)
        items.append((arr[:, :2], sr, rec))

    kept, dropped = audit_zero_speech_two_stage(items, model_name=whisper_model, label="Tools Purify")
    kept_names = {r["file_name"] for _, _, r in kept}
    for _, _, r in items:
        if r["file_name"] not in kept_names:
            (out_dir / r["file_name"]).unlink(missing_ok=True)
            console.print(f"  [yellow]剔除 {r['file_name']} -> {r.get('drop_reason', '')}[/yellow]")

    lines = [json.dumps(r, ensure_ascii=False) for _, _, r in kept]
    meta_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    recs = [r for _, _, r in kept]
    summary: dict[str, Any] = {
        "total_clips": len(recs),
        "total_hours": round(sum(r["duration_sec"] for r in recs) / 3600.0, 3),
        "purify_dropped": dropped,
        "role_counts": dict(Counter(r["role"] for r in recs)),
        "ear_counts": dict(Counter(r["ear_side"] for r in recs)),
        "source_counts": dict(Counter(r["source_tag"] for r in recs)),
        "unique_prompts": len({r["prompt"] for r in recs}),
        "prompts": sorted({r["prompt"] for r in recs}),
    }
    (out_dir / "tools_v1_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    console.print(f"[green]Tools 原地淨化完成：{json.dumps(summary, ensure_ascii=False, indent=2)}[/green]")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build specialist rapid ear rubbing + single-ear cotton swab dataset.")
    parser.add_argument("--spec-json", required=True)
    parser.add_argument("--out-dir", default="data/dataset_tools_v1")
    parser.add_argument("--whisper-model", default="large-v3-turbo")
    parser.add_argument("--no-speech-audit", action="store_true")
    parser.add_argument("--purify-existing", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.purify_existing:
        purify_existing_tools(
            spec_json=Path(args.spec_json),
            out_dir=Path(args.out_dir),
            whisper_model=args.whisper_model,
        )
        return
    build_tools_dataset(
        spec_json=Path(args.spec_json),
        out_dir=Path(args.out_dir),
        audit_speech=not args.no_speech_audit,
        whisper_model=args.whisper_model,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
