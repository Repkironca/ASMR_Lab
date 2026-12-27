"""Build Style A pure licking + natural sensual breathing dataset (4 modes x 3 ear placements = 12 prompts)."""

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
from scipy.signal import resample_poly, welch

from .analyze_style_refs import apply_hpf, extended_style_metrics
from .build_v7_pure_deep10 import (
    _iter_span_windows_sequential,
    _resample_44k,
    _resolve_entry_path,
    _soft_normalize_clip,
)
from .segment_tagger import _apply_edge_fade
from .speech_filter import _WHISPER_BOILERPLATE, _compute_noise_floor_db

console = Console()

EAR_PHRASES: dict[str, str] = {
    "left_ear": "left ear only",
    "right_ear": "right ear only",
    "dual": "both ears simultaneously",
}

STYLE_A_MODES: tuple[str, ...] = ("mid_wet_breath", "suction_kiss", "fast_flick", "deep_wave_80")

STYLE_A_PROMPTS: dict[tuple[str, str], str] = {
    ("mid_wet_breath", ear): (
        "style_A binaural close-up ASMR, sensual slow to medium wet ear licking "
        f"with soft warm breathing pauses and gentle exhales, {ep}"
    )
    for ear, ep in EAR_PHRASES.items()
} | {
    ("suction_kiss", ear): (
        "style_A binaural close-up ASMR, erotic close ear-canal tongue suction "
        f"and wet sealing lip-licking pulls with subtle breathing, {ep}"
    )
    for ear, ep in EAR_PHRASES.items()
} | {
    ("fast_flick", ear): (
        "style_A binaural close-up ASMR, rapid agile back-and-forth wet tongue flicking "
        f"and fast teasing ear licking with brief breath catches, {ep}"
    )
    for ear, ep in EAR_PHRASES.items()
} | {
    ("deep_wave_80", ear): (
        "style_A binaural close-up ASMR, intense deep wet ear-canal licking "
        f"and churning pressure waves with natural breathing recovery, {ep}"
    )
    for ear, ep in EAR_PHRASES.items()
}

DEFAULT_TARGET_RMS_DB: dict[str, float] = {
    "mid_wet_breath": -21.0,
    "suction_kiss": -18.5,
    "fast_flick": -18.0,
    "deep_wave_80": -17.0,
}


def _classify_style_A_mode(
    m: dict[str, Any],
    clf_cfg: dict[str, Any],
    allowed_modes: set[str] | None = None,
) -> str | None:
    """Classify a 48Hz-HPF'd licking window into one of 4 Style A modes using calibrated thresholds/centroids."""
    allowed = allowed_modes or set(STYLE_A_MODES)

    # Reject dry broadband rubbing/swab/hiss contamination
    max_flat = float(clf_cfg.get("max_spec_flatness_1k_8k", 0.35))
    if m["spec_flatness_1k_8k"] > max_flat:
        return None
    min_b60 = float(clf_cfg.get("min_b_60_250_db", -31.0))
    if m["b_60_250_db"] < min_b60:
        return None
    min_b250 = float(clf_cfg.get("min_b_250_1k_db", -38.0))
    if m["b_250_1k_db"] < min_b250:
        return None

    # Optional centroid distance scoring if configured explicitly from reference audit
    centroids = clf_cfg.get("centroids")
    scales = clf_cfg.get("scales")
    if centroids and scales:
        best_mode: str | None = None
        best_dist = float("inf")
        for mode_name, target in centroids.items():
            if mode_name not in allowed:
                continue
            d2 = 0.0
            n_f = 0
            for feat, tval in target.items():
                sc = float(scales.get(feat, 1.0))
                if sc <= 1e-9 or feat not in m:
                    continue
                diff = (float(m[feat]) - float(tval)) / sc
                d2 += diff * diff
                n_f += 1
            if n_f > 0:
                dist = math.sqrt(d2 / n_f)
                if dist < best_dist:
                    best_dist = dist
                    best_mode = mode_name
        max_dist = float(clf_cfg.get("max_centroid_dist", 3.5))
        if best_mode is not None and best_dist <= max_dist:
            return best_mode
        return None

    # Rule-based fallback thresholds (calibrated via spec_json["classifier"]["rules"])
    rules = clf_cfg.get("rules", {})
    ff_mod = float(rules.get("fast_flick_min_mod_rate_hz", 2.8))
    ff_hfon = float(rules.get("fast_flick_min_hf_onsets", 14.0))
    dp_b60 = float(rules.get("deep_min_b_60_250_db", -21.5))
    dp_cs = float(rules.get("deep_min_canal_vs_surf_db", 10.5))
    sc_b60 = float(rules.get("suction_min_b_60_250_db", -23.5))
    sc_swing = float(rules.get("suction_min_swing_db", 10.0))
    mb_pause = float(rules.get("breath_min_pause_ratio", 0.08))

    if (
        "fast_flick" in allowed
        and (m["mod_rate_hz"] >= ff_mod or m["mod_high_ratio"] >= float(rules.get("fast_flick_min_mod_high_ratio", 0.42)))
        and m["hf_onsets_per_10s"] >= ff_hfon
    ):
        return "fast_flick"
    if (
        "deep_wave_80" in allowed
        and m["b_60_250_db"] >= dp_b60
        and m["canal_vs_surf_db"] >= dp_cs
        and m["bursts_per_10s"] >= float(rules.get("deep_min_bursts", 5.0))
    ):
        return "deep_wave_80"
    if (
        "suction_kiss" in allowed
        and m["b_60_250_db"] >= sc_b60
        and m["swing_60_250_db"] >= sc_swing
    ):
        return "suction_kiss"
    if "mid_wet_breath" in allowed and m["dom_pause_ratio"] >= mb_pause:
        return "mid_wet_breath"
    if "mid_wet_breath" in allowed:
        return "mid_wet_breath"
    return None


def _filter_tonal_moaning_all_modes(
    items: list[tuple[np.ndarray, int, dict[str, Any]]],
    max_harmonic_ratio: float = 0.78,
    max_tonal_frac: float = 0.40,
) -> tuple[list[tuple[np.ndarray, int, dict[str, Any]]], int]:
    """Reject sustained voiced humming/moaning (350-1600 Hz narrowband peaks) across ALL Style A modes."""
    kept: list[tuple[np.ndarray, int, dict[str, Any]]] = []
    dropped = 0
    for arr, sr, rec in items:
        dom = arr[:, 0] if rec["left_db"] >= rec["right_db"] else arr[:, 1]
        hop = max(int(round(0.25 * sr)), 1)
        n_win = len(dom) // hop
        if n_win < 4:
            kept.append((arr, sr, rec))
            continue
        tonal_hits = 0
        checked = 0
        for wi in range(0, n_win, 2):
            seg = dom[wi * hop : (wi + 1) * hop].astype(np.float64)
            freqs, pxx = welch(seg, fs=sr, nperseg=min(2048, len(seg)))
            mask = (freqs >= 350.0) & (freqs <= 1600.0)
            band = pxx[mask]
            if float(np.sum(band)) < 1e-8:
                continue
            checked += 1
            if float(np.max(band) / (np.sum(band) + 1e-18)) > max_harmonic_ratio:
                tonal_hits += 1
        frac = tonal_hits / max(checked, 1)
        rec["mid_tonal_frac"] = round(frac, 3)
        if checked >= 8 and frac > max_tonal_frac:
            dropped += 1
            continue
        kept.append((arr, sr, rec))
    console.print(f"  人聲嗡鳴/嬌喘音高篩檢：保留 {len(kept)} 段，剔除 {dropped} 段")
    return kept, dropped


EXTRA_HALLUCINATION_BOILERPLATE: tuple[str, ...] = (
    "thank you",
    "thanks for watching",
    "i'm going to go to the next video",
    "i'm not sure how to do this",
    "continuing",
    "продолжение следует",
    "구독과 좋아요",
    "영상에서 만나요",
    "치즈가 너무 좋아요",
    "너무 맛있",
    "訂閱",
    "按讚",
    "おやすみなさい",
    "お疲れ様",
    "お疲れさま",
    "ありがとうございます",
)

SHORT_BREATH_INTERJECTIONS: frozenset[str] = frozenset(
    {
        "oh", "ah", "uh", "um", "mm", "hmm", "aah", "ooh", "shh", "hh",
        "ha", "haa", "phew", "嗯", "啊", "哈", "呼", "唔", "唔嗯",
        "嘶", "咕", "噗",
        "はぁ", "はぁー", "はー", "ふー", "ふぅ", "ふぅー",
        "ん", "んっ", "んー", "あっ", "あー", "ああ",
        "うっ", "うー", "はっ", "ちゅ", "ちゅっ", "ぺろ",
    }
)


def audit_zero_speech_two_stage(
    items: list[tuple[np.ndarray, int, dict[str, Any]]],
    model_name: str = "large-v3-turbo",
    vad_prob_thr: float = 0.35,
    max_vad_contig_ms: float = 350.0,
    max_vad_ratio: float = 0.03,
    label: str = "Style A",
) -> tuple[list[tuple[np.ndarray, int, dict[str, Any]]], int]:
    """2-stage zero-speech audit: Silero VAD + active-ear vad_filter=False Whisper (catches unvoiced whispers)."""
    from silero_vad_lite import SileroVAD

    from .speech_filter import _score_audio_array_speech
    from .transcribe_asmr import load_whisper_model

    vad = SileroVAD(16000)
    console.print(f"[cyan]{label} Stage-1 Silero VAD 篩檢（{len(items)} 段）...[/cyan]")
    vad_passed: list[tuple[np.ndarray, int, dict[str, Any]]] = []
    dropped_vad = 0
    for arr, sr, rec in items:
        ear_side = str(rec.get("ear_side", "dual"))
        if ear_side == "left_ear":
            probe_arr = arr[:, :1]
        elif ear_side == "right_ear":
            probe_arr = arr[:, 1:2]
        else:
            probe_arr = arr[:, :2]
        vs = _score_audio_array_speech(vad, probe_arr, sr, prob_thr=vad_prob_thr)
        rec["vad_max_prob"] = vs["max_speech_prob"]
        rec["vad_ratio"] = vs["speech_ratio"]
        rec["vad_contig_ms"] = vs["max_contiguous_speech_ms"]
        if vs["max_contiguous_speech_ms"] >= max_vad_contig_ms or vs["speech_ratio"] >= max_vad_ratio:
            dropped_vad += 1
            rec["drop_reason"] = f"vad(contig={vs['max_contiguous_speech_ms']:.0f}ms,rat={vs['speech_ratio']:.3f})"
            continue
        vad_passed.append((arr, sr, rec))

    console.print(f"  VAD 通過={len(vad_passed)}/{len(items)} | 剔除語音={dropped_vad}")
    if not vad_passed:
        return [], dropped_vad

    model, info = load_whisper_model(model_name=model_name, device="auto", compute_type="auto")
    console.print(f"[cyan]{label} Stage-2 Active-Ear Whisper(vad_filter=False) 稽核（{len(vad_passed)} 段，後端 {info}）...[/cyan]")

    bp_all = tuple(b.lower() for b in (*_WHISPER_BOILERPLATE, *EXTRA_HALLUCINATION_BOILERPLATE))
    clean: list[tuple[np.ndarray, int, dict[str, Any]]] = []
    dropped_w = 0

    for idx, (arr, sr, rec) in enumerate(vad_passed, start=1):
        l_db = 20.0 * math.log10(math.sqrt(float(np.mean(arr[:, 0] ** 2)) + 1e-12) + 1e-12)
        r_db = 20.0 * math.log10(math.sqrt(float(np.mean(arr[:, 1] ** 2)) + 1e-12) + 1e-12)
        probes: list[np.ndarray] = []
        if l_db > -44.0 and l_db >= r_db - 12.0:
            probes.append(arr[:, 0])
        if r_db > -44.0 and r_db >= l_db - 12.0:
            probes.append(arr[:, 1])

        src_lang = rec.get("source_lang") or None
        has_speech = False
        reason = ""
        for ch in probes:
            sig_16 = resample_poly(ch, 160, 441).astype(np.float32) if sr == 44100 else ch.astype(np.float32)
            pk = float(np.max(np.abs(sig_16)))
            if pk > 1e-3:
                sig_16 = (sig_16 * min(4.0, 0.70 / pk)).astype(np.float32)
            sub_spans = [sig_16[: 30 * 16000]]
            if len(sig_16) > 32 * 16000:
                sub_spans.append(sig_16[-16 * 16000 :])
            for sub in sub_spans:
                it, _ = model.transcribe(
                    sub,
                    language=src_lang,
                    beam_size=1,
                    temperature=0.0,
                    condition_on_previous_text=False,
                    vad_filter=False,
                    no_speech_threshold=0.70,
                    log_prob_threshold=-1.95,
                )
                qualifying: list[tuple[str, float]] = []
                distinct_txts: set[str] = set()
                for seg in it:
                    txt = str(getattr(seg, "text", "") or "").strip()
                    nsp = float(getattr(seg, "no_speech_prob", 1.0))
                    lp = float(getattr(seg, "avg_logprob", -5.0))
                    cr = float(getattr(seg, "compression_ratio", 1.0))
                    dur = float(getattr(seg, "end", 0.0)) - float(getattr(seg, "start", 0.0))
                    if not txt:
                        continue
                    low = txt.lower().strip(" .!,?~。，！？〜ー…")
                    if any(b in low for b in bp_all):
                        continue
                    if cr >= 1.9 or nsp >= 0.72:
                        continue
                    clean_w = "".join(c for c in txt if c.isalnum())
                    if len(clean_w) < 2:
                        continue
                    if dur >= 20.0 and len(clean_w) <= 10:
                        continue
                    if len(clean_w) >= 4 and len(set(clean_w)) <= 3:
                        continue
                    if low in SHORT_BREATH_INTERJECTIONS or clean_w.lower() in SHORT_BREATH_INTERJECTIONS:
                        continue
                    qualifying.append((txt[:40], lp))
                    distinct_txts.add(clean_w.lower())

                high_conf = [t for t, lp in qualifying if lp >= -1.35]
                soft_multi = [t for t, lp in qualifying if lp >= -1.90]
                if high_conf:
                    has_speech = True
                    reason = high_conf[0]
                    break
                if len(distinct_txts) >= 2 and len(soft_multi) >= 2:
                    has_speech = True
                    reason = f"{soft_multi[0]} / {soft_multi[1]}"[:45]
                    break
            if has_speech:
                break

        if has_speech:
            dropped_w += 1
            rec["drop_reason"] = f"whisper:{reason}"
        else:
            clean.append((arr, sr, rec))
        if idx % 25 == 0 or idx == len(vad_passed):
            console.print(f"  Whisper 稽核進度 {idx}/{len(vad_passed)} | 通過={len(clean)} | 剔除={dropped_w}")
    return clean, dropped_vad + dropped_w


def _crossfade_concat(segments: list[np.ndarray], sr: int, fade_ms: float = 180.0, target_sec: float = 38.0) -> np.ndarray:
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
    return out[:target_n] if out.shape[0] > target_n else out


def _collect_audio_source(
    entry: dict[str, Any],
    defaults: dict[str, Any],
    clf_cfg: dict[str, Any],
    mode_rms_map: dict[str, float],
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
    tag = str(entry.get("tag", "src"))
    win_sec = float(entry.get("win_sec", defaults.get("win_sec", 38.0)))
    stride_sec = float(entry.get("stride_sec", defaults.get("stride_sec", 18.0)))
    hpf_hz = float(entry.get("hpf_hz", defaults.get("hpf_hz", 48.0)))
    min_active = float(entry.get("min_active_frac", defaults.get("min_active_frac", 0.42)))
    single_ild_min = float(entry.get("single_ild_min_db", defaults.get("single_ild_min_db", 6.0)))
    single_ild_std_max = float(entry.get("single_ild_std_max_db", defaults.get("single_ild_std_max_db", 16.0)))
    dual_ild_max = float(entry.get("dual_ild_max_db", defaults.get("dual_ild_max_db", 4.5)))
    dual_ear_min_db = float(entry.get("dual_ear_min_db", defaults.get("dual_ear_min_db", -36.0)))
    allowed_modes = set(entry["allowed_modes"]) if entry.get("allowed_modes") else set(STYLE_A_MODES)
    force_mode = str(entry["force_mode"]) if entry.get("force_mode") else None
    max_per_mode = int(entry.get("max_per_mode", defaults.get("max_per_mode", 40)))
    priority = float(entry.get("priority", 1.0))
    chapters = entry.get("chapters")

    by_mode: dict[str, list[tuple[np.ndarray, int, dict[str, Any]]]] = defaultdict(list)
    scanned = 0
    for t0, seg_raw in _iter_span_windows_sequential(audio_path, sr, chapters, float(info.duration), win_sec, stride_sec):
        scanned += 1
        seg_44, use_sr = _resample_44k(seg_raw, sr)
        m_pre = extended_style_metrics(seg_44, use_sr, hpf_hz=hpf_hz)
        if m_pre["active_frac"] < min_active:
            continue
        if m_pre["rms_db"] < -46.0:
            continue

        abs_ild = abs(m_pre["ild_db"])
        if abs_ild >= single_ild_min and m_pre["ild_std_db"] <= single_ild_std_max:
            ear_side = "left_ear" if m_pre["ild_db"] > 0 else "right_ear"
        elif abs_ild <= dual_ild_max and m_pre["left_db"] >= dual_ear_min_db and m_pre["right_db"] >= dual_ear_min_db:
            ear_side = "dual"
        else:
            continue

        mode = force_mode if force_mode else _classify_style_A_mode(m_pre, clf_cfg, allowed_modes=allowed_modes)
        if mode is None or mode not in allowed_modes:
            continue

        target_rms = float(mode_rms_map.get(mode, DEFAULT_TARGET_RMS_DB[mode]))
        y_hp = apply_hpf(seg_44, use_sr, cutoff_hz=hpf_hz, order=4)
        y_norm = _soft_normalize_clip(y_hp, use_sr, ear_side, target_rms_db=target_rms)
        y_norm = _apply_edge_fade(y_norm, use_sr, fade_ms=25.0)
        m_post = extended_style_metrics(y_norm, use_sr, hpf_hz=hpf_hz)

        h = hashlib.sha1(f"{audio_path.as_posix()}_{t0:.1f}_{mode}".encode("utf-8")).hexdigest()[:8]
        out_name = f"sa_{mode}_{ear_side}_{tag}_{h}.flac"
        rec: dict[str, Any] = {
            "file_name": f"clips/{out_name}",
            "role": mode,
            "ear_side": ear_side,
            "source_tag": tag,
            "source_lang": entry.get("language"),
            "source_file": audio_path.name,
            "source_start_sec": round(float(t0), 2),
            "priority": priority,
            "duration_sec": round(y_norm.shape[0] / use_sr, 3),
            "prompt": STYLE_A_PROMPTS[(mode, ear_side)],
            "noise_floor_db": _compute_noise_floor_db(y_norm, use_sr),
            "pre_norm_b_60_250_db": m_pre["b_60_250_db"],
            "pre_norm_pause_ratio": m_pre["dom_pause_ratio"],
            "pre_norm_mod_rate_hz": m_pre["mod_rate_hz"],
            "window_kind": "source_slice",
            **m_post,
        }
        by_mode[mode].append((y_norm, use_sr, rec))

    kept: list[tuple[np.ndarray, int, dict[str, Any]]] = []
    mode_counts_str: dict[str, int] = {}
    for m_name, cands in by_mode.items():
        # Prefer balanced L/R/dual with natural diversity
        ls = [x for x in cands if x[2]["ear_side"] == "left_ear"]
        rs = [x for x in cands if x[2]["ear_side"] == "right_ear"]
        ds = [x for x in cands if x[2]["ear_side"] == "dual"]
        rng.shuffle(ls); rng.shuffle(rs); rng.shuffle(ds)
        chosen: list[tuple[np.ndarray, int, dict[str, Any]]] = []
        li = ri = di = 0
        while len(chosen) < max_per_mode and (li < len(ls) or ri < len(rs) or di < len(ds)):
            if di < len(ds):
                chosen.append(ds[di]); di += 1
            if len(chosen) < max_per_mode and li < len(ls):
                chosen.append(ls[li]); li += 1
            if len(chosen) < max_per_mode and ri < len(rs):
                chosen.append(rs[ri]); ri += 1
        mode_counts_str[m_name] = len(chosen)
        kept.extend(chosen)

    console.print(f"  [{tag}] 掃描 {scanned} 段 -> 各模式保留 {mode_counts_str}")
    return kept


def _collect_index_stitch_suction(
    entry: dict[str, Any],
    defaults: dict[str, Any],
    mode_rms_map: dict[str, float],
    rng: random.Random,
) -> list[tuple[np.ndarray, int, dict[str, Any]]]:
    idx_path = Path(entry["index_path"])
    roots = [Path(p) for p in entry.get("clip_roots", [])]
    clusters = set(entry.get("cluster_ids", ["C02"]))
    role = str(entry.get("force_mode", "suction_kiss"))
    tag = str(entry.get("tag", "c02_suction"))
    target_sec = float(entry.get("target_sec", 38.0))
    max_wins = int(entry.get("max_per_mode", 25))
    priority = float(entry.get("priority", 1.0))
    hpf_hz = float(entry.get("hpf_hz", defaults.get("hpf_hz", 48.0)))
    single_ild_min = float(entry.get("single_ild_min_db", 6.0))

    rows = [json.loads(l) for l in idx_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    buckets: dict[tuple[str, str], list[tuple[Path, dict[str, Any]]]] = defaultdict(list)
    for r in rows:
        if r.get("cluster_id") not in clusters:
            continue
        if str(r.get("vocal_side")) != "none" or bool(r.get("whisper_flagged", False)):
            continue
        p = None
        rel = str(r.get("file_name", ""))
        for rt in roots:
            cand = rt / rel
            if cand.exists():
                p = cand
                break
        if p is None:
            continue
        ild = float(r.get("ild_mean_db", 0.0))
        if abs(ild) >= single_ild_min:
            side = "left_ear" if ild > 0 else "right_ear"
        elif abs(ild) <= 4.5:
            side = "dual"
        else:
            continue
        buckets[(str(r.get("source_file", "src")), side)].append((p, r))

    kept: list[tuple[np.ndarray, int, dict[str, Any]]] = []
    for (sk, side), cands in buckets.items():
        cands.sort(key=lambda x: float(x[1].get("source_start_sec", 0.0)))
        grp: list[tuple[Path, dict[str, Any]]] = []
        tot = 0.0
        for item in cands:
            grp.append(item)
            tot += float(item[1].get("duration_sec", 10.0))
            if tot >= target_sec + 1.5 or (len(grp) >= 4 and tot >= target_sec - 2.0):
                segs = []
                sr_u = 44100
                for cp, _ in grp:
                    arr, sr = sf.read(str(cp), dtype="float32", always_2d=True)
                    if arr.shape[1] >= 2:
                        arr44, sr_u = _resample_44k(arr[:, :2], sr)
                        segs.append(apply_hpf(arr44, sr_u, cutoff_hz=hpf_hz, order=4).astype(np.float32))
                if segs:
                    st = _crossfade_concat(segs, sr_u, fade_ms=180.0, target_sec=target_sec)
                    if st.shape[0] >= int((target_sec - 6.0) * sr_u):
                        m_pre = extended_style_metrics(st, sr_u, hpf_hz=hpf_hz)
                        if m_pre["active_frac"] >= 0.42:
                            target_rms = float(mode_rms_map.get(role, DEFAULT_TARGET_RMS_DB[role]))
                            y_norm = _soft_normalize_clip(st, sr_u, side, target_rms_db=target_rms)
                            y_norm = _apply_edge_fade(y_norm, sr_u, fade_ms=25.0)
                            m_post = extended_style_metrics(y_norm, sr_u, hpf_hz=hpf_hz)
                            actual_side = side if side == "dual" else ("left_ear" if m_post["ild_db"] > 0 else "right_ear")
                            h = hashlib.sha1(f"{sk}_{grp[0][0].name}_{role}".encode("utf-8")).hexdigest()[:8]
                            out_name = f"sa_{role}_{actual_side}_{tag}_{h}.flac"
                            rec: dict[str, Any] = {
                                "file_name": f"clips/{out_name}",
                                "role": role,
                                "ear_side": actual_side,
                                "source_tag": tag,
                                "source_lang": entry.get("language"),
                                "source_file": sk,
                                "source_start_sec": round(float(grp[0][1].get("source_start_sec", 0.0)), 2),
                                "priority": priority,
                                "duration_sec": round(y_norm.shape[0] / sr_u, 3),
                                "prompt": STYLE_A_PROMPTS[(role, actual_side)],
                                "noise_floor_db": _compute_noise_floor_db(y_norm, sr_u),
                                "window_kind": "master_index_stitch",
                                **m_post,
                            }
                            kept.append((y_norm, sr_u, rec))
                grp = []
                tot = 0.0

    rng.shuffle(kept)
    kept = kept[:max_wins]
    console.print(f"  [{tag}] 拼接 {role} 保留 {len(kept)} 段")
    return kept


def _attenuate_bleed(sig: np.ndarray, atten_db: float = -10.0) -> np.ndarray:
    return (sig * (10.0 ** (atten_db / 20.0))).astype(np.float32)


def _synthesize_dual_pairs(
    items: list[tuple[np.ndarray, int, dict[str, Any]]],
    min_dual_per_mode: int,
    mode_rms_map: dict[str, float],
    rng: random.Random,
    hpf_hz: float = 48.0,
) -> list[tuple[np.ndarray, int, dict[str, Any]]]:
    """Ensure every Style A mode has >= min_dual_per_mode authentic uncorrelated binaural dual clips."""
    synth: list[tuple[np.ndarray, int, dict[str, Any]]] = []
    for mode in STYLE_A_MODES:
        native_dual = [x for x in items if x[2]["role"] == mode and x[2]["ear_side"] == "dual"]
        need = max(0, min_dual_per_mode - len(native_dual))
        if need <= 0:
            continue
        lefts = [x for x in items if x[2]["role"] == mode and x[2]["ear_side"] == "left_ear"]
        rights = [x for x in items if x[2]["role"] == mode and x[2]["ear_side"] == "right_ear"]
        if not lefts or not rights:
            continue
        pairs: list[tuple[tuple[np.ndarray, int, dict[str, Any]], tuple[np.ndarray, int, dict[str, Any]]]] = []
        for l_it in lefts:
            for r_it in rights:
                same_src = l_it[2]["source_file"] == r_it[2]["source_file"]
                dt = abs(float(l_it[2]["source_start_sec"]) - float(r_it[2]["source_start_sec"]))
                if same_src and dt < 120.0:
                    continue
                pairs.append((l_it, r_it))
        rng.shuffle(pairs)
        use_cnt: Counter[str] = Counter()
        made = 0
        for l_it, r_it in pairs:
            if made >= need:
                break
            lf, rf = l_it[2]["file_name"], r_it[2]["file_name"]
            if use_cnt[lf] >= 2 or use_cnt[rf] >= 2:
                continue
            la, lsr, lr = l_it
            ra, rsr, rr = r_it
            n_len = min(la.shape[0], ra.shape[0])
            if n_len < int(25.0 * lsr):
                continue
            # Attenuate opposite-ear bleed by -10 dB before summing independent L+R ears
            l_sig = la[:n_len, 0] + _attenuate_bleed(ra[:n_len, 0], -10.0)
            r_sig = ra[:n_len, 1] + _attenuate_bleed(la[:n_len, 1], -10.0)
            dual_arr = np.stack([l_sig, r_sig], axis=1).astype(np.float32)
            target_rms = float(mode_rms_map.get(mode, DEFAULT_TARGET_RMS_DB[mode]))
            dual_arr = _soft_normalize_clip(dual_arr, lsr, "dual", target_rms_db=target_rms)
            dual_arr = _apply_edge_fade(dual_arr, lsr, fade_ms=25.0)
            m_post = extended_style_metrics(dual_arr, lsr, hpf_hz=hpf_hz)
            if abs(m_post["ild_db"]) > 4.5:
                continue
            h = hashlib.sha1(f"dual_{lf}_{rf}".encode("utf-8")).hexdigest()[:8]
            rec: dict[str, Any] = {
                "file_name": f"clips/sa_{mode}_dual_synth_{h}.flac",
                "role": mode,
                "ear_side": "dual",
                "source_tag": f"synth_{lr['source_tag']}+{rr['source_tag']}",
                "source_file": f"{lr['source_file']}+{rr['source_file']}",
                "source_start_sec": 0.0,
                "priority": min(float(lr.get("priority", 1.0)), float(rr.get("priority", 1.0))),
                "duration_sec": round(dual_arr.shape[0] / lsr, 3),
                "prompt": STYLE_A_PROMPTS[(mode, "dual")],
                "noise_floor_db": _compute_noise_floor_db(dual_arr, lsr),
                "window_kind": "dual_pair",
                **m_post,
            }
            synth.append((dual_arr, lsr, rec))
            use_cnt[lf] += 1
            use_cnt[rf] += 1
            made += 1
        console.print(f"  [dual_synth | {mode}] 原生雙耳={len(native_dual)} -> 合成獨立雙耳={made}")
    return synth


def build_style_A_dataset(
    spec_json: Path,
    out_dir: Path,
    audit_speech: bool = True,
    whisper_model: str = "large-v3-turbo",
    seed: int = 42,
) -> dict[str, Any]:
    spec = json.loads(spec_json.read_text(encoding="utf-8"))
    defaults = dict(spec.get("defaults", {}))
    clf_cfg = dict(spec.get("classifier", {}))
    mode_rms_map = {**DEFAULT_TARGET_RMS_DB, **spec.get("mode_target_rms_db", {})}
    rng = random.Random(seed)

    clips_dir = out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    for old in clips_dir.glob("*.flac"):
        old.unlink(missing_ok=True)

    all_items: list[tuple[np.ndarray, int, dict[str, Any]]] = []
    for entry in spec.get("sources", []):
        kind = str(entry.get("kind", "audio_chapters"))
        if kind == "audio_chapters":
            all_items.extend(_collect_audio_source(entry, defaults, clf_cfg, mode_rms_map, rng))
        elif kind == "master_index_stitch":
            all_items.extend(_collect_index_stitch_suction(entry, defaults, mode_rms_map, rng))
        else:
            raise ValueError(f"Unknown Style A source kind: {kind}")

    dropped_tonal = 0
    if spec.get("filter_voiced_moaning", True) and all_items:
        all_items, dropped_tonal = _filter_tonal_moaning_all_modes(
            all_items,
            max_harmonic_ratio=float(spec.get("max_mid_tonal_peak_ratio", 0.78)),
            max_tonal_frac=float(spec.get("max_mid_tonal_frac", 0.40)),
        )

    dropped_speech = 0
    if audit_speech and all_items:
        all_items, dropped_speech = audit_zero_speech_two_stage(all_items, model_name=whisper_model, label="Style A")

    # Balance per mode favoring higher-priority sources (primary persona anchor!) while preserving diversity
    mode_cap = int(spec.get("max_clips_per_mode", 70))
    balanced: list[tuple[np.ndarray, int, dict[str, Any]]] = []
    for mode in STYLE_A_MODES:
        cands = [x for x in all_items if x[2]["role"] == mode]
        # Slight randomized tie-breaking within priority tiers
        cands.sort(key=lambda x: (float(x[2].get("priority", 1.0)), rng.random()), reverse=True)
        balanced.extend(cands[:mode_cap])
    all_items = balanced

    # Synthesize balanced independent binaural dual pairs if needed
    min_dual = int(spec.get("min_dual_per_mode", 18))
    if min_dual > 0:
        all_items.extend(
            _synthesize_dual_pairs(all_items, min_dual_per_mode=min_dual, mode_rms_map=mode_rms_map, rng=rng)
        )

    lines: list[str] = []
    for arr, sr, rec in all_items:
        sf.write(str(out_dir / rec["file_name"]), arr, sr, subtype="PCM_16", format="FLAC")
        lines.append(json.dumps(rec, ensure_ascii=False))
    (out_dir / "metadata.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    recs = [r for _, _, r in all_items]
    by_mode_summary: dict[str, Any] = {}
    for mode in STYLE_A_MODES:
        sub = [r for r in recs if r["role"] == mode]
        if sub:
            by_mode_summary[mode] = {
                "count": len(sub),
                "ear_counts": dict(Counter(r["ear_side"] for r in sub)),
                "median_b_60_250_db": round(float(np.median([r["b_60_250_db"] for r in sub])), 2),
                "median_b_250_1k_db": round(float(np.median([r["b_250_1k_db"] for r in sub])), 2),
                "median_b_1k_6k_db": round(float(np.median([r["b_1k_6k_db"] for r in sub])), 2),
                "median_pause_ratio": round(float(np.median([r["dom_pause_ratio"] for r in sub])), 3),
                "median_mod_rate_hz": round(float(np.median([r["mod_rate_hz"] for r in sub])), 2),
                "median_hf_onsets": round(float(np.median([r["hf_onsets_per_10s"] for r in sub])), 1),
            }

    summary: dict[str, Any] = {
        "total_clips": len(recs),
        "total_hours": round(sum(r["duration_sec"] for r in recs) / 3600.0, 3),
        "dropped_tonal": dropped_tonal,
        "dropped_whisper_speech": dropped_speech,
        "unique_prompts": len({r["prompt"] for r in recs}),
        "mode_counts": dict(Counter(r["role"] for r in recs)),
        "ear_counts": dict(Counter(r["ear_side"] for r in recs)),
        "source_counts": dict(Counter(r["source_tag"] for r in recs)),
        "by_mode": by_mode_summary,
    }
    (out_dir / "style_A_lick_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    console.print(f"[green]Style A 資料集完成：{json.dumps(summary, ensure_ascii=False, indent=2)}[/green]")
    return summary


def purify_existing_style_A(
    spec_json: Path,
    out_dir: Path,
    whisper_model: str = "large-v3-turbo",
    seed: int = 42,
) -> dict[str, Any]:
    """Re-audit existing native clips in-place with updated 2-stage unvoiced-whisper purifier and rebuild dual pairs."""
    spec = json.loads(spec_json.read_text(encoding="utf-8"))
    mode_rms_map = {**DEFAULT_TARGET_RMS_DB, **spec.get("mode_target_rms_db", {})}
    tag_lang = {str(e.get("tag", "")): e.get("language") for e in spec.get("sources", [])}
    rng = random.Random(seed)

    meta_path = out_dir / "metadata.jsonl"
    old_records = [json.loads(l) for l in meta_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    native_items: list[tuple[np.ndarray, int, dict[str, Any]]] = []
    removed_files: list[str] = []

    for rec in old_records:
        fp = out_dir / rec["file_name"]
        if rec.get("window_kind") == "dual_pair":
            fp.unlink(missing_ok=True)
            removed_files.append(rec["file_name"])
            continue
        if not fp.exists():
            continue
        if rec.get("source_tag") in tag_lang:
            rec["source_lang"] = tag_lang[rec["source_tag"]]
        arr, sr = sf.read(str(fp), dtype="float32", always_2d=True)
        native_items.append((arr[:, :2], sr, rec))

    kept_native, dropped = audit_zero_speech_two_stage(native_items, model_name=whisper_model, label="Style A Purify")
    kept_names = {r["file_name"] for _, _, r in kept_native}
    for _, _, r in native_items:
        if r["file_name"] not in kept_names:
            (out_dir / r["file_name"]).unlink(missing_ok=True)
            removed_files.append(r["file_name"])
            console.print(f"  [yellow]剔除 {r['file_name']} -> {r.get('drop_reason', '')}[/yellow]")

    all_items = list(kept_native)
    min_dual = int(spec.get("min_dual_per_mode", 18))
    if min_dual > 0:
        all_items.extend(
            _synthesize_dual_pairs(all_items, min_dual_per_mode=min_dual, mode_rms_map=mode_rms_map, rng=rng)
        )

    lines: list[str] = []
    for arr, sr, rec in all_items:
        fp = out_dir / rec["file_name"]
        if rec.get("window_kind") == "dual_pair":
            sf.write(str(fp), arr, sr, subtype="PCM_16", format="FLAC")
        lines.append(json.dumps(rec, ensure_ascii=False))
    meta_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    recs = [r for _, _, r in all_items]
    by_mode_summary: dict[str, Any] = {}
    for mode in STYLE_A_MODES:
        sub = [r for r in recs if r["role"] == mode]
        if sub:
            by_mode_summary[mode] = {
                "count": len(sub),
                "ear_counts": dict(Counter(r["ear_side"] for r in sub)),
                "median_b_60_250_db": round(float(np.median([r["b_60_250_db"] for r in sub])), 2),
                "median_b_250_1k_db": round(float(np.median([r["b_250_1k_db"] for r in sub])), 2),
                "median_b_1k_6k_db": round(float(np.median([r["b_1k_6k_db"] for r in sub])), 2),
                "median_pause_ratio": round(float(np.median([r["dom_pause_ratio"] for r in sub])), 3),
                "median_mod_rate_hz": round(float(np.median([r["mod_rate_hz"] for r in sub])), 2),
                "median_hf_onsets": round(float(np.median([r["hf_onsets_per_10s"] for r in sub])), 1),
            }
    summary: dict[str, Any] = {
        "total_clips": len(recs),
        "total_hours": round(sum(r["duration_sec"] for r in recs) / 3600.0, 3),
        "purify_dropped_native": dropped,
        "native_kept": len(kept_native),
        "unique_prompts": len({r["prompt"] for r in recs}),
        "mode_counts": dict(Counter(r["role"] for r in recs)),
        "ear_counts": dict(Counter(r["ear_side"] for r in recs)),
        "source_counts": dict(Counter(r["source_tag"] for r in recs)),
        "by_mode": by_mode_summary,
    }
    (out_dir / "style_A_lick_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    console.print(f"[green]Style A 原地淨化完成：{json.dumps(summary, ensure_ascii=False, indent=2)}[/green]")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Style A pure licking + sensual breathing dataset.")
    parser.add_argument("--spec-json", required=True)
    parser.add_argument("--out-dir", default="data/dataset_style_A_lick")
    parser.add_argument("--whisper-model", default="large-v3-turbo")
    parser.add_argument("--no-speech-audit", action="store_true")
    parser.add_argument("--purify-existing", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.purify_existing:
        purify_existing_style_A(
            spec_json=Path(args.spec_json),
            out_dir=Path(args.out_dir),
            whisper_model=args.whisper_model,
            seed=args.seed,
        )
        return
    build_style_A_dataset(
        spec_json=Path(args.spec_json),
        out_dir=Path(args.out_dir),
        audit_speech=not args.no_speech_audit,
        whisper_model=args.whisper_model,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
