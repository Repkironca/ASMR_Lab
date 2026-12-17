"""Event-driven binaural ASMR mixer supporting decoupled breath SFX, 4-act spatial beds, and progressive mastering."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from rich.console import Console
from rich.table import Table
from scipy.signal import butter, resample_poly, sosfiltfilt

from .mix_countdown_asmr import (
    _apply_close_mic_eq,
    _binaural_head_shadow,
    _compact_internal_silences,
    _smooth_sidechain_gain,
)
from .mix_tw_3min_asmr import _balance_bed_multiband, _trim_silence_edges

console = Console()


def _active_rms_db(wav: np.ndarray, sr: int, gate_db: float = -48.0) -> float:
    hop = max(int(round(0.02 * sr)), 1)
    n_win = len(wav) // hop
    if n_win < 2:
        return 20.0 * math.log10(math.sqrt(float(np.mean(wav * wav)) + 1e-12) + 1e-12)
    frames = wav[: n_win * hop].reshape(n_win, hop)
    f_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    f_db = 20.0 * np.log10(f_rms + 1e-12)
    act = f_rms[f_db > gate_db]
    rms = float(np.sqrt(np.mean(act * act))) if act.size > 0 else float(np.sqrt(np.mean(wav * wav)))
    return 20.0 * math.log10(max(rms, 1e-9))


def _prep_mono_voice_or_sfx(
    wav_path: Path,
    sr_out: int,
    target_rms_db: float,
    ear: str,
    trim_thresh_db: float = -42.0,
    pad_sec: float = 0.05,
    compact_gap_sec: float | None = 0.24,
    speed_mult: float = 1.0,
    max_gain_db: float = 16.0,
) -> np.ndarray:
    raw, sr_in = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if raw.ndim > 1:
        raw = raw.mean(axis=-1)
    sig = raw.astype(np.float64)

    eff_sr = sr_in
    if abs(speed_mult - 1.0) > 1e-3:
        eff_sr = max(8000, int(round(sr_in / max(0.75, min(1.30, speed_mult)))))
    if eff_sr != sr_out:
        g = math.gcd(sr_out, eff_sr)
        sig = resample_poly(sig, sr_out // g, eff_sr // g)

    sig = _apply_close_mic_eq(sig, sr_out)
    sig = _trim_silence_edges(sig, sr_out, thresh_db=trim_thresh_db, pad_sec=pad_sec)
    if compact_gap_sec is not None:
        sig = _compact_internal_silences(sig, sr_out, thresh_db=-44.0, keep_sec=compact_gap_sec)

    cur_db = _active_rms_db(sig, sr_out, gate_db=-50.0)
    gain_db = min(max_gain_db, max(-12.0, target_rms_db - cur_db))
    sig *= 10.0 ** (gain_db / 20.0)

    ef = min(int(0.025 * sr_out), len(sig) // 6)
    if ef > 1:
        sig[:ef] *= np.sin(np.linspace(0.0, 0.5 * math.pi, ef))
        sig[-ef:] *= np.cos(np.linspace(0.0, 0.5 * math.pi, ef))

    return _binaural_head_shadow(sig, ear, sr_out)


def _build_event_spatial_bed(
    bed_l: np.ndarray,
    bed_r: np.ndarray,
    sr: int,
    total_sec: float,
    phase2_start_sec: float,
    phase3_start_sec: float,
    phase4_start_sec: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Assemble 4-act alternating -> dual-ear binaural ear-licking bed at strong ASMR presence."""
    n = min(len(bed_l), len(bed_r))
    t_sec = np.linspace(0.0, n / sr, n, dtype=np.float64)

    pan = np.zeros(n, dtype=np.float64)
    hop = max(int(round(0.10 * sr)), 1)
    n_win = n // hop
    comb_mono = 0.5 * (bed_l[: n_win * hop, 0] + bed_r[: n_win * hop, 1])
    rms100 = np.sqrt(np.mean(comb_mono.reshape(n_win, hop) ** 2, axis=1) + 1e-12)

    alt_end_sec = max(phase2_start_sec + 10.0, phase3_start_sec - 4.0)
    alt_end = min(n, int(round(alt_end_sec * sr)))
    cur_idx = 0
    cur_side = 0
    alt_switches = 0

    while cur_idx < alt_end:
        t_cur = cur_idx / sr
        if t_cur < phase2_start_sec:
            dwell = 11.5 - 2.5 * (t_cur / max(phase2_start_sec, 1.0))
            xf_sec = 1.4
        else:
            frac = min(1.0, (t_cur - phase2_start_sec) / max(alt_end_sec - phase2_start_sec, 1.0))
            dwell = 8.5 - 2.5 * frac
            xf_sec = 0.85
        tgt = cur_idx + int(round(dwell * sr))
        xf_len = int(round(xf_sec * sr))
        if tgt + xf_len >= alt_end:
            pan[cur_idx:alt_end] = float(cur_side)
            break

        w0 = max(0, (tgt - int(1.5 * sr)) // hop)
        w1 = min(n_win - 1, (tgt + int(1.5 * sr)) // hop)
        valley = (w0 + int(np.argmin(rms100[w0 : w1 + 1]))) * hop if w1 > w0 else tgt
        xf0 = max(cur_idx + sr, min(alt_end - xf_len, valley - xf_len // 2))
        xf1 = xf0 + xf_len

        pan[cur_idx:xf0] = float(cur_side)
        nxt_side = 1 - cur_side
        curve = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, xf_len)))
        pan[xf0:xf1] = cur_side + (nxt_side - cur_side) * curve
        cur_idx = xf1
        cur_side = nxt_side
        alt_switches += 1

    blend_t0 = max(phase2_start_sec + 5.0, phase3_start_sec - 8.0)
    blend_dur = max(4.0, (phase3_start_sec + 4.0) - blend_t0)
    dual_blend = np.clip((t_sec - blend_t0) / blend_dur, 0.0, 1.0)
    pan[alt_end:] = 0.5

    w_l = (1.0 - dual_blend) * np.cos(0.5 * math.pi * pan) + dual_blend * 0.72
    w_r = (1.0 - dual_blend) * np.sin(0.5 * math.pi * pan) + dual_blend * 0.72

    t_pts = [0.0, phase2_start_sec, phase3_start_sec, phase4_start_sec, max(phase4_start_sec + 5.0, total_sec - 3.5), total_sec]
    low_gain_db = np.interp(t_sec, t_pts, [-3.0, -1.5, 0.0, +0.5, 0.0, -1.5])
    high_gain_db = np.interp(t_sec, t_pts, [6.5, 8.0, 9.0, 9.5, 9.0, 7.0])

    bed_l_bal = _balance_bed_multiband(bed_l, sr, low_gain_db, high_gain_db)
    bed_r_bal = _balance_bed_multiband(bed_r, sr, low_gain_db, high_gain_db)

    def _chan_rms_db(arr1d: np.ndarray) -> float:
        return 20.0 * math.log10(math.sqrt(float(np.mean(arr1d * arr1d)) + 1e-12) + 1e-12)

    # Allow up to +18 dB makeup gain so quiet raw LoRA chunks hit genuine ASMR bed loudness
    target_base_db = -27.0
    bed_l_bal *= 10.0 ** (max(-6.0, min(18.0, target_base_db - _chan_rms_db(bed_l_bal[:, 0]))) / 20.0)
    bed_r_bal *= 10.0 ** (max(-6.0, min(18.0, target_base_db - _chan_rms_db(bed_r_bal[:, 1]))) / 20.0)

    # 4-Act progressive presence arc relative to -27 dBFS: Act1 ~ -31 -> Act2 ~ -27 -> Act3 ~ -24 -> Act4 ~ -23.5
    arc_db = np.interp(t_sec, t_pts, [-4.0, 0.0, +3.0, +3.5, +3.0, -1.0])
    arc_lin = (10.0 ** (arc_db / 20.0))[:, None]
    return bed_l_bal * arc_lin * w_l[:, None], bed_r_bal * arc_lin * w_r[:, None], alt_switches


def _schedule_phase_block(
    items: list[dict[str, Any]],
    t_start: float,
    t_end: float,
    min_gap_sec: float = 0.50,
) -> list[tuple[dict[str, Any], float]]:
    """Place events sequentially inside [t_start, t_end] honoring target_sec proportionally without overlap."""
    if not items:
        return []
    sum_dur = sum(it["dur_sec"] for it in items)
    avail = max(0.0, (t_end - t_start) - sum_dur)
    n_gaps = max(1, len(items) - 1) if items else 1

    # Compute desired proportional positions within [t_start, t_end]
    schedule: list[tuple[dict[str, Any], float]] = []
    if len(items) == 1:
        t_pos = float(items[0]["event"].get("target_sec", 0.5 * (t_start + t_end)))
        t_pos = max(t_start, min(t_end - items[0]["dur_sec"], t_pos))
        return [(items[0], t_pos)]

    # Use script's relative target_sec gaps if valid and positive; fall back to uniform spacing
    targets = [float(it["event"].get("target_sec", -1.0)) for it in items]
    has_targets = all(t >= 0.0 for t in targets) and targets[-1] > targets[0]
    if has_targets:
        raw_gaps = [max(0.25, (targets[i + 1] - targets[i])) for i in range(len(items) - 1)]
        w_sum = max(sum(raw_gaps), 1e-6)
        weights = [g / w_sum for g in raw_gaps]
    else:
        weights = [1.0 / n_gaps] * (len(items) - 1)

    base_req = min_gap_sec * (len(items) - 1)
    cur_t = t_start
    if avail >= base_req:
        slack = avail - base_req
        for i, it in enumerate(items):
            schedule.append((it, cur_t))
            cur_t += it["dur_sec"]
            if i < len(items) - 1:
                cur_t += min_gap_sec + slack * weights[i]
    else:
        g_each = avail / max(len(items) - 1, 1)
        for i, it in enumerate(items):
            schedule.append((it, cur_t))
            cur_t += it["dur_sec"] + (g_each if i < len(items) - 1 else 0.0)
    return schedule


def mix_event_tw_track(
    bed_l_path: Path,
    bed_r_path: Path,
    voices_dir: Path,
    breath_bank_dir: Path,
    script_json: Path,
    out_master: Path,
    out_voice_only: Path,
    out_qa: Path,
) -> dict[str, Any]:
    bed_l, sr = sf.read(str(bed_l_path), dtype="float32", always_2d=True)
    bed_r, sr_r = sf.read(str(bed_r_path), dtype="float32", always_2d=True)
    if sr_r != sr:
        raise ValueError(f"Bed sample rate mismatch: {sr} vs {sr_r}")

    script = json.loads(script_json.read_text(encoding="utf-8"))
    total_sec = float(script.get("total_sec", 300.0))
    n_samples = int(round(total_sec * sr))

    def _fit_len(arr: np.ndarray) -> np.ndarray:
        a = arr[:n_samples].astype(np.float64)
        if len(a) < n_samples:
            a = np.pad(a, ((0, n_samples - len(a)), (0, 0)))
        return a

    breath_manifest_path = breath_bank_dir / "manifest.json"
    breath_by_cat: dict[str, list[dict[str, Any]]] = {}
    if breath_manifest_path.exists():
        b_manifest = json.loads(breath_manifest_path.read_text(encoding="utf-8"))
        for rec in b_manifest.get("events", []):
            breath_by_cat.setdefault(rec["category"], []).append(rec)
    cat_cursors: dict[str, int] = {}

    raw_events = script.get("events") if "events" in script else script.get("lines", [])
    events = [ev for ev in raw_events if ev.get("enabled", True)]

    voice_report_path = voices_dir / "tw_voice_report.json"
    voice_meta = json.loads(voice_report_path.read_text(encoding="utf-8")) if voice_report_path.exists() else {}

    prepped: list[dict[str, Any]] = []
    for ev in events:
        ev_type = ev.get("type", "speech")
        eid = ev["id"]
        phase = int(ev.get("phase", 1))
        ear = str(ev.get("ear", "C"))
        is_cd = bool(ev.get("is_countdown", False))
        is_after = bool(ev.get("is_afterglow", False))

        if ev_type == "speech":
            wav_path = voices_dir / f"{eid}.wav"
            if not wav_path.exists():
                raise FileNotFoundError(f"找不到語音事件音檔：{wav_path}")
            tgt_db = {1: -25.5, 2: -24.5, 3: -23.8, 4: -23.0}.get(phase, -24.5)
            if is_after:
                tgt_db = -25.0
            stereo = _prep_mono_voice_or_sfx(
                wav_path, sr, target_rms_db=tgt_db, ear=ear,
                trim_thresh_db=-40.0, pad_sec=0.04 if is_cd else 0.06,
                compact_gap_sec=0.14 if is_cd else 0.24, speed_mult=1.0,
            )
            chosen_sfx = None
        elif ev_type == "breath_sfx":
            cat = str(ev.get("category", "sigh_soft"))
            pool = breath_by_cat.get(cat) or breath_by_cat.get("sigh_soft") or []
            if not pool:
                raise RuntimeError(f"氣息事件 {eid} 找不到可用素材 (category={cat})於 {breath_bank_dir}")
            idx_c = cat_cursors.get(cat, 0)
            rec = pool[idx_c % len(pool)]
            cat_cursors[cat] = idx_c + 1
            wav_path = breath_bank_dir / rec["file_name"]
            jitter = 0.97 + 0.06 * ((idx_c * 37) % 10) / 9.0
            tgt_db = {1: -27.5, 2: -26.0, 3: -24.5, 4: -24.0}.get(phase, -26.0)
            stereo = _prep_mono_voice_or_sfx(
                wav_path, sr, target_rms_db=tgt_db, ear=ear,
                trim_thresh_db=-46.0, pad_sec=0.05, compact_gap_sec=None, speed_mult=jitter,
            )
            chosen_sfx = rec["clip_id"]
        else:
            continue

        prepped.append({
            "event": ev,
            "type": ev_type,
            "phase": phase,
            "is_cd": is_cd,
            "is_after": is_after,
            "stereo": stereo,
            "dur_sec": len(stereo) / sr,
            "sfx_clip_id": chosen_sfx,
        })

    # Divide timeline cleanly into Act 1..3 + Act 4 Countdown & Afterglow
    anchors = script.get("phase_anchors_sec", {})
    p1_start = float(anchors.get("phase1", 2.5))
    p2_start = float(anchors.get("phase2", max(20.0, total_sec * 0.25)))
    p3_start = float(anchors.get("phase3", max(p2_start + 20.0, total_sec * 0.53)))
    p4_default = max(p3_start + 20.0, total_sec - 46.0)
    p4_start = float(anchors.get("phase4", p4_default))

    after_items = [p for p in prepped if p["is_after"]]
    cd_items = [p for p in prepped if (p["phase"] == 4 or p["is_cd"]) and not p["is_after"]]
    p1_items = [p for p in prepped if p["phase"] == 1 and not p["is_cd"] and not p["is_after"]]
    p2_items = [p for p in prepped if p["phase"] == 2 and not p["is_cd"] and not p["is_after"]]
    p3_items = [p for p in prepped if p["phase"] == 3 and not p["is_cd"] and not p["is_after"]]

    # Reserve exact room at the end for countdown + release afterglow
    after_gap = 0.9
    after_dur = sum(p["dur_sec"] for p in after_items) + after_gap * max(0, len(after_items) - 1) + (1.4 if after_items else 0.0)
    cd_gap = 0.22
    cd_extra_total = sum(0.12 for it in cd_items if it["event"].get("count") in (10, 5, 3, 1, 0))
    cd_dur = sum(p["dur_sec"] for p in cd_items) + cd_gap * max(0, len(cd_items) - 1) + cd_extra_total
    end_limit = total_sec - 2.2
    after_start = max(p4_start + 8.0, end_limit - max(after_dur, 0.0))
    cd_end = after_start - (1.8 if after_items else 0.0)
    cd_start = max(p3_start + 15.0, min(p4_start, cd_end - cd_dur))

    # Clamp phase transitions if Act 3 grew slightly
    p3_end = max(p3_start + 5.0, cd_start - 3.5)
    p2_end = min(p3_start - 2.5, max(p2_start + 5.0, p3_start - 2.0))
    p1_end = min(p2_start - 2.5, max(p1_start + 5.0, p2_start - 2.0))

    schedule: list[tuple[dict[str, Any], float]] = []
    schedule.extend(_schedule_phase_block(p1_items, p1_start, p1_end, min_gap_sec=0.70))
    schedule.extend(_schedule_phase_block(p2_items, p2_start, p2_end, min_gap_sec=0.65))
    schedule.extend(_schedule_phase_block(p3_items, p3_start, p3_end, min_gap_sec=0.55))

    # Place tight rhythmic countdown events
    cur_t = cd_start
    for it in cd_items:
        schedule.append((it, cur_t))
        extra = 0.12 if it["event"].get("count") in (10, 5, 3, 1, 0) else 0.0
        cur_t += it["dur_sec"] + cd_gap + extra

    # Place afterglow cleanly after release beat without overlapping previous items
    after_rem = sum(p["dur_sec"] for p in after_items) + after_gap * max(0, len(after_items) - 1)
    cur_a = max(cur_t + 1.4, after_start)
    if cur_a + after_rem > total_sec - 1.5:
        cur_a = max(cur_t + 0.6, (total_sec - 1.5) - after_rem)
    for it in after_items:
        schedule.append((it, cur_a))
        cur_a += it["dur_sec"] + after_gap

    bed_l_n = _fit_len(bed_l)
    bed_r_n = _fit_len(bed_r)
    bed_l_proc, bed_r_proc, alt_switches = _build_event_spatial_bed(
        bed_l_n, bed_r_n, sr, total_sec=total_sec,
        phase2_start_sec=p2_start, phase3_start_sec=p3_start, phase4_start_sec=cd_start,
    )

    voice_bus = np.zeros((n_samples, 2), dtype=np.float64)
    speech_only_sec = 0.0
    breath_only_sec = 0.0
    duck_tgt_l = np.ones(n_samples, dtype=np.float64)
    duck_tgt_r = np.ones(n_samples, dtype=np.float64)
    placed_events: list[dict[str, Any]] = []

    for item, start_sec in schedule:
        ev = item["event"]
        eid = ev["id"]
        v_stereo = item["stereo"]
        ear = str(ev.get("ear", "C"))
        default_duck = -4.0 if item["type"] == "breath_sfx" else -6.5
        duck_db = float(ev.get("duck_db", default_duck))

        start_idx = max(0, int(round(start_sec * sr)))
        end_idx = min(n_samples - int(round(0.8 * sr)), start_idx + len(v_stereo))
        if end_idx <= start_idx:
            raise RuntimeError(f"事件 {eid} 超出音軌總長 {total_sec:.1f}s (start={start_sec:.2f}s)")
        seg_len = end_idx - start_idx
        voice_bus[start_idx:end_idx] += v_stereo[:seg_len]

        dur_s = seg_len / sr
        if item["type"] == "speech":
            speech_only_sec += dur_s
        else:
            breath_only_sec += dur_s

        duck_lin = 10.0 ** (duck_db / 20.0)
        symp_lin = 10.0 ** (-1.5 / 20.0)
        if ear == "L":
            duck_tgt_l[start_idx:end_idx] = np.minimum(duck_tgt_l[start_idx:end_idx], duck_lin)
            duck_tgt_r[start_idx:end_idx] = np.minimum(duck_tgt_r[start_idx:end_idx], symp_lin)
        elif ear == "R":
            duck_tgt_r[start_idx:end_idx] = np.minimum(duck_tgt_r[start_idx:end_idx], duck_lin)
            duck_tgt_l[start_idx:end_idx] = np.minimum(duck_tgt_l[start_idx:end_idx], symp_lin)
        else:
            duck_tgt_l[start_idx:end_idx] = np.minimum(duck_tgt_l[start_idx:end_idx], duck_lin)
            duck_tgt_r[start_idx:end_idx] = np.minimum(duck_tgt_r[start_idx:end_idx], duck_lin)

        placed_events.append({
            "id": eid,
            "type": item["type"],
            "category": ev.get("category") if item["type"] == "breath_sfx" else None,
            "sfx_clip_id": item["sfx_clip_id"],
            "phase": item["phase"],
            "is_countdown": item["is_cd"],
            "count": ev.get("count"),
            "start_sec": round(start_idx / sr, 2),
            "end_sec": round(end_idx / sr, 2),
            "duration_sec": round(dur_s, 2),
            "ear": ear,
            "duck_db": duck_db,
            "text": ev.get("text", ""),
        })

    sc_l = _smooth_sidechain_gain(duck_tgt_l, sr, attack_ms=140.0, release_ms=280.0)[:, None]
    sc_r = _smooth_sidechain_gain(duck_tgt_r, sr, attack_ms=140.0, release_ms=280.0)[:, None]
    bed_mix = bed_l_proc * sc_l + bed_r_proc * sc_r
    sos_hp = butter(2, 35.0, btype="highpass", fs=sr, output="sos")
    bed_mix = sosfiltfilt(sos_hp, bed_mix, axis=0)

    master = bed_mix + voice_bus
    ceiling = 10.0 ** (-1.5 / 20.0)
    knee = 0.68
    for bus in (master, voice_bus):
        pk_s = np.maximum(np.abs(bus[:, 0]), np.abs(bus[:, 1]))
        over = pk_s > knee
        if np.any(over):
            hr = ceiling - knee
            sc = (pk_s[over] - knee) / max(hr, 1e-6)
            tgt = knee + hr * np.tanh(sc)
            g = np.ones(n_samples, dtype=np.float64)
            g[over] = tgt / np.maximum(pk_s[over], 1e-9)
            bus *= g[:, None]
        np.clip(bus, -ceiling, ceiling, out=bus)

    f_in = min(int(1.5 * sr), n_samples // 10)
    f_out = min(int(2.5 * sr), n_samples // 10)
    master[:f_in] *= np.sin(np.linspace(0.0, 0.5 * math.pi, f_in))[:, None]
    master[-f_out:] *= np.cos(np.linspace(0.0, 0.5 * math.pi, f_out))[:, None]

    out_master.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_master), master.astype(np.float32), sr, subtype="PCM_16", format="FLAC")
    sf.write(str(out_voice_only), voice_bus.astype(np.float32), sr, subtype="PCM_16", format="FLAC")

    rms_master = 20.0 * math.log10(math.sqrt(float(np.mean(master * master)) + 1e-12))
    rms_bed = 20.0 * math.log10(math.sqrt(float(np.mean(bed_mix * bed_mix)) + 1e-12))
    act_mask = (np.abs(voice_bus[:, 0]) + np.abs(voice_bus[:, 1])) > 1e-4
    rms_voice = 20.0 * math.log10(math.sqrt(float(np.mean(voice_bus[act_mask] ** 2)) + 1e-12)) if np.any(act_mask) else -99.0
    peak_master = 20.0 * math.log10(float(np.max(np.abs(master))) + 1e-12)

    def _slice_rms_db(arr: np.ndarray, t0: float, t1: float) -> float:
        s0 = max(0, int(round(t0 * sr)))
        s1 = min(len(arr), int(round(t1 * sr)))
        if s1 <= s0:
            return -99.0
        return round(20.0 * math.log10(math.sqrt(float(np.mean(arr[s0:s1] ** 2)) + 1e-12)), 2)

    act_bed_rms = {
        "act1": _slice_rms_db(bed_mix, 2.0, p2_start),
        "act2": _slice_rms_db(bed_mix, p2_start, p3_start),
        "act3": _slice_rms_db(bed_mix, p3_start, cd_start),
        "act4": _slice_rms_db(bed_mix, cd_start, total_sec - 2.5),
    }

    speech_pct = round(100.0 * speech_only_sec / max(total_sec, 1e-6), 2)
    qa = {
        "duration_sec": round(n_samples / sr, 3),
        "sample_rate": sr,
        "master_rms_db": round(rms_master, 2),
        "master_peak_db": round(peak_master, 2),
        "bed_rms_db": round(rms_bed, 2),
        "bed_rms_by_act_db": act_bed_rms,
        "voice_active_rms_db": round(rms_voice, 2),
        "speech_events_placed": sum(1 for p in placed_events if p["type"] == "speech"),
        "breath_events_placed": sum(1 for p in placed_events if p["type"] == "breath_sfx"),
        "speech_sec": round(speech_only_sec, 2),
        "breath_sfx_sec": round(breath_only_sec, 2),
        "speech_ratio_pct": speech_pct,
        "non_speech_ratio_pct": round(100.0 - speech_pct, 2),
        "bed_alt_switches": alt_switches,
        "placed_events": placed_events,
        "tts_report": voice_meta,
    }
    out_qa.write_text(json.dumps(qa, indent=2, ensure_ascii=False), encoding="utf-8")

    tbl = Table(title=f"事件驅動雙耳混音完成（RMS={rms_master:.1f}dBFS, 床軌={rms_bed:.1f}dBFS, 說話={speech_pct:.1f}%）")
    tbl.add_column("ID", style="bold cyan")
    tbl.add_column("類型", justify="center")
    tbl.add_column("Act", justify="center")
    tbl.add_column("方位", justify="center")
    tbl.add_column("時段")
    tbl.add_column("內容 / SFX", max_width=28)
    for pl in placed_events:
        desc = pl["text"] if pl["type"] == "speech" else f"[{pl['category']}]"
        tbl.add_row(
            pl["id"], pl["type"], str(pl["phase"]), pl["ear"],
            f"{pl['start_sec']:.1f}s – {pl['end_sec']:.1f}s ({pl['duration_sec']:.2f}s)", desc,
        )
    console.print(tbl)
    return qa


def main() -> None:
    parser = argparse.ArgumentParser(description="事件驅動台V雙耳 ASMR 混音器（分離式氣息／喘息軌＋漸進床軌母帶）")
    parser.add_argument("--bed-l", default="data/tmp/tw_5min_bed/bed_5min_L.flac")
    parser.add_argument("--bed-r", default="data/tmp/tw_5min_bed/bed_5min_R.flac")
    parser.add_argument("--voices-dir", default="data/tmp/tw_5min_voices")
    parser.add_argument("--breath-bank", default="data/breath_bank")
    parser.add_argument("--script-json", default="data/tmp/tw_5min_script.json")
    parser.add_argument("--out-master", default="data/neural_demos/asmr_5min_tw_erotic_countdown_master.flac")
    parser.add_argument("--out-voice-only", default="data/neural_demos/asmr_5min_tw_erotic_countdown_voice_only.flac")
    parser.add_argument("--out-qa", default="data/neural_demos/asmr_5min_tw_erotic_countdown_qa.json")
    args = parser.parse_args()

    mix_event_tw_track(
        bed_l_path=Path(args.bed_l),
        bed_r_path=Path(args.bed_r),
        voices_dir=Path(args.voices_dir),
        breath_bank_dir=Path(args.breath_bank),
        script_json=Path(args.script_json),
        out_master=Path(args.out_master),
        out_voice_only=Path(args.out_voice_only),
        out_qa=Path(args.out_qa),
    )


if __name__ == "__main__":
    main()
