"""Binaural 3-minute escalating Taiwanese whisper + 10s countdown & neural ear-licking mixer."""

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

console = Console()


def _trim_silence_edges(mono: np.ndarray, sr: int, thresh_db: float = -46.0, pad_sec: float = 0.08) -> np.ndarray:
    """Trim excessive leading/trailing dead silence cleanly while preserving breath intake/exhale."""
    hop = max(int(round(0.015 * sr)), 1)
    n_frames = len(mono) // hop
    if n_frames < 6:
        return mono
    frames = mono[: n_frames * hop].reshape(n_frames, hop)
    db = 20.0 * np.log10(np.sqrt(np.mean(frames * frames, axis=1) + 1e-12) + 1e-12)
    act = np.where(db > thresh_db)[0]
    if act.size == 0:
        return mono
    pad = int(round(pad_sec * sr))
    s0 = max(0, int(act[0]) * hop - pad)
    s1 = min(len(mono), int(act[-1] + 1) * hop + pad)
    if s1 <= s0 + int(0.10 * sr):
        return mono
    return mono[s0:s1]


def _balance_bed_multiband(bed: np.ndarray, sr: int, low_gain_db: np.ndarray, high_gain_db: np.ndarray) -> np.ndarray:
    """180 Hz complementary zero-phase multiband rescue so saliva detail pops without sub rumble."""
    sos_lp = butter(2, 180.0, btype="lowpass", fs=sr, output="sos")
    low = sosfiltfilt(sos_lp, bed, axis=0)
    high = bed - low

    hop_b = max(int(round(0.05 * sr)), 1)
    nw = len(bed) // hop_b
    if nw >= 2:
        fr = np.sqrt(np.mean(bed[: nw * hop_b].reshape(nw, hop_b, 2) ** 2, axis=(1, 2)) + 1e-12)
        db_fr = 20.0 * np.log10(fr + 1e-12)
        centers = (np.arange(nw, dtype=np.float64) + 0.5) * hop_b
        db_env = np.interp(np.arange(len(bed), dtype=np.float64), centers, db_fr)
    else:
        rms = 20.0 * math.log10(math.sqrt(float(np.mean(bed * bed)) + 1e-12))
        db_env = np.full(len(bed), rms, dtype=np.float64)

    gate = np.clip((db_env - (-56.0)) / 8.0, 0.0, 1.0)[:, None]
    low_lin = (10.0 ** (low_gain_db / 20.0))[:, None]
    high_tgt = (10.0 ** (high_gain_db / 20.0))[:, None]
    high_lin = 1.0 + gate * (high_tgt - 1.0)
    return low * low_lin + high * high_lin


def _build_3min_spatial_bed(
    bed_l: np.ndarray,
    bed_r: np.ndarray,
    sr: int,
    phase2_start_sec: float = 55.0,
    phase3_start_sec: float = 110.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble 3-chapter binaural ear-licking spatial trajectory + target bed arc."""
    n = min(len(bed_l), len(bed_r))
    t_sec = np.linspace(0.0, n / sr, n, dtype=np.float64)

    # Smooth valley-aware alternating pan envelope: 0=Left stream, 1=Right stream, 0.5=Dual-ear wrap
    pan = np.zeros(n, dtype=np.float64)

    hop = max(int(round(0.10 * sr)), 1)
    n_win = n // hop
    comb_mono = 0.5 * (bed_l[: n_win * hop, 0] + bed_r[: n_win * hop, 1])
    rms100 = np.sqrt(np.mean(comb_mono.reshape(n_win, hop) ** 2, axis=1) + 1e-12)

    alt_end_sec = max(phase2_start_sec + 10.0, phase3_start_sec - 4.0)
    alt_end = min(n, int(round(alt_end_sec * sr)))
    cur_idx = 0
    cur_side = 0  # 0->L, 1->R
    alt_switches = 0
    while cur_idx < alt_end:
        t_cur = cur_idx / sr
        if t_cur < phase2_start_sec:
            dwell = 12.0 - 3.0 * (t_cur / max(phase2_start_sec, 1.0))
            xf_sec = 1.5
        else:
            dwell = 7.5 - 2.5 * min(1.0, (t_cur - phase2_start_sec) / max(alt_end_sec - phase2_start_sec, 1.0))
            xf_sec = 0.9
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

    # Blend smoothly into rich simultaneous dual-ear enveloping over [phase3_start_sec - 8s .. phase3_start_sec + 4s]
    blend_t0 = max(phase2_start_sec + 5.0, phase3_start_sec - 8.0)
    blend_dur = max(4.0, (phase3_start_sec + 4.0) - blend_t0)
    dual_blend = np.clip((t_sec - blend_t0) / blend_dur, 0.0, 1.0)
    pan[alt_end:] = 0.5

    # Equal-power gains for L stream vs R stream, morphing smoothly into dual-ear 0.72+0.72
    w_l_alt = np.cos(0.5 * math.pi * pan)
    w_r_alt = np.sin(0.5 * math.pi * pan)
    w_l = (1.0 - dual_blend) * w_l_alt + dual_blend * 0.72
    w_r = (1.0 - dual_blend) * w_r_alt + dual_blend * 0.72

    # Progressive bed loudness & spectral clarity arc (gentle -34 -> tease -28 -> climax -23.5 dBFS scale)
    low_gain_db = np.interp(t_sec, [0.0, phase2_start_sec, phase3_start_sec, 152.0, 180.0], [-4.5, -2.5, -1.5, -0.5, -0.5])
    high_gain_db = np.interp(t_sec, [0.0, phase2_start_sec, phase3_start_sec, 152.0, 180.0], [5.5, 7.5, 8.5, 9.0, 9.0])
    bed_l_bal = _balance_bed_multiband(bed_l, sr, low_gain_db, high_gain_db)
    bed_r_bal = _balance_bed_multiband(bed_r, sr, low_gain_db, high_gain_db)

    def _rms_db(arr1d: np.ndarray) -> float:
        return 20.0 * math.log10(math.sqrt(float(np.mean(arr1d * arr1d)) + 1e-12) + 1e-12)

    bed_l_bal *= 10.0 ** (max(-6.0, min(8.0, -29.0 - _rms_db(bed_l_bal[:, 0]))) / 20.0)
    bed_r_bal *= 10.0 ** (max(-6.0, min(8.0, -29.0 - _rms_db(bed_r_bal[:, 1]))) / 20.0)

    arc_db = np.interp(t_sec, [0.0, phase2_start_sec, phase3_start_sec, 148.0, 175.5, 180.0], [-5.5, -2.0, +0.5, +2.0, +2.5, +0.5])
    arc_lin = (10.0 ** (arc_db / 20.0))[:, None]

    out_l = bed_l_bal * arc_lin * w_l[:, None]
    out_r = bed_r_bal * arc_lin * w_r[:, None]
    meta = np.array([alt_switches], dtype=np.int64)
    return out_l, out_r, meta


def mix_3min_tw_track(
    bed_l_path: Path,
    bed_r_path: Path,
    voices_dir: Path,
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
    total_sec = float(script.get("total_sec", 180.0))
    n_samples = int(round(total_sec * sr))

    def _fit_len(arr: np.ndarray) -> np.ndarray:
        a = arr[:n_samples].astype(np.float64)
        if len(a) < n_samples:
            a = np.pad(a, ((0, n_samples - len(a)), (0, 0)))
        return a

    voice_report_path = voices_dir / "tw_voice_report.json"
    voice_meta = json.loads(voice_report_path.read_text(encoding="utf-8")) if voice_report_path.exists() else {}

    # Pass 1: Pre-process every enabled voice waveform to know exact durations before placement
    lines = [l for l in script["lines"] if l.get("enabled", True)]
    prepped: list[dict[str, Any]] = []
    for line in lines:
        lid = line["id"]
        wav_path = voices_dir / f"{lid}.wav"
        if not wav_path.exists():
            raise FileNotFoundError(f"找不到台V耳語音檔：{wav_path}")

        v_raw, v_sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
        if v_raw.ndim > 1:
            v_raw = v_raw.mean(axis=-1)
        if v_sr != sr:
            g = math.gcd(sr, v_sr)
            v_res = resample_poly(v_raw.astype(np.float64), sr // g, v_sr // g)
        else:
            v_res = v_raw.astype(np.float64)

        v_eq = _apply_close_mic_eq(v_res, sr)
        phase = int(line.get("phase", 1))
        is_cd = bool(line.get("is_countdown", False))
        target_v_db = -25.2 if phase == 1 else (-24.2 if phase == 2 else -23.2)

        v_trim = _trim_silence_edges(v_eq, sr, thresh_db=-40.0, pad_sec=0.04 if is_cd else 0.06)
        v_comp = _compact_internal_silences(
            v_trim, sr, thresh_db=-43.0, keep_sec=0.18 if is_cd else 0.28
        )
        hop_v = max(int(round(0.02 * sr)), 1)
        nv = len(v_comp) // hop_v
        if nv >= 2:
            f_rms = np.sqrt(np.mean(v_comp[: nv * hop_v].reshape(nv, hop_v) ** 2, axis=1) + 1e-12)
            f_db = 20.0 * np.log10(f_rms + 1e-12)
            act_v = f_rms[f_db > -48.0]
            v_rms = float(np.sqrt(np.mean(act_v * act_v))) if act_v.size > 0 else float(np.sqrt(np.mean(v_comp * v_comp)))
        else:
            v_rms = float(np.sqrt(np.mean(v_comp * v_comp)) + 1e-12)

        v_gain = min(6.0, 10.0 ** ((target_v_db - 20.0 * math.log10(max(v_rms, 1e-9))) / 20.0))
        v_comp *= v_gain

        ef = min(int(0.025 * sr), len(v_comp) // 6)
        if ef > 1:
            v_comp[:ef] *= np.sin(np.linspace(0.0, 0.5 * math.pi, ef))
            v_comp[-ef:] *= np.cos(np.linspace(0.0, 0.5 * math.pi, ef))

        v_stereo = _binaural_head_shadow(v_comp, line["ear"], sr)
        prepped.append(
            {
                "line": line,
                "stereo": v_stereo,
                "dur_sec": len(v_stereo) / sr,
                "phase": phase,
                "is_cd": is_cd,
            }
        )

    # Pass 2: Overlap-proof phase-anchored timeline inside [2.5s .. total_sec - 2.2s]
    dlg_items = [p for p in prepped if not p["is_cd"]]
    cd_items = [p for p in prepped if p["is_cd"]]

    cd_gap_sec = 0.14
    cd_end_sec = total_sec - 2.2
    cd_total_dur = sum(p["dur_sec"] for p in cd_items) + cd_gap_sec * max(0, len(cd_items) - 1)
    cd_start_sec = max(2.5, cd_end_sec - cd_total_dur)

    dlg_start_sec = 2.5
    dlg_end_sec = max(dlg_start_sec + 1.0, cd_start_sec - 1.5)
    sum_dlg_dur = sum(p["dur_sec"] for p in dlg_items)

    gap_weights = []
    trans_extras = []
    weight_map = {1: 1.30, 2: 1.40, 3: 0.85}
    for i in range(max(0, len(dlg_items) - 1)):
        p_cur = dlg_items[i]["phase"]
        p_nxt = dlg_items[i + 1]["phase"]
        gap_weights.append(weight_map.get(p_cur, 1.0))
        trans_extras.append(0.80 if p_cur != p_nxt else 0.0)

    min_gap_sec = 0.35
    total_avail_gap = max(0.0, (dlg_end_sec - dlg_start_sec) - sum_dlg_dur)
    base_req = min_gap_sec * len(gap_weights) + sum(trans_extras)
    schedule: list[tuple[dict[str, Any], float]] = []

    if total_avail_gap >= base_req:
        slack = total_avail_gap - base_req
        w_sum = max(sum(gap_weights), 1e-6)
        cur_t = dlg_start_sec
        for i, item in enumerate(dlg_items):
            schedule.append((item, cur_t))
            cur_t += item["dur_sec"]
            if i < len(gap_weights):
                cur_t += min_gap_sec + trans_extras[i] + slack * (gap_weights[i] / w_sum)
    else:
        scale_g = total_avail_gap / max(len(gap_weights), 1)
        cur_t = dlg_start_sec
        for i, item in enumerate(dlg_items):
            schedule.append((item, cur_t))
            cur_t += item["dur_sec"] + (scale_g if i < len(gap_weights) else 0.0)

    cur_cd_t = cd_start_sec
    for item in cd_items:
        schedule.append((item, cur_cd_t))
        cur_cd_t += item["dur_sec"] + cd_gap_sec

    phase2_starts = [t for it, t in schedule if it["phase"] == 2]
    phase3_starts = [t for it, t in schedule if it["phase"] == 3]
    phase2_start_sec = phase2_starts[0] if phase2_starts else 50.0
    phase3_start_sec = phase3_starts[0] if phase3_starts else 108.0

    bed_l_n = _fit_len(bed_l)
    bed_r_n = _fit_len(bed_r)
    bed_l_proc, bed_r_proc, bed_meta = _build_3min_spatial_bed(
        bed_l_n, bed_r_n, sr, phase2_start_sec=phase2_start_sec, phase3_start_sec=phase3_start_sec
    )
    alt_switches = int(bed_meta[0])

    voice_bus = np.zeros((n_samples, 2), dtype=np.float64)
    duck_tgt_l = np.ones(n_samples, dtype=np.float64)
    duck_tgt_r = np.ones(n_samples, dtype=np.float64)
    placed_lines: list[dict[str, Any]] = []

    for item, start_sec in schedule:
        line = item["line"]
        lid = line["id"]
        v_stereo = item["stereo"]
        start_idx = max(0, int(round(start_sec * sr)))
        end_idx = min(n_samples - int(round(1.0 * sr)), start_idx + len(v_stereo))
        if end_idx <= start_idx:
            raise RuntimeError(f"Line {lid} overflows 180s track bounds ({start_sec:.2f}s)")
        seg_len = end_idx - start_idx
        voice_bus[start_idx:end_idx] += v_stereo[:seg_len]

        duck_lin = 10.0 ** (float(line["duck_db"]) / 20.0)
        if line["ear"] == "L":
            duck_tgt_l[start_idx:end_idx] = np.minimum(duck_tgt_l[start_idx:end_idx], duck_lin)
            duck_tgt_r[start_idx:end_idx] = np.minimum(duck_tgt_r[start_idx:end_idx], 10.0 ** (-2.0 / 20.0))
        elif line["ear"] == "R":
            duck_tgt_r[start_idx:end_idx] = np.minimum(duck_tgt_r[start_idx:end_idx], duck_lin)
            duck_tgt_l[start_idx:end_idx] = np.minimum(duck_tgt_l[start_idx:end_idx], 10.0 ** (-2.0 / 20.0))
        else:
            duck_tgt_l[start_idx:end_idx] = np.minimum(duck_tgt_l[start_idx:end_idx], duck_lin)
            duck_tgt_r[start_idx:end_idx] = np.minimum(duck_tgt_r[start_idx:end_idx], duck_lin)

        placed_lines.append(
            {
                "id": lid,
                "phase": item["phase"],
                "is_countdown": item["is_cd"],
                "count": line.get("count"),
                "start_sec": round(start_idx / sr, 2),
                "end_sec": round(end_idx / sr, 2),
                "duration_sec": round(seg_len / sr, 2),
                "ear": line["ear"],
                "duck_db": line["duck_db"],
                "text": line["text"],
            }
        )

    sc_l = _smooth_sidechain_gain(duck_tgt_l, sr, attack_ms=150.0, release_ms=300.0)[:, None]
    sc_r = _smooth_sidechain_gain(duck_tgt_r, sr, attack_ms=150.0, release_ms=300.0)[:, None]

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

    qa = {
        "duration_sec": round(n_samples / sr, 3),
        "sample_rate": sr,
        "master_rms_db": round(rms_master, 2),
        "master_peak_db": round(peak_master, 2),
        "bed_rms_db": round(rms_bed, 2),
        "voice_active_rms_db": round(rms_voice, 2),
        "bed_alt_switches": alt_switches,
        "placed_lines": placed_lines,
        "tts_report": voice_meta,
    }
    out_qa.write_text(json.dumps(qa, indent=2, ensure_ascii=False), encoding="utf-8")

    tbl = Table(title=f"3 分鐘台V遞進耳語倒數＋雙耳舔耳母帶完成（RMS={rms_master:.1f}dBFS, Peak={peak_master:.1f}dBFS）")
    tbl.add_column("ID", style="bold cyan")
    tbl.add_column("Phase", justify="center")
    tbl.add_column("方位", justify="center")
    tbl.add_column("時段 (秒)")
    tbl.add_column("壓低 (dB)", justify="right")
    for pl in placed_lines:
        tbl.add_row(
            pl["id"],
            str(pl["phase"]),
            pl["ear"],
            f"{pl['start_sec']:.1f}s – {pl['end_sec']:.1f}s ({pl['duration_sec']:.2f}s)",
            f"{pl['duck_db']:+.1f}",
        )
    console.print(tbl)
    return qa


def main() -> None:
    parser = argparse.ArgumentParser(description="混音 3 分鐘台V遞進耳語射精倒數與雙耳舔耳床軌")
    parser.add_argument("--bed-l", default="data/tmp/tw_3min_bed/bed_3min_L.flac")
    parser.add_argument("--bed-r", default="data/tmp/tw_3min_bed/bed_3min_R.flac")
    parser.add_argument("--voices-dir", default="data/tmp/tw_3min_voices")
    parser.add_argument("--script-json", default="data/tmp/tw_3min_script.json")
    parser.add_argument("--out-master", default="data/neural_demos/asmr_3min_tw_erotic_countdown_master.flac")
    parser.add_argument("--out-voice-only", default="data/neural_demos/asmr_3min_tw_erotic_countdown_voice_only.flac")
    parser.add_argument("--out-qa", default="data/neural_demos/asmr_3min_tw_erotic_countdown_qa.json")
    args = parser.parse_args()

    mix_3min_tw_track(
        bed_l_path=Path(args.bed_l),
        bed_r_path=Path(args.bed_r),
        voices_dir=Path(args.voices_dir),
        script_json=Path(args.script_json),
        out_master=Path(args.out_master),
        out_voice_only=Path(args.out_voice_only),
        out_qa=Path(args.out_qa),
    )


if __name__ == "__main__":
    main()
