"""Binaural 1-minute escalating Chinese countdown + neural ear-licking mixer & objective QA."""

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
from scipy.signal import butter, resample_poly, sosfilt, sosfiltfilt

console = Console()


def _biquad_shelf_or_peak_sos(
    kind: str, f0: float, db_gain: float, q_or_s: float, sr: int
) -> np.ndarray:
    """Exact RBJ Audio EQ Cookbook second-order section (shape (1, 6))."""
    a_amp = 10.0 ** (db_gain / 40.0)
    w0 = 2.0 * math.pi * f0 / sr
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)

    if kind == "peaking":
        alpha = sin_w0 / (2.0 * q_or_s)
        b0 = 1.0 + alpha * a_amp
        b1 = -2.0 * cos_w0
        b2 = 1.0 - alpha * a_amp
        a0 = 1.0 + alpha / a_amp
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha / a_amp
    elif kind == "lowshelf":
        alpha = (sin_w0 / 2.0) * math.sqrt((a_amp + 1.0 / a_amp) * (1.0 / q_or_s - 1.0) + 2.0)
        sq = 2.0 * math.sqrt(a_amp) * alpha
        b0 = a_amp * ((a_amp + 1.0) - (a_amp - 1.0) * cos_w0 + sq)
        b1 = 2.0 * a_amp * ((a_amp - 1.0) - (a_amp + 1.0) * cos_w0)
        b2 = a_amp * ((a_amp + 1.0) - (a_amp - 1.0) * cos_w0 - sq)
        a0 = (a_amp + 1.0) + (a_amp - 1.0) * cos_w0 + sq
        a1 = -2.0 * ((a_amp - 1.0) + (a_amp + 1.0) * cos_w0)
        a2 = (a_amp + 1.0) + (a_amp - 1.0) * cos_w0 - sq
    elif kind == "highshelf":
        alpha = (sin_w0 / 2.0) * math.sqrt((a_amp + 1.0 / a_amp) * (1.0 / q_or_s - 1.0) + 2.0)
        sq = 2.0 * math.sqrt(a_amp) * alpha
        b0 = a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cos_w0 + sq)
        b1 = -2.0 * a_amp * ((a_amp - 1.0) + (a_amp + 1.0) * cos_w0)
        b2 = a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cos_w0 - sq)
        a0 = (a_amp + 1.0) - (a_amp - 1.0) * cos_w0 + sq
        a1 = 2.0 * ((a_amp - 1.0) - (a_amp + 1.0) * cos_w0)
        a2 = (a_amp + 1.0) - (a_amp - 1.0) * cos_w0 - sq
    else:
        raise ValueError(f"Unknown EQ kind: {kind}")

    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _compact_internal_silences(
    mono: np.ndarray, sr: int, thresh_db: float = -48.0, keep_sec: float = 0.40
) -> np.ndarray:
    """Shorten overly long dead gaps (< thresh_db after level-match) to keep_sec while preserving dramatic pauses."""
    hop = max(int(round(0.02 * sr)), 1)
    n_frames = len(mono) // hop
    keep_samples = int(round(keep_sec * sr))
    fade_samples = min(int(round(0.025 * sr)), keep_samples // 4)
    if n_frames < 4 or keep_samples < 4:
        return mono

    frames = mono[: n_frames * hop].reshape(n_frames, hop)
    db = 20.0 * np.log10(np.sqrt(np.mean(frames * frames, axis=1) + 1e-12) + 1e-12)
    sil = db < thresh_db

    chunks: list[np.ndarray] = []
    pos_s = 0
    i = 0
    while i < n_frames:
        if not sil[i]:
            i += 1
            continue
        j = i
        while j < n_frames and sil[j]:
            j += 1
        s0, s1 = i * hop, j * hop
        if (s1 - s0) > keep_samples:
            if s0 > pos_s:
                chunks.append(mono[pos_s:s0])
            head_k = keep_samples // 2
            tail_k = keep_samples - head_k
            gap_seg = np.concatenate([mono[s0 : s0 + head_k], mono[s1 - tail_k : s1]])
            if fade_samples > 1:
                half_f = min(fade_samples, head_k, tail_k)
                t_c = np.linspace(0.0, 0.5 * math.pi, half_f)
                left_tail = mono[s0 + head_k - half_f : s0 + head_k] * np.cos(t_c)
                right_head = mono[s1 - tail_k : s1 - tail_k + half_f] * np.sin(t_c)
                gap_seg = np.concatenate(
                    [
                        mono[s0 : s0 + head_k - half_f],
                        left_tail + right_head,
                        mono[s1 - tail_k + half_f : s1],
                    ]
                )
            chunks.append(gap_seg)
            pos_s = s1
        i = j

    if pos_s < len(mono):
        chunks.append(mono[pos_s:])
    return np.concatenate(chunks) if chunks else mono


def _apply_close_mic_eq(mono: np.ndarray, sr: int) -> np.ndarray:
    """Close-mic intimate vocal warmth EQ: 60Hz HPF, +2.5dB@180Hz, -1.5dB@3kHz, +2.5dB@7.5kHz."""
    x = mono.astype(np.float64, copy=False)
    if len(x) < 64:
        return x
    sos = np.vstack(
        [
            butter(2, 60.0, btype="highpass", fs=sr, output="sos"),
            _biquad_shelf_or_peak_sos("lowshelf", 180.0, 2.5, 0.7, sr),
            _biquad_shelf_or_peak_sos("peaking", 3000.0, -1.5, 1.2, sr),
            _biquad_shelf_or_peak_sos("highshelf", 7500.0, 2.5, 0.7, sr),
        ]
    )
    return sosfiltfilt(sos, x)


def _binaural_head_shadow(mono: np.ndarray, ear: str, sr: int) -> np.ndarray:
    """Place dry mono whisper on L / R / center using true head-shadow ILD + ITD + LPF."""
    n = len(mono)
    out = np.zeros((n, 2), dtype=np.float64)
    if ear in ("L", "R"):
        sos_shadow = butter(2, 2800.0, btype="lowpass", fs=sr, output="sos")
        itd_samples = max(int(round(0.00055 * sr)), 1)  # 0.55 ms (~24 samples @ 44.1kHz)
        shadow_gain = 10.0 ** (-15.0 / 20.0)
        far_sig = np.zeros(n, dtype=np.float64)
        if n > itd_samples:
            far_sig[itd_samples:] = sosfilt(sos_shadow, mono[:-itd_samples]) * shadow_gain
        if ear == "L":
            out[:, 0] = mono
            out[:, 1] = far_sig
        else:
            out[:, 0] = far_sig
            out[:, 1] = mono
    else:
        # Center intimate close wrap with gentle 0.15 ms binaural air width
        d = max(int(round(0.00015 * sr)), 1)
        out[:, 0] = 0.76 * mono
        if n > d:
            out[d:, 1] = 0.76 * mono[:-d]
        else:
            out[:, 1] = 0.76 * mono
    return out


def _smooth_sidechain_gain(env_db_mask: np.ndarray, sr: int, attack_ms: float = 150.0, release_ms: float = 300.0) -> np.ndarray:
    """Convert target per-sample gain (linear <= 1.0) into click-free attack/release curve."""
    a_coef = math.exp(-1.0 / max(attack_ms * sr / 1000.0, 1.0))
    r_coef = math.exp(-1.0 / max(release_ms * sr / 1000.0, 1.0))
    out = np.ones_like(env_db_mask, dtype=np.float64)
    cur = 1.0
    for i in range(len(env_db_mask)):
        tgt = float(env_db_mask[i])
        coef = a_coef if tgt < cur else r_coef
        cur = coef * cur + (1.0 - coef) * tgt
        out[i] = cur
    return out


def mix_countdown_track(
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
        raise ValueError("Bed sample rates mismatch")

    total_sec = 60.0
    n_samples = int(round(total_sec * sr))
    bed_l = bed_l[:n_samples].astype(np.float64)
    bed_r = bed_r[:n_samples].astype(np.float64)
    if len(bed_l) < n_samples:
        bed_l = np.pad(bed_l, ((0, n_samples - len(bed_l)), (0, 0)))
    if len(bed_r) < n_samples:
        bed_r = np.pad(bed_r, ((0, n_samples - len(bed_r)), (0, 0)))

    # Normalize bed streams gently and apply 180Hz mouth-clarity balance so saliva detail pops cleanly
    def _act_rms_db(x1d: np.ndarray) -> float:
        return 20.0 * math.log10(math.sqrt(float(np.mean(x1d * x1d)) + 1e-12) + 1e-12)

    def _balance_bed_clarity(bed: np.ndarray) -> np.ndarray:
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
            db_env = np.full(len(bed), _act_rms_db(bed.mean(axis=1)), dtype=np.float64)
        gate = np.clip((db_env - (-56.0)) / 8.0, 0.0, 1.0)[:, None]
        low_gain = 10.0 ** (-2.5 / 20.0)
        high_gain = 1.0 + gate * ((10.0 ** (8.0 / 20.0)) - 1.0)
        return low * low_gain + high * high_gain

    bed_l = _balance_bed_clarity(bed_l)
    bed_r = _balance_bed_clarity(bed_r)

    l_db = _act_rms_db(bed_l[:, 0])
    r_db = _act_rms_db(bed_r[:, 1])
    target_bed_ch_db = -29.0
    bed_l *= 10.0 ** (max(-6.0, min(8.0, target_bed_ch_db - l_db)) / 20.0)
    bed_r *= 10.0 ** (max(-6.0, min(8.0, target_bed_ch_db - r_db)) / 20.0)

    # Progressive bed arc: -6.0 dB at 0s -> -2.5 dB at 20s -> 0.0 dB climax at 40..60s
    t_sec = np.linspace(0.0, total_sec, n_samples, dtype=np.float64)
    bed_arc_db = np.interp(t_sec, np.array([0.0, 20.0, 40.0, 60.0]), np.array([-6.0, -2.5, 0.0, 0.0]))
    bed_arc_lin = (10.0 ** (bed_arc_db / 20.0))[:, None]
    bed_l *= bed_arc_lin
    bed_r *= bed_arc_lin

    script = json.loads(script_json.read_text(encoding="utf-8"))
    voice_report_path = voices_dir / "countdown_voice_report.json"
    voice_meta = json.loads(voice_report_path.read_text(encoding="utf-8")) if voice_report_path.exists() else {}

    voice_bus = np.zeros((n_samples, 2), dtype=np.float64)
    duck_tgt_l = np.ones(n_samples, dtype=np.float64)
    duck_tgt_r = np.ones(n_samples, dtype=np.float64)

    placed_lines: list[dict[str, Any]] = []
    prev_end_idx = 0
    gap_samples = int(round(0.35 * sr))
    for line in script["lines"]:
        lid = line["id"]
        wav_path = voices_dir / f"{lid}.wav"
        if not wav_path.exists():
            raise FileNotFoundError(f"找不到倒數音檔：{wav_path}")

        v_raw, v_sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
        if v_raw.ndim > 1:
            v_raw = v_raw.mean(axis=-1)
        if v_sr != sr:
            g = math.gcd(sr, v_sr)
            v_res = resample_poly(v_raw.astype(np.float64), sr // g, v_sr // g)
        else:
            v_res = v_raw.astype(np.float64)

        v_eq = _apply_close_mic_eq(v_res, sr)
        # Level-match whisper cleanly around -24.5 dBFS mono (strong clear intimate voice)
        v_rms = math.sqrt(float(np.mean(v_eq * v_eq)) + 1e-12)
        v_gain = 10.0 ** ((-24.5 - 20.0 * math.log10(v_rms + 1e-12)) / 20.0)
        v_eq *= min(v_gain, 6.0)
        v_eq = _compact_internal_silences(v_eq, sr, thresh_db=-48.0, keep_sec=0.40)

        # Gentle 25ms edge fade on voice phrase
        ef = min(int(0.025 * sr), len(v_eq) // 6)
        if ef > 1:
            v_eq[:ef] *= np.sin(np.linspace(0.0, 0.5 * math.pi, ef))
            v_eq[-ef:] *= np.cos(np.linspace(0.0, 0.5 * math.pi, ef))

        v_stereo = _binaural_head_shadow(v_eq, line["ear"], sr)
        raw_start = max(0, int(round(float(line["target_sec"]) * sr)))
        if prev_end_idx > 0:
            raw_start = max(raw_start, prev_end_idx + gap_samples)
        start_idx = min(raw_start, max(0, n_samples - len(v_stereo) - int(round(0.2 * sr))))
        end_idx = min(n_samples, start_idx + len(v_stereo))
        if end_idx <= start_idx:
            continue
        prev_end_idx = end_idx
        seg_len = end_idx - start_idx
        voice_bus[start_idx:end_idx] += v_stereo[:seg_len]

        duck_lin = 10.0 ** (float(line["duck_db"]) / 20.0)
        if line["ear"] == "L":
            duck_tgt_l[start_idx:end_idx] = np.minimum(duck_tgt_l[start_idx:end_idx], duck_lin)
            # Light -2 dB sympathy duck on right ear so voice always pops clearly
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
                "count": line["count"],
                "start_sec": round(start_idx / sr, 2),
                "end_sec": round(end_idx / sr, 2),
                "duration_sec": round(seg_len / sr, 2),
                "ear": line["ear"],
                "duck_db": line["duck_db"],
            }
        )

    sc_l = _smooth_sidechain_gain(duck_tgt_l, sr, attack_ms=150.0, release_ms=300.0)[:, None]
    sc_r = _smooth_sidechain_gain(duck_tgt_r, sr, attack_ms=150.0, release_ms=300.0)[:, None]

    # Sum ear-ducked L+R neural licking bed + close-mic binaural voices
    bed_mix = 0.72 * (bed_l * sc_l) + 0.72 * (bed_r * sc_r)
    sos_hp = butter(2, 35.0, btype="highpass", fs=sr, output="sos")
    bed_mix = sosfiltfilt(sos_hp, bed_mix, axis=0)

    master = bed_mix + voice_bus

    # Gentle stereo-linked -1.5 dBFS soft peak limiter & intro/outro fade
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
    rms_voice_active = 20.0 * math.log10(math.sqrt(float(np.mean(voice_bus[np.abs(voice_bus[:, 0]) + np.abs(voice_bus[:, 1]) > 1e-4] ** 2)) + 1e-12))
    peak_master = 20.0 * math.log10(float(np.max(np.abs(master))) + 1e-12)

    qa = {
        "duration_sec": round(n_samples / sr, 3),
        "sample_rate": sr,
        "master_rms_db": round(rms_master, 2),
        "master_peak_db": round(peak_master, 2),
        "bed_rms_db": round(rms_bed, 2),
        "voice_active_rms_db": round(rms_voice_active, 2),
        "placed_lines": placed_lines,
        "tts_report": voice_meta,
    }
    out_qa.write_text(json.dumps(qa, indent=2, ensure_ascii=False), encoding="utf-8")

    tbl = Table(title=f"1 分鐘中文倒數＋雙耳舔耳合成完成（RMS={rms_master:.1f}dBFS, Peak={peak_master:.1f}dBFS）")
    tbl.add_column("編號", style="bold cyan")
    tbl.add_column("方位", justify="center")
    tbl.add_column("時段 (秒)")
    tbl.add_column("同耳壓低 (dB)", justify="right")
    for pl in placed_lines:
        tbl.add_row(pl["id"], pl["ear"], f"{pl['start_sec']:.1f}s – {pl['end_sec']:.1f}s ({pl['duration_sec']:.2f}s)", f"{pl['duck_db']:+.1f}")
    console.print(tbl)
    return qa


def main() -> None:
    parser = argparse.ArgumentParser(description="混音 1 分鐘雙耳中文倒數耳語與神經網路舔耳床軌")
    parser.add_argument("--bed-l", default="data/neural_demos/countdown_bed_L.flac")
    parser.add_argument("--bed-r", default="data/neural_demos/countdown_bed_R.flac")
    parser.add_argument("--voices-dir", default="data/tmp/countdown_voices")
    parser.add_argument("--script-json", default="data/tmp/countdown_script.json")
    parser.add_argument("--out-master", default="data/neural_demos/asmr_1min_zh_countdown_master.flac")
    parser.add_argument("--out-voice-only", default="data/neural_demos/asmr_1min_zh_countdown_voice_only.flac")
    parser.add_argument("--out-qa", default="data/neural_demos/asmr_1min_zh_countdown_qa.json")
    args = parser.parse_args()

    mix_countdown_track(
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
