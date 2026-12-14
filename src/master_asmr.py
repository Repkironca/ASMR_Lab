"""YouTube-grade ASMR mastering: HPF, gated wetness exciter, >250Hz mouth-band progression & linked limiter."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import soundfile as sf
from rich.console import Console
from scipy.signal import butter, sosfiltfilt

console = Console()


def master_asmr_track(in_path: Path, out_path: Path) -> dict[str, float]:
    audio, sr = sf.read(str(in_path), dtype="float32", always_2d=True)
    if audio.shape[1] < 2:
        raise ValueError("Input must be stereo audio.")

    x = audio.astype(np.float64)
    n_samples = x.shape[0]

    # 1. 35 Hz zero-phase 2nd-order Butterworth high-pass filter (removes sub-sonic DC/rumble)
    sos_hp = butter(2, 35.0, btype="highpass", fs=sr, output="sos")
    x = sosfiltfilt(sos_hp, x, axis=0)

    # 2. Gated ASMR Wetness Exciter (7.5 kHz - 16.5 kHz bandpass, silent pauses completely untouched)
    hop_50 = max(int(0.05 * sr), 1)
    n_50 = n_samples // hop_50
    if n_50 >= 2:
        trimmed = x[: n_50 * hop_50]
        frames_50 = trimmed.reshape(n_50, hop_50, 2)
        rms_50 = np.sqrt(np.mean(frames_50 * frames_50, axis=(1, 2)) + 1e-12)
        db_50 = 20.0 * np.log10(rms_50 + 1e-12)
        gate_50 = np.clip((db_50 - (-52.0)) / 10.0, 0.0, 1.0)
        centers = (np.arange(n_50, dtype=np.float64) + 0.5) * hop_50
        gate_samples = np.interp(np.arange(n_samples, dtype=np.float64), centers, gate_50)[:, None]
    else:
        gate_samples = np.ones((n_samples, 1), dtype=np.float64)

    sos_wet = butter(4, [7500.0, min(16500.0, 0.45 * sr)], btype="bandpass", fs=sr, output="sos")
    wet_band = sosfiltfilt(sos_wet, x, axis=0)
    x = x + 0.33 * gate_samples * wet_band

    # 2b. Post-HPF Section 4 (7:30-10:00) smooth L/R balance so audible Dual-Ear ILD stays < 1.0 dB
    sec4_start = int(round(3.0 * n_samples / 4.0))
    sec4_len = n_samples - sec4_start
    if sec4_len > sr * 4:
        q4_anchors: list[float] = [float(sec4_start)]
        q4_trims: list[float] = [0.0]
        s4_sub = sec4_len / 4.0
        for q in range(4):
            qi0 = sec4_start + int(round(q * s4_sub))
            qi1 = sec4_start + int(round((q + 1) * s4_sub)) if q < 3 else n_samples
            seg4 = x[qi0:qi1]
            ldb = 20.0 * math.log10(math.sqrt(float(np.mean(seg4[:, 0] ** 2)) + 1e-12))
            rdb = 20.0 * math.log10(math.sqrt(float(np.mean(seg4[:, 1] ** 2)) + 1e-12))
            trim_db = max(-3.5, min(3.5, 0.5 * (ldb - rdb)))
            if q == 0:
                q4_anchors.append(float(min(n_samples - 1, sec4_start + int(round(1.5 * sr)))))
                q4_trims.append(trim_db)
            q4_anchors.append(0.5 * (qi0 + qi1))
            q4_trims.append(trim_db)
        q4_anchors.append(float(n_samples - 1))
        q4_trims.append(q4_trims[-1])
        idx4 = np.arange(sec4_start, n_samples, dtype=np.float64)
        trim_curve = np.interp(idx4, np.array(q4_anchors), np.array(q4_trims))
        x[sec4_start:, 0] *= 10.0 ** (-trim_curve / 20.0)
        x[sec4_start:, 1] *= 10.0 ** (+trim_curve / 20.0)

    # 3. Noise-Gated Weak -> Strong Macro Loudness Arc via >250Hz Mouth-Band active RMS (zero hiss lift)
    hop_80 = max(int(0.08 * sr), 1)
    n_80 = n_samples // hop_80
    if n_80 >= 2:
        trimmed_80 = x[: n_80 * hop_80].reshape(n_80, hop_80, 2)
        db_80 = 20.0 * np.log10(np.sqrt(np.mean(trimmed_80 * trimmed_80, axis=(1, 2)) + 1e-12) + 1e-12)
        act_gate_80 = np.clip((db_80 - (-54.0)) / 9.0, 0.0, 1.0)
        centers_80 = (np.arange(n_80, dtype=np.float64) + 0.5) * hop_80
        act_gate = np.interp(np.arange(n_samples, dtype=np.float64), centers_80, act_gate_80)
    else:
        act_gate = np.ones(n_samples, dtype=np.float64)

    sos_mouth = butter(2, 250.0, btype="highpass", fs=sr, output="sos")
    x_mouth = sosfiltfilt(sos_mouth, x, axis=0)

    sec_len = n_samples / 4.0
    sub_sec = sec_len / 4.0
    centers_sub: list[float] = []
    gains_db_sub: list[float] = []

    target_mouth_dbs = [-34.0, -31.0, -28.0, -25.0]
    hop_100 = max(sr // 10, 1)

    for s_idx in range(4):
        for q_idx in range(4):
            i0 = int(round(s_idx * sec_len + q_idx * sub_sec))
            i1 = int(round(s_idx * sec_len + (q_idx + 1) * sub_sec))
            i1 = min(n_samples, max(i0 + sr, i1))

            seg_mouth = x_mouth[i0:i1]
            nw = seg_mouth.shape[0] // hop_100
            if nw >= 4:
                wm = seg_mouth[: nw * hop_100].reshape(nw, hop_100, 2)
                m_db = 20.0 * np.log10(np.sqrt(np.mean(wm * wm, axis=(1, 2)) + 1e-12) + 1e-12)
                act_mask = m_db > -50.0
                active_mouth_db = float(np.mean(m_db[act_mask])) if np.any(act_mask) else float(np.median(m_db))
            else:
                active_mouth_db = 20.0 * math.log10(math.sqrt(float(np.mean(seg_mouth * seg_mouth)) + 1e-12))

            desired_gain_db = max(-4.0, min(12.0, target_mouth_dbs[q_idx] - active_mouth_db))
            centers_sub.append(0.5 * (i0 + i1))
            gains_db_sub.append(desired_gain_db)

    macro_db = np.interp(
        np.arange(n_samples, dtype=np.float64),
        np.array(centers_sub, dtype=np.float64),
        np.array(gains_db_sub, dtype=np.float64),
    )
    eff_gain_db = act_gate * np.maximum(macro_db, 0.0) + np.minimum(macro_db, 0.0)
    x = x * (10.0 ** (eff_gain_db / 20.0))[:, None]

    # 4. Gentle 2:1 stereo-linked soft-knee saliva click tamer above -14 dBFS (preserves ILD 100%)
    thresh = 10.0 ** (-14.0 / 20.0)
    inst_peak = np.maximum(np.abs(x[:, 0]), np.abs(x[:, 1]))
    # Smooth envelope with ~3ms boxcar so micro-transients are smoothly rounded without harmonic buzz
    sm_len = max(int(round(0.003 * sr)), 1)
    env = np.convolve(inst_peak, np.ones(sm_len, dtype=np.float64) / sm_len, mode="same")
    env = np.maximum(env, inst_peak * 0.85)
    tame_gain = np.ones(n_samples, dtype=np.float64)
    over = env > thresh
    if np.any(over):
        tame_gain[over] = np.sqrt(thresh / env[over])
    x = x * tame_gain[:, None]

    # 5. YouTube-safe stereo-linked soft peak limiter (-1.5 dBFS ceiling = 0.8414, preserves ILD 100%)
    ceiling = 10.0 ** (-1.5 / 20.0)
    knee = 0.70
    pk_stereo = np.maximum(np.abs(x[:, 0]), np.abs(x[:, 1]))
    over_lim = pk_stereo > knee
    if np.any(over_lim):
        headroom = ceiling - knee
        scaled = (pk_stereo[over_lim] - knee) / max(headroom, 1e-6)
        target_amp = knee + headroom * np.tanh(scaled)
        lim_gain = np.ones(n_samples, dtype=np.float64)
        lim_gain[over_lim] = target_amp / np.maximum(pk_stereo[over_lim], 1e-9)
        x = x * lim_gain[:, None]
    x = np.clip(x, -ceiling, ceiling)

    # Gentle 3.0s intro fade-in and 4.0s outro fade-out
    f_in = min(int(3.0 * sr), n_samples // 10)
    f_out = min(int(4.0 * sr), n_samples // 10)
    if f_in > 1:
        x[:f_in] *= np.sin(np.linspace(0.0, 0.5 * math.pi, f_in))[:, None]
    if f_out > 1:
        x[-f_out:] *= np.cos(np.linspace(0.0, 0.5 * math.pi, f_out))[:, None]

    out_arr = x.astype(np.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), out_arr, sr, subtype="PCM_16", format="FLAC")

    rms_all = 20.0 * math.log10(math.sqrt(float(np.mean(x * x)) + 1e-12))
    peak_all = 20.0 * math.log10(float(np.max(np.abs(x))) + 1e-12)
    console.print(
        f"[green]母帶處理完成：{out_path} ({n_samples/sr:.2f}s | RMS={rms_all:.2f}dBFS | Peak={peak_all:.2f}dBFS)[/green]"
    )
    return {"duration_sec": round(n_samples / sr, 3), "rms_db": round(rms_all, 2), "peak_db": round(peak_all, 2)}


def main() -> None:
    parser = argparse.ArgumentParser(description="YouTube ASMR 母帶處理（>250Hz 感知強弱動態 / 動態補濕 / 雙耳連動限幅）")
    parser.add_argument("--in-file", default="data/neural_demos/asmr_10min_raw.flac")
    parser.add_argument("--out-file", default="data/neural_demos/asmr_10min_master.flac")
    args = parser.parse_args()
    master_asmr_track(Path(args.in_file), Path(args.out_file))


if __name__ == "__main__":
    main()
