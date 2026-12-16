"""YouTube-safe ASMR mastering: progressive <160Hz tilt, breath/friction de-harsher, RMS leveler, wetness exciter & linked limiter."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import soundfile as sf
from rich.console import Console
from scipy.signal import butter, sosfiltfilt

console = Console()


def _frame_rms_envelope(sig_stereo: np.ndarray, sr: int, win_ms: float) -> np.ndarray:
    """Compute smoothly interpolated stereo-linked RMS envelope (shape N) in dBFS."""
    n_samples = sig_stereo.shape[0]
    hop = max(int(round(win_ms * sr / 1000.0)), 1)
    n_win = n_samples // hop
    if n_win < 2:
        rms = math.sqrt(float(np.mean(sig_stereo * sig_stereo)) + 1e-12)
        return np.full(n_samples, 20.0 * math.log10(rms + 1e-12), dtype=np.float64)

    trimmed = sig_stereo[: n_win * hop].reshape(n_win, hop, 2)
    rms_win = np.sqrt(np.mean(trimmed * trimmed, axis=(1, 2)) + 1e-12)
    db_win = 20.0 * np.log10(rms_win + 1e-12)
    centers = (np.arange(n_win, dtype=np.float64) + 0.5) * hop
    return np.interp(np.arange(n_samples, dtype=np.float64), centers, db_win)


def _window_active_rms_db(seg_stereo: np.ndarray, floor_db: float, hop_samples: int) -> float:
    nw = seg_stereo.shape[0] // hop_samples
    if nw < 4:
        return 20.0 * math.log10(math.sqrt(float(np.mean(seg_stereo * seg_stereo)) + 1e-12))
    wm = seg_stereo[: nw * hop_samples].reshape(nw, hop_samples, 2)
    m_db = 20.0 * np.log10(np.sqrt(np.mean(wm * wm, axis=(1, 2)) + 1e-12) + 1e-12)
    act_mask = m_db > floor_db
    return float(np.mean(m_db[act_mask])) if np.any(act_mask) else float(np.median(m_db))


def master_asmr_track(
    in_path: Path,
    out_path: Path,
    arc: str = "progressive",
    num_chapters: int = 8,
) -> dict[str, float]:
    audio, sr = sf.read(str(in_path), dtype="float32", always_2d=True)
    if audio.shape[1] < 2:
        raise ValueError("Input must be stereo audio.")

    x = audio.astype(np.float64)
    n_samples = x.shape[0]

    # 1. 35 Hz zero-phase 2nd-order Butterworth high-pass filter (removes sub-sonic DC/rumble)
    sos_hp = butter(2, 35.0, btype="highpass", fs=sr, output="sos")
    x = sosfiltfilt(sos_hp, x, axis=0)

    # 2. Complementary 180 Hz zero-phase split & independent low/high progressive balancing
    sos_lp = butter(2, 180.0, btype="lowpass", fs=sr, output="sos")
    x_low = sosfiltfilt(sos_lp, x, axis=0)
    x_high = x - x_low

    db_80 = _frame_rms_envelope(x, sr, win_ms=80.0)
    act_gate = np.clip((db_80 - (-56.0)) / 8.0, 0.0, 1.0)

    total_wins = max(4, num_chapters * 4)
    win_len = n_samples / float(total_wins)
    hop_100 = max(sr // 10, 1)
    centers_sub: list[float] = []
    gains_low_sub: list[float] = []
    gains_high_sub: list[float] = []
    t_low_sub: list[float] = []
    t_high_sub: list[float] = []

    for w_idx in range(total_wins):
        i0 = int(round(w_idx * win_len))
        i1 = int(round((w_idx + 1) * win_len)) if w_idx < total_wins - 1 else n_samples
        i1 = min(n_samples, max(i0 + sr, i1))

        prog = float(w_idx) / float(max(total_wins - 1, 1))
        if arc == "progressive":
            t_low = -35.0 + 11.5 * prog
            t_high = -39.0 + 6.0 * prog
        else:
            t_low = -29.0
            t_high = -36.0

        act_low_db = _window_active_rms_db(x_low[i0:i1], floor_db=-54.0, hop_samples=hop_100)
        act_high_db = _window_active_rms_db(x_high[i0:i1], floor_db=-58.0, hop_samples=hop_100)

        g_low_db = max(-12.0, min(6.0, t_low - act_low_db))
        g_high_db = max(-4.0, min(16.0, t_high - act_high_db))

        centers_sub.append(0.5 * (i0 + i1))
        gains_low_sub.append(g_low_db)
        gains_high_sub.append(g_high_db)
        t_low_sub.append(t_low)
        t_high_sub.append(t_high)

    idx_arr = np.arange(n_samples, dtype=np.float64)
    c_arr = np.array(centers_sub, dtype=np.float64)
    low_gain_db = np.interp(idx_arr, c_arr, np.array(gains_low_sub, dtype=np.float64))
    high_gain_db = np.interp(idx_arr, c_arr, np.array(gains_high_sub, dtype=np.float64))
    target_low_curve = np.interp(idx_arr, c_arr, np.array(t_low_sub, dtype=np.float64))
    target_high_curve = np.interp(idx_arr, c_arr, np.array(t_high_sub, dtype=np.float64))

    eff_low_db = act_gate * np.maximum(low_gain_db, 0.0) + np.minimum(low_gain_db, 0.0)
    eff_high_db = act_gate * np.maximum(high_gain_db, 0.0) + np.minimum(high_gain_db, 0.0)
    x_low = x_low * (10.0 ** (eff_low_db / 20.0))[:, None]
    x_high = x_high * (10.0 ** (eff_high_db / 20.0))[:, None]

    # 3a. Stereo-linked 2.2-5.5kHz harsh friction de-harsher on x_high (preserves L/R ILD)
    sos_harsh = butter(4, [2200.0, min(5500.0, 0.45 * sr)], btype="bandpass", fs=sr, output="sos")
    b_harsh = sosfiltfilt(sos_harsh, x_high, axis=0)
    db_harsh = _frame_rms_envelope(b_harsh, sr, win_ms=30.0)
    excess_h = np.maximum(0.0, db_harsh - (-28.0))
    cut_h_db = -np.minimum(5.5, excess_h * (1.0 - 1.0 / 2.5))
    sub_frac_h = (1.0 - (10.0 ** (cut_h_db / 20.0)))[:, None]
    x_high = x_high - sub_frac_h * b_harsh

    # 3b. Gated ASMR saliva wetness exciter on x_high (7.5-16.5kHz bandpass, silent pauses untouched)
    db_50 = _frame_rms_envelope(x_low + x_high, sr, win_ms=50.0)
    gate_samples = np.clip((db_50 - (-52.0)) / 10.0, 0.0, 1.0)[:, None]
    sos_wet = butter(4, [7500.0, min(16500.0, 0.45 * sr)], btype="bandpass", fs=sr, output="sos")
    wet_band = sosfiltfilt(sos_wet, x_high, axis=0)
    x_high = x_high + 0.25 * gate_samples * wet_band

    # 3c. Sudden air-puff tamer on x_low (40-220Hz, tracks progressive low-band ceiling + 4.0 dB)
    sos_puff = butter(2, [40.0, 220.0], btype="bandpass", fs=sr, output="sos")
    b_puff = sosfiltfilt(sos_puff, x_low, axis=0)
    db_puff = _frame_rms_envelope(b_puff, sr, win_ms=30.0)
    excess_p = np.maximum(0.0, db_puff - (target_low_curve + 4.0))
    cut_p_db = -np.minimum(5.0, excess_p * 0.65)
    sub_frac_p = (1.0 - (10.0 ** (cut_p_db / 20.0)))[:, None]
    x_low = x_low - sub_frac_p * b_puff

    x = x_low + x_high

    # 4. Sleep-safe stereo-linked smooth RMS leveler (150ms windows, centered on combined band target)
    db_lvl = _frame_rms_envelope(x, sr, win_ms=150.0)
    lvl_gate = np.clip((db_lvl - (-48.0)) / 4.0, 0.0, 1.0)
    target_comb_db = 10.0 * np.log10((10.0 ** (target_low_curve / 10.0)) + (10.0 ** (target_high_curve / 10.0)))
    over_cut_db = -np.minimum(6.0, np.maximum(0.0, db_lvl - (target_comb_db + 2.5)) * (1.0 - 1.0 / 2.2))
    under_lift_db = lvl_gate * np.clip(((target_comb_db - 2.5) - db_lvl) * 0.45, 0.0, 3.5)
    lvl_gain_db = over_cut_db + under_lift_db
    x = x * (10.0 ** (lvl_gain_db / 20.0))[:, None]

    # 7. Gentle 2:1 stereo-linked soft-knee saliva click tamer above -14 dBFS
    thresh = 10.0 ** (-14.0 / 20.0)
    inst_peak = np.maximum(np.abs(x[:, 0]), np.abs(x[:, 1]))
    sm_len = max(int(round(0.003 * sr)), 1)
    env = np.convolve(inst_peak, np.ones(sm_len, dtype=np.float64) / sm_len, mode="same")
    env = np.maximum(env, inst_peak * 0.85)
    tame_gain = np.ones(n_samples, dtype=np.float64)
    over = env > thresh
    if np.any(over):
        tame_gain[over] = np.sqrt(thresh / env[over])
    x = x * tame_gain[:, None]

    # 8. YouTube-safe stereo-linked soft peak limiter (-1.5 dBFS ceiling, preserves ILD 100%)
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

    # Gentle 3.0s intro fade-in and 5.0s outro fade-out
    f_in = min(int(3.0 * sr), n_samples // 10)
    f_out = min(int(5.0 * sr), n_samples // 10)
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
        f"[green]母帶處理完成 ({arc})：{out_path} ({n_samples/sr:.2f}s | RMS={rms_all:.2f}dBFS | Peak={peak_all:.2f}dBFS)[/green]"
    )
    return {"duration_sec": round(n_samples / sr, 3), "rms_db": round(rms_all, 2), "peak_db": round(peak_all, 2)}


def main() -> None:
    parser = argparse.ArgumentParser(description="ASMR 漸進母帶處理（低頻耳壓曲線 / 去刺耳去噴麥 / 睡前平滑等響 / 連動限幅）")
    parser.add_argument("--in-file", default="data/neural_demos/asmr_20min_raw.flac")
    parser.add_argument("--out-file", default="data/neural_demos/asmr_20min_master.flac")
    parser.add_argument("--arc", choices=["progressive", "flat"], default="progressive")
    parser.add_argument("--num-chapters", type=int, default=8)
    args = parser.parse_args()
    master_asmr_track(Path(args.in_file), Path(args.out_file), arc=args.arc, num_chapters=args.num_chapters)


if __name__ == "__main__":
    main()
