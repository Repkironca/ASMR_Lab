"""Non-destructive CLAP + acoustic DSP taxonomy clustering and human-in-the-loop labeling."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sqlite3
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from rich.console import Console
from rich.table import Table
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import minimize
from scipy.signal import butter, resample_poly, sosfiltfilt, welch
from scipy.stats import rankdata
from silero_vad_lite import SileroVAD

from .config_loader import load_config
from .db import connect_db
from .segment_tagger import _analyze_clip
from .speech_filter import (
    _is_whisper_real_speech,
    _score_audio_array_speech,
    _score_clip_speech,
)

console = Console()

# Acoustic prompt bank for zero-shot scoring & prototype naming suggestions (18 categories)
CANDIDATE_TAXONOMY: tuple[dict[str, Any], ...] = (
    {
        "id": "wet_ear_licking",
        "zh_name": "濕潤舔耳／濃稠口水",
        "prompts": [
            "close-up binaural wet tongue licking ear with thick sticky saliva and squelching mouth sounds",
            "intense wet ear licking ASMR with sloppy saliva texture and suction",
        ],
    },
    {
        "id": "gentle_ear_licking",
        "zh_name": "輕柔慢速舔耳／微濕貼耳",
        "prompts": [
            "gentle slow soft ear licking ASMR with light moist tongue strokes",
            "delicate slow binaural ear licking close to microphone without harsh clicks",
        ],
    },
    {
        "id": "ear_sucking",
        "zh_name": "深耳吮吸／強吸附口腔音",
        "prompts": [
            "deep binaural ear sucking ASMR with wet mouth suction popping and vacuum release",
            "intimate wet sucking and slurping inside dummy head ear canal",
        ],
    },
    {
        "id": "ear_biting_chewing",
        "zh_name": "咬耳朵／啃麥／齒感摩擦",
        "prompts": [
            "binaural ear biting and nibbling ASMR with sharp teeth crunching silicone ear",
            "close-up ear chewing and biting rubber microphone ear with crisp contacts",
        ],
    },
    {
        "id": "glass_screen_licking",
        "zh_name": "舔屏／玻璃板平面滑動",
        "prompts": [
            "wet tongue licking flat glass screen or acrylic surface close to stereo microphones",
            "centered wet licking gliding across smooth glass plate ASMR",
        ],
    },
    {
        "id": "ear_cleaning_scratching",
        "zh_name": "掏耳／棉棒／耳勺乾摩擦",
        "prompts": [
            "binaural ear cleaning ASMR with dry cotton swab scratching and ear pick scraping",
            "dry crisp earwax scraping and fluffy earpick brushing inside ear canal",
        ],
    },
    {
        "id": "tube_mic_friction",
        "zh_name": "管麥／海綿套近距乾摩擦",
        "prompts": [
            "extreme close-up dry rubbing friction on foam windshield or tube microphone capsule",
            "scratchy close-mic tactile rubbing and dense dry brushing on microphone mesh",
        ],
    },
    {
        "id": "breathy_ear_pressure",
        "zh_name": "重氣音吐息／貼耳吹氣低頻耳壓",
        "prompts": [
            "heavy warm breathy exhaling and blowing air directly into ear microphone causing low frequency ear pressure",
            "soft slow breathing and low rumble air pressure puffing inside binaural ear",
        ],
    },
    {
        "id": "whispering_talking",
        "zh_name": "耳語／輕聲說話",
        "prompts": [
            "soft female close-up whispering voice speaking quietly into binaural microphone",
            "intimate quiet spoken whispering and vocal consonants in ASMR",
        ],
    },
    {
        "id": "moaning_panting_vocal",
        "zh_name": "嬌喘／呻吟／帶喉音呼吸",
        "prompts": [
            "sensual voiced panting breathing sighs and soft feminine moaning vocalizations",
            "breathy voiced gasps and melodic throat sighs close to ear",
        ],
    },
    {
        "id": "mouth_clicks_popping",
        "zh_name": "口腔彈舌／咂嘴／跳跳糖清脆爆音",
        "prompts": [
            "crisp repetitive tongue clicking mouth popping and crackling popping candy ASMR",
            "sharp dry and wet staccato mouth clicks without long tongue drags",
        ],
    },
    {
        "id": "tapping_brushing_sleep",
        "zh_name": "敲擊／刷毛／助眠道具觸發音",
        "prompts": [
            "rhythmic fingernail tapping scratching and soft makeup brush sweeping ASMR triggers",
            "gentle repetitive object tapping and crinkling sleep trigger sounds",
        ],
    },
    {
        "id": "water_oil_squelch",
        "zh_name": "水聲／精油／黏液揉搓",
        "prompts": [
            "liquid water droplets oil lotion squelching and viscous slime bubbling ASMR",
            "wet foamy gel squeezing and oily bubbling texture sounds",
        ],
    },
    {
        "id": "wet_hand_rubbing",
        "zh_name": "濕滑手部節奏搓揉",
        "prompts": [
            "rhythmic wet lubricated skin hand rubbing and slippery stroking squelch sounds",
            "fast steady sliding wet skin friction with liquid squelching",
        ],
    },
    {
        "id": "deep_oral_slurping",
        "zh_name": "深喉口腔吞吐／重度濕吮吸",
        "prompts": [
            "rhythmic deep wet oral slurping gulping and hollow mouth cavity suction sounds",
            "heavy bubbly choking wet oral suction and deep throat saliva sounds",
        ],
    },
    {
        "id": "rhythmic_skin_slapping",
        "zh_name": "節奏性肌膚拍打／撞擊音",
        "prompts": [
            "repetitive rhythmic soft flesh slapping clapping and dull skin thud impacts",
            "steady percussive skin body thumping and moist patting impacts",
        ],
    },
    {
        "id": "vibrator_buzz_hum",
        "zh_name": "震動器嗡鳴／低頻馬達聲",
        "prompts": [
            "continuous steady low-frequency mechanical motor hum and vibrating buzz against microphone",
            "humming electric vibrator buzzing pressed near binaural ear",
        ],
    },
    {
        "id": "heartbeat_ambient_room",
        "zh_name": "心跳／極輕底噪／環境留白",
        "prompts": [
            "quiet studio room tone with soft muffled low heartbeat pulse or minimal breathing pause",
            "near-silent ambient pause with very faint cloth rustle or low thump",
        ],
    },
)

DSP_FEATURE_KEYS: tuple[str, ...] = (
    "sub_pressure_db",
    "dry_friction_db",
    "wet_saliva_db",
    "ultra_hf_db",
    "spectral_centroid_hz",
    "spectral_flatness",
    "zcr",
    "onset_rate_hz",
    "env_kurtosis",
    "pause_ratio",
    "abs_ild_mean_db",
    "ild_std_db",
    "lr_corr",
    "vad_speech_ratio",
    "env_lr_corr",
    "only_left_ratio",
    "only_right_ratio",
    "both_bal_ratio",
    "vad_left_ratio",
    "vad_right_ratio",
    "voicing_ratio",
    "voicing_p85",
)

SPATIAL_ZH_MAP: dict[str, str] = {
    "left_ear": "左耳單側",
    "right_ear": "右耳單側",
    "alternating_binaural": "雙耳交替",
    "simultaneous_binaural": "雙耳同時",
    "both_ears_simultaneous": "雙耳同時",
    "center_binaural": "雙耳居中同源",
}


def _format_mmss(sec: float) -> str:
    sec_i = max(0, int(round(float(sec))))
    m, s = divmod(sec_i, 60)
    return f"{m:02d}:{s:02d}"


def _build_telegram_url(channel_ref: str | None, channel_id: int | None, msg_id: int | None) -> str:
    if msg_id is None or int(msg_id) <= 0:
        return ""
    mid = int(msg_id)
    ref = (channel_ref or "").strip()
    if ref.startswith("https://t.me/") or ref.startswith("http://t.me/"):
        return f"https://t.me/{ref.split('t.me/', 1)[1].strip('/')}/{mid}?single"
    if ref.startswith("@"):
        return f"https://t.me/{ref.lstrip('@').strip('/')}/{mid}?single"
    if channel_id is not None and int(channel_id) > 0:
        return f"https://t.me/c/{int(channel_id)}/{mid}?single"
    return ""


def _display_title(orig_filename: str, caption_snippet: str, source_file: str) -> str:
    orig = (orig_filename or "").strip()
    cap = (caption_snippet or "").strip()
    if (not orig or orig.startswith("tg_")) and cap:
        return cap[:72]
    return orig or cap[:72] or source_file


def _load_manifest_lookup(db_path: Path) -> tuple[dict[tuple[str, int], dict[str, Any]], dict[int, dict[str, Any]]]:
    if not db_path.exists():
        return {}, {}
    conn = connect_db(db_path)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT id, job_name, channel_ref, channel_id, msg_id, orig_filename, caption_snippet, local_path, quality_tier FROM items"
    ).fetchall()
    conn.close()
    by_job_msg: dict[tuple[str, int], dict[str, Any]] = {}
    by_msg: dict[int, dict[str, Any]] = {}
    for r in rows:
        d = dict(r)
        mid = int(d["msg_id"] or 0)
        jname = str(d["job_name"] or "")
        if jname and mid:
            by_job_msg[(jname, mid)] = d
        if mid and mid not in by_msg:
            by_msg[mid] = d
    return by_job_msg, by_msg


def _load_whisper_index(
    audit_paths: list[Path],
) -> tuple[dict[str, dict[str, Any]], dict[str, list[tuple[float, float, str, str]]]]:
    """Load Whisper audits and project verified speech spans onto source-video absolute timelines."""
    w_map: dict[str, dict[str, Any]] = {}
    clip_starts: dict[str, float] = {}
    for meta_candidate in sorted(Path("data").glob("dataset_*/metadata.jsonl")):
        if meta_candidate.exists():
            for line in meta_candidate.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                fn = row.get("file_name")
                if fn:
                    clip_starts[fn] = float(row.get("source_start_sec", 0.0))

    intervals: dict[str, list[tuple[float, float, str, str]]] = defaultdict(list)
    for p in audit_paths:
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            fname = row.get("file_name")
            if fname:
                w_map[fname] = row
            src_file = str(row.get("source_file", ""))
            base_s0 = clip_starts.get(fname, -1.0)
            if src_file and base_s0 >= 0.0:
                for seg in row.get("segments", []):
                    seg_start = base_s0 + float(seg.get("start", 0.0))
                    seg_end = base_s0 + max(float(seg.get("end", 0.0)), float(seg.get("start", 0.0)) + 0.3)
                    rtag, txt = _is_whisper_real_speech(
                        {"text": seg.get("text", ""), "segments": [seg]},
                        source_start_sec=seg_start,
                    )
                    if rtag:
                        intervals[src_file].append((seg_start, seg_end, rtag, txt))

    return w_map, intervals


def _match_whisper_for_clip(
    rec: dict[str, Any],
    w_map: dict[str, dict[str, Any]],
    intervals: dict[str, list[tuple[float, float, str, str]]],
) -> tuple[str, str]:
    src_file = str(rec.get("source_file", ""))
    r0 = float(rec.get("source_start_sec", 0.0))
    r1 = float(rec.get("source_end_sec", 0.0))
    hits: list[tuple[str, str]] = []
    for s0, s1, rtag, txt in intervals.get(src_file, []):
        overlap = min(r1, s1) - max(r0, s0)
        if overlap >= 0.25:
            hits.append((rtag, txt))
    if hits:
        tags = list(dict.fromkeys(h[0] for h in hits))
        texts = list(dict.fromkeys(h[1] for h in hits if h[1]))
        return "+".join(tags), " / ".join(texts)[:200]
    w_rec = w_map.get(rec["file_name"])
    if w_rec is not None and not intervals.get(src_file):
        return _is_whisper_real_speech(w_rec, source_start_sec=r0)
    return "", ""


def _channel_speech_band_voicing(sig: np.ndarray, sr: int) -> tuple[float, float]:
    """Compute vectorized 120-3500 Hz harmonic voicing ratio and p85."""
    n = sig.shape[0]
    if n < max(int(0.1 * sr), 128):
        return 0.0, 0.0
    hi_hz = min(3500.0, 0.45 * sr)
    lo_hz = min(120.0, hi_hz * 0.5)
    sos = butter(4, [lo_hz / (0.5 * sr), hi_hz / (0.5 * sr)], btype="bandpass", output="sos")
    sig64 = sig.astype(np.float64, copy=False)
    bp = sosfiltfilt(sos, sig64) if n > 64 else sig64

    if sr == 44100:
        bp16 = resample_poly(bp, 160, 441)
    elif sr != 16000:
        g = math.gcd(16000, sr)
        bp16 = resample_poly(bp, 16000 // g, sr // g)
    else:
        bp16 = bp

    win = 640  # 40ms @ 16kHz
    hop = 320  # 20ms @ 16kHz
    if len(bp16) < win:
        return 0.0, 0.0

    frames = np.lib.stride_tricks.sliding_window_view(bp16, win)[::hop]
    rms_all = math.sqrt(float(np.mean(bp16 * bp16)) + 1e-12)
    frame_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    act = frames[frame_rms >= max(rms_all * 0.25, 1e-4)]
    if act.shape[0] == 0:
        return 0.0, 0.0

    act = act - np.mean(act, axis=1, keepdims=True)
    n_fft = 2048
    spec = np.fft.rfft(act, n=n_fft, axis=1)
    ac = np.fft.irfft(spec.real * spec.real + spec.imag * spec.imag, n=n_fft, axis=1)
    ac0 = np.maximum(ac[:, 0:1], 1e-12)
    ac_norm = ac[:, :win] / ac0
    pks = np.max(ac_norm[:, 35:161], axis=1)
    return float(np.mean(pks >= 0.45)), float(np.percentile(pks, 85))


def _compute_speech_band_voicing(clip: np.ndarray, sr: int) -> dict[str, float]:
    """Compute per-ear speech-band (120-3500 Hz) harmonic voicing metrics."""
    vr_l, vp_l = _channel_speech_band_voicing(clip[:, 0], sr)
    if clip.shape[1] >= 2:
        vr_r, vp_r = _channel_speech_band_voicing(clip[:, 1], sr)
    else:
        vr_r, vp_r = vr_l, vp_l
    return {
        "voicing_left_ratio": round(vr_l, 4),
        "voicing_right_ratio": round(vr_r, 4),
        "voicing_left_p85": round(vp_l, 4),
        "voicing_right_p85": round(vp_r, 4),
        "voicing_ratio": round(max(vr_l, vr_r), 4),
        "voicing_p85": round(max(vp_l, vp_r), 4),
    }


def _infer_vocal_side(vad_metrics: dict[str, Any], voicing_metrics: dict[str, float]) -> str:
    vad_side = str(vad_metrics.get("vad_vocal_side", "none"))
    if vad_side != "none":
        return vad_side
    vr_l = float(voicing_metrics.get("voicing_left_ratio", 0.0))
    vr_r = float(voicing_metrics.get("voicing_right_ratio", 0.0))
    if max(vr_l, vr_r) >= 0.30 and float(voicing_metrics.get("voicing_p85", 0.0)) >= 0.75:
        if vr_l >= 1.8 * max(vr_r, 0.02):
            return "left"
        if vr_r >= 1.8 * max(vr_l, 0.02):
            return "right"
        return "both"
    return "none"


def _compute_dsp_features(
    clip: np.ndarray,
    sr: int,
    base_rec: dict[str, Any],
    vad_metrics: dict[str, Any] | None = None,
    voicing_metrics: dict[str, float] | None = None,
) -> dict[str, float]:
    left = clip[:, 0].astype(np.float64, copy=False)
    right = clip[:, 1].astype(np.float64, copy=False) if clip.shape[1] >= 2 else left
    mono = 0.5 * (left + right)
    n = mono.shape[0]

    # Stereo Pearson correlation
    l_c = left - np.mean(left)
    r_c = right - np.mean(right)
    denom = math.sqrt(float(np.dot(l_c, l_c)) * float(np.dot(r_c, r_c)))
    lr_corr = float(max(-1.0, min(1.0, np.dot(l_c, r_c) / denom))) if denom > 1e-18 else 1.0

    # Zero-crossing rate
    zcr = float(np.mean((mono[:-1] * mono[1:]) < 0.0)) if n > 1 else 0.0

    # 20ms envelope kurtosis
    hop_20 = max(int(0.02 * sr), 1)
    n_20 = n // hop_20
    env_kurtosis = 3.0
    if n_20 >= 10:
        env20 = np.sqrt(np.mean(mono[: n_20 * hop_20].reshape(n_20, hop_20) ** 2, axis=1) + 1e-12)
        mu = float(np.mean(env20))
        sd = float(np.std(env20))
        if sd > 1e-9:
            env_kurtosis = float(np.clip(np.mean(((env20 - mu) / sd) ** 4), 1.0, 40.0))

    # Multi-band Welch PSD ratios referenced against 300Hz-2kHz mouth/mid body band
    nperseg = min(4096, max(n, 256))
    freqs, pxx = welch(mono, fs=sr, nperseg=nperseg)
    ref_p = float(np.sum(pxx[(freqs >= 300.0) & (freqs <= 2000.0)])) + 1e-18
    sub_p = float(np.sum(pxx[(freqs >= 20.0) & (freqs < 200.0)])) + 1e-18
    dry_p = float(np.sum(pxx[(freqs >= 2000.0) & (freqs < 5500.0)])) + 1e-18
    wet_p = float(np.sum(pxx[(freqs >= 5500.0) & (freqs < 15000.0)])) + 1e-18
    uhf_p = float(np.sum(pxx[(freqs >= 15000.0) & (freqs <= 20000.0)])) + 1e-18

    sub_pressure_db = 10.0 * math.log10(sub_p / ref_p)
    dry_friction_db = 10.0 * math.log10(dry_p / ref_p)
    wet_saliva_db = 10.0 * math.log10(wet_p / ref_p)
    ultra_hf_db = 10.0 * math.log10(uhf_p / ref_p)

    valid = (freqs >= 100.0) & (freqs <= 16000.0)
    if np.any(valid):
        vp = pxx[valid] + 1e-18
        vf = freqs[valid]
        spectral_centroid_hz = float(np.sum(vf * vp) / np.sum(vp))
        geo_mean = math.exp(float(np.mean(np.log(vp))))
        arith_mean = float(np.mean(vp))
        spectral_flatness = float(geo_mean / max(arith_mean, 1e-18))
    else:
        spectral_centroid_hz = 1000.0
        spectral_flatness = 0.0

    vm = vad_metrics or base_rec
    vom = voicing_metrics or base_rec
    vad_speech = float(vm.get("speech_ratio", vm.get("vad_speech_ratio", 0.0)))
    return {
        "sub_pressure_db": round(sub_pressure_db, 2),
        "dry_friction_db": round(dry_friction_db, 2),
        "wet_saliva_db": round(wet_saliva_db, 2),
        "ultra_hf_db": round(ultra_hf_db, 2),
        "spectral_centroid_hz": round(spectral_centroid_hz, 1),
        "spectral_flatness": round(spectral_flatness, 5),
        "zcr": round(zcr, 5),
        "onset_rate_hz": round(float(base_rec.get("onset_rate_hz", 0.0)), 3),
        "env_kurtosis": round(env_kurtosis, 3),
        "pause_ratio": round(float(base_rec.get("pause_ratio", 0.0)), 3),
        "abs_ild_mean_db": round(abs(float(base_rec.get("ild_mean_db", 0.0))), 2),
        "ild_std_db": round(float(base_rec.get("ild_std_db", 0.0)), 2),
        "lr_corr": round(float(base_rec.get("lr_corr", lr_corr)), 4),
        "vad_speech_ratio": round(vad_speech, 4),
        "env_lr_corr": round(float(base_rec.get("env_lr_corr", lr_corr)), 4),
        "only_left_ratio": round(float(base_rec.get("only_left_ratio", 0.0)), 4),
        "only_right_ratio": round(float(base_rec.get("only_right_ratio", 0.0)), 4),
        "both_bal_ratio": round(float(base_rec.get("both_bal_ratio", 0.0)), 4),
        "vad_left_ratio": round(float(vm.get("vad_left_ratio", vad_speech)), 4),
        "vad_right_ratio": round(float(vm.get("vad_right_ratio", vad_speech)), 4),
        "voicing_ratio": round(float(vom.get("voicing_ratio", 0.0)), 4),
        "voicing_p85": round(float(vom.get("voicing_p85", 0.0)), 4),
    }


def _extract_clip_acoustics(
    clip_audio: np.ndarray,
    sr: int,
    rec: dict[str, Any],
    vad: SileroVAD,
) -> dict[str, Any]:
    """Shared acoustic/spatial/VAD/voicing extraction for pack preparation and feature refresh."""
    analyzed = _analyze_clip(clip_audio, sr, rec.get("style_tags", ["ear licking"]))
    base_rec = {**rec, **analyzed} if analyzed else dict(rec)
    vad_metrics = _score_audio_array_speech(vad, clip_audio, sr, prob_thr=0.40)
    voicing_metrics = _compute_speech_band_voicing(clip_audio, sr)
    dsp = _compute_dsp_features(
        clip_audio, sr, base_rec, vad_metrics=vad_metrics, voicing_metrics=voicing_metrics
    )
    vocal_side = _infer_vocal_side(vad_metrics, voicing_metrics)
    return {
        **base_rec,
        **dsp,
        **voicing_metrics,
        "vad_speech_ratio": vad_metrics["speech_ratio"],
        "vad_left_ratio": vad_metrics["vad_left_ratio"],
        "vad_right_ratio": vad_metrics["vad_right_ratio"],
        "vad_left_max": vad_metrics["vad_left_max"],
        "vad_right_max": vad_metrics["vad_right_max"],
        "vad_max_prob": vad_metrics["max_speech_prob"],
        "vad_max_contiguous_ms": vad_metrics["max_contiguous_speech_ms"],
        "vad_vocal_side": vad_metrics["vad_vocal_side"],
        "vocal_side": vocal_side,
        "noise_floor_db": vad_metrics["noise_floor_db"],
    }


def _to_48k_mono_ogg(clip: np.ndarray, sr: int) -> np.ndarray:
    mono = 0.5 * (clip[:, 0] + clip[:, 1]) if clip.shape[1] >= 2 else clip[:, 0]
    mono = mono.astype(np.float32, copy=False)
    if sr != 48000:
        g = math.gcd(48000, sr)
        mono = resample_poly(mono, 48000 // g, sr // g).astype(np.float32)
    rms = math.sqrt(float(np.mean(mono * mono)) + 1e-12)
    if rms > 1e-4:
        peak = float(np.max(np.abs(mono)))
        if peak > 1e-4:
            mono = (mono / peak) * 0.85
    return np.clip(mono, -1.0, 1.0).astype(np.float32)


_WORKER_CTX: dict[str, Any] = {}


def _init_pack_worker(ctx: dict[str, Any]) -> None:
    _WORKER_CTX.clear()
    _WORKER_CTX.update(ctx)
    _WORKER_CTX["vad"] = SileroVAD(16000)


def _process_single_pack_clip(rec: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]] | None:
    in_dir: Path = _WORKER_CTX["in_dir"]
    clips_pack_dir: Path = _WORKER_CTX["clips_pack_dir"]
    by_job_msg = _WORKER_CTX["by_job_msg"]
    by_msg = _WORKER_CTX["by_msg"]
    w_map = _WORKER_CTX["w_map"]
    w_intervals = _WORKER_CTX["w_intervals"]
    vad: SileroVAD = _WORKER_CTX["vad"]

    clip_path = in_dir / rec["file_name"]
    if not clip_path.exists():
        return None

    clip_audio, sr = sf.read(str(clip_path), dtype="float32", always_2d=True)
    acoustics = _extract_clip_acoustics(clip_audio, sr, rec, vad)
    w_tag, w_text = _match_whisper_for_clip(rec, w_map, w_intervals)

    jname = str(rec.get("job_name", ""))
    mid = int(rec.get("msg_id", 0) or 0)
    m_item = by_job_msg.get((jname, mid)) or by_msg.get(mid) or {}
    channel_ref = m_item.get("channel_ref")
    channel_id = m_item.get("channel_id")
    tg_url = _build_telegram_url(channel_ref, channel_id, mid)

    ogg_name = f"{clip_path.stem}.ogg"
    mono_48k = _to_48k_mono_ogg(clip_audio, sr)
    sf.write(str(clips_pack_dir / ogg_name), mono_48k, 48000, format="OGG", subtype="OPUS")

    orig_fn = m_item.get("orig_filename") or rec.get("source_file", "")
    cap_snip = m_item.get("caption_snippet") or ""
    disp_title = _display_title(orig_fn, cap_snip, rec.get("source_file", ""))

    enriched = {
        **acoustics,
        "whisper_flagged": bool(w_tag),
        "whisper_tag": w_tag or "",
        "whisper_text": w_text,
        "channel_ref": channel_ref or "",
        "channel_id": channel_id or 0,
        "telegram_url": tg_url,
        "orig_filename": orig_fn,
        "caption_snippet": cap_snip,
        "display_title": disp_title,
        "quality_tier": m_item.get("quality_tier") or "",
    }
    pack_row = {
        "file_name": rec["file_name"],
        "pack_file": f"clips/{ogg_name}",
        "duration_sec": rec.get("duration_sec", round(clip_audio.shape[0] / sr, 2)),
    }
    return enriched, pack_row


def _process_refresh_clip(rec: dict[str, Any]) -> dict[str, Any] | None:
    clips_dir: Path = _WORKER_CTX["clips_dir"]
    vad: SileroVAD = _WORKER_CTX["vad"]
    fn = rec["file_name"]
    clip_path = clips_dir / Path(fn).name
    if not clip_path.exists():
        clip_path = clips_dir / fn
    if not clip_path.exists():
        return None
    clip_audio, sr = sf.read(str(clip_path), dtype="float32", always_2d=True)
    return _extract_clip_acoustics(clip_audio, sr, rec, vad)


def run_refresh_features(lib_dir: Path, clips_dir: Path, workers: int = 4) -> dict[str, Any]:
    """Recompute 22-dim spatial, voicing, and per-ear VAD features locally without re-running CLAP."""
    feat_path = lib_dir / "acoustic_features.jsonl"
    if not feat_path.exists():
        raise FileNotFoundError(f"找不到 {feat_path}")

    records = [
        json.loads(line)
        for line in feat_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ctx = {"clips_dir": clips_dir}
    updated: list[dict[str, Any]] = []

    if workers <= 1:
        _init_pack_worker(ctx)
        for idx, rec in enumerate(records, start=1):
            res = _process_refresh_clip(rec)
            if res is not None:
                updated.append(res)
            if idx % 200 == 0 or idx == len(records):
                console.print(f"重算 22 維聲學與空間特徵：{idx}/{len(records)}")
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_pack_worker,
            initargs=(ctx,),
        ) as pool:
            for idx, res in enumerate(pool.map(_process_refresh_clip, records, chunksize=24), start=1):
                if res is not None:
                    updated.append(res)
                if idx % 200 == 0 or idx == len(records):
                    console.print(f"重算 22 維聲學與空間特徵 ({workers} workers)：{idx}/{len(records)}")

    tmp_path = feat_path.with_suffix(".jsonl.tmp")
    tmp_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in updated),
        encoding="utf-8",
    )
    tmp_path.replace(feat_path)

    sp_counts = Counter(r.get("spatial_mode") or r.get("ear_side", "") for r in updated)
    vs_counts = Counter(r.get("vocal_side", "none") for r in updated)
    tbl = Table(title=f"特徵重算完成（{len(updated)} 段）-> {lib_dir}")
    tbl.add_column("維度", style="bold")
    tbl.add_column("分佈", style="cyan")
    tbl.add_row(
        "spatial_mode",
        " ｜ ".join(f"{SPATIAL_ZH_MAP.get(k, k)} ({k}): {v}" for k, v in sp_counts.most_common()),
    )
    tbl.add_row("vocal_side", " ｜ ".join(f"{k}: {v}" for k, v in vs_counts.most_common()))
    console.print(tbl)
    return {
        "updated_clips": len(updated),
        "spatial_counts": dict(sp_counts),
        "vocal_side_counts": dict(vs_counts),
    }


def run_prepare_pack(
    in_dir: Path,
    lib_dir: Path,
    pack_dir: Path,
    config_path: str,
    whisper_audit_paths: list[Path],
    workers: int = 4,
) -> dict[str, Any]:
    """Extract 14-dim DSP + Silero VAD + manifest links and pack 48kHz OGG for Colab CLAP."""
    meta_in = in_dir / "metadata.jsonl"
    if not meta_in.exists():
        raise FileNotFoundError(f"找不到切片目錄 metadata.jsonl：{meta_in}")

    cfg = load_config(config_path)
    db_path = Path(cfg["storage"]["manifest_db"])
    by_job_msg, by_msg = _load_manifest_lookup(db_path)
    w_map, w_intervals = _load_whisper_index(whisper_audit_paths)

    records = [
        json.loads(line)
        for line in meta_in.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    lib_dir.mkdir(parents=True, exist_ok=True)
    clips_pack_dir = pack_dir / "clips"
    clips_pack_dir.mkdir(parents=True, exist_ok=True)
    for old_f in clips_pack_dir.glob("*.ogg"):
        old_f.unlink(missing_ok=True)

    ctx = {
        "in_dir": in_dir,
        "clips_pack_dir": clips_pack_dir,
        "by_job_msg": by_job_msg,
        "by_msg": by_msg,
        "w_map": w_map,
        "w_intervals": w_intervals,
    }
    enriched_rows: list[dict[str, Any]] = []
    pack_rows: list[dict[str, Any]] = []

    if workers <= 1:
        _init_pack_worker(ctx)
        iterator = map(_process_single_pack_clip, records)
        for idx, res in enumerate(iterator, start=1):
            if res is not None:
                enriched_rows.append(res[0])
                pack_rows.append(res[1])
            if idx % 100 == 0 or idx == len(records):
                console.print(f"特徵提取與 48k OGG 打包：{idx}/{len(records)}")
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_pack_worker,
            initargs=(ctx,),
        ) as pool:
            for idx, res in enumerate(pool.map(_process_single_pack_clip, records, chunksize=16), start=1):
                if res is not None:
                    enriched_rows.append(res[0])
                    pack_rows.append(res[1])
                if idx % 100 == 0 or idx == len(records):
                    console.print(f"特徵提取與 48k OGG 打包 ({workers} workers)：{idx}/{len(records)}")

    (lib_dir / "acoustic_features.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in enriched_rows),
        encoding="utf-8",
    )
    (pack_dir / "metadata.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in pack_rows),
        encoding="utf-8",
    )
    (pack_dir / "candidate_bank.json").write_text(
        json.dumps(list(CANDIDATE_TAXONOMY), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    pack_mb = sum(p.stat().st_size for p in clips_pack_dir.glob("*.ogg")) / (1024**2)
    console.print(
        f"[green]準備完成：{len(enriched_rows)} 段特徵已寫入 {lib_dir / 'acoustic_features.jsonl'}；"
        f"48kHz OGG 輕量包共 {pack_mb:.1f} MB -> {pack_dir.resolve()}[/green]"
    )
    return {"clip_count": len(enriched_rows), "pack_mb": round(pack_mb, 2)}


def _row_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(norms, 1e-12)


def _softmax(x: np.ndarray, tau: float) -> np.ndarray:
    scaled = (x - np.max(x)) / max(tau, 1e-6)
    e = np.exp(scaled)
    return e / np.maximum(np.sum(e), 1e-12)


def _cosine_silhouette(vectors: np.ndarray, labels: np.ndarray) -> float:
    unique_labels = np.unique(labels)
    if len(unique_labels) < 2 or len(vectors) <= len(unique_labels):
        return -1.0
    sim = np.clip(vectors @ vectors.T, -1.0, 1.0)
    dist = 1.0 - sim
    masks = {int(c): (labels == c) for c in unique_labels}
    counts = {c: int(np.sum(m)) for c, m in masks.items()}
    sil_vals = np.zeros(len(vectors), dtype=np.float64)
    for c, mask in masks.items():
        if counts[c] <= 1:
            continue
        sub_same = dist[np.ix_(mask, mask)]
        a = np.sum(sub_same, axis=1) / max(counts[c] - 1, 1)
        b = np.full(counts[c], np.inf, dtype=np.float64)
        for oc, omask in masks.items():
            if oc == c:
                continue
            mean_other = np.mean(dist[np.ix_(mask, omask)], axis=1)
            b = np.minimum(b, mean_other)
        denom = np.maximum(a, b)
        sil_vals[mask] = np.where(denom > 1e-12, (b - a) / denom, 0.0)
    return float(np.mean(sil_vals))


def _merge_small_clusters(
    labels: np.ndarray, vectors: np.ndarray, min_size: int
) -> np.ndarray:
    cur = labels.copy()
    while True:
        counts = Counter(cur.tolist())
        valid = [c for c, cnt in counts.items() if cnt >= min_size]
        small = [c for c, cnt in counts.items() if cnt < min_size]
        if not small or not valid:
            break
        # Merge the smallest tiny cluster into its nearest valid cluster centroid
        small_c = min(small, key=lambda c: counts[c])
        small_vec = np.mean(vectors[cur == small_c], axis=0)
        small_vec = small_vec / max(float(np.linalg.norm(small_vec)), 1e-12)
        best_target = valid[0]
        best_sim = -2.0
        for vc in valid:
            v_vec = np.mean(vectors[cur == vc], axis=0)
            v_vec = v_vec / max(float(np.linalg.norm(v_vec)), 1e-12)
            sim = float(np.dot(small_vec, v_vec))
            if sim > best_sim:
                best_sim = sim
                best_target = vc
        cur[cur == small_c] = best_target
    return cur


def _relabel_contiguous_by_size(labels: np.ndarray) -> np.ndarray:
    counts = Counter(labels.tolist())
    order = [c for c, _ in counts.most_common()]
    remap = {old: idx for idx, old in enumerate(order)}
    return np.array([remap[int(x)] for x in labels], dtype=np.int32)


def _format_rep_block(rec: dict[str, Any], sim_score: float) -> dict[str, Any]:
    s0 = float(rec.get("source_start_sec", 0.0))
    s1 = float(rec.get("source_end_sec", 0.0))
    orig_fn = rec.get("orig_filename") or rec.get("source_file", "")
    cap_snip = rec.get("caption_snippet") or ""
    disp_title = rec.get("display_title") or _display_title(orig_fn, cap_snip, rec.get("source_file", ""))
    return {
        "file_name": rec["file_name"],
        "source_file": rec.get("source_file", ""),
        "orig_filename": orig_fn,
        "display_title": disp_title,
        "msg_id": int(rec.get("msg_id", 0) or 0),
        "job_name": rec.get("job_name", ""),
        "telegram_url": rec.get("telegram_url", ""),
        "source_start_sec": round(s0, 2),
        "source_end_sec": round(s1, 2),
        "timestamp": f"{_format_mmss(s0)} – {_format_mmss(s1)}",
        "duration_sec": round(float(rec.get("duration_sec", 0.0)), 2),
        "centroid_sim": round(float(sim_score), 4),
    }


def _spatial_breakdown(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    counts = Counter(r.get("spatial_mode") or r.get("ear_side", "unknown") for r in records)
    total = max(len(records), 1)
    return [
        {
            "mode": mode,
            "zh_name": SPATIAL_ZH_MAP.get(mode, mode),
            "count": cnt,
            "pct": round(100.0 * cnt / total, 1),
        }
        for mode, cnt in counts.most_common()
    ]


def _describe_cluster_acoustics(
    records: list[dict[str, Any]],
    whisper_z: float | None = None,
    moan_z: float | None = None,
) -> str:
    sp_top = _spatial_breakdown(records)
    sp_str = "/".join(f"{s['zh_name']}{s['pct']:.0f}%" for s in sp_top[:2])
    wet_med = float(np.median([r["wet_saliva_db"] for r in records]))
    sub_med = float(np.median([r["sub_pressure_db"] for r in records]))
    dry_med = float(np.median([r["dry_friction_db"] for r in records]))
    rate_med = float(np.median([r["onset_rate_hz"] for r in records]))
    ild_med = float(np.median([r["abs_ild_mean_db"] for r in records]))
    env_corr_med = float(np.median([r.get("env_lr_corr", r.get("lr_corr", 0.0)) for r in records]))
    voicing_med = float(np.median([r.get("voicing_p85", 0.0) for r in records]))
    speech_pct = 100.0 * float(
        np.mean(
            [
                1.0 if (r.get("whisper_flagged") or float(r.get("vad_speech_ratio", 0.0)) >= 0.02) else 0.0
                for r in records
            ]
        )
    )
    parts = [
        f"空間 {sp_str}",
        f"口水濕度 {wet_med:+.1f}dB",
        f"低頻耳壓 {sub_med:+.1f}dB",
        f"高頻乾摩擦 {dry_med:+.1f}dB",
        f"節奏 {rate_med:.2f}Hz",
        f"|ILD| {ild_med:.1f}dB (包絡相關 {env_corr_med:+.2f})",
        f"語音帶諧波p85 {voicing_med:.2f}",
        f"VAD人聲檢出 {speech_pct:.0f}%",
    ]
    if whisper_z is not None or moan_z is not None:
        wz = whisper_z if whisper_z is not None else 0.0
        mz = moan_z if moan_z is not None else 0.0
        parts.append(f"CLAP人聲傾向(耳語{wz:+.1f}σ/嬌喘{mz:+.1f}σ)")
    return "｜".join(parts)


def _build_feature_matrix(
    u_clap: np.ndarray,
    dsp_mat: np.ndarray,
    dsp_mean: np.ndarray | None = None,
    dsp_std: np.ndarray | None = None,
    dsp_scale: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if dsp_mean is None:
        dsp_mean = np.mean(dsp_mat, axis=0, keepdims=True)
    if dsp_std is None:
        dsp_std = np.maximum(np.std(dsp_mat, axis=0, keepdims=True), 1e-6)
    dsp_z = np.clip((dsp_mat - dsp_mean) / np.maximum(dsp_std, 1e-6), -3.5, 3.5)
    x_mat = np.concatenate([u_clap, dsp_scale * dsp_z], axis=1)
    return x_mat, dsp_mean, dsp_std


def _fit_ovr_logreg(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    reg_c: float = 4.0,
) -> tuple[np.ndarray, float]:
    """Fit balanced L2-regularized binary logistic regression via L-BFGS-B."""
    n = max(len(y_tr), 1)
    n_pos = max(float(np.sum(y_tr == 1)), 1.0)
    n_neg = max(float(np.sum(y_tr == 0)), 1.0)
    w_pos = min(math.sqrt(n_neg / n_pos), 3.0) if n_pos < n_neg else 1.0
    sw = np.where(y_tr == 1, w_pos, 1.0)
    lam = 1.0 / max(reg_c, 1e-4)

    def _loss_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        w = params[:-1]
        b = params[-1]
        z = np.clip(x_tr @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        loss = float(np.mean(sw * (np.logaddexp(0.0, z) - y_tr * z)) + 0.5 * lam * np.dot(w, w) / n)
        diff = sw * (p - y_tr) / n
        gw = x_tr.T @ diff + (lam / n) * w
        gb = float(np.sum(diff))
        return loss, np.append(gw, gb)

    init = np.zeros(x_tr.shape[1] + 1, dtype=np.float64)
    res = minimize(_loss_grad, init, jac=True, method="L-BFGS-B", options={"maxiter": 150})
    return res.x[:-1].astype(np.float64), float(res.x[-1])


def _predict_logreg_probs(
    x_mat: np.ndarray,
    weights: np.ndarray,
    biases: np.ndarray,
) -> np.ndarray:
    logits = np.clip(x_mat @ weights.T + biases[None, :], -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-logits))


def _roc_auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.0
    ranks = rankdata(y_score, method="average")
    r_pos = float(np.sum(ranks[y_true == 1]))
    return float((r_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, thr: float = 0.5) -> dict[str, float]:
    pred = (y_prob >= thr).astype(np.float64)
    tp = float(np.sum((pred == 1.0) & (y_true == 1.0)))
    fp = float(np.sum((pred == 1.0) & (y_true == 0.0)))
    fn = float(np.sum((pred == 0.0) & (y_true == 1.0)))
    prec = tp / max(tp + fp, 1e-9)
    rec = tp / max(tp + fn, 1e-9)
    f1 = 2.0 * prec * rec / max(prec + rec, 1e-9)
    auc = _roc_auc_score(y_true, y_prob)
    return {
        "f1": round(f1, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "auc": round(auc, 4),
    }


def _balanced_group_folds(
    groups: np.ndarray,
    y: np.ndarray,
    max_folds: int = 5,
) -> tuple[np.ndarray | None, int]:
    """Assign entire source_file groups into folds without splitting a single video."""
    vid_pos_counts: Counter[str] = Counter()
    vid_tot_counts: Counter[str] = Counter()
    for g, yi in zip(groups, y):
        gs = str(g)
        vid_tot_counts[gs] += 1
        if yi >= 0.5:
            vid_pos_counts[gs] += 1

    pos_vids = [v for v, cnt in vid_pos_counts.most_common() if cnt > 0]
    n_pos_vids = len(pos_vids)
    if n_pos_vids < 3:
        return None, n_pos_vids

    k_folds = min(max_folds, n_pos_vids)
    pos_load = [0] * k_folds
    tot_load = [0] * k_folds
    vid_to_fold: dict[str, int] = {}

    for v in pos_vids:
        f = min(range(k_folds), key=lambda idx: (pos_load[idx], tot_load[idx]))
        vid_to_fold[v] = f
        pos_load[f] += vid_pos_counts[v]
        tot_load[f] += vid_tot_counts[v]

    neg_vids = [v for v, _ in vid_tot_counts.most_common() if v not in vid_to_fold]
    for v in neg_vids:
        f = min(range(k_folds), key=lambda idx: tot_load[idx])
        vid_to_fold[v] = f
        tot_load[f] += vid_tot_counts[v]

    fold_ids = np.array([vid_to_fold[str(g)] for g in groups], dtype=np.int32)
    return fold_ids, n_pos_vids


def _stratified_folds(y: np.ndarray, n_folds: int = 5, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y >= 0.5)[0].copy()
    neg_idx = np.where(y < 0.5)[0].copy()
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)
    fold_ids = np.zeros(len(y), dtype=np.int32)
    for k, sub in enumerate(np.array_split(pos_idx, n_folds)):
        fold_ids[sub] = k
    for k, sub in enumerate(np.array_split(neg_idx, n_folds)):
        fold_ids[sub] = k
    return fold_ids


def _load_multilabel_model(model_path: Path) -> dict[str, Any] | None:
    if not model_path.exists():
        return None
    npz = np.load(str(model_path), allow_pickle=False)
    return {
        "tag_names": [str(x) for x in npz["tag_names"]],
        "tag_axes": [str(x) for x in npz["tag_axes"]],
        "weights": npz["weights"].astype(np.float64),
        "biases": npz["biases"].astype(np.float64),
        "dsp_mean": npz["dsp_mean"].astype(np.float64),
        "dsp_std": npz["dsp_std"].astype(np.float64),
        "dsp_keys": [str(x) for x in npz["dsp_keys"]],
        "dsp_scale": float(npz["dsp_scale"][0]) if "dsp_scale" in npz else 0.15,
    }


def _predict_with_model(
    model: dict[str, Any],
    u_clap: np.ndarray,
    rows: list[dict[str, Any]],
) -> np.ndarray:
    dsp_mat = np.array(
        [[float(r.get(k, 0.0)) for k in model["dsp_keys"]] for r in rows],
        dtype=np.float64,
    )
    x_mat, _, _ = _build_feature_matrix(
        u_clap,
        dsp_mat,
        dsp_mean=model["dsp_mean"],
        dsp_std=model["dsp_std"],
        dsp_scale=model["dsp_scale"],
    )
    return _predict_logreg_probs(x_mat, model["weights"], model["biases"])


def _format_clip_axis_preds(
    p_vec: np.ndarray,
    tag_names: list[str],
    tag_axes: list[str],
) -> dict[str, dict[str, float]]:
    preds: dict[str, dict[str, float]] = {"vocals": {}, "actions": {}, "attributes": {}}
    for ti, (tname, tax) in enumerate(zip(tag_names, tag_axes)):
        pct = round(float(p_vec[ti] * 100.0), 1)
        if tax == "vocals" or pct >= 5.0:
            preds[tax][tname] = pct
    return preds


def _summarize_axis_probs(
    mean_probs: np.ndarray,
    tag_names: list[str],
    tag_axes: list[str],
    target_axis: str,
    min_pct: float = 0.0,
    top_n: int = 8,
) -> list[dict[str, Any]]:
    items = [
        {"tag": t, "prob_pct": round(float(mean_probs[i] * 100.0), 1)}
        for i, (t, ax) in enumerate(zip(tag_names, tag_axes))
        if ax == target_axis
    ]
    items.sort(key=lambda d: d["prob_pct"], reverse=True)
    if min_pct > 0.0:
        filtered = [d for d in items if d["prob_pct"] >= min_pct]
        if filtered:
            return filtered[:top_n]
        return items[: min(3, len(items))]
    return items[:top_n]


def run_cluster(
    lib_dir: Path,
    clips_dir: Path,
    out_md: Path,
    k: int = 0,
    min_cluster_size: int = 6,
    tau: float = 0.045,
    known_thr: float = 0.78,
    memory_dir: Path | None = None,
    prefix: str = "C",
    min_k: int = 0,
    max_k: int = 0,
) -> dict[str, Any]:
    """Cluster CLAP+DSP vectors, score multi-axis probabilities, and export medoid review sheet."""
    feat_path = lib_dir / "acoustic_features.jsonl"
    clap_npz_path = lib_dir / "clap_embeddings.npz"
    if not feat_path.exists() or not clap_npz_path.exists():
        raise FileNotFoundError(f"缺少 {feat_path} 或 {clap_npz_path}，請先執行 prepare-pack 與 Colab CLAP 提取。")

    feat_rows = [
        json.loads(line)
        for line in feat_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    feat_by_name = {r["file_name"]: r for r in feat_rows}

    clap_data = np.load(str(clap_npz_path), allow_pickle=False)
    clap_files = [str(x) for x in clap_data["file_names"]]
    audio_embeds_raw = clap_data["audio_embeds"].astype(np.float64)
    text_embeds = _row_normalize(clap_data["text_embeds"].astype(np.float64))
    cat_ids = [str(x) for x in clap_data["category_ids"]]
    cat_zh_map = {c["id"]: c["zh_name"] for c in CANDIDATE_TAXONOMY}
    whisper_cat_idx = cat_ids.index("whispering_talking") if "whispering_talking" in cat_ids else None
    moan_cat_idx = cat_ids.index("moaning_panting_vocal") if "moaning_panting_vocal" in cat_ids else None

    aligned_rows: list[dict[str, Any]] = []
    aligned_clap_idx: list[int] = []
    for i, fname in enumerate(clap_files):
        if fname in feat_by_name:
            aligned_rows.append(feat_by_name[fname])
            aligned_clap_idx.append(i)
    if not aligned_rows:
        raise RuntimeError("acoustic_features.jsonl 與 clap_embeddings.npz 無共同切片！")

    u_clap = _row_normalize(audio_embeds_raw[aligned_clap_idx])
    dsp_mat = np.array(
        [[float(r.get(key, 0.0)) for key in DSP_FEATURE_KEYS] for r in aligned_rows],
        dtype=np.float64,
    )
    dsp_mu = np.mean(dsp_mat, axis=0, keepdims=True)
    dsp_sd = np.maximum(np.std(dsp_mat, axis=0, keepdims=True), 1e-6)
    dsp_z = np.clip((dsp_mat - dsp_mu) / dsp_sd, -3.5, 3.5)
    for col_name in ("vad_speech_ratio", "voicing_p85", "env_lr_corr"):
        if col_name in DSP_FEATURE_KEYS:
            dsp_z[:, DSP_FEATURE_KEYS.index(col_name)] *= 1.25
    u_dsp = _row_normalize(dsp_z)

    v_hybrid = _row_normalize(np.concatenate([1.0 * u_clap, 0.50 * u_dsp], axis=1))
    n_total = len(aligned_rows)

    mem_base = memory_dir or lib_dir
    clf_npz_path = mem_base / "multilabel_classifier.npz"
    ml_model = _load_multilabel_model(clf_npz_path) if clf_npz_path.exists() else None
    clf_probs = _predict_with_model(ml_model, u_clap, aligned_rows) if ml_model is not None else None

    # Only fall back to legacy prototypes if v2 multi-label model does not exist AND never load glued compound labels
    mem_json_path = mem_base / "taxonomy_memory.json"
    proto_npz_path = mem_base / "prototypes.npz"
    assigned_known: dict[int, tuple[str, float]] = {}
    proto_labels: list[str] = []
    proto_clap = np.zeros((0, u_clap.shape[1]), dtype=np.float64)
    proto_centered = np.zeros((0, u_clap.shape[1]), dtype=np.float64)
    proto_anchor = np.zeros(u_clap.shape[1], dtype=np.float64)

    if ml_model is None and mem_json_path.exists() and proto_npz_path.exists():
        proto_npz = np.load(str(proto_npz_path), allow_pickle=False)
        raw_labels = [str(x) for x in proto_npz["label_names"]]
        keep_mask = [("＋" not in lbl and "+" not in lbl) for lbl in raw_labels]
        if any(keep_mask):
            proto_labels = [lbl for lbl, k_ok in zip(raw_labels, keep_mask) if k_ok]
            proto_clap = _row_normalize(proto_npz["proto_clap"][keep_mask].astype(np.float64))
            proto_anchor = 0.5 * np.mean(u_clap, axis=0) + 0.5 * np.mean(proto_clap, axis=0)
            proto_centered = _row_normalize(proto_clap - proto_anchor[None, :])
            if known_thr <= 1.0:
                sim_mat = u_clap @ proto_clap.T
                best_idx = np.argmax(sim_mat, axis=1)
                best_sim = np.max(sim_mat, axis=1)
                for idx in range(n_total):
                    if float(best_sim[idx]) >= known_thr:
                        assigned_known[idx] = (proto_labels[int(best_idx[idx])], float(best_sim[idx]))

    novel_indices = [i for i in range(n_total) if i not in assigned_known]
    ml_tag_cnt = len(ml_model["tag_names"]) if ml_model is not None else len(proto_labels)
    console.print(
        f"總片段：{n_total} 段｜已知獨立標籤數：{ml_tag_cnt}｜待分群確認：{len(novel_indices)} 段"
    )

    samples_dir = lib_dir / "review_samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    for old_f in samples_dir.glob("*.flac"):
        old_f.unlink(missing_ok=True)

    review_clusters: list[dict[str, Any]] = []
    chosen_k_eff = 0
    best_sil = 0.0

    if len(novel_indices) >= 2:
        v_novel = v_hybrid[novel_indices]
        u_clap_novel = u_clap[novel_indices]
        z_link = linkage(v_novel, method="ward", metric="euclidean")

        if k > 0:
            raw_lbl = fcluster(z_link, t=min(k, len(novel_indices)), criterion="maxclust")
            merged_lbl = _merge_small_clusters(raw_lbl, v_novel, min_cluster_size)
            best_labels = _relabel_contiguous_by_size(merged_lbl)
            best_sil = _cosine_silhouette(v_novel, best_labels)
        else:
            default_min_k = 10 if len(novel_indices) >= 1200 else 8
            default_max_k = 14 if len(novel_indices) >= 1200 else 12
            lo_k = min_k if min_k > 0 else min(default_min_k, max(2, len(novel_indices) // max(min_cluster_size * 2, 12)))
            hi_k = max_k if max_k > 0 else min(default_max_k, max(lo_k, len(novel_indices) // max(min_cluster_size, 2)))
            best_score = -2.0
            best_labels = np.zeros(len(novel_indices), dtype=np.int32)
            seen_partitions: set[tuple[int, ...]] = set()
            for cand_k in range(lo_k, hi_k + 1):
                raw_lbl = fcluster(z_link, t=cand_k, criterion="maxclust")
                merged_lbl = _merge_small_clusters(raw_lbl, v_novel, min_cluster_size)
                canon = _relabel_contiguous_by_size(merged_lbl)
                key = tuple(canon.tolist())
                if key in seen_partitions:
                    continue
                seen_partitions.add(key)
                score = _cosine_silhouette(v_novel, canon)
                n_eff = int(np.max(canon)) + 1
                console.print(f"  候選 k={cand_k} -> 合併後 {n_eff} 群 | Cosine Silhouette={score:.4f}")
                if score > best_score:
                    best_score = score
                    best_labels = canon
            best_sil = best_score

        n_clusters = int(np.max(best_labels)) + 1
        chosen_k_eff = n_clusters

        cos_all = u_clap @ text_embeds.T
        cos_mean = np.mean(cos_all, axis=0)
        cos_std = np.maximum(np.std(cos_all, axis=0), 1e-4)

        for cid_num in range(n_clusters):
            cid = f"{prefix}{cid_num + 1:02d}"
            local_pos = np.where(best_labels == cid_num)[0]
            global_idxs = [novel_indices[int(p)] for p in local_pos]
            c_rows = [aligned_rows[g] for g in global_idxs]
            total_dur_sec = sum(float(r.get("duration_sec", 0.0)) for r in c_rows)

            mu_clap = np.mean(u_clap_novel[local_pos], axis=0)
            mu_clap = mu_clap / max(float(np.linalg.norm(mu_clap)), 1e-12)
            cos_scores = mu_clap @ text_embeds.T
            if n_total >= 30:
                z_scores = (cos_scores - cos_mean) / cos_std
                probs = _softmax(z_scores, tau=0.85)
            else:
                z_scores = cos_scores
                probs = _softmax(cos_scores, tau=tau)
            top_order = np.argsort(probs)[::-1][:5]
            top5 = [
                {
                    "id": cat_ids[int(ti)],
                    "zh_name": cat_zh_map.get(cat_ids[int(ti)], cat_ids[int(ti)]),
                    "prob_pct": round(float(probs[int(ti)] * 100.0), 1),
                    "raw_cos": round(float(cos_scores[int(ti)]), 4),
                    "z_score": round(float(z_scores[int(ti)]), 2),
                }
                for ti in top_order
            ]

            whisper_z = round(float(z_scores[whisper_cat_idx]), 2) if (whisper_cat_idx is not None and n_total >= 30) else None
            moan_z = round(float(z_scores[moan_cat_idx]), 2) if (moan_cat_idx is not None and n_total >= 30) else None

            pred_vocals: list[dict[str, Any]] = []
            pred_actions: list[dict[str, Any]] = []
            pred_attributes: list[dict[str, Any]] = []
            if ml_model is not None and clf_probs is not None:
                mean_p = np.mean(clf_probs[global_idxs], axis=0)
                pred_vocals = _summarize_axis_probs(mean_p, ml_model["tag_names"], ml_model["tag_axes"], "vocals", min_pct=0.0, top_n=6)
                pred_actions = _summarize_axis_probs(mean_p, ml_model["tag_names"], ml_model["tag_axes"], "actions", min_pct=10.0, top_n=6)
                pred_attributes = _summarize_axis_probs(mean_p, ml_model["tag_names"], ml_model["tag_axes"], "attributes", min_pct=15.0, top_n=6)

            memory_matches: list[dict[str, Any]] = []
            if len(proto_labels) > 0:
                mu_diff = mu_clap - proto_anchor
                mu_diff /= max(float(np.linalg.norm(mu_diff)), 1e-12)
                c_sims = mu_diff @ proto_centered.T
                r_sims = mu_clap @ proto_clap.T
                m_order = np.argsort(c_sims)[::-1][:2]
                for mi in m_order:
                    memory_matches.append(
                        {
                            "label": proto_labels[int(mi)],
                            "centered_cos": round(float(c_sims[int(mi)]), 3),
                            "raw_cos": round(float(r_sims[int(mi)]), 3),
                        }
                    )

            mu_hyb = np.mean(v_novel[local_pos], axis=0)
            mu_hyb = mu_hyb / max(float(np.linalg.norm(mu_hyb)), 1e-12)
            sims = v_novel[local_pos] @ mu_hyb

            scored_members: list[tuple[int, float, float]] = []
            for p_idx, g_idx in enumerate(global_idxs):
                dur = float(aligned_rows[g_idx].get("duration_sec", 0.0))
                if dur > 30.0:
                    continue
                pref_bonus = 0.02 if (10.0 <= dur <= 26.0) else 0.0
                scored_members.append((g_idx, float(sims[p_idx]) + pref_bonus, float(sims[p_idx])))
            if not scored_members:
                scored_members = [(global_idxs[p], float(sims[p]), float(sims[p])) for p in range(len(global_idxs))]

            scored_members.sort(key=lambda x: x[1], reverse=True)
            rep1_idx, _, rep1_raw_sim = scored_members[0]
            rep1_rec = aligned_rows[rep1_idx]
            rep1 = _format_rep_block(rep1_rec, rep1_raw_sim)

            src_flac = clips_dir / Path(rep1_rec["file_name"]).name
            if not src_flac.exists():
                src_flac = clips_dir / rep1_rec["file_name"]
            rep_sample_path = samples_dir / f"{cid}_rep.flac"
            if src_flac.exists():
                shutil.copy2(src_flac, rep_sample_path)
            rep1["local_sample_path"] = str(rep_sample_path.resolve())

            rep2: dict[str, Any] | None = None
            rep1_mid = int(rep1_rec.get("msg_id", 0) or 0)
            for g_idx, _, raw_sim in scored_members[1:]:
                cand_rec = aligned_rows[g_idx]
                if int(cand_rec.get("msg_id", 0) or 0) != rep1_mid:
                    rep2 = _format_rep_block(cand_rec, raw_sim)
                    break

            src_counts = Counter(
                f"msg={int(r.get('msg_id', 0) or 0)} ({(r.get('display_title') or Path(r.get('orig_filename') or r.get('source_file', '')).stem)[:26]})"
                for r in c_rows
            )
            acoustics_desc = _describe_cluster_acoustics(c_rows, whisper_z=whisper_z, moan_z=moan_z)
            whisper_samples = [
                r["whisper_text"][:40]
                for r in c_rows
                if r.get("whisper_flagged") and r.get("whisper_text")
            ][:3]

            review_clusters.append(
                {
                    "cluster_id": cid,
                    "clip_count": len(c_rows),
                    "total_sec": round(total_dur_sec, 1),
                    "total_min": round(total_dur_sec / 60.0, 2),
                    "spatial_breakdown": _spatial_breakdown(c_rows),
                    "pred_vocals": pred_vocals,
                    "pred_actions": pred_actions,
                    "pred_attributes": pred_attributes,
                    "top5": top5,
                    "memory_matches": memory_matches,
                    "acoustics_desc": acoustics_desc,
                    "clap_whisper_z": whisper_z,
                    "clap_moan_z": moan_z,
                    "wet_saliva_db_med": round(float(np.median([r["wet_saliva_db"] for r in c_rows])), 2),
                    "sub_pressure_db_med": round(float(np.median([r["sub_pressure_db"] for r in c_rows])), 2),
                    "dry_friction_db_med": round(float(np.median([r["dry_friction_db"] for r in c_rows])), 2),
                    "onset_rate_hz_med": round(float(np.median([r["onset_rate_hz"] for r in c_rows])), 2),
                    "abs_ild_mean_db_med": round(float(np.median([r["abs_ild_mean_db"] for r in c_rows])), 2),
                    "lr_corr_med": round(float(np.median([r["lr_corr"] for r in c_rows])), 3),
                    "speech_pct": round(
                        100.0
                        * float(
                            np.mean(
                                [
                                    1.0
                                    if (r.get("whisper_flagged") or float(r.get("vad_speech_ratio", 0.0)) >= 0.02)
                                    else 0.0
                                    for r in c_rows
                                ]
                            )
                        ),
                        1,
                    ),
                    "whisper_samples": whisper_samples,
                    "rep_primary": rep1,
                    "rep_secondary": rep2,
                    "top_sources": [
                        {"source": k_s, "count": v_c} for k_s, v_c in src_counts.most_common(4)
                    ],
                    "member_files": [r["file_name"] for r in c_rows],
                }
            )

    cluster_by_file: dict[str, dict[str, Any]] = {}
    for cl in review_clusters:
        for fn in cl["member_files"]:
            cluster_by_file[fn] = cl

    master_rows: list[dict[str, Any]] = []
    for g_idx, rec in enumerate(aligned_rows):
        fn = rec["file_name"]
        cl_info = cluster_by_file.get(fn)
        known_info = assigned_known.get(g_idx)
        clip_preds = (
            _format_clip_axis_preds(clf_probs[g_idx], ml_model["tag_names"], ml_model["tag_axes"])
            if (ml_model is not None and clf_probs is not None)
            else {"vocals": {}, "actions": {}, "attributes": {}}
        )

        master_rows.append(
            {
                **rec,
                "cluster_id": cl_info["cluster_id"] if cl_info else "",
                "confirmed_label": known_info[0] if known_info else "",
                "confirmed_sim": round(known_info[1], 4) if known_info else None,
                "label_source": "prototype_auto" if known_info else "pending_human_review",
                "pred_vocals": clip_preds["vocals"],
                "pred_actions": clip_preds["actions"],
                "pred_attributes": clip_preds["attributes"],
                "cluster_top3_guess": cl_info["top5"][:3] if cl_info else [],
            }
        )

    (lib_dir / "master_index.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in master_rows),
        encoding="utf-8",
    )

    review_queue = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "total_clips": n_total,
        "auto_assigned_known": len(assigned_known),
        "clustered_novel": len(novel_indices),
        "num_clusters": chosen_k_eff,
        "cosine_silhouette": round(best_sil, 4),
        "clusters": review_clusters,
    }
    (lib_dir / "review_queue.json").write_text(
        json.dumps(review_queue, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    _write_review_markdown(out_md, review_queue, prefix=prefix)

    tbl = Table(title=f"聲音聚類完成：{chosen_k_eff} 群（Silhouette={best_sil:.4f}）")
    tbl.add_column("群組", style="bold cyan")
    tbl.add_column("片段數", justify="right")
    tbl.add_column("時長", justify="right")
    tbl.add_column("多標籤預測 / 參考", style="green")
    tbl.add_column("主要來源 msg_id 與代表時間段")
    for cl in review_clusters:
        r1 = cl["rep_primary"]
        if cl.get("pred_actions") or cl.get("pred_vocals"):
            v_str = cl["pred_vocals"][0]["tag"] if cl.get("pred_vocals") else ""
            a_str = ",".join(a["tag"] for a in cl.get("pred_actions", [])[:2])
            guess_str = f"[{v_str}] {a_str}".strip()
        else:
            t1 = cl["top5"][0]
            guess_str = f"{t1['zh_name']} ({t1['prob_pct']:.1f}%)"
        tbl.add_row(
            cl["cluster_id"],
            str(cl["clip_count"]),
            f"{cl['total_min']:.1f} 分",
            guess_str,
            f"msg={r1['msg_id']} @ {r1['timestamp']}",
        )
    console.print(tbl)
    console.print(f"審核清單 JSON：{(lib_dir / 'review_queue.json').resolve()}")
    console.print(f"中文對照審核表：{out_md.resolve()}")
    return review_queue


def _write_review_markdown(out_md: Path, rq: dict[str, Any], prefix: str = "C") -> None:
    out_md.parent.mkdir(parents=True, exist_ok=True)
    round_tag = "Round 2" if prefix.startswith("R2") else ("Round 3" if prefix.startswith("R3") else "Round 1")
    lines: list[str] = [
        f"# ASMR_Lab 主動學習多軸分類審核單（{round_tag}）",
        "",
        f"- **總掃描片段**：`{rq['total_clips']}` 段（待確認分群：`{rq['clustered_novel']}` 段）",
        f"- **分群數量**：`{rq['num_clusters']}` 群（`LAION-CLAP` 512 維語意向量 ＋ 22 維物理聲學與語音諧波特徵；Cosine Silhouette = `{rq['cosine_silhouette']}`）",
        f"- **回覆格式**：請依【空間 / 人聲 / 原子動作 / 強度】分開回覆，例如 `{prefix}01：雙耳同時、無說話、深舔、中高速`；若單群混雜多動作請註明「需細分」。",
        "",
        "---",
        "",
    ]
    for cl in rq["clusters"]:
        cid = cl["cluster_id"]
        r1 = cl["rep_primary"]
        r2 = cl["rep_secondary"]
        sample_uri = Path(r1["local_sample_path"]).as_posix()
        lines.append(f"## {cid}（{cl['clip_count']} 段／共 {cl['total_min']:.1f} 分鐘）")
        lines.append("")
        sp_list = cl.get("spatial_breakdown") or []
        if sp_list:
            sp_str = " ｜ ".join(f"{s['zh_name']} `{s['pct']:.1f}%`" for s in sp_list[:3])
            lines.append(f"- **雙耳空間分佈**：{sp_str}")
        if cl.get("pred_vocals"):
            pv_str = " ｜ ".join(f"**{d['tag']} `{d['prob_pct']:.1f}%`**" for d in cl["pred_vocals"])
            lines.append(f"- **多標籤人聲機率（獨立）**：{pv_str}")
        if cl.get("pred_actions"):
            pa_str = " ｜ ".join(f"**{d['tag']} `{d['prob_pct']:.1f}%`**" for d in cl["pred_actions"])
            lines.append(f"- **多標籤原子動作（獨立）**：{pa_str}")
        if cl.get("pred_attributes"):
            pat_str = " ｜ ".join(f"{d['tag']} `{d['prob_pct']:.1f}%`" for d in cl["pred_attributes"])
            lines.append(f"- **多標籤強度／風格屬性**：{pat_str}")
        top5_str = " ｜ ".join(
            f"{i}. {t['zh_name']} `{t['prob_pct']:.1f}%`"
            for i, t in enumerate(cl["top5"], start=1)
        )
        lines.append(f"- **Zero-shot CLAP 前 5 名（未知新音效參考）**：{top5_str}")
        mem_matches = cl.get("memory_matches") or []
        if mem_matches:
            mem_str = " ｜ ".join(
                f"{m['label']} (去均值餘弦 `{m['centered_cos']:+.3f}`)" for m in mem_matches
            )
            lines.append(f"- **已知記憶原型參考**：{mem_str}")
        lines.append(f"- **22 維聲學特徵指紋**：{cl['acoustics_desc']}")
        if cl["whisper_samples"]:
            lines.append(f"- **Whisper 聽寫樣本**：`{'` / `'.join(cl['whisper_samples'])}`")
        if r1["telegram_url"]:
            lines.append(
                f"- **代表片段（Telegram 原片看畫面＋時間段）**："
                f"[{r1['telegram_url']}]({r1['telegram_url']}) ｜ **時間段 `{r1['timestamp']}`**（{r1['duration_sec']:.1f} 秒，`{r1.get('display_title') or r1['orig_filename']}`）"
            )
        lines.append(
            f"- **本地快速試聽（<=30 秒）**：[`{cid}_rep.flac`](file:///{sample_uri})"
        )
        if r2 and r2.get("telegram_url"):
            lines.append(
                f"- **跨影片同群抽檢**：[{r2['telegram_url']}]({r2['telegram_url']}) ｜ **時間段 `{r2['timestamp']}`**（`{r2.get('display_title') or r2['orig_filename']}`）"
            )
        src_summary = "、".join(f"`{s['source']}` x{s['count']}" for s in cl["top_sources"])
        lines.append(f"- **主要分佈來源**：{src_summary}")
        lines.append("")
    out_md.write_text("\n".join(lines), encoding="utf-8")


def _normalize_label_payload(raw_data: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], list[str]]:
    special_notes = [str(x) for x in (raw_data.get("special_notes") or []) if str(x).strip()]
    mapping: dict[str, dict[str, Any]] = {}
    for k_raw, v_raw in raw_data.items():
        if k_raw == "special_notes":
            continue
        cid = k_raw.strip().upper()
        if isinstance(v_raw, str):
            lbl = v_raw.strip()
            if lbl:
                mapping[cid] = {"label": lbl, "notes": "", "tags": []}
        elif isinstance(v_raw, dict):
            lbl = str(v_raw.get("label", "")).strip()
            if lbl:
                mapping[cid] = {
                    "label": lbl,
                    "notes": str(v_raw.get("notes", "")).strip(),
                    "tags": [str(t).strip() for t in (v_raw.get("tags") or []) if str(t).strip()],
                }
    return mapping, special_notes


def _parse_label_map_arg(map_str: str) -> dict[str, dict[str, Any]]:
    raw: dict[str, Any] = {}
    for part in map_str.split(","):
        if "=" not in part:
            continue
        k_raw, v_raw = part.split("=", 1)
        cid = k_raw.strip().upper()
        lbl = v_raw.strip()
        if cid and lbl:
            raw[cid] = lbl
    mapping, _ = _normalize_label_payload(raw)
    return mapping


def run_apply_labels(
    lib_dir: Path,
    labels_map: dict[str, dict[str, Any]],
    special_notes: list[str] | None = None,
) -> dict[str, Any]:
    """Legacy cluster helper (rejects glued compound strings; prefer train-multilabel)."""
    for cid, meta_lbl in labels_map.items():
        lbl = meta_lbl.get("label", "")
        if "＋" in lbl or "+" in lbl:
            raise ValueError(
                f"{cid} 標籤 '{lbl}' 含複合連接符；請改用 human_annotations_v2.json 搭配 train-multilabel 拆為獨立多標籤。"
            )
    rq_path = lib_dir / "review_queue.json"
    feat_path = lib_dir / "acoustic_features.jsonl"
    clap_npz_path = lib_dir / "clap_embeddings.npz"
    if not rq_path.exists() or not feat_path.exists() or not clap_npz_path.exists():
        raise FileNotFoundError("找不到 review_queue.json、acoustic_features.jsonl 或 clap_embeddings.npz")

    rq = json.loads(rq_path.read_text(encoding="utf-8"))
    feat_by_name = {
        r["file_name"]: r
        for r in (
            json.loads(line)
            for line in feat_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    clap_data = np.load(str(clap_npz_path), allow_pickle=False)
    clap_idx = {str(fn): idx for idx, fn in enumerate(clap_data["file_names"])}
    audio_embeds = _row_normalize(clap_data["audio_embeds"].astype(np.float64))

    mem_json_path = lib_dir / "taxonomy_memory.json"
    proto_npz_path = lib_dir / "prototypes.npz"
    memory: dict[str, Any] = (
        json.loads(mem_json_path.read_text(encoding="utf-8"))
        if mem_json_path.exists()
        else {"categories": {}, "special_notes": []}
    )
    existing_proto_clap: dict[str, np.ndarray] = {}
    existing_proto_dsp: dict[str, np.ndarray] = {}
    if proto_npz_path.exists():
        pnpz = np.load(str(proto_npz_path), allow_pickle=False)
        for i, lname in enumerate(pnpz["label_names"]):
            existing_proto_clap[str(lname)] = pnpz["proto_clap"][i].astype(np.float64)
            existing_proto_dsp[str(lname)] = pnpz["proto_dsp"][i].astype(np.float64)

    file_to_confirmed: dict[str, str] = {}
    for cl in rq.get("clusters", []):
        cid = cl["cluster_id"].upper()
        if cid not in labels_map:
            continue
        meta_lbl = labels_map[cid]
        zh_label = meta_lbl["label"]
        members = cl.get("member_files", [])
        if not members:
            continue

        valid_embeds: list[np.ndarray] = []
        valid_dsps: list[np.ndarray] = []
        for fn in members:
            file_to_confirmed[fn] = zh_label
            if fn in clap_idx:
                valid_embeds.append(audio_embeds[clap_idx[fn]])
            if fn in feat_by_name:
                valid_dsps.append(
                    np.array([float(feat_by_name[fn].get(k, 0.0)) for k in DSP_FEATURE_KEYS], dtype=np.float64)
                )

        if not valid_embeds:
            continue

        new_clap_mean = np.mean(np.stack(valid_embeds, axis=0), axis=0)
        new_clap_mean /= max(float(np.linalg.norm(new_clap_mean)), 1e-12)
        new_dsp_mean = np.mean(np.stack(valid_dsps, axis=0), axis=0)

        prev_info = memory["categories"].get(zh_label)
        n_new = len(valid_embeds)
        if prev_info and zh_label in existing_proto_clap:
            n_old = int(prev_info.get("clip_count", 0))
            comb_clap = n_old * existing_proto_clap[zh_label] + n_new * new_clap_mean
            comb_clap /= max(float(np.linalg.norm(comb_clap)), 1e-12)
            comb_dsp = (n_old * existing_proto_dsp[zh_label] + n_new * new_dsp_mean) / max(n_old + n_new, 1)
            total_n = n_old + n_new
        else:
            comb_clap = new_clap_mean
            comb_dsp = new_dsp_mean
            total_n = n_new

        existing_proto_clap[zh_label] = comb_clap
        existing_proto_dsp[zh_label] = comb_dsp
        refs = list(dict.fromkeys((prev_info.get("sample_refs", []) if prev_info else []) + [
            f"{cl['rep_primary'].get('telegram_url', '')} @ {cl['rep_primary'].get('timestamp', '')}"
        ]))
        merged_tags = list(dict.fromkeys((prev_info.get("tags", []) if prev_info else []) + meta_lbl.get("tags", [])))
        merged_notes = "；".join(
            p for p in dict.fromkeys([(prev_info.get("notes", "") if prev_info else ""), meta_lbl.get("notes", "")]) if p
        )
        memory["categories"][zh_label] = {
            "label": zh_label,
            "clip_count": total_n,
            "tags": merged_tags,
            "notes": merged_notes,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "dsp_centroid": {k: round(float(comb_dsp[i]), 3) for i, k in enumerate(DSP_FEATURE_KEYS)},
            "sample_refs": refs[:8],
        }

    if special_notes:
        existing_notes = list(memory.get("special_notes") or [])
        memory["special_notes"] = list(dict.fromkeys(existing_notes + special_notes))

    sorted_labels = sorted(existing_proto_clap.keys())
    if sorted_labels:
        np.savez(
            str(proto_npz_path),
            label_names=np.array(sorted_labels),
            proto_clap=np.stack([existing_proto_clap[k] for k in sorted_labels], axis=0).astype(np.float32),
            proto_dsp=np.stack([existing_proto_dsp[k] for k in sorted_labels], axis=0).astype(np.float32),
        )
    mem_json_path.write_text(json.dumps(memory, ensure_ascii=False, indent=2), encoding="utf-8")

    master_path = lib_dir / "master_index.jsonl"
    if master_path.exists():
        m_rows = [
            json.loads(line)
            for line in master_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for r in m_rows:
            fn = r["file_name"]
            if fn in file_to_confirmed:
                r["confirmed_label"] = file_to_confirmed[fn]
                r["label_source"] = "human_cluster_confirm"
        master_path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in m_rows),
            encoding="utf-8",
        )

    console.print(
        f"[green]已將 {len(file_to_confirmed)} 段人工確認標籤寫入原型庫 -> {mem_json_path.resolve()}[/green]"
    )
    return {"labeled_clips": len(file_to_confirmed), "total_categories": len(sorted_labels)}


def _validate_atomic_annotations(raw_ann: dict[str, Any]) -> dict[str, dict[str, Any]]:
    clusters = raw_ann.get("clusters") or {}
    validated: dict[str, dict[str, Any]] = {}
    for cid_raw, entry in clusters.items():
        cid = str(cid_raw).strip().upper()
        norm_entry: dict[str, Any] = {
            "vocals": [],
            "actions": [],
            "attributes": [],
            "mixed_cluster": bool(entry.get("mixed_cluster", False)),
            "notes": str(entry.get("notes", "")).strip(),
        }
        for axis in ("vocals", "actions", "attributes"):
            tags = [str(t).strip() for t in (entry.get(axis) or []) if str(t).strip()]
            for tag in tags:
                if "＋" in tag or "+" in tag:
                    raise ValueError(f"群組 {cid} ({axis}) 包含未拆解複合標籤：'{tag}'")
            norm_entry[axis] = list(dict.fromkeys(tags))
        validated[cid] = norm_entry
    return validated


def run_train_multilabel(
    round_dirs: list[Path],
    annotations_path: Path,
    out_dir: Path,
    min_tag_clips: int = 10,
    reg_c: float = 4.0,
) -> dict[str, Any]:
    """Train orthogonal multi-axis One-vs-Rest classifier across rounds and score unified index."""
    if not annotations_path.exists():
        raise FileNotFoundError(f"找不到標註檔案：{annotations_path}")

    raw_ann = json.loads(annotations_path.read_text(encoding="utf-8"))
    ann_clusters = _validate_atomic_annotations(raw_ann)
    special_notes = [str(x) for x in (raw_ann.get("special_notes") or []) if str(x).strip()]

    all_rows: list[dict[str, Any]] = []
    all_clap: list[np.ndarray] = []
    cluster_refs: dict[str, list[str]] = defaultdict(list)

    for r_idx, rdir in enumerate(round_dirs, start=1):
        round_id = f"round_{r_idx}"
        rq_path = rdir / "review_queue.json"
        feat_path = rdir / "acoustic_features.jsonl"
        clap_npz_path = rdir / "clap_embeddings.npz"
        if not rq_path.exists() or not feat_path.exists() or not clap_npz_path.exists():
            raise FileNotFoundError(f"回合目錄 {rdir} 缺少必要檔案 (review_queue / acoustic_features / clap_embeddings)")

        rq = json.loads(rq_path.read_text(encoding="utf-8"))
        file_to_cid: dict[str, str] = {}
        for cl in rq.get("clusters", []):
            cid = str(cl["cluster_id"]).strip().upper()
            r1 = cl.get("rep_primary") or {}
            ref = f"{r1.get('telegram_url', '')} @ {r1.get('timestamp', '')}".strip(" @")
            if ref:
                cluster_refs[cid].append(ref)
            for fn in cl.get("member_files", []):
                file_to_cid[fn] = cid

        feat_by_name = {
            r["file_name"]: r
            for r in (
                json.loads(line)
                for line in feat_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
        }
        clap_data = np.load(str(clap_npz_path), allow_pickle=False)
        clap_files = [str(x) for x in clap_data["file_names"]]
        audio_embeds = _row_normalize(clap_data["audio_embeds"].astype(np.float64))

        for i, fname in enumerate(clap_files):
            rec = feat_by_name.get(fname)
            if rec is None:
                continue
            cid = file_to_cid.get(fname, "")
            ann = ann_clusters.get(cid)
            all_rows.append(
                {
                    **rec,
                    "round_id": round_id,
                    "cluster_id": cid,
                    "human_vocals": ann["vocals"] if ann else [],
                    "human_actions": ann["actions"] if ann else [],
                    "human_attributes": ann["attributes"] if ann else [],
                    "mixed_cluster": ann["mixed_cluster"] if ann else False,
                    "is_labeled": ann is not None,
                    "label_source": (
                        "human_mixed_cluster"
                        if (ann is not None and ann["mixed_cluster"])
                        else ("human_cluster_multilabel" if ann is not None else "unlabeled_pending")
                    ),
                }
            )
            all_clap.append(audio_embeds[i])

    if not all_rows:
        raise RuntimeError("無任何可用片段！")

    n_total = len(all_rows)
    u_clap_all = np.stack(all_clap, axis=0)
    dsp_all = np.array(
        [[float(r.get(k, 0.0)) for k in DSP_FEATURE_KEYS] for r in all_rows],
        dtype=np.float64,
    )
    train_mask = np.array(
        [bool(r["is_labeled"] and not r["mixed_cluster"]) for r in all_rows],
        dtype=bool,
    )
    train_indices = np.where(train_mask)[0]
    if len(train_indices) < 20:
        raise RuntimeError("非混合已標記訓練樣本不足 20 段，無法訓練多標籤分類器。")

    u_clap_tr = u_clap_all[train_indices]
    dsp_tr = dsp_all[train_indices]
    groups_tr = np.array([str(all_rows[int(idx)].get("source_file", "")) for idx in train_indices])

    # Collect unique (axis, tag) pairs with >= min_tag_clips positives
    axis_order = ("vocals", "actions", "attributes")
    tag_specs: list[tuple[str, str]] = []
    seen_tags: set[str] = set()
    for axis in axis_order:
        axis_key = f"human_{axis}"
        counts: Counter[str] = Counter()
        for idx in train_indices:
            for t in all_rows[int(idx)][axis_key]:
                counts[t] += 1
        for tag, cnt in counts.most_common():
            if cnt >= min_tag_clips and tag not in seen_tags:
                tag_specs.append((axis, tag))
                seen_tags.add(tag)

    dsp_scale = 0.15
    x_tr_full, global_dsp_mu, global_dsp_sd = _build_feature_matrix(u_clap_tr, dsp_tr, dsp_scale=dsp_scale)
    weights: list[np.ndarray] = []
    biases: list[float] = []
    tag_memories: dict[str, Any] = {}

    cv_table = Table(title=f"獨立多標籤分類器 5 折交叉驗證（乾淨訓練池 {len(train_indices)}/{n_total} 段）")
    cv_table.add_column("軸向", style="magenta")
    cv_table.add_column("獨立原子標籤", style="bold cyan")
    cv_table.add_column("正樣本/影片數", justify="right")
    cv_table.add_column("5-Fold F1 / AUC", style="green", justify="right")
    cv_table.add_column("未見影片 GroupKFold F1 / AUC", style="yellow", justify="right")

    for axis, tag in tag_specs:
        axis_key = f"human_{axis}"
        y = np.array(
            [1.0 if tag in all_rows[int(idx)][axis_key] else 0.0 for idx in train_indices],
            dtype=np.float64,
        )
        pos_mask = y >= 0.5
        n_pos = int(np.sum(pos_mask))
        pos_vids = sorted({str(groups_tr[j]) for j in np.where(pos_mask)[0]})
        n_pos_vids = len(pos_vids)

        # 1) Leak-free Stratified 5-Fold CV
        st_folds = _stratified_folds(y, n_folds=5, seed=42)
        st_oof = np.zeros(len(train_indices), dtype=np.float64)
        for fk in range(5):
            va_m = st_folds == fk
            tr_m = ~va_m
            x_f_tr, mu_f, sd_f = _build_feature_matrix(u_clap_tr[tr_m], dsp_tr[tr_m], dsp_scale=dsp_scale)
            x_f_va, _, _ = _build_feature_matrix(u_clap_tr[va_m], dsp_tr[va_m], dsp_mean=mu_f, dsp_std=sd_f, dsp_scale=dsp_scale)
            wf, bf = _fit_ovr_logreg(x_f_tr, y[tr_m], reg_c=reg_c)
            st_oof[va_m] = _predict_logreg_probs(x_f_va, wf[None, :], np.array([bf]))[:, 0]
        st_metrics = _binary_metrics(y, st_oof, thr=0.5)

        # 2) Leak-free Unseen-Video GroupKFold CV
        grp_folds, _ = _balanced_group_folds(groups_tr, y, max_folds=5)
        grp_metrics: dict[str, Any] | None = None
        if grp_folds is not None:
            n_gfolds = int(np.max(grp_folds)) + 1
            grp_oof = np.zeros(len(train_indices), dtype=np.float64)
            grp_valid = np.zeros(len(train_indices), dtype=bool)
            for fk in range(n_gfolds):
                va_m = grp_folds == fk
                tr_m = ~va_m
                if np.sum(y[tr_m] >= 0.5) < 2 or np.sum(y[tr_m] < 0.5) < 2:
                    continue
                x_g_tr, mu_g, sd_g = _build_feature_matrix(u_clap_tr[tr_m], dsp_tr[tr_m], dsp_scale=dsp_scale)
                x_g_va, _, _ = _build_feature_matrix(u_clap_tr[va_m], dsp_tr[va_m], dsp_mean=mu_g, dsp_std=sd_g, dsp_scale=dsp_scale)
                wg, bg = _fit_ovr_logreg(x_g_tr, y[tr_m], reg_c=reg_c)
                grp_oof[va_m] = _predict_logreg_probs(x_g_va, wg[None, :], np.array([bg]))[:, 0]
                grp_valid[va_m] = True
            if np.any(grp_valid) and np.sum(y[grp_valid] >= 0.5) > 0:
                grp_metrics = _binary_metrics(y[grp_valid], grp_oof[grp_valid], thr=0.5)

        # 3) Full final weights on all clean training clips
        w_full, b_full = _fit_ovr_logreg(x_tr_full, y, reg_c=reg_c)
        weights.append(w_full)
        biases.append(b_full)

        # Compute DSP centroid & sample refs for inspection
        dsp_med = np.median(dsp_tr[pos_mask], axis=0)
        tag_cids = sorted(
            {
                all_rows[int(train_indices[j])]["cluster_id"]
                for j in np.where(pos_mask)[0]
                if all_rows[int(train_indices[j])]["cluster_id"]
            }
        )
        refs: list[str] = []
        for cid in tag_cids:
            refs.extend(cluster_refs.get(cid, []))

        tag_memories[tag] = {
            "axis": axis,
            "clip_count": n_pos,
            "video_count": n_pos_vids,
            "source_clusters": tag_cids,
            "stratified_5fold_cv": st_metrics,
            "unseen_video_group_cv": grp_metrics,
            "group_cv_note": (
                f"{min(5, n_pos_vids)}-Fold GroupKFold (按原始影片隔離)"
                if grp_metrics is not None
                else f"僅出現於 {n_pos_vids} 支影片，待擴充多創作者樣本再評跨片泛化"
            ),
            "dsp_median": {k: round(float(dsp_med[ki]), 3) for ki, k in enumerate(DSP_FEATURE_KEYS)},
            "sample_refs": list(dict.fromkeys(refs))[:6],
        }

        grp_str = (
            f"{grp_metrics['f1']:.3f} / {grp_metrics['auc']:.3f}"
            if grp_metrics is not None
            else f"僅 {n_pos_vids} 支影片"
        )
        cv_table.add_row(
            axis,
            tag,
            f"{n_pos} / {n_pos_vids}",
            f"{st_metrics['f1']:.3f} / {st_metrics['auc']:.3f}",
            grp_str,
        )

    console.print(cv_table)

    out_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale v1 glued compound prototypes so they can NEVER be recalled again
    (out_dir / "prototypes.npz").unlink(missing_ok=True)
    (out_dir / "taxonomy_memory.json").unlink(missing_ok=True)

    tag_names = [t for _, t in tag_specs]
    tag_axes = [ax for ax, _ in tag_specs]
    w_mat = np.stack(weights, axis=0).astype(np.float32)
    b_vec = np.array(biases, dtype=np.float32)
    model_npz_path = out_dir / "multilabel_classifier.npz"
    np.savez(
        str(model_npz_path),
        tag_names=np.array(tag_names),
        tag_axes=np.array(tag_axes),
        weights=w_mat,
        biases=b_vec,
        dsp_mean=global_dsp_mu.astype(np.float64),
        dsp_std=global_dsp_sd.astype(np.float64),
        dsp_keys=np.array(list(DSP_FEATURE_KEYS)),
        dsp_scale=np.array([dsp_scale], dtype=np.float64),
        tag_pos_counts=np.array([tag_memories[t]["clip_count"] for t in tag_names], dtype=np.int32),
    )

    # Score EVERY clip across all rounds (including R2_C02 mixed & R1_C08 unlabeled)
    x_all, _, _ = _build_feature_matrix(
        u_clap_all, dsp_all, dsp_mean=global_dsp_mu, dsp_std=global_dsp_sd, dsp_scale=dsp_scale
    )
    all_probs = _predict_logreg_probs(x_all, w_mat.astype(np.float64), b_vec.astype(np.float64))

    unified_rows: list[dict[str, Any]] = []
    mixed_by_cid: dict[str, list[tuple[dict[str, Any], np.ndarray]]] = defaultdict(list)
    unlabeled_by_cid: dict[str, list[tuple[dict[str, Any], np.ndarray]]] = defaultdict(list)

    for idx, rec in enumerate(all_rows):
        p_vec = all_probs[idx]
        preds = _format_clip_axis_preds(p_vec, tag_names, tag_axes)

        enriched_rec = {
            **rec,
            "pred_vocals": preds["vocals"],
            "pred_actions": preds["actions"],
            "pred_attributes": preds["attributes"],
        }
        unified_rows.append(enriched_rec)
        if rec["mixed_cluster"]:
            mixed_by_cid[rec["cluster_id"]].append((enriched_rec, p_vec))
        elif not rec["is_labeled"] and rec["cluster_id"]:
            unlabeled_by_cid[rec["cluster_id"]].append((enriched_rec, p_vec))

    idx_out_path = out_dir / "unified_master_index.jsonl"
    idx_out_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in unified_rows),
        encoding="utf-8",
    )

    # Analyze mixed clusters (e.g. R2_C02) and unlabeled clusters (e.g. R1_C08)
    tag_pos_map = {t: i for i, t in enumerate(tag_names)}
    mixed_splits: dict[str, Any] = {}
    for cid, pairs in sorted(mixed_by_cid.items()):
        i_ear = tag_pos_map.get("掏耳")
        i_lick = tag_pos_map.get("舔耳")
        i_whisp = tag_pos_map.get("耳語")
        buckets: Counter[str] = Counter()
        bucket_spatial: dict[str, Counter[str]] = defaultdict(Counter)
        for rec, p_vec in pairs:
            sp = SPATIAL_ZH_MAP.get(rec.get("spatial_mode") or rec.get("ear_side", ""), "未知")
            is_ear = (float(p_vec[i_ear]) >= 0.50) if i_ear is not None else False
            is_lick = (float(p_vec[i_lick]) >= 0.50) if i_lick is not None else False
            if is_ear and not is_lick:
                bname = "純掏耳／乾摩擦為主 (掏耳>=50%, 舔耳<50%)"
            elif is_lick and not is_ear:
                bname = "偏舔耳／濕磨為主 (舔耳>=50%, 掏耳<50%)"
            elif is_ear and is_lick:
                bname = "掏耳與舔耳過渡混合 (>=50% 雙命中)"
            else:
                bname = "其他過渡音 (<50%)"
            if i_whisp is not None and float(p_vec[i_whisp]) >= 0.50:
                buckets["含耳語偵測 (>=50%)"] += 1
            buckets[bname] += 1
            bucket_spatial[bname][sp] += 1

        split_info = {
            "total_clips": len(pairs),
            "buckets": {
                k: {"count": v, "spatial": dict(bucket_spatial[k])}
                for k, v in buckets.items()
            },
        }
        mixed_splits[cid] = split_info
        console.print(f"[cyan]混合群自動拆解 {cid}（共 {len(pairs)} 段）：[/cyan]")
        for bname, cnt in buckets.most_common():
            sp_desc = "、".join(f"{sk}:{sv}" for sk, sv in bucket_spatial[bname].most_common(3))
            console.print(f"  - {bname}: {cnt} 段 ({sp_desc})")

    unlabeled_preds: dict[str, Any] = {}
    for cid, pairs in sorted(unlabeled_by_cid.items()):
        mean_p = np.mean(np.stack([p for _, p in pairs], axis=0), axis=0)
        unlabeled_preds[cid] = {
            "total_clips": len(pairs),
            "spatial": [
                {"zh_name": d["zh_name"], "pct": d["pct"]}
                for d in _spatial_breakdown([r for r, _ in pairs])
            ],
            "pred_vocals": _summarize_axis_probs(mean_p, tag_names, tag_axes, "vocals", min_pct=0.0),
            "pred_actions": _summarize_axis_probs(mean_p, tag_names, tag_axes, "actions", min_pct=10.0),
            "pred_attributes": _summarize_axis_probs(mean_p, tag_names, tag_axes, "attributes", min_pct=15.0),
        }

    sp_counts_all = Counter(
        SPATIAL_ZH_MAP.get(r.get("spatial_mode") or r.get("ear_side", ""), r.get("ear_side", ""))
        for r in unified_rows
    )
    vs_counts_all = Counter(r.get("vocal_side", "none") for r in unified_rows)
    total_hours = sum(float(r.get("duration_sec", 0.0)) for r in unified_rows) / 3600.0

    mem_v2 = {
        "version": 2,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "orthogonal_axes": [
            "spatial_mode (物理雙耳方向：左耳 / 右耳 / 雙耳交替 / 雙耳同時 / 雙耳居中同源)",
            "vocals (人聲獨立多標籤：正常說話 / 耳語 / 喘息／嬌喘 / 無說話)",
            "actions (原子動作與道具獨立多標籤：舔耳 / 掏耳 / 棉花棒 / 吮吸 / 揉耳朵 / 心音 / ...)",
            "attributes (強度深度節奏風格獨立多標籤：深舔 / 淺舔 / 輕舔 / 高耳壓 / 中高速 / 助眠向 / 色氣向)",
        ],
        "total_clips": n_total,
        "total_hours": round(total_hours, 3),
        "clean_labeled_train_clips": int(len(train_indices)),
        "trained_tags": tag_memories,
        "spatial_distribution": dict(sp_counts_all),
        "vocal_side_distribution": dict(vs_counts_all),
        "mixed_cluster_splits": mixed_splits,
        "unlabeled_cluster_predictions": unlabeled_preds,
        "special_notes": special_notes,
    }
    mem_v2_path = out_dir / "taxonomy_memory_v2.json"
    mem_v2_path.write_text(json.dumps(mem_v2, ensure_ascii=False, indent=2), encoding="utf-8")

    console.print(
        f"[green]多軸多標籤分類系統重建完成：{n_total} 段（{total_hours:.2f} 小時）｜"
        f"{len(tag_names)} 個獨立原子分類器 -> {model_npz_path.resolve()} / {idx_out_path.resolve()}[/green]"
    )
    return mem_v2


def main() -> None:
    parser = argparse.ArgumentParser(description="CLAP + 22 維物理聲學多軸多標籤分類引擎")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare-pack", help="提取 22 維物理特徵 + 雙耳 Silero VAD 並打包 48kHz OGG")
    p_prep.add_argument("--in-dir", default="data/master_library/raw_clips")
    p_prep.add_argument("--lib-dir", default="data/master_library")
    p_prep.add_argument("--pack-dir", default="data/tmp/clap_pack_48k")
    p_prep.add_argument("--config", default="config.yaml")
    p_prep.add_argument("--workers", type=int, default=4)
    p_prep.add_argument(
        "--whisper-audit",
        default="data/whisper_audit_v2.jsonl,data/whisper_audit.jsonl",
        help="逗號分隔之既有 Whisper 聽寫紀錄",
    )

    p_ref = sub.add_parser("refresh-features", help="本地重算 22 維空間／語音諧波／雙耳 VAD 特徵（免重跑 CLAP）")
    p_ref.add_argument("--lib-dir", default="data/master_library")
    p_ref.add_argument("--clips-dir", default="data/master_library/raw_clips")
    p_ref.add_argument("--workers", type=int, default=4)

    p_cl = sub.add_parser("cluster", help="對 CLAP+DSP 向量分群並輸出多軸多標籤審核清單")
    p_cl.add_argument("--lib-dir", default="data/master_library")
    p_cl.add_argument("--clips-dir", default="data/master_library/raw_clips")
    p_cl.add_argument("--memory-dir", default="", help="讀取多標籤分類模型的目錄（空白時同 --lib-dir）")
    p_cl.add_argument("--prefix", default="C", help="分群編號前綴，例如 C 或 R2_C")
    p_cl.add_argument("--min-k", type=int, default=0)
    p_cl.add_argument("--max-k", type=int, default=0)
    p_cl.add_argument("--k", type=int, default=0, help="指定分群數（0 代表自動挑選最佳 Silhouette）")
    p_cl.add_argument("--min-cluster-size", type=int, default=6)
    p_cl.add_argument("--tau", type=float, default=0.045)
    p_cl.add_argument("--known-thr", type=float, default=0.78)
    p_cl.add_argument("--out-md", default="docs/taxonomy_review_round1.md")

    p_train = sub.add_parser("train-multilabel", help="跨回合彙整人類正交多標籤並訓練監督式獨立多標籤分類器")
    p_train.add_argument(
        "--rounds",
        default="data/master_library,data/master_library/round2",
        help="逗號分隔的各回合資料庫目錄",
    )
    p_train.add_argument("--annotations-json", required=True, help="結構化多軸原子標籤 JSON")
    p_train.add_argument("--out-dir", default="data/master_library")
    p_train.add_argument("--min-tag-clips", type=int, default=10)
    p_train.add_argument("--reg-c", type=float, default=4.0)

    p_app = sub.add_parser("apply-labels", help="舊版單群字串相容指令（拒絕複合標籤；請優先使用 train-multilabel）")
    p_app.add_argument("--lib-dir", default="data/master_library")
    p_app.add_argument("--labels-json", default="")
    p_app.add_argument("--map", default="")

    args = parser.parse_args()
    if args.cmd == "prepare-pack":
        w_paths = [Path(p.strip()) for p in args.whisper_audit.split(",") if p.strip()]
        run_prepare_pack(
            in_dir=Path(args.in_dir),
            lib_dir=Path(args.lib_dir),
            pack_dir=Path(args.pack_dir),
            config_path=args.config,
            whisper_audit_paths=w_paths,
            workers=args.workers,
        )
    elif args.cmd == "refresh-features":
        run_refresh_features(
            lib_dir=Path(args.lib_dir),
            clips_dir=Path(args.clips_dir),
            workers=args.workers,
        )
    elif args.cmd == "cluster":
        run_cluster(
            lib_dir=Path(args.lib_dir),
            clips_dir=Path(args.clips_dir),
            out_md=Path(args.out_md),
            k=args.k,
            min_cluster_size=args.min_cluster_size,
            tau=args.tau,
            known_thr=args.known_thr,
            memory_dir=Path(args.memory_dir) if args.memory_dir else None,
            prefix=args.prefix,
            min_k=args.min_k,
            max_k=args.max_k,
        )
    elif args.cmd == "train-multilabel":
        r_dirs = [Path(p.strip()) for p in args.rounds.split(",") if p.strip()]
        run_train_multilabel(
            round_dirs=r_dirs,
            annotations_path=Path(args.annotations_json),
            out_dir=Path(args.out_dir),
            min_tag_clips=args.min_tag_clips,
            reg_c=args.reg_c,
        )
    elif args.cmd == "apply-labels":
        lmap: dict[str, dict[str, Any]] = {}
        special_notes: list[str] = []
        if args.labels_json:
            raw_json = json.loads(Path(args.labels_json).read_text(encoding="utf-8"))
            jmap, special_notes = _normalize_label_payload(raw_json)
            lmap.update(jmap)
        if args.map:
            lmap.update(_parse_label_map_arg(args.map))
        if not lmap:
            raise ValueError("請提供 --labels-json 或 --map")
        run_apply_labels(lib_dir=Path(args.lib_dir), labels_map=lmap, special_notes=special_notes)


if __name__ == "__main__":
    main()
