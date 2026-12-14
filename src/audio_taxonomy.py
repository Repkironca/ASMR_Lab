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
from scipy.signal import resample_poly, welch
from silero_vad_lite import SileroVAD

from .config_loader import load_config
from .db import connect_db
from .segment_tagger import _analyze_clip
from .speech_filter import _is_whisper_real_speech, _score_clip_speech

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
)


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


def _compute_dsp_features(clip: np.ndarray, sr: int, base_rec: dict[str, Any]) -> dict[str, float]:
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
        "lr_corr": round(lr_corr, 4),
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
    base_rec = rec
    if "onset_rate_hz" not in rec or "ild_mean_db" not in rec:
        analyzed = _analyze_clip(clip_audio, sr, rec.get("style_tags", ["ear licking"]))
        if analyzed:
            base_rec = {**rec, **analyzed}

    dsp = _compute_dsp_features(clip_audio, sr, base_rec)
    vad_metrics = _score_clip_speech(vad, clip_path, prob_thr=0.40)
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
        **base_rec,
        **dsp,
        "vad_speech_ratio": vad_metrics["speech_ratio"],
        "vad_max_prob": vad_metrics["max_speech_prob"],
        "vad_max_contiguous_ms": vad_metrics["max_contiguous_speech_ms"],
        "noise_floor_db": vad_metrics["noise_floor_db"],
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


def _describe_cluster_acoustics(
    records: list[dict[str, Any]],
    whisper_z: float | None = None,
    moan_z: float | None = None,
) -> str:
    wet_med = float(np.median([r["wet_saliva_db"] for r in records]))
    sub_med = float(np.median([r["sub_pressure_db"] for r in records]))
    dry_med = float(np.median([r["dry_friction_db"] for r in records]))
    rate_med = float(np.median([r["onset_rate_hz"] for r in records]))
    ild_med = float(np.median([r["abs_ild_mean_db"] for r in records]))
    corr_med = float(np.median([r["lr_corr"] for r in records]))
    speech_pct = 100.0 * float(
        np.mean(
            [
                1.0 if (r.get("whisper_flagged") or float(r.get("vad_speech_ratio", 0.0)) >= 0.02) else 0.0
                for r in records
            ]
        )
    )
    parts = [
        f"口水濕度 {wet_med:+.1f}dB",
        f"低頻耳壓 {sub_med:+.1f}dB",
        f"高頻乾摩擦 {dry_med:+.1f}dB",
        f"節奏 {rate_med:.2f}Hz",
        f"左右偏置 |ILD| {ild_med:.1f}dB (L/R相干 {corr_med:+.2f})",
        f"VAD人聲檢出 {speech_pct:.0f}%",
    ]
    if whisper_z is not None or moan_z is not None:
        wz = whisper_z if whisper_z is not None else 0.0
        mz = moan_z if moan_z is not None else 0.0
        parts.append(f"CLAP人聲傾向(耳語{wz:+.1f}σ/嬌喘{mz:+.1f}σ)")
    return "｜".join(parts)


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
    """Cluster CLAP+DSP vectors, compute Top-5 probabilities, and export medoid review sheet."""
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

    # Align order strictly between acoustic_features and clap_embeddings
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
    vad_col = DSP_FEATURE_KEYS.index("vad_speech_ratio")
    dsp_z[:, vad_col] *= 1.5
    u_dsp = _row_normalize(dsp_z)

    v_hybrid = _row_normalize(np.concatenate([1.0 * u_clap, 0.50 * u_dsp], axis=1))
    n_total = len(aligned_rows)

    # Load confirmed prototype memory for optional auto-assignment and cluster recall cues
    mem_base = memory_dir or lib_dir
    mem_json_path = mem_base / "taxonomy_memory.json"
    proto_npz_path = mem_base / "prototypes.npz"
    assigned_known: dict[int, tuple[str, float]] = {}
    proto_labels: list[str] = []
    proto_clap = np.zeros((0, u_clap.shape[1]), dtype=np.float64)
    proto_centered = np.zeros((0, u_clap.shape[1]), dtype=np.float64)
    proto_anchor = np.zeros(u_clap.shape[1], dtype=np.float64)

    if mem_json_path.exists() and proto_npz_path.exists():
        proto_npz = np.load(str(proto_npz_path), allow_pickle=False)
        proto_labels = [str(x) for x in proto_npz["label_names"]]
        if len(proto_labels) > 0:
            proto_clap = _row_normalize(proto_npz["proto_clap"].astype(np.float64))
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
    console.print(
        f"總片段：{n_total} 段｜已知原型數：{len(proto_labels)}｜自動歸檔：{len(assigned_known)} 段｜待分群確認：{len(novel_indices)} 段"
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

        # Debias CLAP zero-shot text-prompt baseline shifts across the full corpus
        cos_all = u_clap @ text_embeds.T
        cos_mean = np.mean(cos_all, axis=0)
        cos_std = np.maximum(np.std(cos_all, axis=0), 1e-4)

        for cid_num in range(n_clusters):
            cid = f"{prefix}{cid_num + 1:02d}"
            local_pos = np.where(best_labels == cid_num)[0]
            global_idxs = [novel_indices[int(p)] for p in local_pos]
            c_rows = [aligned_rows[g] for g in global_idxs]
            total_dur_sec = sum(float(r.get("duration_sec", 0.0)) for r in c_rows)

            # Zero-shot Top-5 probability from debiased cluster mean CLAP embedding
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

            # Centered prototype memory recall (Top-2 closest confirmed categories)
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

            # Hybrid centroid similarity to rank medoids strictly <= 30s
            mu_hyb = np.mean(v_novel[local_pos], axis=0)
            mu_hyb = mu_hyb / max(float(np.linalg.norm(mu_hyb)), 1e-12)
            sims = v_novel[local_pos] @ mu_hyb

            # Prefer 10s-26s, strictly <= 30s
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

            # Pick secondary representative from a different source video when available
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

    # Write master_index.jsonl combining cluster_id + top3 guesses + known labels
    cluster_by_file: dict[str, dict[str, Any]] = {}
    for cl in review_clusters:
        for fn in cl["member_files"]:
            cluster_by_file[fn] = cl

    master_rows: list[dict[str, Any]] = []
    for g_idx, rec in enumerate(aligned_rows):
        fn = rec["file_name"]
        cl_info = cluster_by_file.get(fn)
        known_info = assigned_known.get(g_idx)
        master_rows.append(
            {
                **rec,
                "cluster_id": cl_info["cluster_id"] if cl_info else "",
                "confirmed_label": known_info[0] if known_info else "",
                "confirmed_sim": round(known_info[1], 4) if known_info else None,
                "label_source": "prototype_auto" if known_info else "pending_human_review",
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

    # Render clean Traditional Chinese Markdown review sheet
    _write_review_markdown(out_md, review_queue, prefix=prefix)

    tbl = Table(title=f"聲音聚類完成：{chosen_k_eff} 群（Silhouette={best_sil:.4f}）")
    tbl.add_column("群組", style="bold cyan")
    tbl.add_column("片段數", justify="right")
    tbl.add_column("時長", justify="right")
    tbl.add_column("Top-1 猜測 (機率)", style="green")
    tbl.add_column("主要來源 msg_id 與代表時間段")
    for cl in review_clusters:
        r1 = cl["rep_primary"]
        t1 = cl["top5"][0]
        tbl.add_row(
            cl["cluster_id"],
            str(cl["clip_count"]),
            f"{cl['total_min']:.1f} 分",
            f"{t1['zh_name']} ({t1['prob_pct']:.1f}%)",
            f"msg={r1['msg_id']} @ {r1['timestamp']}",
        )
    console.print(tbl)
    console.print(f"審核清單 JSON：{(lib_dir / 'review_queue.json').resolve()}")
    console.print(f"中文對照審核表：{out_md.resolve()}")
    return review_queue


def _write_review_markdown(out_md: Path, rq: dict[str, Any], prefix: str = "C") -> None:
    out_md.parent.mkdir(parents=True, exist_ok=True)
    round_tag = "Round 2" if prefix.startswith("R2") else "Round 1"
    lines: list[str] = [
        f"# ASMR_Lab 主動學習分類審核單（{round_tag}）",
        "",
        f"- **總掃描片段**：`{rq['total_clips']}` 段（已自動匹配已知原型：`{rq['auto_assigned_known']}` 段；本次待確認分群：`{rq['clustered_novel']}` 段）",
        f"- **分群數量**：`{rq['num_clusters']}` 群（`LAION-CLAP` 512 維語意向量 ＋ 14 維物理聲學特徵混合聚類；Cosine Silhouette = `{rq['cosine_silhouette']}`）",
        f"- **回覆格式範例**：直接在聊天室回覆例如 `{prefix}01=純濕舔耳, {prefix}02=掏耳乾摩擦`；若某一群裡面混了兩種明顯不同動作，請告訴我「需再細分」即可。",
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
        top5_str = " ｜ ".join(
            f"**{i}. {t['zh_name']} `{t['prob_pct']:.1f}%`**"
            for i, t in enumerate(cl["top5"], start=1)
        )
        lines.append(f"- **猜測機率前 5 名**：{top5_str}")
        mem_matches = cl.get("memory_matches") or []
        if mem_matches:
            mem_str = " ｜ ".join(
                f"{m['label']} (去均值餘弦 `{m['centered_cos']:+.3f}`)" for m in mem_matches
            )
            lines.append(f"- **已知記憶召回最接近**：{mem_str}")
        lines.append(f"- **聲學特徵指紋**：{cl['acoustics_desc']}")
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
    """Persist human-confirmed cluster labels into incremental CLAP+DSP prototype memory."""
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

    # Save prototypes.npz & taxonomy_memory.json
    sorted_labels = sorted(existing_proto_clap.keys())
    if sorted_labels:
        np.savez(
            str(proto_npz_path),
            label_names=np.array(sorted_labels),
            proto_clap=np.stack([existing_proto_clap[k] for k in sorted_labels], axis=0).astype(np.float32),
            proto_dsp=np.stack([existing_proto_dsp[k] for k in sorted_labels], axis=0).astype(np.float32),
        )
    mem_json_path.write_text(json.dumps(memory, ensure_ascii=False, indent=2), encoding="utf-8")

    # Update master_index.jsonl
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
        f"[green]已將 {len(file_to_confirmed)} 段人工確認標籤寫入永久原型庫 -> {mem_json_path.resolve()}[/green]"
    )
    return {"labeled_clips": len(file_to_confirmed), "total_categories": len(sorted_labels)}


def main() -> None:
    parser = argparse.ArgumentParser(description="CLAP + 物理聲學主動學習音訊分類引擎")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare-pack", help="提取 14 維物理特徵 + Silero VAD 並打包 48kHz OGG")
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

    p_cl = sub.add_parser("cluster", help="對 CLAP+DSP 向量分群並輸出人類審核清單")
    p_cl.add_argument("--lib-dir", default="data/master_library")
    p_cl.add_argument("--clips-dir", default="data/master_library/raw_clips")
    p_cl.add_argument("--memory-dir", default="", help="讀取既有原型記憶的目錄（空白時同 --lib-dir）")
    p_cl.add_argument("--prefix", default="C", help="分群編號前綴，例如 C 或 R2_C")
    p_cl.add_argument("--min-k", type=int, default=0)
    p_cl.add_argument("--max-k", type=int, default=0)
    p_cl.add_argument("--k", type=int, default=0, help="指定分群數（0 代表自動挑選最佳 Silhouette）")
    p_cl.add_argument("--min-cluster-size", type=int, default=6)
    p_cl.add_argument("--tau", type=float, default=0.045)
    p_cl.add_argument("--known-thr", type=float, default=0.78)
    p_cl.add_argument("--out-md", default="docs/taxonomy_review_round1.md")

    p_app = sub.add_parser("apply-labels", help="將人類回饋標籤寫入永久原型記憶")
    p_app.add_argument("--lib-dir", default="data/master_library")
    p_app.add_argument("--labels-json", default="")
    p_app.add_argument("--map", default="", help="格式例如 C01=純濕舔耳,C02=掏耳乾摩擦")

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
            raise ValueError("請提供 --labels-json 或 --map，例如 --map 'C01=純濕舔耳'")
        run_apply_labels(lib_dir=Path(args.lib_dir), labels_map=lmap, special_notes=special_notes)


if __name__ == "__main__":
    main()
