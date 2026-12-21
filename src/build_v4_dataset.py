"""Build LoRA v4 binaural ASMR dataset prioritizing clean close-mic wet licking and rapid ear rubbing."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from rich.console import Console
from rich.table import Table
from scipy.signal import butter, resample_poly, sosfilt, welch

from .dataset_builder import _bg_cleanliness_tag, _compute_lr_corr
from .segment_tagger import _analyze_clip, _apply_edge_fade
from .speech_filter import _WHISPER_BOILERPLATE, _compute_noise_floor_db

console = Console()

_ROLE_PHRASES: dict[str, str] = {
    "lick_clean": "authentic wet close-mic tongue ear licking, crisp delicate saliva micro-texture",
    "lick_intense": "intense deep enveloping wet ear licking and suction, rich warm ear pressure, sensual erotic climax",
    "rapid_ear_rub": "rapid fast ear rubbing and gentle skin massage, enveloping warm binaural friction, fast rhythmic texture",
    "oil_massage": "smooth essential oil ear massage, warm gliding binaural texture",
}

_PROMPT_EAR_MAP: dict[str, str] = {
    "left_ear": "left ear dominant",
    "right_ear": "right ear dominant",
    "alternating_binaural": "alternating left and right ears",
    "simultaneous_binaural": "both ears simultaneously, dual binaural",
    "both_ears_simultaneous": "both ears simultaneously, dual binaural",
    "center_binaural": "centered binaural close-up",
}


def _compute_spectral_fingerprint(audio: np.ndarray, sr: int) -> dict[str, float]:
    """Measure sub-bass thump vs wet saliva transient energy (2-8 kHz) and RMS."""
    mono = 0.5 * (audio[:, 0].astype(np.float64) + audio[:, 1].astype(np.float64)) if audio.shape[1] >= 2 else audio[:, 0].astype(np.float64)
    nperseg = min(4096, max(len(mono), 256))
    freqs, pxx = welch(mono, fs=sr, nperseg=nperseg)
    ref_p = float(np.sum(pxx[(freqs >= 300.0) & (freqs <= 2000.0)])) + 1e-18
    sub_p = float(np.sum(pxx[(freqs >= 20.0) & (freqs < 200.0)])) + 1e-18
    wet_p = float(np.sum(pxx[(freqs >= 2000.0) & (freqs <= 8500.0)])) + 1e-18
    air_p = float(np.sum(pxx[(freqs >= 8500.0) & (freqs <= 16000.0)])) + 1e-18
    tot_p = float(np.sum(pxx)) + 1e-18
    return {
        "sub_pressure_db": round(10.0 * math.log10(sub_p / ref_p), 2),
        "saliva_2k_8k_db": round(10.0 * math.log10(wet_p / ref_p), 2),
        "air_8k_16k_ratio": round(air_p / tot_p, 4),
    }


def _format_v4_prompt(
    role: str,
    ear_side: str,
    speed: str,
    wetness: str,
    pause_ratio: float,
    bg_tag: str,
) -> str:
    role_txt = _ROLE_PHRASES.get(role, _ROLE_PHRASES["lick_clean"])
    ear_txt = _PROMPT_EAR_MAP.get(ear_side, "binaural close-up")
    if role == "rapid_ear_rub":
        tex_txt = "crisp warm continuous skin friction"
        spd_txt = "fast"
    elif role == "oil_massage":
        tex_txt = "smooth soft warm gliding texture"
        spd_txt = speed
    else:
        tex_txt = {
            "wet_intense": "wet intense saliva texture",
            "moist_rhythmic": "moist rhythmic saliva texture",
            "soft_breathy": "delicate soft close-mic texture",
        }.get(wetness, "moist rhythmic saliva texture")
        spd_txt = speed
    pause_txt = "with natural breathing pauses" if 0.08 <= pause_ratio <= 0.55 else "continuous steady flow"
    return f"binaural close-up ASMR, {role_txt}, {ear_txt}, {spd_txt} pace, {tex_txt}, {pause_txt}, {bg_tag}"


def _resolve_ranges(src_entry: dict[str, Any], total_sec: float) -> list[tuple[str, float, float]]:
    """Expand explicit ranges_sec or chapter metadata JSON into (role, t0, t1) intervals."""
    default_role = str(src_entry.get("role", "lick_clean"))
    if src_entry.get("ranges_sec"):
        out: list[tuple[str, float, float]] = []
        for rng in src_entry["ranges_sec"]:
            if len(rng) == 3:
                out.append((str(rng[2]), max(0.0, float(rng[0])), min(total_sec, float(rng[1]))))
            else:
                out.append((default_role, max(0.0, float(rng[0])), min(total_sec, float(rng[1]))))
        return out

    ch_json = src_entry.get("chapters_json")
    ch_map: dict[str, str] = src_entry.get("chapter_role_map") or {}
    if ch_json and Path(ch_json).exists() and ch_map:
        meta = json.loads(Path(ch_json).read_text(encoding="utf-8"))
        out = []
        for ch in meta.get("chapters") or []:
            title = str(ch.get("title", ""))
            matched_role = None
            for kw, rname in ch_map.items():
                if kw.lower() in title.lower():
                    matched_role = rname
                    break
            if matched_role:
                t0 = max(0.0, float(ch.get("start_time", 0.0)))
                t1 = min(total_sec, float(ch.get("end_time", total_sec)))
                # Trim 1.5s chapter boundary transition guard
                if t1 - t0 > 12.0:
                    out.append((matched_role, t0 + 1.5, t1 - 1.5))
        return out

    # Whole file
    return [(default_role, 0.0, total_sec)]


def _slice_audio_windows(
    audio_path: Path,
    role_ranges: list[tuple[str, float, float]],
    win_sec: float,
    stride_sec: float,
    max_windows: int,
    max_noise_floor_db: float,
    source_tag: str,
    rng: random.Random,
    reject_water_balloon: bool = False,
    force_clean_bg: bool = False,
) -> list[tuple[np.ndarray, int, dict[str, Any]]]:
    info = sf.info(str(audio_path))
    sr = int(info.samplerate)
    total_frames = int(info.frames)
    if info.channels < 2:
        console.print(f"[yellow]跳過單聲道來源：{audio_path.name}[/yellow]")
        return []

    cand_slots: list[tuple[str, float, float]] = []
    for role, t0, t1 in role_ranges:
        if t1 - t0 < min(12.0, win_sec):
            continue
        if t1 - t0 <= win_sec + 4.0:
            cand_slots.append((role, t0, min(t1, t0 + 44.0)))
        else:
            pos = t0
            while pos + min(18.0, win_sec * 0.6) <= t1:
                w_end = min(t1, pos + win_sec)
                if w_end - pos >= 18.0:
                    cand_slots.append((role, pos, w_end))
                pos += stride_sec

    if len(cand_slots) > max_windows * 2:
        rng.shuffle(cand_slots)
        cand_slots = sorted(cand_slots[: max_windows * 2], key=lambda x: x[1])

    kept: list[tuple[np.ndarray, int, dict[str, Any]]] = []
    rejected_sub = 0
    rejected_nf = 0
    rejected_quiet = 0

    with sf.SoundFile(str(audio_path), mode="r") as f:
        for idx, (role, t0, t1) in enumerate(cand_slots):
            if len(kept) >= max_windows:
                break
            f0 = max(0, int(round(t0 * sr)))
            f1 = min(total_frames, int(round(t1 * sr)))
            if f1 - f0 < int(14.0 * sr):
                continue
            f.seek(f0)
            arr = f.read(f1 - f0, dtype="float32", always_2d=True)[:, :2]
            if arr.shape[0] < int(14.0 * sr):
                continue

            if sr != 44100:
                g = math.gcd(44100, sr)
                l_rs = resample_poly(arr[:, 0], 44100 // g, sr // g)
                r_rs = resample_poly(arr[:, 1], 44100 // g, sr // g)
                arr = np.stack([l_rs, r_rs], axis=1).astype(np.float32)
                use_sr = 44100
            else:
                use_sr = sr

            nf_db = _compute_noise_floor_db(arr, use_sr)
            if nf_db > max_noise_floor_db:
                rejected_nf += 1
                continue

            rms_db = 20.0 * math.log10(math.sqrt(float(np.mean(arr.astype(np.float64) ** 2)) + 1e-12))
            if rms_db < -53.0:
                rejected_quiet += 1
                continue

            fp = _compute_spectral_fingerprint(arr, use_sr)
            if reject_water_balloon and role in ("lick_clean", "lick_intense"):
                # Drop dull bass-heavy water-balloon thump lacking genuine 2-8kHz saliva crispness
                if fp["sub_pressure_db"] > 11.5 and fp["saliva_2k_8k_db"] < -14.0:
                    rejected_sub += 1
                    continue

            ana = _analyze_clip(arr, use_sr, ["ear licking"])
            if ana is None:
                continue

            arr = _apply_edge_fade(arr, use_sr, fade_ms=20.0)
            bg_tag = "ultra clean silent background" if force_clean_bg else _bg_cleanliness_tag(nf_db)
            prompt = _format_v4_prompt(
                role=role,
                ear_side=ana["ear_side"],
                speed=ana["speed"],
                wetness=ana["wetness"],
                pause_ratio=ana["pause_ratio"],
                bg_tag=bg_tag,
            )
            tag_hash = hashlib.sha1(f"{audio_path.as_posix()}_{t0:.1f}_{t1:.1f}".encode("utf-8")).hexdigest()[:8]
            out_name = f"v4_{role}_{source_tag}_{tag_hash}.flac"
            rec: dict[str, Any] = {
                "file_name": f"clips/{out_name}",
                "role": role,
                "source_tag": source_tag,
                "source_file": audio_path.name,
                "source_start_sec": round(t0, 2),
                "source_end_sec": round(t1, 2),
                "duration_sec": round(arr.shape[0] / use_sr, 3),
                "ear_side": ana["ear_side"],
                "spatial_mode": ana["spatial_mode"],
                "speed": ana["speed"],
                "wetness": ana["wetness"],
                "pause_ratio": ana["pause_ratio"],
                "ild_mean_db": ana["ild_mean_db"],
                "ild_std_db": ana["ild_std_db"],
                "lr_corr": ana["lr_corr"],
                "rms_db": ana["rms_db"],
                "hf_wetness_db": ana["hf_wetness_db"],
                "noise_floor_db": nf_db,
                "bg_tag": bg_tag,
                "prompt": prompt,
                "window_kind": "source_slice",
                **fp,
            }
            kept.append((arr, use_sr, rec))

    console.print(
        f"  [{source_tag}] 切片完成：保留 {len(kept)} 段 "
        f"(剔除底噪={rejected_nf}, 過靜={rejected_quiet}, 水球低頻={rejected_sub})"
    )
    return kept


def _audit_zero_speech(
    items: list[tuple[np.ndarray, int, dict[str, Any]]],
    model_name: str = "large-v3-turbo",
) -> tuple[list[tuple[np.ndarray, int, dict[str, Any]]], int]:
    """Filter out ANY slice containing audible speech/whisper in zh/ja/ko/en."""
    from .transcribe_asmr import _condition_for_whisper, load_whisper_model

    model, info = load_whisper_model(model_name=model_name, device="auto", compute_type="auto")
    console.print(f"[cyan]Whisper 零人聲稽核（{len(items)} 段，後端 {info}）...[/cyan]")

    clean: list[tuple[np.ndarray, int, dict[str, Any]]] = []
    dropped = 0
    for idx, (arr, sr, rec) in enumerate(items, start=1):
        # Quick energy-dominant mono check + opposite ear check
        l_ch = arr[:, 0]
        r_ch = arr[:, 1]
        l_rms = float(np.sqrt(np.mean(l_ch * l_ch) + 1e-12))
        r_rms = float(np.sqrt(np.mean(r_ch * r_ch) + 1e-12))
        probe_chs = [l_ch if l_rms >= r_rms else r_ch]
        if min(l_rms, r_rms) > 0.35 * max(l_rms, r_rms):
            probe_chs.append(r_ch if l_rms >= r_rms else l_ch)

        has_speech = False
        for ch in probe_chs:
            sig_16 = resample_poly(ch, 160, 441).astype(np.float32) if sr == 44100 else ch.astype(np.float32)
            # Only probe first 30s (standard clips are <=44s; check tail if >30s)
            segs_to_check = [sig_16[: 30 * 16000]]
            if len(sig_16) > 33 * 16000:
                segs_to_check.append(sig_16[-16 * 16000 :])
            for sub in segs_to_check:
                sub_c = _condition_for_whisper(sub, 16000)
                it, _ = model.transcribe(
                    sub_c,
                    language=None,
                    beam_size=1,
                    temperature=0.0,
                    condition_on_previous_text=False,
                    vad_filter=False,
                    no_speech_threshold=0.72,
                    log_prob_threshold=-1.0,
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
                    # Ignore pure 1-word English breath tags like "oh", "ah", "mm"
                    clean_w = "".join(c for c in txt if c.isalnum())
                    if len(clean_w) < 2:
                        continue
                    if txt.lower().strip(" .!,?") in ("oh", "ah", "uh", "um", "mm", "hmm", "aah", "ooh", "shh"):
                        continue
                    has_speech = True
                    break
                if has_speech:
                    break
            if has_speech:
                break

        if has_speech:
            dropped += 1
        else:
            clean.append((arr, sr, rec))
        if idx % 25 == 0 or idx == len(items):
            console.print(f"  稽核進度 {idx}/{len(items)} | 通過={len(clean)} | 剔除含語音={dropped}")
    return clean, dropped


def build_v4_dataset(
    spec_json: Path,
    out_dir: Path,
    target_dual_pairs: int = 120,
    max_noise_floor_db: float = -42.0,
    audit_speech: bool = True,
    whisper_model: str = "large-v3-turbo",
    seed: int = 42,
) -> dict[str, Any]:
    spec = json.loads(spec_json.read_text(encoding="utf-8"))
    rng = random.Random(seed)
    clips_out = out_dir / "clips"
    clips_out.mkdir(parents=True, exist_ok=True)
    for old in clips_out.glob("*.flac"):
        old.unlink(missing_ok=True)

    all_items: list[tuple[np.ndarray, int, dict[str, Any]]] = []

    # 1. Process configured audio sources (Tier 1 clean wet licking, Tier 3 rapid ear rubbing / oil massage)
    for entry in spec.get("sources", []):
        kind = entry.get("kind", "audio_file")
        source_tag = str(entry.get("tag", "src"))
        max_wins = int(entry.get("max_windows", 80))
        win_sec = float(entry.get("win_sec", 38.0))
        stride_sec = float(entry.get("stride_sec", 42.0))
        nf_limit = float(entry.get("max_noise_floor_db", max_noise_floor_db))
        reject_wb = bool(entry.get("reject_water_balloon", False))

        if kind == "v3_subset":
            # Pull strictly filtered top wet intense clips from an existing v3 metadata.jsonl
            v3_dir = Path(entry["path"])
            meta_p = v3_dir / "metadata.jsonl"
            if not meta_p.exists():
                console.print(f"[yellow]跳過不存在的 v3 資料夾：{v3_dir}[/yellow]")
                continue
            rows = [json.loads(l) for l in meta_p.read_text(encoding="utf-8").splitlines() if l.strip()]
            tier_allow = set(entry.get("sensuality_tiers", ["deep_sensual", "teasing_moist"]))
            cands = [
                r for r in rows
                if r.get("sensuality_tier") in tier_allow
                and r.get("window_kind") != "dual_pair"
                and float(r.get("noise_floor_db", 0.0)) <= nf_limit
            ]
            # Sort to prefer crisp wet high-saliva clips with low water-balloon sub thump
            cands.sort(key=lambda r: (float(r.get("sub_pressure_db", 0.0)) - 1.5 * float(r.get("hf_wetness_db", -20.0))))
            selected = 0
            rejected_wb = 0
            for r in cands:
                if selected >= max_wins:
                    break
                p_wav = v3_dir / r["file_name"]
                if not p_wav.exists():
                    continue
                arr, sr = sf.read(str(p_wav), dtype="float32", always_2d=True)
                if arr.shape[1] < 2 or arr.shape[0] < int(12.0 * sr):
                    continue
                fp = _compute_spectral_fingerprint(arr, sr)
                if reject_wb and fp["sub_pressure_db"] > 11.5 and fp["saliva_2k_8k_db"] < -14.0:
                    rejected_wb += 1
                    continue
                if sr != 44100:
                    g = math.gcd(44100, sr)
                    arr = np.stack([
                        resample_poly(arr[:, 0], 44100 // g, sr // g),
                        resample_poly(arr[:, 1], 44100 // g, sr // g),
                    ], axis=1).astype(np.float32)
                    sr = 44100
                role = "lick_intense"
                bg_tag = _bg_cleanliness_tag(float(r.get("noise_floor_db", -50.0)))
                prompt = _format_v4_prompt(
                    role=role,
                    ear_side=r.get("ear_side", "left_ear"),
                    speed=r.get("speed", "medium"),
                    wetness=r.get("wetness", "wet_intense"),
                    pause_ratio=float(r.get("pause_ratio", 0.15)),
                    bg_tag=bg_tag,
                )
                out_name = f"v4_{role}_{source_tag}_{selected:04d}.flac"
                rec = {
                    "file_name": f"clips/{out_name}",
                    "role": role,
                    "source_tag": source_tag,
                    "source_file": Path(r.get("source_file", p_wav.name)).name,
                    "duration_sec": round(arr.shape[0] / sr, 3),
                    "ear_side": r.get("ear_side", "left_ear"),
                    "spatial_mode": r.get("spatial_mode", r.get("ear_side", "left_ear")),
                    "speed": r.get("speed", "medium"),
                    "wetness": r.get("wetness", "wet_intense"),
                    "pause_ratio": float(r.get("pause_ratio", 0.15)),
                    "ild_mean_db": float(r.get("ild_mean_db", 0.0)),
                    "ild_std_db": float(r.get("ild_std_db", 0.0)),
                    "lr_corr": float(r.get("lr_corr", 0.0)),
                    "rms_db": float(r.get("rms_db", -30.0)),
                    "hf_wetness_db": float(r.get("hf_wetness_db", -12.0)),
                    "noise_floor_db": float(r.get("noise_floor_db", -50.0)),
                    "bg_tag": bg_tag,
                    "prompt": prompt,
                    "window_kind": "v3_filtered",
                    **fp,
                }
                all_items.append((arr, sr, rec))
                selected += 1
            console.print(f"  [{source_tag}] v3 嚴選：保留 {selected} 段 (剔除水球低頻={rejected_wb})")
            continue

        ap = Path(entry["path"])
        if not ap.exists():
            console.print(f"[yellow]跳過不存在的音訊檔：{ap}[/yellow]")
            continue
        inf = sf.info(str(ap))
        ranges = _resolve_ranges(entry, inf.duration)
        if not ranges:
            continue
        all_items.extend(
            _slice_audio_windows(
                ap, ranges, win_sec=win_sec, stride_sec=stride_sec,
                max_windows=max_wins, max_noise_floor_db=nf_limit,
                source_tag=source_tag, rng=rng, reject_water_balloon=reject_wb,
                force_clean_bg=bool(entry.get("force_clean_bg", False)),
            )
        )

    dropped_speech = 0
    if audit_speech and all_items:
        # Only Whisper-audit slices that aren't already pre-audited v3_filtered (still safe to audit all if fast)
        to_audit = [it for it in all_items if it[2]["window_kind"] != "v3_filtered"]
        already_ok = [it for it in all_items if it[2]["window_kind"] == "v3_filtered"]
        if to_audit:
            audited_ok, dropped_speech = _audit_zero_speech(to_audit, model_name=whisper_model)
            all_items = audited_ok + already_ok

    # Write base clips
    final_records: list[dict[str, Any]] = []
    for arr, sr, rec in all_items:
        sf.write(str(out_dir / rec["file_name"]), arr, sr, subtype="PCM_16", format="FLAC")
        final_records.append(rec)

    # Synthesize balanced dual-ear simultaneous wet licking pairs from clean L/R pools
    left_pool = [it for it in all_items if it[2]["role"] in ("lick_clean", "lick_intense") and it[2]["ear_side"] == "left_ear" and it[2]["ild_mean_db"] >= 6.5]
    right_pool = [it for it in all_items if it[2]["role"] in ("lick_clean", "lick_intense") and it[2]["ear_side"] == "right_ear" and it[2]["ild_mean_db"] <= -6.5]
    dual_count = 0
    if left_pool and right_pool and target_dual_pairs > 0:
        pairs = []
        for l_it in left_pool:
            for r_it in right_pool:
                if abs(l_it[2]["rms_db"] - r_it[2]["rms_db"]) <= 6.5:
                    if l_it[2]["role"] == r_it[2]["role"]:
                        pairs.append((l_it, r_it))
        rng.shuffle(pairs)
        use_cnt: Counter[str] = Counter()
        for l_it, r_it in pairs:
            if dual_count >= target_dual_pairs:
                break
            la, lsr, lr = l_it
            ra, rsr, rr = r_it
            if lsr != rsr or use_cnt[lr["file_name"]] >= 4 or use_cnt[rr["file_name"]] >= 4:
                continue
            n = min(len(la), len(ra), int(44.0 * lsr))
            if n < int(14.0 * lsr):
                continue
            diff_db = lr["rms_db"] - rr["rms_db"]
            trim = max(-2.5, min(2.5, 0.5 * diff_db))
            gl = 0.72 * (10.0 ** (-trim / 20.0))
            gr = 0.72 * (10.0 ** (trim / 20.0))
            mix = gl * la[:n] + gr * ra[:n]
            pk = float(np.max(np.abs(mix)))
            if pk > 0.92:
                mix *= 0.92 / pk
            mix = _apply_edge_fade(mix.astype(np.float32), lsr, fade_ms=20.0)
            ana = _analyze_clip(mix, lsr, ["ear licking"])
            if ana is None or abs(ana["ild_mean_db"]) >= 3.5 or abs(_compute_lr_corr(mix)) >= 0.30:
                continue
            nf_db = _compute_noise_floor_db(mix, lsr)
            if nf_db > max(max_noise_floor_db, -28.0):
                continue
            dual_count += 1
            use_cnt[lr["file_name"]] += 1
            use_cnt[rr["file_name"]] += 1
            fp = _compute_spectral_fingerprint(mix, lsr)
            role = lr["role"]
            bg_tag = "ultra clean silent background" if (lr["bg_tag"] == "ultra clean silent background" and rr["bg_tag"] == "ultra clean silent background") else _bg_cleanliness_tag(nf_db)
            prompt = _format_v4_prompt(role, "both_ears_simultaneous", lr["speed"], lr["wetness"], ana["pause_ratio"], bg_tag)
            out_name = f"v4_dual_{dual_count:04d}_{role}.flac"
            sf.write(str(clips_out / out_name), mix, lsr, subtype="PCM_16", format="FLAC")
            final_records.append({
                "file_name": f"clips/{out_name}",
                "role": role,
                "source_tag": "dual_synthetic_v4",
                "source_file": f"{lr['source_file']}+{rr['source_file']}",
                "duration_sec": round(mix.shape[0] / lsr, 3),
                "ear_side": "both_ears_simultaneous",
                "spatial_mode": "simultaneous_binaural",
                "speed": lr["speed"],
                "wetness": lr["wetness"],
                "pause_ratio": ana["pause_ratio"],
                "ild_mean_db": ana["ild_mean_db"],
                "ild_std_db": ana["ild_std_db"],
                "lr_corr": round(_compute_lr_corr(mix), 4),
                "rms_db": ana["rms_db"],
                "hf_wetness_db": ana["hf_wetness_db"],
                "noise_floor_db": nf_db,
                "bg_tag": bg_tag,
                "prompt": prompt,
                "window_kind": "dual_pair",
                **fp,
            })

    (out_dir / "metadata.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in final_records),
        encoding="utf-8",
    )

    role_c = Counter(r["role"] for r in final_records)
    src_c = Counter(r["source_tag"] for r in final_records)
    ear_c = Counter(r["ear_side"] for r in final_records)
    total_hours = sum(float(r["duration_sec"]) for r in final_records) / 3600.0

    # Spectral summary per role to quantify water-balloon reduction & wet saliva richness
    spectral_by_role: dict[str, dict[str, float]] = {}
    for role_k in sorted(role_c.keys()):
        rs = [r for r in final_records if r["role"] == role_k]
        spectral_by_role[role_k] = {
            "count": len(rs),
            "mean_sub_pressure_db": round(float(np.mean([r["sub_pressure_db"] for r in rs])), 2),
            "mean_saliva_2k_8k_db": round(float(np.mean([r["saliva_2k_8k_db"] for r in rs])), 2),
            "mean_noise_floor_db": round(float(np.mean([r["noise_floor_db"] for r in rs])), 2),
        }

    summary = {
        "total_clips": len(final_records),
        "total_hours": round(total_hours, 3),
        "dropped_whisper_speech": dropped_speech,
        "dual_pairs": dual_count,
        "role_counts": dict(role_c),
        "source_counts": dict(src_c),
        "ear_counts": dict(ear_c),
        "spectral_by_role": spectral_by_role,
    }
    (out_dir / "v4_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    tbl = Table(title=f"ASMR LoRA v4 訓練資料集完成：{len(final_records)} 段 / {total_hours:.2f} 小時 (剔除含語音 {dropped_speech} 段)")
    tbl.add_column("維度", style="bold")
    tbl.add_column("明細", style="cyan")
    tbl.add_row("role", ", ".join(f"{k}: {v}" for k, v in role_c.most_common()))
    tbl.add_row("source", ", ".join(f"{k}: {v}" for k, v in src_c.most_common()))
    tbl.add_row("ear_side", ", ".join(f"{k}: {v}" for k, v in ear_c.most_common()))
    for rk, sv in spectral_by_role.items():
        tbl.add_row(f"spectrum:{rk}", f"sub={sv['mean_sub_pressure_db']:+.1f}dB, wet2-8k={sv['mean_saliva_2k_8k_db']:+.1f}dB, floor={sv['mean_noise_floor_db']:.1f}dB")
    console.print(tbl)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="建置 LoRA v4 高純度近距濕舔耳＋快速搓耳訓練資料集")
    parser.add_argument("--spec-json", required=True, help="本地來源設定 JSON")
    parser.add_argument("--out-dir", default="data/dataset_v4_asmr_train", help="輸出資料集目錄")
    parser.add_argument("--target-dual-pairs", type=int, default=120, help="雙耳同時合成配對數")
    parser.add_argument("--max-noise-floor-db", type=float, default=-42.0, help="最大容許底噪 (dBFS)")
    parser.add_argument("--no-whisper-audit", action="store_true", help="跳過 Whisper 零語音稽核")
    parser.add_argument("--whisper-model", default="large-v3-turbo", help="零語音稽核模型")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    build_v4_dataset(
        spec_json=Path(args.spec_json),
        out_dir=Path(args.out_dir),
        target_dual_pairs=args.target_dual_pairs,
        max_noise_floor_db=args.max_noise_floor_db,
        audit_speech=not args.no_whisper_audit,
        whisper_model=args.whisper_model,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
