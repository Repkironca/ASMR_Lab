"""Assemble verified 24kHz single-ear Taiwanese ASMR voice dataset and anti-metallic curated refs from transcripts."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from rich.console import Console
from rich.table import Table
from scipy.signal import butter, resample_poly, sosfilt, welch

from .build_tw_whisper_dataset import _compute_whisper_acoustics, _resample_1d

console = Console()
_HAS_BAD_TOK = re.compile(r"[A-Za-zＡ-Ｚａ-ｚ]")


def _compute_spec_qc(mono_24k: np.ndarray, sr: int = 24000) -> dict[str, float]:
    x = mono_24k.astype(np.float64, copy=False)
    nperseg = min(2048, max(len(x), 64))
    freqs, pxx = welch(x, fs=sr, nperseg=nperseg)
    e_tot = float(np.sum(pxx)) + 1e-18
    hi_4k = float(np.sum(pxx[freqs >= 4000.0]) / e_tot)
    pos = np.maximum(pxx, 1e-18)
    sfm = float(np.exp(np.mean(np.log(pos))) / (np.mean(pos) + 1e-18))
    pk = float(np.max(np.abs(x))) if len(x) else 0.0
    rms = math.sqrt(float(np.mean(x * x)) + 1e-12)
    crest = pk / max(rms, 1e-6)
    # Check tail click/spike (last 80ms peak vs median 80ms peak)
    hop = max(1, int(0.08 * sr))
    tail_ratio = 1.0
    if len(x) >= hop * 5:
        n_w = len(x) // hop
        pks = np.max(np.abs(x[: n_w * hop].reshape(n_w, hop)), axis=1)
        med_pk = max(float(np.median(pks)), 1e-5)
        tail_ratio = float(pks[-1] / med_pk)
    return {
        "hi_4k_ratio": round(hi_4k, 4),
        "spectral_flatness": round(sfm, 4),
        "crest": round(crest, 2),
        "tail_spike_ratio": round(tail_ratio, 2),
    }


def _clean_verified_text(raw: str) -> str:
    txt = raw.strip()
    txt = txt.replace("~", "，").replace("～", "，").replace("...", "……").replace("…", "……")
    while "…………" in txt:
        txt = txt.replace("…………", "……")
    txt = re.sub(r"[♡♥♪♫★☆※◆◇●○◎■□▲△▼▽\ufffd]+", "", txt)
    txt = re.sub(r"\s+", " ", txt).strip(" ，。")
    return txt


def _cjk_len(txt: str) -> int:
    return len(re.findall(r"[\u4e00-\u9fff\u3400-\u4dbf]", txt))


def _extract_mono_ear(seg_st: np.ndarray, sr: int, ear_hint: str) -> tuple[np.ndarray, str]:
    if seg_st.shape[1] < 2:
        return seg_st[:, 0].astype(np.float32), "C"
    sos_bp = butter(2, [200.0, min(4000.0, sr * 0.45)], btype="bandpass", fs=sr, output="sos")
    lb = sosfilt(sos_bp, seg_st[:, 0].astype(np.float64))
    rb = sosfilt(sos_bp, seg_st[:, 1].astype(np.float64))
    l_db = 10.0 * math.log10(float(np.mean(lb * lb)) + 1e-12)
    r_db = 10.0 * math.log10(float(np.mean(rb * rb)) + 1e-12)
    if ear_hint == "L" or l_db - r_db >= 2.5:
        return seg_st[:, 0].astype(np.float32), "L"
    if ear_hint == "R" or r_db - l_db >= 2.5:
        return seg_st[:, 1].astype(np.float32), "R"
    # Center: take cleaner/louder channel or safe sum if strongly correlated
    lc = lb - float(np.mean(lb))
    rc = rb - float(np.mean(rb))
    den = math.sqrt(float(np.dot(lc, lc)) * float(np.dot(rc, rc)))
    corr = (float(np.dot(lc, rc)) / den) if den > 1e-12 else 1.0
    if corr >= 0.45:
        return (0.5 * (seg_st[:, 0] + seg_st[:, 1])).astype(np.float32), "C"
    return (seg_st[:, 0] if l_db >= r_db else seg_st[:, 1]).astype(np.float32), ("L" if l_db >= r_db else "R")


def build_tw_v3(
    spec_json: Path,
    out_dir: Path,
    curated_refs_dir: Path,
    target_sr: int = 24000,
) -> dict[str, Any]:
    spec = json.loads(spec_json.read_text(encoding="utf-8"))
    clips_dir = out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    for old in clips_dir.glob("*.wav"):
        old.unlink(missing_ok=True)
    curated_refs_dir.mkdir(parents=True, exist_ok=True)
    for old in curated_refs_dir.glob("*.wav"):
        old.unlink(missing_ok=True)

    rows_out: list[dict[str, Any]] = []
    skipped = Counter()
    target_rms = 10.0 ** (-22.0 / 20.0)
    peak_ceil = 10.0 ** (-1.5 / 20.0)
    fade_len = int(round(0.020 * target_sr))
    t_fade = np.linspace(0.0, 0.5 * math.pi, fade_len, dtype=np.float32)

    for entry in spec.get("sources", []):
        jsonl_p = Path(entry["jsonl_path"])
        audio_p = Path(entry["audio_path"])
        group_id = str(entry.get("group_id", "spk"))
        is_primary = bool(entry.get("is_primary", False))
        max_clips = int(entry.get("max_clips", 300))
        max_nf_db = float(entry.get("max_noise_floor_db", -38.0))
        min_lp = float(entry.get("min_avg_logprob", -0.65))
        if not jsonl_p.exists() or not audio_p.exists():
            console.print(f"[yellow]跳過不存在的配對：{jsonl_p.name} / {audio_p.name}[/yellow]")
            continue

        utts = [json.loads(l) for l in jsonl_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        inf = sf.info(str(audio_p))
        sr = int(inf.samplerate)
        total_frames = int(inf.frames)
        file_tag = hashlib.sha1(audio_p.as_posix().encode("utf-8")).hexdigest()[:8]
        kept_src = 0

        with sf.SoundFile(str(audio_p), mode="r") as f:
            for ui, u in enumerate(utts):
                if kept_src >= max_clips:
                    break
                dur = float(u.get("duration_sec", 0.0))
                if dur < 1.8 or dur > 10.5:
                    skipped["dur"] += 1
                    continue
                if float(u.get("avg_logprob", -2.0)) < min_lp:
                    skipped["low_lp"] += 1
                    continue
                txt = _clean_verified_text(str(u.get("text", "")))
                n_cjk = _cjk_len(txt)
                if n_cjk < 4 or n_cjk > 42:
                    skipped["cjk_len"] += 1
                    continue
                if _HAS_BAD_TOK.search(txt):
                    skipped["ascii"] += 1
                    continue

                t0 = max(0.0, float(u["start_sec"]) - 0.08)
                t1 = min(inf.duration, float(u["end_sec"]) + 0.10)
                f0 = int(round(t0 * sr))
                f1 = min(total_frames, int(round(t1 * sr)))
                if f1 <= f0 + int(1.6 * sr):
                    skipped["short_frames"] += 1
                    continue
                f.seek(f0)
                seg_st = f.read(f1 - f0, dtype="float32", always_2d=True)
                mono_orig, ear = _extract_mono_ear(seg_st, sr, str(u.get("ear", "C")))
                mono_24k = _resample_1d(mono_orig, sr, target_sr)

                ac = _compute_whisper_acoustics(mono_24k, sr=target_sr)
                sq = _compute_spec_qc(mono_24k, sr=target_sr)
                if ac["noise_floor_db"] > max_nf_db:
                    skipped["noise_floor"] += 1
                    continue
                if ac["active_rms_db"] < -49.0:
                    skipped["too_quiet"] += 1
                    continue
                if sq["hi_4k_ratio"] > 0.40 or sq["spectral_flatness"] > 0.08:
                    skipped["metallic_source"] += 1
                    continue

                act_lin = 10.0 ** (ac["active_rms_db"] / 20.0)
                gain = min(10.0, target_rms / max(act_lin, 1e-6))
                wav = (mono_24k * gain).astype(np.float32)
                pk = float(np.max(np.abs(wav)))
                if pk > peak_ceil:
                    wav *= peak_ceil / pk
                if len(wav) > 2 * fade_len + 32:
                    wav[:fade_len] *= np.sin(t_fade)
                    wav[-fade_len:] *= np.cos(t_fade)

                clip_id = f"{group_id}_{file_tag}_{ui:04d}"
                rel_fn = f"clips/{clip_id}.wav"
                sf.write(str(out_dir / rel_fn), wav, target_sr, subtype="PCM_16", format="WAV")
                rows_out.append({
                    "clip_id": clip_id,
                    "group_id": group_id,
                    "is_primary": is_primary,
                    "file_name": rel_fn,
                    "duration_sec": round(len(wav) / target_sr, 3),
                    "isolated_ear": ear,
                    "verified_text": txt,
                    "cjk_chars": n_cjk,
                    "avg_logprob": round(float(u.get("avg_logprob", -0.2)), 4),
                    "no_speech_prob": round(float(u.get("no_speech_prob", 0.05)), 4),
                    **ac,
                    **sq,
                })
                kept_src += 1
        console.print(f"  [{group_id}] {audio_p.name[:42]} -> 收入 {kept_src} 段 (is_primary={is_primary})")

    # Write manifest.jsonl
    (out_dir / "manifest.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows_out),
        encoding="utf-8",
    )

    # Curate 3 ultra-clean SINGLE-SPEAKER (is_primary=True ONLY!) anti-metallic refs
    prim = [r for r in rows_out if r["is_primary"]]
    if not prim:
        prim = rows_out
    has_digit = re.compile(r"[0-9]")

    def _ref_pool(lo_vr: float, hi_vr: float, max_hi4: float, max_sfm: float, max_nf: float, max_crest: float) -> list[dict[str, Any]]:
        return [
            r for r in prim
            if 3.6 <= r["duration_sec"] <= 8.2
            and 8 <= r["cjk_chars"] <= 34
            and not has_digit.search(r["verified_text"])
            and lo_vr <= r["voicing_ratio"] <= hi_vr
            and r["hi_4k_ratio"] <= max_hi4
            and r["spectral_flatness"] <= max_sfm
            and r["noise_floor_db"] <= max_nf
            and r["crest"] <= max_crest
            and r["tail_spike_ratio"] <= 2.8
            and r["avg_logprob"] >= -0.40
        ]

    pool = _ref_pool(0.42, 0.82, 0.25, 0.035, -48.0, 6.5)
    if len(pool) < 6:
        pool = _ref_pool(0.38, 0.85, 0.30, 0.045, -43.0, 7.5)
    if len(pool) < 3:
        pool = sorted(prim, key=lambda r: (abs(r["voicing_ratio"] - 0.55), r["spectral_flatness"], r["noise_floor_db"]))[:15]

    pool_sorted = sorted(pool, key=lambda r: r["arousal_score"])
    n_p = len(pool_sorted)
    ref_gentle = min(
        pool_sorted[: max(1, n_p // 2)],
        key=lambda r: (abs(r["voicing_ratio"] - 0.55), r["spectral_flatness"], r["noise_floor_db"]),
    )
    tease_cands = [r for r in pool_sorted if r["clip_id"] != ref_gentle["clip_id"]]
    ref_tease = min(
        tease_cands[max(0, n_p // 4) : max(1, (3 * n_p) // 4)] or tease_cands,
        key=lambda r: (abs(r["voicing_ratio"] - 0.52), r["spectral_flatness"], -r["arousal_score"]),
    )
    climax_cands = [r for r in pool_sorted if r["clip_id"] not in (ref_gentle["clip_id"], ref_tease["clip_id"])]
    ref_climax = max(
        climax_cands[max(0, n_p // 2) :] or climax_cands,
        key=lambda r: (r["arousal_score"] - 5.0 * r["spectral_flatness"] - 0.8 * abs(r["voicing_ratio"] - 0.50)),
    )

    ov_meta: dict[str, Any] = {}
    for tier, item in (("gentle", ref_gentle), ("tease", ref_tease), ("climax", ref_climax)):
        src_w = out_dir / item["file_name"]
        dst_name = f"ref_{tier}.wav"
        dst_w = curated_refs_dir / dst_name
        dst_w.write_bytes(src_w.read_bytes())
        ov_meta[tier] = {
            "clip_id": item["clip_id"],
            "file_name": dst_name,
            "duration_sec": item["duration_sec"],
            "voicing_ratio": item["voicing_ratio"],
            "breath_air_db": item["breath_air_db"],
            "hi_4k_ratio": item["hi_4k_ratio"],
            "spectral_flatness": item["spectral_flatness"],
            "crest": item["crest"],
            "noise_floor_db": item["noise_floor_db"],
            "arousal_score": item["arousal_score"],
            "avg_logprob": item["avg_logprob"],
            "text": item["verified_text"],
        }
    (curated_refs_dir / "selected_refs_override.json").write_text(
        json.dumps(ov_meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    prim_sec = sum(r["duration_sec"] for r in rows_out if r["is_primary"])
    tot_sec = sum(r["duration_sec"] for r in rows_out)
    tbl = Table(title=f"TW Whisper v3 資料集完成：{len(rows_out)} 段 / {tot_sec/60:.1f} 分 (主聲線佔比 {100*prim_sec/max(tot_sec,1):.1f}%)")
    tbl.add_column("Tier / 統計", style="bold cyan")
    tbl.add_column("明細")
    tbl.add_row("剔除統計", str(dict(skipped)))
    for tier, info in ov_meta.items():
        tbl.add_row(
            f"ref_{tier}",
            f"{info['clip_id']} | vr={info['voicing_ratio']} hi4k={info['hi_4k_ratio']} sfm={info['spectral_flatness']} nf={info['noise_floor_db']}dB | {info['text']}",
        )
    console.print(tbl)
    return {"total_clips": len(rows_out), "total_min": round(tot_sec / 60.0, 2), "primary_share_pct": round(100.0 * prim_sec / max(tot_sec, 1e-6), 1), "refs": ov_meta}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec-json", required=True)
    parser.add_argument("--out-dir", default="data/dataset_tw_whisper_v3_raw")
    parser.add_argument("--curated-refs-dir", default="data/tmp/curated_refs_v3")
    args = parser.parse_args()
    build_tw_v3(Path(args.spec_json), Path(args.out_dir), Path(args.curated_refs_dir))


if __name__ == "__main__":
    main()
