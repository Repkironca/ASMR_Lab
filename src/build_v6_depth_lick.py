"""Build a depth-separated binaural ear-licking dataset (v6) using 6 exact canonical prompts."""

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
from scipy.signal import resample_poly, welch

from .build_v4_dataset import _audit_zero_speech
from .segment_tagger import _apply_edge_fade
from .speech_filter import _compute_noise_floor_db

console = Console()

# Strictly 6 canonical prompts shared verbatim between training and inference
CANONICAL_PROMPTS: dict[tuple[str, str], str] = {
    ("shallow_wet", "left_ear"): (
        "binaural close-up ASMR, light gentle shallow outer ear licking, "
        "delicate crisp saliva clicks, left ear only, slow teasing rhythm"
    ),
    ("shallow_wet", "right_ear"): (
        "binaural close-up ASMR, light gentle shallow outer ear licking, "
        "delicate crisp saliva clicks, right ear only, slow teasing rhythm"
    ),
    ("shallow_wet", "dual"): (
        "binaural close-up ASMR, light gentle shallow outer ear licking, "
        "delicate crisp saliva clicks, both ears simultaneously"
    ),
    ("deep_canal", "left_ear"): (
        "binaural extreme deep ear canal licking and heavy tongue suction, "
        "muffled bass ear pressure penetrating deep inside ear hole, "
        "thick wet churning, left ear only, intense erotic"
    ),
    ("deep_canal", "right_ear"): (
        "binaural extreme deep ear canal licking and heavy tongue suction, "
        "muffled bass ear pressure penetrating deep inside ear hole, "
        "thick wet churning, right ear only, intense erotic"
    ),
    ("deep_canal", "dual"): (
        "binaural extreme deep ear canal licking and heavy tongue suction, "
        "muffled bass ear pressure penetrating deep inside ear hole, "
        "thick wet churning, both ears simultaneously, intense erotic"
    ),
}


def _compute_metrics(arr: np.ndarray, sr: int) -> dict[str, float]:
    l_ch = arr[:, 0].astype(np.float64, copy=False)
    r_ch = arr[:, 1].astype(np.float64, copy=False)
    l_rms = math.sqrt(float(np.mean(l_ch * l_ch)) + 1e-12)
    r_rms = math.sqrt(float(np.mean(r_ch * r_ch)) + 1e-12)
    l_db = 20.0 * math.log10(l_rms + 1e-12)
    r_db = 20.0 * math.log10(r_rms + 1e-12)
    rms_db = 20.0 * math.log10(math.sqrt(0.5 * (l_rms * l_rms + r_rms * r_rms)) + 1e-12)
    ild_mean = l_db - r_db

    hop = max(int(round(0.25 * sr)), 1)
    n_win = arr.shape[0] // hop
    ild_std = 0.0
    active_frac = 0.0
    if n_win >= 2:
        lw = np.sqrt(np.mean(l_ch[: n_win * hop].reshape(n_win, hop) ** 2, axis=1) + 1e-12)
        rw = np.sqrt(np.mean(r_ch[: n_win * hop].reshape(n_win, hop) ** 2, axis=1) + 1e-12)
        comb_db = 20.0 * np.log10(np.sqrt(0.5 * (lw * lw + rw * rw)) + 1e-12)
        act = comb_db > -50.0
        active_frac = float(np.mean(act))
        if np.any(act):
            ilds = 20.0 * np.log10((lw[act] + 1e-6) / (rw[act] + 1e-6))
            ild_std = float(np.std(ilds))

    dom = l_ch if l_rms >= r_rms else r_ch
    nperseg = min(4096, max(len(dom), 256))
    freqs, pxx = welch(dom, fs=sr, nperseg=nperseg)
    ref_p = float(np.sum(pxx[(freqs >= 300.0) & (freqs <= 2000.0)])) + 1e-18
    sub_p = float(np.sum(pxx[(freqs >= 20.0) & (freqs < 200.0)])) + 1e-18
    sub120_p = float(np.sum(pxx[freqs < 120.0])) + 1e-18
    wet_p = float(np.sum(pxx[(freqs >= 2000.0) & (freqs <= 8000.0)])) + 1e-18
    band_p = float(np.sum(pxx[(freqs >= 300.0) & (freqs <= 8000.0)]))
    tot_p = float(np.sum(pxx)) + 1e-18
    df_hz = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 1.0
    mid_rms = math.sqrt(max(band_p * df_hz, 1e-18))

    return {
        "left_db": round(l_db, 2),
        "right_db": round(r_db, 2),
        "rms_db": round(rms_db, 2),
        "ild_mean_db": round(ild_mean, 2),
        "ild_std_db": round(ild_std, 2),
        "active_frac": round(active_frac, 3),
        "sub_pressure_db": round(10.0 * math.log10(sub_p / ref_p), 2),
        "sub120_ratio": round(sub120_p / tot_p, 4),
        "mid_rms_db": round(20.0 * math.log10(max(mid_rms, 1e-9)), 2),
        "saliva_2k_8k_db": round(10.0 * math.log10(wet_p / ref_p), 2),
    }


def _resample_44k(arr: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
    if sr == 44100:
        return arr, 44100
    g = math.gcd(44100, sr)
    l_rs = resample_poly(arr[:, 0], 44100 // g, sr // g)
    r_rs = resample_poly(arr[:, 1], 44100 // g, sr // g)
    return np.stack([l_rs, r_rs], axis=1).astype(np.float32), 44100


def _collect_audio_source(entry: dict[str, Any], rng: random.Random) -> list[tuple[np.ndarray, int, dict[str, Any]]]:
    audio_path = Path(entry["path"])
    if not audio_path.exists():
        console.print(f"[red]找不到來源音檔：{audio_path}[/red]")
        return []
    info = sf.info(str(audio_path))
    if info.channels < 2:
        console.print(f"[yellow]跳過單聲道來源：{audio_path.name}[/yellow]")
        return []

    sr = int(info.samplerate)
    win_sec = float(entry.get("win_sec", 38.0))
    stride_sec = float(entry.get("stride_sec", 28.0))
    max_single = int(entry.get("max_single_ear", 120))
    max_dual = int(entry.get("max_dual", 40))
    single_ild_min = float(entry.get("single_ild_min_db", 6.0))
    single_ild_std_max = float(entry.get("single_ild_std_max_db", 14.0))
    dual_ild_max = float(entry.get("dual_ild_max_db", 4.0))
    dual_ear_min_db = float(entry.get("dual_ear_min_db", -38.0))
    min_active = float(entry.get("min_active_frac", 0.70))
    min_rms_db = float(entry.get("min_rms_db", -42.0))
    min_mid_rms_db = entry.get("min_mid_rms_db")
    min_sub_db = entry.get("min_sub_pressure_db")
    max_sub_db = entry.get("max_sub_pressure_db")
    min_saliva_db = entry.get("min_saliva_2k_8k_db")
    max_saliva_db = entry.get("max_saliva_2k_8k_db")
    role = str(entry.get("role", "deep_canal"))
    tag = str(entry.get("tag", "src"))
    chapters = entry.get("chapters")

    if (role, "left_ear") not in CANONICAL_PROMPTS:
        raise ValueError(f"Unknown role: {role}")

    starts: list[float] = []
    if chapters:
        for span in chapters:
            c0 = max(0.0, float(span[0]))
            c1 = min(float(info.duration), float(span[1]))
            if c1 - c0 >= win_sec:
                starts.extend(float(x) for x in np.arange(c0, c1 - win_sec + 1e-6, stride_sec))
    else:
        starts = [float(x) for x in np.arange(0.0, max(0.0, info.duration - win_sec), stride_sec)]
    rng.shuffle(starts)

    single_kept: list[tuple[np.ndarray, int, dict[str, Any]]] = []
    dual_kept: list[tuple[np.ndarray, int, dict[str, Any]]] = []
    single_l = 0
    single_r = 0

    with sf.SoundFile(str(audio_path), mode="r") as f:
        for t0 in starts:
            if len(single_kept) >= max_single and len(dual_kept) >= max_dual:
                break
            f0 = int(round(t0 * sr))
            f_len = int(round(win_sec * sr))
            if f0 + f_len > info.frames:
                continue
            f.seek(f0)
            arr = f.read(f_len, dtype="float32", always_2d=True)[:, :2]
            arr, use_sr = _resample_44k(arr, sr)
            m = _compute_metrics(arr, use_sr)

            if m["active_frac"] < min_active or m["rms_db"] < min_rms_db:
                continue
            if min_mid_rms_db is not None and m["mid_rms_db"] < float(min_mid_rms_db):
                continue
            if min_sub_db is not None and m["sub_pressure_db"] < float(min_sub_db):
                continue
            if max_sub_db is not None and m["sub_pressure_db"] > float(max_sub_db):
                continue
            if min_saliva_db is not None and m["saliva_2k_8k_db"] < float(min_saliva_db):
                continue
            if max_saliva_db is not None and m["saliva_2k_8k_db"] > float(max_saliva_db):
                continue

            abs_ild = abs(m["ild_mean_db"])
            ear_side: str | None = None
            if (
                abs_ild >= single_ild_min
                and m["ild_std_db"] <= single_ild_std_max
                and len(single_kept) < max_single
            ):
                cand_side = "left_ear" if m["ild_mean_db"] > 0 else "right_ear"
                if cand_side == "left_ear" and single_l > max_single // 2 + 12:
                    continue
                if cand_side == "right_ear" and single_r > max_single // 2 + 12:
                    continue
                ear_side = cand_side
            elif (
                abs_ild <= dual_ild_max
                and m["left_db"] >= dual_ear_min_db
                and m["right_db"] >= dual_ear_min_db
                and len(dual_kept) < max_dual
            ):
                ear_side = "dual"
            else:
                continue

            prompt = CANONICAL_PROMPTS[(role, ear_side)]
            arr = _apply_edge_fade(arr, use_sr, fade_ms=20.0)
            h = hashlib.sha1(f"{audio_path.as_posix()}_{t0:.1f}".encode("utf-8")).hexdigest()[:8]
            out_name = f"v6_{role}_{ear_side}_{tag}_{h}.flac"
            rec: dict[str, Any] = {
                "file_name": f"clips/{out_name}",
                "role": role,
                "ear_side": ear_side,
                "source_tag": tag,
                "source_file": audio_path.name,
                "source_start_sec": round(float(t0), 2),
                "duration_sec": round(arr.shape[0] / use_sr, 3),
                "prompt": prompt,
                "noise_floor_db": _compute_noise_floor_db(arr, use_sr),
                **m,
            }
            if ear_side == "dual":
                dual_kept.append((arr, use_sr, rec))
            else:
                if ear_side == "left_ear":
                    single_l += 1
                else:
                    single_r += 1
                single_kept.append((arr, use_sr, rec))

    console.print(
        f"  [{tag} | {role}] 切片完成：單耳={len(single_kept)} (L={single_l}, R={single_r}), 雙耳={len(dual_kept)}"
    )
    return single_kept + dual_kept


def _filter_voiced_moaning(
    items: list[tuple[np.ndarray, int, dict[str, Any]]],
    max_harmonic_ratio: float = 0.72,
) -> tuple[list[tuple[np.ndarray, int, dict[str, Any]]], int]:
    """Optional light harmonic tonal guard against sustained vocal humming/moaning (preserves deep unvoiced suction)."""
    # Compute voiced-formant tonal peakiness strictly in 350–1600 Hz (ignores <200 Hz deep ear-canal bass completely!)
    kept: list[tuple[np.ndarray, int, dict[str, Any]]] = []
    dropped = 0
    for arr, sr, rec in items:
        if rec.get("role") != "deep_canal":
            kept.append((arr, sr, rec))
            continue
        dom = arr[:, 0] if rec["left_db"] >= rec["right_db"] else arr[:, 1]
        hop = max(int(round(0.25 * sr)), 1)
        n_win = len(dom) // hop
        if n_win < 4:
            kept.append((arr, sr, rec))
            continue
        # Only inspect frames where mid-band (350–1600 Hz) has sustained narrowband harmonic dominance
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
            peak_ratio = float(np.max(band) / (np.sum(band) + 1e-18))
            if peak_ratio > max_harmonic_ratio:
                tonal_hits += 1
        rec["mid_tonal_frac"] = round(tonal_hits / max(checked, 1), 3)
        if checked >= 8 and (tonal_hits / checked) > 0.35:
            dropped += 1
            continue
        kept.append((arr, sr, rec))
    console.print(f"  人聲嗡鳴/嬌喘音高篩檢：保留 {len(kept)} 段，剔除持續調音/人聲 {dropped} 段")
    return kept, dropped


def build_v6_dataset(
    spec_json: Path,
    out_dir: Path,
    audit_speech: bool = True,
    whisper_model: str = "large-v3-turbo",
    seed: int = 42,
) -> dict[str, Any]:
    spec = json.loads(spec_json.read_text(encoding="utf-8"))
    rng = random.Random(seed)
    clips_dir = out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    for old in clips_dir.glob("*.flac"):
        old.unlink(missing_ok=True)

    all_items: list[tuple[np.ndarray, int, dict[str, Any]]] = []
    for entry in spec.get("sources", []):
        all_items.extend(_collect_audio_source(entry, rng))

    dropped_tonal = 0
    if spec.get("filter_voiced_moaning", True) and all_items:
        all_items, dropped_tonal = _filter_voiced_moaning(
            all_items, max_harmonic_ratio=float(spec.get("max_mid_tonal_peak_ratio", 0.72))
        )

    dropped_speech = 0
    if audit_speech and all_items:
        all_items, dropped_speech = _audit_zero_speech(all_items, model_name=whisper_model)

    meta_lines: list[str] = []
    for arr, sr, rec in all_items:
        sf.write(str(out_dir / rec["file_name"]), arr, sr, subtype="PCM_16", format="FLAC")
        meta_lines.append(json.dumps(rec, ensure_ascii=False))

    (out_dir / "metadata.jsonl").write_text("\n".join(meta_lines) + "\n", encoding="utf-8")

    # Summary stats per role so balance and physical depth separation are immediately visible
    role_stats: dict[str, dict[str, Any]] = {}
    for role in sorted({r["role"] for _, _, r in all_items}):
        sub = [r for _, _, r in all_items if r["role"] == role]
        role_stats[role] = {
            "count": len(sub),
            "left_ear": sum(1 for r in sub if r["ear_side"] == "left_ear"),
            "right_ear": sum(1 for r in sub if r["ear_side"] == "right_ear"),
            "dual": sum(1 for r in sub if r["ear_side"] == "dual"),
            "sub_pressure_db_median": round(float(np.median([r["sub_pressure_db"] for r in sub])), 2),
            "sub120_ratio_median": round(float(np.median([r["sub120_ratio"] for r in sub])), 4),
            "saliva_2k_8k_db_median": round(float(np.median([r["saliva_2k_8k_db"] for r in sub])), 2),
        }

    summary = {
        "total_clips": len(all_items),
        "total_hours": round(sum(r["duration_sec"] for _, _, r in all_items) / 3600.0, 3),
        "dropped_tonal": dropped_tonal,
        "dropped_whisper_speech": dropped_speech,
        "unique_prompts": len({r["prompt"] for _, _, r in all_items}),
        "role_stats": role_stats,
        "source_counts": dict(Counter(r["source_tag"] for _, _, r in all_items)),
    }
    (out_dir / "v6_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    console.print(f"[green]v6 資料集建置完成：{json.dumps(summary, ensure_ascii=False, indent=2)}[/green]")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="建置深淺分離雙耳舔耳 LoRA v6 資料集（6 組固定 canonical prompt）")
    parser.add_argument("--spec-json", required=True, help="來源設定 JSON 路徑")
    parser.add_argument("--out-dir", default="data/dataset_v6_depth_lick", help="輸出資料集目錄")
    parser.add_argument("--no-speech-audit", action="store_true", help="跳過 Whisper 零人聲稽核")
    parser.add_argument("--whisper-model", default="large-v3-turbo", help="零人聲稽核模型")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build_v6_dataset(
        spec_json=Path(args.spec_json),
        out_dir=Path(args.out_dir),
        audit_speech=not args.no_speech_audit,
        whisper_model=args.whisper_model,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
