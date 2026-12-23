"""Build a pure wet ear-licking binaural dataset (v5) using exactly 5 canonical prompts."""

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

# Strictly 5 canonical prompts shared verbatim between training and inference
CANONICAL_PROMPTS: dict[tuple[str, str], str] = {
    ("gentle_wet", "left_ear"): (
        "binaural close-up ASMR, pure wet close-mic tongue ear licking, "
        "silky saliva texture, left ear only, slow steady rhythm, clean studio"
    ),
    ("gentle_wet", "right_ear"): (
        "binaural close-up ASMR, pure wet close-mic tongue ear licking, "
        "silky saliva texture, right ear only, slow steady rhythm, clean studio"
    ),
    ("intense_wet", "left_ear"): (
        "binaural close-up ASMR, intense deep wet ear licking and sensual suction, "
        "rich wet saliva clicks, left ear only, fast erotic rhythm, clean studio"
    ),
    ("intense_wet", "right_ear"): (
        "binaural close-up ASMR, intense deep wet ear licking and sensual suction, "
        "rich wet saliva clicks, right ear only, fast erotic rhythm, clean studio"
    ),
    ("gentle_wet", "dual"): (
        "binaural close-up ASMR, pure wet close-mic tongue ear licking, "
        "silky saliva texture, both ears simultaneously, dual binaural, clean studio"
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
    tot_p = float(np.sum(pxx)) + 1e-18

    return {
        "left_db": round(l_db, 2),
        "right_db": round(r_db, 2),
        "rms_db": round(rms_db, 2),
        "ild_mean_db": round(ild_mean, 2),
        "ild_std_db": round(ild_std, 2),
        "active_frac": round(active_frac, 3),
        "sub_pressure_db": round(10.0 * math.log10(sub_p / ref_p), 2),
        "sub120_ratio": round(sub120_p / tot_p, 4),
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
    stride_sec = float(entry.get("stride_sec", 35.0))
    max_single = int(entry.get("max_single_ear", 90))
    max_dual = int(entry.get("max_dual", 30))
    single_ild_min = float(entry.get("single_ild_min_db", 8.0))
    single_ild_std_max = float(entry.get("single_ild_std_max_db", 6.0))
    dual_ild_max = float(entry.get("dual_ild_max_db", 4.0))
    dual_ear_min_db = float(entry.get("dual_ear_min_db", -38.0))
    min_active = float(entry.get("min_active_frac", 0.75))
    min_rms_db = float(entry.get("min_rms_db", -42.0))
    min_saliva_db = float(entry.get("min_saliva_2k_8k_db", -20.0))
    role = str(entry.get("role", "gentle_wet"))
    tag = str(entry.get("tag", "src"))

    starts = list(np.arange(0.0, max(0.0, info.duration - win_sec), stride_sec))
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
            if m["saliva_2k_8k_db"] < min_saliva_db:
                continue

            abs_ild = abs(m["ild_mean_db"])
            ear_side: str | None = None
            if (
                abs_ild >= single_ild_min
                and m["ild_std_db"] <= single_ild_std_max
                and len(single_kept) < max_single
            ):
                cand_side = "left_ear" if m["ild_mean_db"] > 0 else "right_ear"
                # Keep left/right roughly balanced inside each source
                if cand_side == "left_ear" and single_l > max_single // 2 + 8:
                    continue
                if cand_side == "right_ear" and single_r > max_single // 2 + 8:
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
            out_name = f"v5_{role}_{ear_side}_{tag}_{h}.flac"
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
        f"  [{tag}] 切片完成：單耳={len(single_kept)} (L={single_l}, R={single_r}), 雙耳={len(dual_kept)}"
    )
    return single_kept + dual_kept


def _collect_v3_subset(entry: dict[str, Any]) -> list[tuple[np.ndarray, int, dict[str, Any]]]:
    v3_dir = Path(entry["path"])
    meta_p = v3_dir / "metadata.jsonl"
    if not meta_p.exists():
        console.print(f"[red]找不到 v3 metadata：{meta_p}[/red]")
        return []
    max_wins = int(entry.get("max_windows", 80))
    min_hf = float(entry.get("min_hf_wetness_db", -10.0))
    max_nf = float(entry.get("max_noise_floor_db", -44.0))
    max_sub = float(entry.get("max_sub_pressure_db", 11.5))
    role = str(entry.get("role", "intense_wet"))
    tag = str(entry.get("tag", "intense_src"))

    rows = [json.loads(l) for l in meta_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    cands = [
        r for r in rows
        if r.get("ear_side") in ("left_ear", "right_ear")
        and r.get("window_kind") != "dual_pair"
        and float(r.get("hf_wetness_db", -99.0)) >= min_hf
        and float(r.get("noise_floor_db", 0.0)) <= max_nf
    ]
    cands.sort(key=lambda r: float(r.get("hf_wetness_db", -99.0)), reverse=True)

    kept: list[tuple[np.ndarray, int, dict[str, Any]]] = []
    for r in cands:
        if len(kept) >= max_wins:
            break
        cp = v3_dir / r["file_name"]
        if not cp.exists():
            continue
        arr, sr = sf.read(str(cp), dtype="float32", always_2d=True)
        if arr.shape[1] < 2 or arr.shape[0] < int(14.0 * sr):
            continue
        arr, use_sr = _resample_44k(arr[:, :2], sr)
        m = _compute_metrics(arr, use_sr)
        if m["sub_pressure_db"] > max_sub or abs(m["ild_mean_db"]) < 8.0:
            continue
        ear_side = "left_ear" if m["ild_mean_db"] > 0 else "right_ear"
        prompt = CANONICAL_PROMPTS[(role, ear_side)]
        arr = _apply_edge_fade(arr, use_sr, fade_ms=20.0)
        out_name = f"v5_{role}_{ear_side}_{tag}_{len(kept):03d}.flac"
        rec: dict[str, Any] = {
            "file_name": f"clips/{out_name}",
            "role": role,
            "ear_side": ear_side,
            "source_tag": tag,
            "source_file": Path(r["file_name"]).name,
            "duration_sec": round(arr.shape[0] / use_sr, 3),
            "prompt": prompt,
            "noise_floor_db": float(r.get("noise_floor_db", -50.0)),
            **m,
        }
        kept.append((arr, use_sr, rec))

    console.print(f"  [{tag}] 單耳濕潤篩選完成：保留 {len(kept)} 段 (候選={len(cands)})")
    return kept


def build_v5_dataset(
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
        kind = entry.get("kind", "audio_file")
        if kind == "v3_subset":
            all_items.extend(_collect_v3_subset(entry))
        else:
            all_items.extend(_collect_audio_source(entry, rng))

    dropped_speech = 0
    if audit_speech and all_items:
        all_items, dropped_speech = _audit_zero_speech(all_items, model_name=whisper_model)

    meta_lines: list[str] = []
    for arr, sr, rec in all_items:
        sf.write(str(out_dir / rec["file_name"]), arr, sr, subtype="PCM_16", format="FLAC")
        meta_lines.append(json.dumps(rec, ensure_ascii=False))

    (out_dir / "metadata.jsonl").write_text("\n".join(meta_lines) + "\n", encoding="utf-8")
    summary = {
        "total_clips": len(all_items),
        "total_hours": round(sum(r["duration_sec"] for _, _, r in all_items) / 3600.0, 3),
        "dropped_whisper_speech": dropped_speech,
        "unique_prompts": len({r["prompt"] for _, _, r in all_items}),
        "role_counts": dict(Counter(r["role"] for _, _, r in all_items)),
        "ear_counts": dict(Counter(r["ear_side"] for _, _, r in all_items)),
        "source_counts": dict(Counter(r["source_tag"] for _, _, r in all_items)),
    }
    (out_dir / "v5_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    console.print(f"[green]v5 資料集建置完成：{json.dumps(summary, ensure_ascii=False)}[/green]")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="建置純濕潤舔耳雙耳 LoRA v5 資料集（5 組固定 canonical prompt）")
    parser.add_argument("--spec-json", required=True, help="來源設定 JSON 路徑")
    parser.add_argument("--out-dir", default="data/dataset_v5_pure_lick", help="輸出資料集目錄")
    parser.add_argument("--no-speech-audit", action="store_true", help="跳過 Whisper 零人聲稽核")
    parser.add_argument("--whisper-model", default="large-v3-turbo", help="零人聲稽核模型")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build_v5_dataset(
        spec_json=Path(args.spec_json),
        out_dir=Path(args.out_dir),
        audit_speech=not args.no_speech_audit,
        whisper_model=args.whisper_model,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
