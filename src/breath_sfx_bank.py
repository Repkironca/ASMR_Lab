"""Extract clean single-ear non-verbal breath puffs, soft sighs, and sensual pants outside transcribed speech."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from rich.console import Console
from rich.table import Table
from scipy.signal import butter, sosfilt, welch

from .build_tw_whisper_dataset import _compute_whisper_acoustics, _isolate_dominant_ear, _resample_1d
from .speech_filter import _WHISPER_BOILERPLATE
from .transcribe_asmr import load_whisper_model

console = Console()
_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
_JA_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")
_KO_RE = re.compile(r"[\uac00-\ud7af]")


def _compute_anti_metallic_metrics(mono_24k: np.ndarray, sr: int = 24000) -> dict[str, float]:
    """Compute high-frequency hiss ratio and spectral flatness to reject metallic/static noise."""
    x = mono_24k.astype(np.float64, copy=False)
    nperseg = min(2048, max(len(x), 64))
    freqs, pxx = welch(x, fs=sr, nperseg=nperseg)
    e_tot = float(np.sum(pxx)) + 1e-18
    hi_4k_ratio = float(np.sum(pxx[freqs >= 4000.0]) / e_tot)
    pos = np.maximum(pxx, 1e-18)
    spectral_flatness = float(np.exp(np.mean(np.log(pos))) / (np.mean(pos) + 1e-18))
    return {
        "hi_4k_ratio": round(hi_4k_ratio, 4),
        "spectral_flatness": round(spectral_flatness, 4),
    }


def _merge_intervals(spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not spans:
        return []
    ordered = sorted(spans)
    merged = [ordered[0]]
    for a, b in ordered[1:]:
        pa, pb = merged[-1]
        if a <= pb:
            merged[-1] = (pa, max(pb, b))
        else:
            merged.append((a, b))
    return merged


def _build_speech_exclusion_mask(
    jsonl_path: Path,
    n_win: int,
    win_sec: float = 0.05,
    guard_sec: float = 0.35,
) -> np.ndarray:
    """Boolean mask (True = safe non-speech region outside every utterance +/- guard_sec)."""
    safe = np.ones(n_win, dtype=bool)
    if not jsonl_path.exists():
        return safe
    intervals: list[tuple[float, float]] = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        intervals.append((max(0.0, float(r["start_sec"]) - guard_sec), float(r["end_sec"]) + guard_sec))
    for a, b in _merge_intervals(intervals):
        i0 = max(0, int(math.floor(a / win_sec)))
        i1 = min(n_win, int(math.ceil(b / win_sec)))
        safe[i0:i1] = False
    return safe


def _find_candidate_windows(
    audio_path: Path,
    jsonl_path: Path,
    min_dur_sec: float = 0.45,
    max_dur_sec: float = 2.20,
) -> tuple[int, float, list[tuple[float, float]]]:
    """Stream stereo file in 50ms windows to find isolated non-speech active islands."""
    win_sec = 0.05
    rms_chunks: list[np.ndarray] = []
    with sf.SoundFile(str(audio_path), mode="r") as f:
        sr = int(f.samplerate)
        total_sec = len(f) / max(sr, 1)
        hop = max(int(round(win_sec * sr)), 1)
        blk_frames = hop * 400  # 20s chunks
        for blk in f.blocks(blocksize=blk_frames, dtype="float32", always_2d=True):
            nw = len(blk) // hop
            if nw == 0:
                continue
            w = blk[: nw * hop]
            if w.shape[1] >= 2:
                r = np.sqrt(0.5 * (
                    np.mean(w[:, 0].reshape(nw, hop) ** 2, axis=1)
                    + np.mean(w[:, 1].reshape(nw, hop) ** 2, axis=1)
                ) + 1e-12)
            else:
                r = np.sqrt(np.mean(w[:, 0].reshape(nw, hop) ** 2, axis=1) + 1e-12)
            rms_chunks.append(r.astype(np.float32))

    if not rms_chunks:
        return 44100, 0.0, []
    rms = np.concatenate(rms_chunks)
    db = 20.0 * np.log10(rms + 1e-12)
    floor_db = float(np.percentile(db, 10))
    if floor_db > -45.0:
        return sr, total_sec, []

    safe = _build_speech_exclusion_mask(jsonl_path, len(db), win_sec=win_sec, guard_sec=0.35)
    act_thr = max(-48.0, floor_db + 6.5)
    act = safe & (db >= act_thr)

    spans: list[tuple[int, int]] = []
    s0: int | None = None
    for i, flag in enumerate(act):
        if flag and s0 is None:
            s0 = i
        elif not flag and s0 is not None:
            spans.append((s0, i))
            s0 = None
    if s0 is not None:
        spans.append((s0, len(act)))

    # Merge tiny <= 0.15s dips only when remaining safe
    merged: list[tuple[int, int]] = []
    gap_lim = int(round(0.15 / win_sec))
    for a, b in spans:
        if merged and (a - merged[-1][1]) <= gap_lim and bool(np.all(safe[merged[-1][1] : a])):
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))

    windows: list[tuple[float, float]] = []
    min_w = int(round(min_dur_sec / win_sec))
    max_w = int(round(max_dur_sec / win_sec))
    for a, b in merged:
        wlen = b - a
        if wlen < min_w:
            continue
        if wlen <= max_w:
            t0 = max(0.0, a * win_sec - 0.04)
            t1 = min(total_sec, b * win_sec + 0.04)
            windows.append((t0, t1))
        else:
            # Take top 1.5s energy window around peak inside long non-speech run
            sub_db = db[a:b]
            pk_rel = int(np.argmax(sub_db))
            half_w = max_w // 2
            c0 = max(a, min(b - max_w, a + pk_rel - half_w))
            c1 = min(b, c0 + int(round(1.6 / win_sec)))
            if c1 - c0 >= min_w:
                windows.append((max(0.0, c0 * win_sec), min(total_sec, c1 * win_sec)))
    return sr, total_sec, windows


def _classify_nonverbal_event(
    ac: dict[str, float],
    mono_24k: np.ndarray,
    spec: dict[str, float],
) -> str | None:
    """Classify clean unvoiced puffs, soft sighs, and sensual pants while rejecting static/metallic noise."""
    vr = ac["voicing_ratio"]
    air = ac["breath_air_db"]
    act_db = ac["active_rms_db"]
    if ac["noise_floor_db"] > -48.0 or act_db < -46.0:
        return None
    # Anti-metallic / anti-hiss spectral guards (catches high-frequency static bursts like false pants)
    if spec["hi_4k_ratio"] > 0.35 or spec["spectral_flatness"] > 0.06:
        return None
    # Crest factor guard against sharp microphone taps/scrapes
    act_lin = 10.0 ** (act_db / 20.0)
    peak = float(np.max(np.abs(mono_24k))) if len(mono_24k) > 0 else 0.0
    crest = peak / max(act_lin, 1e-6)
    if crest > 7.0:
        return None

    if vr <= 0.18 and air >= -10.0 and spec["hi_4k_ratio"] <= 0.30 and spec["spectral_flatness"] <= 0.05:
        return "breath_puff"
    if 0.08 <= vr <= 0.42 and air >= -16.0:
        return "sigh_soft"
    if 0.30 <= vr <= 0.78 and act_db >= -44.0 and spec["hi_4k_ratio"] <= 0.25:
        return "pant_sensual"
    return None


def _is_zero_speech(w_model: Any, mono_16k: np.ndarray, language: str = "zh") -> bool:
    """Confirm Whisper finds NO spoken words (empty or no_speech_prob >= 0.65 without speech tokens)."""
    pk = max(float(np.max(np.abs(mono_16k))), 1e-6)
    sig = np.clip(mono_16k / pk * 0.70, -1.0, 1.0).astype(np.float32) if pk > 0.01 else mono_16k.astype(np.float32)
    segs_it, _ = w_model.transcribe(
        sig,
        language=language,
        beam_size=5,
        temperature=0.0,
        condition_on_previous_text=False,
        vad_filter=False,
        repetition_penalty=1.15,
        no_repeat_ngram_size=3,
    )
    segs = list(segs_it)
    if not segs:
        return True
    tok_re = _CJK_RE if language == "zh" else (_JA_RE if language == "ja" else (_KO_RE if language == "ko" else re.compile(r"[A-Za-z]")))
    for s in segs:
        txt = str(getattr(s, "text", "") or "").strip()
        nsp = float(getattr(s, "no_speech_prob", 1.0))
        lp = float(getattr(s, "avg_logprob", -5.0))
        if not txt or any(b in txt for b in _WHISPER_BOILERPLATE):
            continue
        if len(tok_re.findall(txt)) >= 1 and (nsp < 0.65 or lp >= -0.80):
            return False
    return True


def build_breath_bank(
    audio_dirs: list[Path],
    transcript_dir: Path,
    out_dir: Path,
    max_per_category: int = 40,
    model_name: str = "large-v3-turbo",
    language: str = "zh",
) -> dict[str, Any]:
    """Extract clean non-verbal breath_puff, sigh_soft, and pant_sensual events into out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cats = ("breath_puff", "sigh_soft", "pant_sensual")
    for c in cats:
        cdir = out_dir / c
        cdir.mkdir(parents=True, exist_ok=True)
        for old_w in cdir.glob("*.wav"):
            old_w.unlink()

    audio_files: list[Path] = []
    for ad in audio_dirs:
        if ad.is_file():
            audio_files.append(ad)
        elif ad.is_dir():
            audio_files.extend(sorted(p for p in ad.rglob("*") if p.is_file() and p.suffix.lower() in (".flac", ".wav")))

    if not audio_files:
        raise FileNotFoundError("找不到符合條件的音訊檔案。")

    jsonl_by_stem: dict[str, Path] = {p.stem: p for p in transcript_dir.rglob("*.jsonl")}
    raw_cands: list[dict[str, Any]] = []

    for ap in audio_files:
        jp = jsonl_by_stem.get(ap.stem)
        if jp is None:
            console.print(f"[yellow]跳過尚無時間軸逐字稿的檔案：{ap.name}[/yellow]")
            continue
        console.print(f"掃描非語音區間：{ap.name}...")
        sr, total_sec, wins = _find_candidate_windows(ap, jp)
        if not wins:
            continue

        sos_bp = butter(2, [150.0, 4000.0], btype="bandpass", fs=sr, output="sos")
        file_tag = hashlib.sha1(ap.as_posix().encode("utf-8")).hexdigest()[:8]
        with sf.SoundFile(str(ap), mode="r") as sf_obj:
            total_frames = len(sf_obj)
            for idx_w, (t0, t1) in enumerate(wins):
                i0 = max(0, min(total_frames - 1, int(round(t0 * sr))))
                i1 = min(total_frames, int(round(t1 * sr)))
                if i1 <= i0 + int(0.40 * sr):
                    continue
                sf_obj.seek(i0)
                seg_st = sf_obj.read(i1 - i0, dtype="float32", always_2d=True)
                if seg_st.shape[1] < 2:
                    continue

                mono_orig, ear, dom_margin_db, _ = _isolate_dominant_ear(seg_st, sos_bp)
                if ear not in ("L", "R") or dom_margin_db < 3.0:
                    continue
                mono_24k = _resample_1d(mono_orig, sr, 24000)
                ac = _compute_whisper_acoustics(mono_24k, sr=24000)
                spec = _compute_anti_metallic_metrics(mono_24k, sr=24000)
                cat = _classify_nonverbal_event(ac, mono_24k, spec)
                if cat is None:
                    continue

                raw_cands.append({
                    "clip_id": f"{cat}_{file_tag}_{idx_w:04d}",
                    "category": cat,
                    "source_path": str(ap),
                    "source_name": ap.name,
                    "start_sec": round(t0, 3),
                    "end_sec": round(t1, 3),
                    "duration_sec": round(len(mono_24k) / 24000.0, 3),
                    "isolated_ear": ear,
                    "dom_ear_margin_db": dom_margin_db,
                    **ac,
                    **spec,
                })

    # Pre-rank per category so we run Whisper zero-speech confirmation on strongest candidates first
    ranked_pool: list[dict[str, Any]] = []
    for cat in cats:
        pool = [c for c in raw_cands if c["category"] == cat]
        if cat == "breath_puff":
            pool.sort(key=lambda x: (-x["breath_air_db"], x["voicing_ratio"], x["noise_floor_db"]))
        elif cat == "sigh_soft":
            pool.sort(key=lambda x: (-x["breath_air_db"], -x["dom_ear_margin_db"], x["noise_floor_db"]))
        else:
            pool.sort(key=lambda x: (-x["arousal_score"], -x["dom_ear_margin_db"], x["noise_floor_db"]))
        ranked_pool.extend(pool[: max_per_category * 3])

    console.print(f"[cyan]候選非語音事件 {len(ranked_pool)} 段，開始 Whisper 零詞彙雙重確認...[/cyan]")
    w_model, _ = load_whisper_model(model_name=model_name, device="auto", compute_type="auto")

    kept: dict[str, list[dict[str, Any]]] = {c: [] for c in cats}
    target_rms = 10.0 ** (-24.0 / 20.0)
    peak_ceil = 10.0 ** (-1.5 / 20.0)
    fade_len = int(round(0.025 * 24000))
    t_fade = np.linspace(0.0, 0.5 * math.pi, fade_len, dtype=np.float32)

    file_cache: dict[str, tuple[int, np.ndarray]] = {}
    rejected_speech = 0

    for item in ranked_pool:
        cat = item["category"]
        if len(kept[cat]) >= max_per_category:
            continue
        sp = item["source_path"]
        if sp not in file_cache:
            f_sr = int(sf.info(sp).samplerate)
            file_cache[sp] = (f_sr, butter(2, [150.0, 4000.0], btype="bandpass", fs=f_sr, output="sos"))
        f_sr, sos_bp = file_cache[sp]

        with sf.SoundFile(sp, mode="r") as f:
            i0 = max(0, int(round(item["start_sec"] * f_sr)))
            i1 = min(len(f), int(round(item["end_sec"] * f_sr)))
            f.seek(i0)
            seg_st = f.read(i1 - i0, dtype="float32", always_2d=True)

        mono_orig, _, _, _ = _isolate_dominant_ear(seg_st, sos_bp)
        mono_16k = _resample_1d(mono_orig, f_sr, 16000)
        if not _is_zero_speech(w_model, mono_16k, language=language):
            rejected_speech += 1
            continue

        mono_24k = _resample_1d(mono_orig, f_sr, 24000)
        act_lin = 10.0 ** (item["active_rms_db"] / 20.0)
        gain = min(8.0, target_rms / max(act_lin, 1e-6))
        wav = (mono_24k * gain).astype(np.float32)
        pk = float(np.max(np.abs(wav)))
        if pk > peak_ceil:
            wav *= peak_ceil / pk
        if len(wav) > 2 * fade_len + 16:
            wav[:fade_len] *= np.sin(t_fade)
            wav[-fade_len:] *= np.cos(t_fade)

        rel_file = f"{cat}/{item['clip_id']}.wav"
        sf.write(str(out_dir / rel_file), wav, 24000, subtype="PCM_16", format="WAV")
        rec = {k: v for k, v in item.items() if k != "source_path"}
        rec["file_name"] = rel_file
        kept[cat].append(rec)

    all_kept = [r for cat in cats for r in kept[cat]]
    manifest = {
        "counts": {c: len(kept[c]) for c in cats},
        "total_kept": len(all_kept),
        "rejected_whisper_speech": rejected_speech,
        "events": all_kept,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    tbl = Table(title=f"非語音氣息事件庫建置完成（共 {len(all_kept)} 段，Whisper 剔除漏詞 {rejected_speech} 段）")
    tbl.add_column("類別", style="bold cyan")
    tbl.add_column("數量", justify="right")
    tbl.add_column("平均長度(s)", justify="right")
    tbl.add_column("平均氣息比(dB)", justify="right")
    for c in cats:
        rows_c = kept[c]
        avg_d = float(np.mean([r["duration_sec"] for r in rows_c])) if rows_c else 0.0
        avg_a = float(np.mean([r["breath_air_db"] for r in rows_c])) if rows_c else 0.0
        tbl.add_row(c, str(len(rows_c)), f"{avg_d:.2f}", f"{avg_a:+.1f}")
    console.print(tbl)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="從既有 ASMR 音檔與轉錄逐字稿提取零詞彙氣息／嘆息／喘息事件庫")
    parser.add_argument("--audio-dir", action="append", required=True, help="來源音訊檔案或資料夾（可重複）")
    parser.add_argument("--transcript-dir", default="data/transcripts", help="對應的 .jsonl 逐字稿根目錄")
    parser.add_argument("--out-dir", default="data/breath_bank", help="氣息事件庫輸出目錄")
    parser.add_argument("--max-per-category", type=int, default=40, help="每個類別最多保留筆數")
    parser.add_argument("--model", default="large-v3-turbo", help="確認零詞彙的 faster-whisper 模型")
    parser.add_argument("--language", default="zh", choices=["zh", "ja", "ko", "en"], help="來源音訊語言")
    args = parser.parse_args()

    build_breath_bank(
        audio_dirs=[Path(p) for p in args.audio_dir],
        transcript_dir=Path(args.transcript_dir),
        out_dir=Path(args.out_dir),
        max_per_category=args.max_per_category,
        model_name=args.model,
        language=args.language,
    )


if __name__ == "__main__":
    main()
