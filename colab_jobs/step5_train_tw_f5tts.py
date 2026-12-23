"""Staged Colab GPU script: Prepare Taiwanese whisper corpus, fine-tune F5-TTS, synthesize & QC voices + 3-min licking bed."""

from __future__ import annotations

import argparse
import csv
import gc
import inspect
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
from difflib import SequenceMatcher
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly, welch

sys.path.insert(0, "/content/F5-TTS/src")
sys.path.insert(0, "/content")


def _write_ok_flag(out_dir: Path, stage: str) -> None:
    tmp = out_dir / f".tmp_{stage}_ok.flag"
    dst = out_dir / f"stage_{stage}_ok.flag"
    tmp.write_text("OK\n", encoding="utf-8")
    os.replace(tmp, dst)


def _patch_torchaudio() -> None:
    """Fallback torchaudio.load/info to soundfile if torchcodec fails on Colab PyTorch."""
    import torchaudio

    orig_load = getattr(torchaudio, "_orig_load", torchaudio.load)
    if not hasattr(torchaudio, "_orig_load"):
        torchaudio._orig_load = orig_load

    def _safe_load(filepath: Any, *args: Any, **kwargs: Any) -> tuple[torch.Tensor, int]:
        try:
            return orig_load(filepath, *args, **kwargs)
        except Exception:
            data, sr = sf.read(str(filepath), dtype="float32", always_2d=True)
            wav = torch.from_numpy(np.ascontiguousarray(data.T))
            frame_offset = int(kwargs.get("frame_offset", 0) or 0)
            num_frames = int(kwargs.get("num_frames", -1) or -1)
            if frame_offset > 0:
                wav = wav[:, frame_offset:]
            if num_frames > 0:
                wav = wav[:, :num_frames]
            return wav, int(sr)

    def _safe_info(filepath: Any, *args: Any, **kwargs: Any) -> Any:
        i = sf.info(str(filepath))
        return SimpleNamespace(
            sample_rate=int(i.samplerate),
            num_frames=int(i.frames),
            num_channels=int(i.channels),
            bits_per_sample=16,
            encoding="PCM_S",
        )

    torchaudio.load = _safe_load
    if hasattr(torchaudio, "info"):
        torchaudio.info = _safe_info


def _ensure_patch_runner() -> Path:
    runner = Path("/content/f5_patch_runner.py")
    code = """import os, runpy, sys, types
import numpy as np
import soundfile as sf
import torch
import torchaudio

sys.path.insert(0, "/content/F5-TTS/src")
sys.path.insert(0, "/content")

try:
    import tw_g2p
    vocab_p = "/content/f5_patch_vocab.txt" if os.path.exists("/content/f5_patch_vocab.txt") else None
    tw_g2p.install_f5tts_tw_g2p_hook(vocab_p)
    print(f"[TW-G2P] Subprocess hook active (vocab={vocab_p})", flush=True)
except Exception as exc:
    print(f"[TW-G2P WARN] Hook init failed in subprocess: {exc}", flush=True)

orig_load = torchaudio.load
def _safe_load(filepath, *args, **kwargs):
    try:
        return orig_load(filepath, *args, **kwargs)
    except Exception:
        data, sr = sf.read(str(filepath), dtype="float32", always_2d=True)
        wav = torch.from_numpy(np.ascontiguousarray(data.T))
        frame_offset = int(kwargs.get("frame_offset", 0) or 0)
        num_frames = int(kwargs.get("num_frames", -1) or -1)
        if frame_offset > 0:
            wav = wav[:, frame_offset:]
        if num_frames > 0:
            wav = wav[:, :num_frames]
        return wav, int(sr)

def _safe_info(filepath, *args, **kwargs):
    i = sf.info(str(filepath))
    return types.SimpleNamespace(
        sample_rate=int(i.samplerate),
        num_frames=int(i.frames),
        num_channels=int(i.channels),
        bits_per_sample=16,
        encoding="PCM_S",
    )

torchaudio.load = _safe_load
if hasattr(torchaudio, "info"):
    torchaudio.info = _safe_info

target = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(target, run_name="__main__")
"""
    runner.write_text(code, encoding="utf-8")
    return runner


def _activate_tw_g2p(vocab_path: Path | None = None) -> None:
    try:
        import tw_g2p
        vp = str(vocab_path) if (vocab_path and vocab_path.exists()) else None
        tw_g2p.install_f5tts_tw_g2p_hook(vp)
        chk = tw_g2p.tw_convert_char_to_pinyin(["氣息", "發現囉"])
        print(f"[TW-G2P] Hook active (vocab={vp}) verify={chk}", flush=True)
    except Exception as exc:
        print(f"[TW-G2P WARN] Failed activating TW-G2P hook: {exc}", flush=True)


def _get_speech_lines(script: dict[str, Any]) -> list[dict[str, Any]]:
    items = script.get("events") if "events" in script else script.get("lines", [])
    return [ev for ev in items if ev.get("enabled", True) and ev.get("type", "speech") == "speech"]


_WHISPER_PROMPT_TW = (
    "以下是台灣繁體中文貼耳耳語對話，保留語氣詞如嗯、啊、唔、哈、喔、嘛、呢、好不好、對不對，使用台灣繁體字。"
)

_BOILERPLATE_EXTRA: tuple[str, ...] = (
    "字幕", "請不吝點讚", "訂閱", "小鈴鐺", "謝謝收看", "感謝收看", "點贊", "轉發", "投幣",
)


def _clean_tw_text(raw: str) -> str:
    txt = raw.strip()
    txt = txt.replace("~", "，").replace("～", "，").replace("...", "……").replace("…", "……")
    while "…………" in txt:
        txt = txt.replace("…………", "……")
    txt = re.sub(r"[♡♥♪♫★☆※◆◇●○◎■□▲△▼▽]+", "", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    # Collapse spurious single-character loops like 哈哈哈哈哈哈哈 -> 哈哈
    txt = re.sub(r"([\u4e00-\u9fff])\1{3,}", r"\1\1", txt)
    return txt.strip(" ，。")


def _cjk_count(txt: str) -> int:
    return len(re.findall(r"[\u4e00-\u9fff\u3400-\u4dbf]", txt))


_DIGIT_CJK_MAP = {
    "10": "十", "9": "九", "8": "八", "7": "七", "6": "六",
    "5": "五", "4": "四", "3": "三", "2": "二", "1": "一", "0": "零",
}


def _pinyin_seq(text: str) -> list[str]:
    from pypinyin import Style, lazy_pinyin

    norm = text
    for d, w in _DIGIT_CJK_MAP.items():
        norm = norm.replace(d, w)
    cleaned = re.sub(r"[^\u4e00-\u9fff\u3400-\u4dbf]+", "", norm)
    if not cleaned:
        return []
    return [p.lower() for p in lazy_pinyin(cleaned, style=Style.NORMAL)]


def _compute_asr_score(
    ref_text: str, hyp_text: str, is_countdown: bool = False, target_digit: str = ""
) -> tuple[float, bool]:
    ref_py = _pinyin_seq(ref_text)
    hyp_py = _pinyin_seq(hyp_text)
    if not ref_py or not hyp_py:
        return 0.0, False
    sim = float(SequenceMatcher(None, ref_py, hyp_py).ratio())
    digit_hit = True
    if is_countdown and target_digit:
        t_py = _pinyin_seq(target_digit)
        digit_hit = bool(t_py and (t_py[0] in hyp_py))
    return round(sim, 4), digit_hit


def _compute_mono_acoustics(wav: np.ndarray, sr: int) -> dict[str, float]:
    x = wav.astype(np.float64, copy=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    hop100 = max(int(round(0.10 * sr)), 1)
    n100 = len(x) // hop100
    floor_db = -60.0
    if n100 >= 2:
        fr100 = np.sqrt(np.mean(x[: n100 * hop100].reshape(n100, hop100) ** 2, axis=1) + 1e-12)
        db100 = 20.0 * np.log10(fr100 + 1e-12)
        floor_db = float(np.percentile(db100, 10))
        act_t = np.where(db100 > -45.0)[0]
        trimmed_sec = float((act_t[-1] - act_t[0] + 1) * 0.10) if act_t.size > 0 else 0.0
    else:
        trimmed_sec = len(x) / max(sr, 1)

    win_v = max(int(round(0.025 * sr)), 16)
    hop_v = max(int(round(0.0125 * sr)), 8)
    lag_min = max(1, int(round(sr / 500.0)))
    lag_max = max(lag_min + 2, int(round(sr / 70.0)))
    v_thr = 10.0 ** (max(-52.0, floor_db + 6.0) / 20.0)
    voiced = 0
    active = 0
    for s in range(0, len(x) - win_v + 1, hop_v):
        fr = x[s : s + win_v]
        if math.sqrt(float(np.mean(fr * fr)) + 1e-12) < v_thr:
            continue
        active += 1
        fc = fr - float(np.mean(fr))
        e0 = float(np.dot(fc, fc))
        if e0 <= 1e-12:
            continue
        ac = np.correlate(fc, fc, mode="full")[win_v - 1 :]
        if lag_max < len(ac) and (float(np.max(ac[lag_min : lag_max + 1])) / e0) >= 0.58:
            voiced += 1
    voicing_ratio = float(voiced / max(active, 1)) if active > 0 else 0.5

    nperseg = min(2048, max(len(x), 64))
    freqs, pxx = welch(x, fs=sr, nperseg=nperseg)
    e_tot = float(np.sum(pxx)) + 1e-18
    air_p = float(np.sum(pxx[(freqs >= 4000.0) & (freqs <= 11000.0)])) + 1e-18
    body_p = float(np.sum(pxx[(freqs >= 300.0) & (freqs <= 2500.0)])) + 1e-18
    breath_air_db = 10.0 * math.log10(air_p / body_p)
    hi_4k_ratio = float(np.sum(pxx[freqs >= 4000.0]) / e_tot)
    pos_pxx = np.maximum(pxx, 1e-18)
    spectral_flatness = float(np.exp(np.mean(np.log(pos_pxx))) / (np.mean(pos_pxx) + 1e-18))

    # Estimate pitch contour variance (F0 std in semitones) on clearly voiced frames to reward expressive human prosody
    f0_vals: list[float] = []
    for s in range(0, len(x) - win_v + 1, hop_v):
        fr = x[s : s + win_v]
        if math.sqrt(float(np.mean(fr * fr)) + 1e-12) < v_thr:
            continue
        fc = fr - float(np.mean(fr))
        e0 = float(np.dot(fc, fc))
        if e0 <= 1e-12:
            continue
        ac = np.correlate(fc, fc, mode="full")[win_v - 1 :]
        if lag_max < len(ac):
            seg_ac = ac[lag_min : lag_max + 1]
            pk_idx = int(np.argmax(seg_ac))
            if (float(seg_ac[pk_idx]) / e0) >= 0.62:
                f0_vals.append(float(sr) / float(lag_min + pk_idx))
    f0_std_st = 0.0
    if len(f0_vals) >= 6:
        med_f0 = float(np.median(f0_vals))
        st = [12.0 * math.log2(max(fv, 1.0) / max(med_f0, 1.0)) for fv in f0_vals]
        # Clamp extreme octave jumps
        st_c = [v for v in st if abs(v) <= 12.0]
        if len(st_c) >= 5:
            f0_std_st = float(np.std(st_c))

    peak = float(np.max(np.abs(x))) if len(x) > 0 else 0.0
    rms_all = math.sqrt(float(np.mean(x * x)) + 1e-12)
    crest = peak / max(rms_all, 1e-6)
    return {
        "duration_sec": round(len(x) / max(sr, 1), 3),
        "trimmed_sec": round(trimmed_sec, 3),
        "voicing_ratio": round(voicing_ratio, 4),
        "breath_air_db": round(breath_air_db, 2),
        "hi_4k_ratio": round(hi_4k_ratio, 4),
        "spectral_flatness": round(spectral_flatness, 4),
        "f0_std_st": round(f0_std_st, 3),
        "crest": round(crest, 2),
        "peak": round(peak, 4),
    }


def _stage_transcribe(
    dataset_dir: Path,
    f5_dir: Path,
    out_dir: Path,
    device: str,
    refs_override_dir: Path | None = None,
) -> None:
    import whisper as whisper_mod
    from huggingface_hub import hf_hub_download
    import step2_train_v3_and_gen20min as s2

    manifest_path = dataset_dir / "manifest.jsonl"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing raw manifest: {manifest_path}")
    rows = [json.loads(l) for l in manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"[transcribe] Loaded {len(rows)} candidate single-ear clips from {manifest_path}")

    w_model = whisper_mod.load_model("turbo", device=device)
    use_fp16 = device == "cuda"

    transcribed_rows: list[dict[str, Any]] = []
    rejected_reasons: dict[str, int] = {}

    def _rej(reason: str) -> None:
        rejected_reasons[reason] = rejected_reasons.get(reason, 0) + 1

    for idx, rec in enumerate(rows, start=1):
        wav_path = dataset_dir / rec["file_name"]
        if not wav_path.exists():
            _rej("missing_wav")
            continue
        # Fast path: reuse verified pre-transcribed text from high-accuracy local/script alignment when supplied
        if rec.get("verified_text"):
            clean_txt = _clean_tw_text(str(rec["verified_text"]))
            n_cjk = _cjk_count(clean_txt)
            if n_cjk >= 2:
                transcribed_rows.append(
                    {
                        **rec,
                        "wav_path": str(wav_path),
                        "text": clean_txt,
                        "cjk_chars": n_cjk,
                        "avg_logprob": float(rec.get("avg_logprob", -0.15)),
                        "no_speech_prob": float(rec.get("no_speech_prob", 0.05)),
                        "compression_ratio": float(rec.get("compression_ratio", 1.0)),
                    }
                )
                continue
        wav, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        g = math.gcd(16000, int(sr))
        sig_16k = resample_poly(wav, 16000 // g, int(sr) // g).astype(np.float32)
        pk = max(float(np.max(np.abs(sig_16k))), 1e-6)
        if pk > 0.01:
            sig_16k = np.clip(sig_16k / pk * 0.70, -1.0, 1.0)

        res = w_model.transcribe(
            sig_16k,
            language="zh",
            initial_prompt=_WHISPER_PROMPT_TW,
            fp16=use_fp16,
            temperature=0.0,
            beam_size=5,
            condition_on_previous_text=False,
            no_speech_threshold=0.68,
            verbose=False,
        )
        segs = res.get("segments") or []
        raw_txt = str(res.get("text", "")).strip()
        if not segs or not raw_txt:
            _rej("empty_asr")
            continue
        if any(b in raw_txt for b in s2._WHISPER_BOILERPLATE) or any(b in raw_txt for b in _BOILERPLATE_EXTRA):
            _rej("boilerplate")
            continue

        total_w = sum(max(0.05, float(s.get("end", 0.0)) - float(s.get("start", 0.0))) for s in segs)
        avg_lp = sum(float(s.get("avg_logprob", -5.0)) * max(0.05, float(s.get("end", 0.0)) - float(s.get("start", 0.0))) for s in segs) / max(total_w, 1e-6)
        min_nsp = min(float(s.get("no_speech_prob", 1.0)) for s in segs)
        max_cr = max(float(s.get("compression_ratio", 1.0)) for s in segs)

        if min_nsp > 0.65:
            _rej("high_no_speech")
            continue
        if avg_lp < -0.75:
            _rej("low_logprob")
            continue
        if max_cr > 1.8:
            _rej("high_compression")
            continue

        clean_txt = _clean_tw_text(raw_txt)
        n_cjk = _cjk_count(clean_txt)
        if n_cjk < 4:
            _rej("too_few_cjk")
            continue
        # Reject non-Chinese gibberish dominance
        cjk_ratio = n_cjk / max(len(re.sub(r"[\s，。？！、……]+", "", clean_txt)), 1)
        if cjk_ratio < 0.75:
            _rej("non_cjk_text")
            continue

        transcribed_rows.append(
            {
                **rec,
                "wav_path": str(wav_path),
                "text": clean_txt,
                "cjk_chars": n_cjk,
                "avg_logprob": round(avg_lp, 4),
                "no_speech_prob": round(min_nsp, 4),
                "compression_ratio": round(max_cr, 3),
            }
        )
        if idx % 100 == 0 or idx == len(rows):
            print(f"  Transcribed {idx}/{len(rows)} -> kept={len(transcribed_rows)}, rejected={rejected_reasons}")

    del w_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if len(transcribed_rows) < 120:
        raise RuntimeError(f"Too few valid transcribed Taiwanese whisper clips: {len(transcribed_rows)}")

    # Inspect prepare_csv_wavs.py so metadata.csv format matches upstream cleanly
    prep_script = f5_dir / "src/f5_tts/train/datasets/prepare_csv_wavs.py"
    prep_src = prep_script.read_text(encoding="utf-8", errors="replace")
    print("[transcribe] prepare_csv_wavs.py snippet:")
    for line in prep_src.splitlines()[:120]:
        if any(k in line for k in ("reader", "delimiter", "wavs", "audio_path", "text", "metadata.csv")):
            print(f"    {line}")

    raw_in = Path("/content/f5_raw_in")
    wavs_dir = raw_in / "wavs"
    if raw_in.exists():
        shutil.rmtree(raw_in)
    wavs_dir.mkdir(parents=True, exist_ok=True)

    # Download official vocab BEFORE prepare_csv_wavs so TW-G2P subprocess runner validates against it
    official_vocab = Path(hf_hub_download("SWivid/F5-TTS", "F5TTS_v1_Base/vocab.txt"))
    shutil.copy2(official_vocab, "/content/f5_patch_vocab.txt")

    # Standard SWivid/F5-TTS prepare_csv_wavs.py skips header via next(reader) and reads audio_file|text
    meta_csv = raw_in / "metadata.csv"
    f5_data_dir = f5_dir / "data/tw_vtuber_whisper_pinyin"
    runner = _ensure_patch_runner()

    for row_w in transcribed_rows:
        src_w = Path(row_w["wav_path"])
        dst_w = wavs_dir / src_w.name
        if not dst_w.exists():
            os.symlink(src_w, dst_w)

    def _write_meta_csv(mode: str) -> None:
        with meta_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, delimiter="|")
            writer.writerow(["audio_file", "text"])
            for r_item in transcribed_rows:
                name_w = Path(r_item["wav_path"]).name
                if mode == "abs":
                    ref = str(wavs_dir / name_w)
                elif mode == "with_dir":
                    ref = f"wavs/{name_w}"
                else:
                    ref = name_w
                writer.writerow([ref, r_item["text"]])

    prep_ok = False
    attempts = [
        ("abs_csv", str(meta_csv), "abs"),
        ("rel_csv", str(meta_csv), "with_dir"),
        ("rel_dir", str(raw_in), "with_dir"),
        ("name_dir", str(raw_in), "filename"),
    ]
    for label_m, inp_arg, csv_mode in attempts:
        _write_meta_csv(csv_mode)
        if f5_data_dir.exists():
            shutil.rmtree(f5_data_dir)
        cmd = [sys.executable, str(runner), str(prep_script), inp_arg, str(f5_data_dir)]
        print(f"[transcribe] Trying prepare_csv_wavs ({label_m}): {' '.join(cmd)}")
        res_p = subprocess.run(cmd, cwd=str(f5_dir), check=False)
        dur_p = f5_data_dir / "duration.json"
        if res_p.returncode == 0 and dur_p.exists():
            d_chk = json.loads(dur_p.read_text(encoding="utf-8")).get("duration", [])
            if len(d_chk) >= max(50, len(transcribed_rows) // 2):
                prep_ok = True
                print(f"[transcribe] prepare_csv_wavs succeeded ({label_m}, {len(d_chk)} items).")
                break
    if not prep_ok:
        raise RuntimeError("prepare_csv_wavs.py failed across all metadata input formats")

    # Ensure vocab.txt exactly matches F5TTS_v1_Base official vocab.txt
    ds_vocab = f5_data_dir / "vocab.txt"
    if not ds_vocab.exists() or ds_vocab.read_bytes() != official_vocab.read_bytes():
        print("[transcribe] Aligning dataset vocab.txt to official F5TTS_v1_Base/vocab.txt...")
        shutil.copy2(official_vocab, ds_vocab)
    shutil.copy2(official_vocab, out_dir / "vocab.txt")

    dur_file = f5_data_dir / "duration.json"
    dur_info = json.loads(dur_file.read_text(encoding="utf-8")) if dur_file.exists() else {}
    durs = dur_info.get("duration", [])
    total_prep_sec = float(sum(durs)) if isinstance(durs, list) else float(sum(r["duration_sec"] for r in transcribed_rows))
    print(f"[transcribe] Prepared F5-TTS dataset: {len(durs)} items, {total_prep_sec/60.0:.2f} min")

    # Select 3 cohesive primary-speaker intensity-tiered reference clips (gentle -> tease -> climax)
    prim = [r for r in transcribed_rows if r.get("is_primary")] or transcribed_rows
    has_ascii_or_digit = re.compile(r"[A-Za-zＡ-Ｚａ-ｚ0-9]")
    prim_pure = [r for r in prim if not has_ascii_or_digit.search(r["text"])] or prim

    def _intimate_cue_bonus(txt: str) -> float:
        cues = ("嗯", "啊", "哈", "唔", "呼", "喔", "乖", "耳朵", "輕輕", "近一點", "好不好", "對不對", "忍")
        hits = sum(1 for c in cues if c in txt)
        return 0.12 * min(hits, 3)

    strict = [
        r for r in prim_pure
        if 4.0 <= r["duration_sec"] <= 8.5
        and r["avg_logprob"] >= -0.45
        and r["no_speech_prob"] <= 0.30
        and r["noise_floor_db"] <= -46.0
        and 8 <= r["cjk_chars"] <= 34
        and 0.40 <= r["voicing_ratio"] <= 0.82
        and float(r.get("hi_4k_ratio", 0.10)) <= 0.28
        and float(r.get("spectral_flatness", 0.01)) <= 0.04
    ]
    if len(strict) < 8:
        strict = [
            r for r in prim_pure
            if 3.4 <= r["duration_sec"] <= 8.9
            and r["avg_logprob"] >= -0.58
            and r["noise_floor_db"] <= -40.0
            and 6 <= r["cjk_chars"] <= 36
            and 0.35 <= r["voicing_ratio"] <= 0.85
        ]
    if len(strict) < 3:
        strict = sorted(prim_pure, key=lambda r: (r["noise_floor_db"], abs(r["voicing_ratio"] - 0.55), -r["avg_logprob"]))[: min(15, len(prim_pure))]

    strict_sorted = sorted(strict, key=lambda r: r["arousal_score"])
    n_s = len(strict_sorted)
    q35 = max(1, int(math.ceil(0.35 * n_s)))
    # Prefer healthy warm intimate voicing (~0.48-0.65), NEVER unvoiced metallic clips
    gentle_pool = [r for r in strict_sorted if 0.42 <= r["voicing_ratio"] <= 0.72] or strict_sorted[:q35]
    gentle_pool.sort(key=lambda r: (r["arousal_score"], abs(r["voicing_ratio"] - 0.52), r["noise_floor_db"]))
    ref_gentle = gentle_pool[0]

    tease_target_idx = int(round(0.60 * (n_s - 1)))
    tease_pool = [
        r for r in strict_sorted
        if r["clip_id"] != ref_gentle["clip_id"] and 0.40 <= r["voicing_ratio"] <= 0.78
    ] or [r for r in strict_sorted if r["clip_id"] != ref_gentle["clip_id"]]
    ref_tease = min(
        tease_pool,
        key=lambda r: (
            abs(strict_sorted.index(r) - tease_target_idx) - 3.0 * _intimate_cue_bonus(r["text"]),
            abs(r["voicing_ratio"] - 0.54),
            r["noise_floor_db"],
        ),
    )

    climax_lo = max(0, int(math.floor(0.65 * n_s)))
    climax_pool = [
        r for r in strict_sorted[climax_lo:]
        if r["clip_id"] not in (ref_gentle["clip_id"], ref_tease["clip_id"]) and r["voicing_ratio"] >= 0.40
    ] or [r for r in strict_sorted if r["clip_id"] not in (ref_gentle["clip_id"], ref_tease["clip_id"])]

    def _climax_key(r: dict[str, Any]) -> tuple[float, float]:
        score = (
            r["arousal_score"]
            + _intimate_cue_bonus(r["text"])
            - 0.6 * abs(r["voicing_ratio"] - 0.52)
        )
        return (-score, r["noise_floor_db"])

    ref_climax = sorted(climax_pool, key=_climax_key)[0]

    refs_dir = out_dir / "refs"
    refs_dir.mkdir(parents=True, exist_ok=True)
    selected_refs: dict[str, Any] = {}
    override_json = (refs_override_dir / "selected_refs_override.json") if refs_override_dir else None
    if override_json and override_json.exists():
        ov = json.loads(override_json.read_text(encoding="utf-8"))
        for tier in ("gentle", "tease", "climax"):
            info = ov[tier]
            src_wav = refs_override_dir / Path(info["file_name"]).name
            if not src_wav.exists():
                src_wav = refs_override_dir / info["file_name"]
            dst_ref = refs_dir / f"ref_{tier}.wav"
            shutil.copy2(src_wav, dst_ref)
            selected_refs[tier] = {**info, "path": str(dst_ref)}
            print(f"  [CURATED REF {tier:6s}] {info.get('clip_id', dst_ref.name)} ({info.get('duration_sec', 0):.2f}s): {info['text']}")
    else:
        for tier, item in (("gentle", ref_gentle), ("tease", ref_tease), ("climax", ref_climax)):
            dst_ref = refs_dir / f"ref_{tier}.wav"
            shutil.copy2(item["wav_path"], dst_ref)
            selected_refs[tier] = {
                "path": str(dst_ref),
                "clip_id": item["clip_id"],
                "duration_sec": item["duration_sec"],
                "voicing_ratio": item["voicing_ratio"],
                "breath_air_db": item["breath_air_db"],
                "arousal_score": item["arousal_score"],
                "noise_floor_db": item["noise_floor_db"],
                "avg_logprob": item["avg_logprob"],
                "text": item["text"],
            }
            print(
                f"  [REF {tier:6s}] {item['clip_id']} ({item['duration_sec']:.2f}s, voice={item['voicing_ratio']:.3f}, "
                f"air={item['breath_air_db']:+.1f}dB, arousal={item['arousal_score']:.3f}): {item['text']}"
            )

    (out_dir / "selected_refs.json").write_text(json.dumps(selected_refs, indent=2, ensure_ascii=False), encoding="utf-8")
    stats = {
        "raw_clips": len(rows),
        "transcribed_kept": len(transcribed_rows),
        "prepared_count": len(durs) if isinstance(durs, list) else len(transcribed_rows),
        "prepared_total_sec": round(total_prep_sec, 2),
        "rejected_reasons": rejected_reasons,
    }
    (out_dir / "transcribe_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_ok_flag(out_dir, "transcribe")
    print("[transcribe] STAGE DONE.")


def _stage_train_f5(f5_dir: Path, out_dir: Path, device: str) -> None:
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from safetensors.torch import save_file as save_st

    _patch_torchaudio()
    stats = json.loads((out_dir / "transcribe_stats.json").read_text(encoding="utf-8"))
    total_sec = max(float(stats.get("prepared_total_sec", 1800.0)), 300.0)

    finetune_cli = f5_dir / "src/f5_tts/train/finetune_cli.py"
    help_res = subprocess.run([sys.executable, str(finetune_cli), "--help"], capture_output=True, text=True, check=False)
    help_txt = (help_res.stdout or "") + "\n" + (help_res.stderr or "")
    print("[train_f5] Supported flags scan complete.")

    def _has_flag(flag: str) -> bool:
        return bool(re.search(rf"{re.escape(flag)}\b", help_txt))

    pretrain_ckpt = Path(hf_hub_download("SWivid/F5-TTS", "F5TTS_v1_Base/model_1250000.safetensors"))
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 15.0
    is_ampere = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    mixed_prec = "bf16" if is_ampere else "fp16"

    batch_frames = 2400 if vram_gb >= 22.0 else 1600
    max_samples = 24 if vram_gb >= 22.0 else 16
    grad_accum = 3 if vram_gb >= 22.0 else 4
    sec_per_update = max(10.0, (batch_frames / 100.0) * grad_accum)
    updates_per_epoch = max(1.0, total_sec / sec_per_update)
    epochs = max(15, min(35, int(round(1700.0 / updates_per_epoch))))
    print(f"[train_f5] VRAM={vram_gb:.1f}GB, prec={mixed_prec}, total_sec={total_sec:.0f}s (~{updates_per_epoch:.1f} upd/ep) -> epochs={epochs}")

    bnb_ok = False
    if _has_flag("--bnb_optimizer") and device == "cuda":
        try:
            import bitsandbytes as bnb
            _p = torch.nn.Parameter(torch.randn(16, 16, device=device))
            _opt = bnb.optim.AdamW8bit([_p], lr=1e-4)
            (_p.sum()).backward()
            _opt.step()
            del _p, _opt
            bnb_ok = True
        except Exception:
            bnb_ok = False

    ckpts_root = f5_dir / "ckpts"
    if ckpts_root.exists():
        shutil.rmtree(ckpts_root)

    runner = _ensure_patch_runner()

    def _run_train(b_frames: int, m_samp: int, g_acc: int) -> None:
        if ckpts_root.exists():
            shutil.rmtree(ckpts_root)
        cmd = [
            sys.executable, "-m", "accelerate.commands.launch",
            "--mixed_precision", mixed_prec,
            str(runner), str(finetune_cli),
            "--exp_name", "F5TTS_v1_Base",
            "--dataset_name", "tw_vtuber_whisper",
            "--tokenizer", "pinyin",
            "--finetune",
            "--learning_rate", "2.5e-5",
            "--epochs", str(epochs),
            "--batch_size_type", "frame",
            "--batch_size_per_gpu", str(b_frames),
            "--grad_accumulation_steps", str(g_acc),
            "--num_warmup_updates", "100",
            "--save_per_updates", "400",
            "--last_per_updates", "200",
        ]
        if _has_flag("--pretrain"):
            cmd.extend(["--pretrain", str(pretrain_ckpt)])
        if _has_flag("--max_samples"):
            cmd.extend(["--max_samples", str(m_samp)])
        if _has_flag("--keep_last_n_checkpoints"):
            cmd.extend(["--keep_last_n_checkpoints", "2"])
        if bnb_ok and vram_gb < 22.0:
            cmd.append("--bnb_optimizer")
        print(f"[train_f5] Launch: {' '.join(cmd)}")
        subprocess.run(cmd, cwd=str(f5_dir), check=True)

    try:
        _run_train(batch_frames, max_samples, grad_accum)
    except subprocess.CalledProcessError:
        print("[train_f5] Retrying with conservative VRAM settings (batch_frames=1200, max_samples=12, grad_accum=5)...")
        _run_train(1200, 12, 5)

    # Locate checkpoint & inspect weight delta vs pretrained base with low host RAM usage
    pt_cands = sorted(ckpts_root.rglob("model_last.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not pt_cands:
        pt_cands = sorted(ckpts_root.rglob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not pt_cands:
        raise FileNotFoundError(f"No .pt checkpoint found under {ckpts_root}")
    last_ckpt_path = pt_cands[0]
    print(f"[train_f5] Loading checkpoint {last_ckpt_path}...")
    ckpt = torch.load(str(last_ckpt_path), map_location="cpu", weights_only=False)
    ckpt.pop("optimizer_state_dict", None)
    ckpt.pop("scheduler_state_dict", None)
    gc.collect()

    model_sd = ckpt.get("model_state_dict") or {}
    ema_sd = ckpt.get("ema_model_state_dict") or {}
    trained_step = int(ckpt.get("update", ckpt.get("step", 0)) or 0)
    del ckpt
    gc.collect()

    def _strip(sd: dict[str, Any]) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for k, v in sd.items():
            if not torch.is_tensor(v):
                continue
            if k in ("initted", "step"):
                continue
            nk = k.replace("module.", "")
            if nk.startswith("ema_model."):
                nk = nk[len("ema_model.") :]
            out[nk] = v
        return out

    m_clean = _strip(model_sd)
    e_clean = _strip(ema_sd)
    del model_sd, ema_sd
    gc.collect()

    with safe_open(str(pretrain_ckpt), framework="pt", device="cpu") as sf_base:
        base_raw_keys = list(sf_base.keys())
        base_has_ema_prefix = any(k.startswith("ema_model.") for k in base_raw_keys)
        base_key_map = {(k[len("ema_model.") :] if k.startswith("ema_model.") else k): k for k in base_raw_keys}
        sample_keys = [k for k in m_clean.keys() if k in base_key_map and m_clean[k].is_floating_point()][:25]
        b_sample = {k: sf_base.get_tensor(base_key_map[k]) for k in sample_keys}
        b_non_trans = {
            k: sf_base.get_tensor(raw_k)
            for k, raw_k in base_key_map.items()
            if not k.startswith("transformer.") and k not in ("initted", "step")
        }

    # Quantify how much EMA moved vs raw online weights
    m_delta = float(np.mean([float((m_clean[k].float() - b_sample[k].float()).abs().mean()) for k in sample_keys])) if sample_keys else 0.0
    e_delta = float(np.mean([float((e_clean[k].float() - b_sample[k].float()).abs().mean()) for k in sample_keys if k in e_clean])) if sample_keys and e_clean else 0.0
    del b_sample
    print(f"[train_f5] trained_step={trained_step} | mean |W_model - W_base|={m_delta:.6f} | mean |W_ema - W_base|={e_delta:.6f}")

    # Use 100% online fine-tuned weights if EMA lagged badly (< 25% movement)
    export_src: dict[str, torch.Tensor] = {}
    weight_mode = "ema_model_state_dict"
    if (not e_clean) or (m_clean and e_delta < 0.25 * max(m_delta, 1e-8)):
        weight_mode = "model_state_dict"
        src_map = m_clean
    else:
        src_map = e_clean

    for k, t in src_map.items():
        if not k.startswith("transformer."):
            continue
        out_key = f"ema_model.{k}" if base_has_ema_prefix else k
        export_src[out_key] = t.half() if t.is_floating_point() else t
    for k, t in b_non_trans.items():
        out_key = f"ema_model.{k}" if base_has_ema_prefix else k
        t_sel = src_map.get(k, t)
        export_src[out_key] = t_sel.half() if t_sel.is_floating_point() else t_sel

    del m_clean, e_clean, src_map, b_non_trans
    gc.collect()

    out_st = out_dir / "f5tts_tw_vtuber_ema_fp16.safetensors"
    save_st(export_src, str(out_st))
    ckpt_mb = out_st.stat().st_size / (1024**2)
    print(f"[train_f5] Exported {out_st} ({ckpt_mb:.1f} MB, mode={weight_mode}, prefix={base_has_ema_prefix})")
    del export_src
    gc.collect()

    # Smoke test load & 1-sentence synthesis to confirm checkpoint compatibility
    _activate_tw_g2p(out_dir / "vocab.txt")
    from f5_tts.api import F5TTS

    refs = json.loads((out_dir / "selected_refs.json").read_text(encoding="utf-8"))
    f5 = F5TTS(
        model="F5TTS_v1_Base",
        ckpt_file=str(out_st),
        vocab_file=str(out_dir / "vocab.txt"),
        device=device,
    )
    smoke_params = set(inspect.signature(f5.infer).parameters.keys())
    smoke_wav = out_dir / "_smoke.wav"
    smoke_kw = {
        k: v
        for k, v in {
            "ref_file": refs["gentle"]["path"],
            "ref_text": refs["gentle"]["text"],
            "gen_text": "乖喔，我在你耳邊輕輕說話。",
            "file_wave": str(smoke_wav),
            "nfe_step": 24,
            "speed": 0.9,
            "remove_silence": False,
        }.items()
        if k in smoke_params
    }
    res_smoke = f5.infer(**smoke_kw)
    if not smoke_wav.exists() and isinstance(res_smoke, tuple) and len(res_smoke) >= 2:
        sf.write(str(smoke_wav), np.asarray(res_smoke[0], dtype=np.float32), int(res_smoke[1]), subtype="PCM_16", format="WAV")
    sw, ssr = sf.read(str(smoke_wav), dtype="float32")
    print(f"[train_f5] Smoke infer OK: {len(sw)/ssr:.2f}s, max_amp={float(np.max(np.abs(sw))):.3f}")
    smoke_wav.unlink(missing_ok=True)
    del f5
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    train_metrics = {
        "epochs": epochs,
        "trained_step": trained_step,
        "vram_gb": round(vram_gb, 2),
        "mixed_precision": mixed_prec,
        "batch_size_frames": batch_frames,
        "grad_accum": grad_accum,
        "m_delta": round(m_delta, 6),
        "e_delta": round(e_delta, 6),
        "weight_mode": weight_mode,
        "ckpt_size_mb": round(ckpt_mb, 2),
    }
    (out_dir / "train_metrics.json").write_text(json.dumps(train_metrics, indent=2), encoding="utf-8")
    shutil.rmtree(ckpts_root, ignore_errors=True)
    _write_ok_flag(out_dir, "train_f5")
    print("[train_f5] STAGE DONE.")


def _synthesize_batch(
    lines_to_run: list[dict[str, Any]],
    refs: dict[str, Any],
    out_dir: Path,
    device: str,
    round_tag: str,
    speed_mult: float = 1.0,
) -> list[dict[str, Any]]:
    from f5_tts.api import F5TTS

    _patch_torchaudio()
    _activate_tw_g2p(out_dir / "vocab.txt")
    f5 = F5TTS(
        model="F5TTS_v1_Base",
        ckpt_file=str(out_dir / "f5tts_tw_vtuber_ema_fp16.safetensors"),
        vocab_file=str(out_dir / "vocab.txt"),
        device=device,
    )
    infer_params = set(inspect.signature(f5.infer).parameters.keys())
    print(f"[synth] infer_params={sorted(infer_params)}", flush=True)
    cand_dir = out_dir / "candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)

    meta_path = out_dir / "candidates_meta.json"
    meta_rows: list[dict[str, Any]] = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else []
    existing_keys = {(r["line_id"], r["take_name"]) for r in meta_rows}

    for idx_l, line in enumerate(lines_to_run, start=1):
        lid = line["id"]
        tier = line.get("ref_tier", "gentle")
        ref_info = refs[tier]
        ref_text_raw = str(ref_info["text"]).strip()
        if not ref_text_raw.endswith(("。", "！", "？", "，")):
            ref_text_raw += "。"
        ref_text_use = ref_text_raw + " "

        is_digit_pair = bool(line.get("is_digit_pair", False))
        is_bare_digit = (not is_digit_pair) and bool(line.get("is_countdown", False)) and (_cjk_count(str(line.get("text", ""))) <= 2)
        if is_bare_digit:
            base_digit = str(line.get("target_digit") or str(line["text"]).strip("…，。？！ ")).strip()
            gen_text_use = f"{base_digit}。"
            ref_dur_sec = float(sf.info(ref_info["path"]).duration)
            dur_cycle = (1.15, 1.35, 1.55, 1.00, 1.45)
            spd = 1.0
        else:
            gen_text_use = str(line["text"])
            spd = max(0.80, min(1.04, float(line.get("speed", 0.90)) * speed_mult))

        cfg_cycle = (1.85, 2.0, 2.15, 1.95, 2.05)
        for take_k in range(5):
            take_name = f"{round_tag}t{take_k}"
            if (lid, take_name) in existing_keys:
                continue
            seed_val = 4100 + idx_l * 31 + take_k * 1009 + (hash(round_tag) & 0xFF)
            torch.manual_seed(seed_val)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed_val)
            random.seed(seed_val)

            out_wav = cand_dir / f"{lid}_{take_name}.wav"
            kw: dict[str, Any] = {
                "ref_file": ref_info["path"],
                "ref_text": ref_text_use,
                "gen_text": gen_text_use,
                "file_wave": str(out_wav),
                "nfe_step": 48,
                "cfg_strength": cfg_cycle[take_k % len(cfg_cycle)],
                "sway_sampling_coef": -1.0,
                "cross_fade_duration": 0.15,
                "speed": spd,
                "remove_silence": False,
            }
            if is_bare_digit and "fix_duration" in infer_params:
                target_add = dur_cycle[take_k % len(dur_cycle)] * (1.0 / max(speed_mult, 0.85))
                kw["fix_duration"] = round(ref_dur_sec + min(1.9, max(0.9, target_add)), 2)
            if "seed" in infer_params:
                kw["seed"] = seed_val
            kw = {k: v for k, v in kw.items() if k in infer_params}
            res_inf = f5.infer(**kw)
            if not out_wav.exists() and isinstance(res_inf, tuple) and len(res_inf) >= 2:
                sf.write(str(out_wav), np.asarray(res_inf[0], dtype=np.float32), int(res_inf[1]), subtype="PCM_16", format="WAV")

            wav, sr = sf.read(str(out_wav), dtype="float32", always_2d=False)
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
                sf.write(str(out_wav), wav, sr, subtype="PCM_16", format="WAV")
            ac = _compute_mono_acoustics(wav, sr)
            row = {
                "line_id": lid,
                "take_name": take_name,
                "file_name": f"candidates/{out_wav.name}",
                "ref_tier": tier,
                "speed": round(spd, 3),
                "seed": seed_val,
                "is_countdown": bool(line.get("is_countdown", False)),
                "target_digit": line.get("target_digit", ""),
                "target_text": line["text"],
                "sr": int(sr),
                "qc_done": False,
                **ac,
            }
            meta_rows.append(row)
            existing_keys.add((lid, take_name))
            print(f"  [{idx_l}/{len(lines_to_run)}] {lid}_{take_name}: dur={ac['trimmed_sec']:.2f}s voice={ac['voicing_ratio']:.3f} air={ac['breath_air_db']:+.1f}dB")

    meta_path.write_text(json.dumps(meta_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    del f5
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return meta_rows


def _stage_gen_voices(script_json: Path, out_dir: Path, device: str) -> None:
    script = json.loads(script_json.read_text(encoding="utf-8"))
    refs = json.loads((out_dir / "selected_refs.json").read_text(encoding="utf-8"))
    lines = _get_speech_lines(script)
    _synthesize_batch(lines, refs, out_dir, device=device, round_tag="", speed_mult=1.0)
    _write_ok_flag(out_dir, "gen_voices")
    print("[gen_voices] STAGE DONE.")


def _stage_qc_voices(script_json: Path, out_dir: Path, device: str) -> None:
    import whisper as whisper_mod

    script = json.loads(script_json.read_text(encoding="utf-8"))
    meta_path = out_dir / "candidates_meta.json"
    cands: list[dict[str, Any]] = json.loads(meta_path.read_text(encoding="utf-8"))

    pending = [c for c in cands if not c.get("qc_done", False)]
    print(f"[qc_voices] Checking {len(pending)}/{len(cands)} synthesized takes with Whisper turbo...")
    if pending:
        w_model = whisper_mod.load_model("turbo", device=device)
        use_fp16 = device == "cuda"
        for c in pending:
            wav, sr = sf.read(str(out_dir / c["file_name"]), dtype="float32", always_2d=False)
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            g = math.gcd(16000, int(sr))
            sig_16k = resample_poly(wav, 16000 // g, int(sr) // g).astype(np.float32)
            pk = max(float(np.max(np.abs(sig_16k))), 1e-6)
            sig_16k = np.clip(sig_16k / pk * 0.70, -1.0, 1.0)

            res = w_model.transcribe(
                sig_16k,
                language="zh",
                initial_prompt=_WHISPER_PROMPT_TW,
                fp16=use_fp16,
                temperature=0.0,
                beam_size=5,
                condition_on_previous_text=False,
                verbose=False,
            )
            hyp_txt = _clean_tw_text(str(res.get("text", "")))
            sim, digit_hit = _compute_asr_score(
                c["target_text"],
                hyp_txt,
                is_countdown=bool(c["is_countdown"]),
                target_digit=str(c.get("target_digit", "")),
            )
            c["whisper_hyp"] = hyp_txt
            c["asr_sim"] = sim
            c["digit_hit"] = digit_hit
            c["qc_done"] = True
        del w_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        meta_path.write_text(json.dumps(cands, indent=2, ensure_ascii=False), encoding="utf-8")

    voices_dir = out_dir / "voices"
    voices_dir.mkdir(parents=True, exist_ok=True)
    by_line: dict[str, list[dict[str, Any]]] = {}
    for c in cands:
        by_line.setdefault(c["line_id"], []).append(c)

    refs_data = json.loads((out_dir / "selected_refs.json").read_text(encoding="utf-8"))
    all_ref_bigrams: set[str] = set()
    for _info in refs_data.values():
        _rcjk = re.sub(r"[^\u4e00-\u9fff]+", "", str(_info.get("text", "")))
        for _i in range(len(_rcjk) - 1):
            all_ref_bigrams.add(_rcjk[_i : _i + 2])

    flagged: list[dict[str, Any]] = []
    winners: list[dict[str, Any]] = []
    speech_lines = _get_speech_lines(script)
    for line in speech_lines:
        lid = line["id"]
        pool = by_line.get(lid, [])
        is_cd = bool(line.get("is_countdown", False))
        is_cd_zero = is_cd and int(line.get("count", -1)) == 0
        is_digit_pair = bool(line.get("is_digit_pair", False))
        is_bare_digit = (not is_digit_pair) and is_cd and (_cjk_count(str(line.get("text", ""))) <= 2)
        max_trim = 5.5 if is_cd_zero else (4.5 if is_digit_pair else (2.6 if is_bare_digit else (3.8 if is_cd else 8.5)))
        min_trim = 1.20 if is_digit_pair else (0.28 if is_bare_digit else (0.45 if is_cd else 0.70))
        target_digits = [str(d) for d in (line.get("target_digits") or [])]
        line_cjk = re.sub(r"[^\u4e00-\u9fff]+", "", str(line.get("text", "")))
        forbidden_ref_bigrams = {bg for bg in all_ref_bigrams if bg not in line_cjk}

        def _has_ref_leak(hyp_s: str) -> bool:
            hc = re.sub(r"[^\u4e00-\u9fff]+", "", hyp_s)
            return any(bg in hc for bg in forbidden_ref_bigrams)

        def _has_leading_stutter(hyp_s: str) -> bool:
            hc = re.sub(r"[^\u4e00-\u9fff]+", "", hyp_s)
            if len(hc) >= 2 and hc[0] == hc[1]:
                if len(line_cjk) < 2 or line_cjk[0] != line_cjk[1]:
                    return True
            return False

        def _pair_digits_hit(hyp_s: str) -> bool:
            if not target_digits:
                return True
            hyp_py = _pinyin_seq(hyp_s)
            for td in target_digits:
                tp = _pinyin_seq(td)
                if not tp or tp[0] not in hyp_py:
                    return False
            return True

        def _is_metallic(t: dict[str, Any]) -> bool:
            sfm = float(t.get("spectral_flatness", 0.0))
            hi4 = float(t.get("hi_4k_ratio", 0.0))
            if float(t.get("voicing_ratio", 0.0)) < 0.22:
                return True
            if hi4 > 0.32:
                return True
            if (sfm > 0.055 and hi4 >= 0.12) or sfm > 0.095:
                return True
            return False

        def _valid_take(t: dict[str, Any]) -> bool:
            if not np.isfinite(t["peak"]) or t["peak"] <= 0.005 or t["peak"] > 1.5:
                return False
            if t["trimmed_sec"] < min_trim or t["trimmed_sec"] > max_trim:
                return False
            # Anti-metallic / anti-collapsed-voicing guards (prevents robotic buzzing takes)
            if _is_metallic(t):
                return False
            hyp = str(t.get("whisper_hyp", ""))
            if _has_ref_leak(hyp) or _has_leading_stutter(hyp):
                return False
            if re.search(r"([^\u4e00-\u9fff\s])\1{4,}", hyp) or re.search(r"[A-Za-zＡ-Ｚａ-ｚ]{4,}", hyp):
                return False
            if is_digit_pair:
                hc = re.sub(r"[^\u4e00-\u9fff]+", "", hyp)
                return _pair_digits_hit(hyp) and len(hc) <= 5
            if is_bare_digit:
                return bool(t.get("digit_hit", False)) and len(hyp) <= 5
            if len(hyp) > max(28, int(len(str(t.get("target_text", ""))) * 2.5)):
                return False
            if is_cd and not t.get("digit_hit", False):
                return False
            return float(t.get("asr_sim", 0.0)) >= 0.72

        def _take_rank_score(t: dict[str, Any]) -> float:
            vr = float(t.get("voicing_ratio", 0.5))
            sfm = float(t.get("spectral_flatness", 0.02))
            hi4 = float(t.get("hi_4k_ratio", 0.12))
            f0_std = float(t.get("f0_std_st", 0.0))
            expr_bonus = 0.08 * min(f0_std, 4.0) if float(t.get("trimmed_sec", 0.0)) >= 1.2 else 0.0
            return (
                1.50 * float(t.get("asr_sim", 0.0))
                - 0.80 * abs(vr - 0.50)
                - 4.50 * max(0.0, sfm - 0.015)
                - 1.20 * max(0.0, hi4 - 0.18)
                + expr_bonus
            )

        passing = [t for t in pool if _valid_take(t)]
        if not passing:
            # Penalize ref-text leaks, stutters, and metallic/collapsed takes heavily even in fallback selection
            best_any = max(
                pool,
                key=lambda t: (
                    1 if (not _has_ref_leak(str(t.get("whisper_hyp", ""))) and not _has_leading_stutter(str(t.get("whisper_hyp", "")))) else 0,
                    1 if ((_pair_digits_hit(str(t.get("whisper_hyp", ""))) if is_digit_pair else (not is_cd or t.get("digit_hit")))) else 0,
                    1 if not _is_metallic(t) else 0,
                    _take_rank_score(t),
                ),
            )
            winner = best_any
            hyp_b = str(best_any.get("whisper_hyp", ""))
            if _has_ref_leak(hyp_b):
                reason = "ref_text_leak"
            elif _has_leading_stutter(hyp_b):
                reason = "leading_stutter"
            elif float(best_any.get("voicing_ratio", 0.0)) < 0.22:
                reason = "low_voicing_metallic"
            elif _is_metallic(best_any):
                reason = "high_flatness_metallic"
            elif is_digit_pair and not _pair_digits_hit(hyp_b):
                reason = "pair_digit_miss"
            elif is_cd and not is_digit_pair and not best_any.get("digit_hit"):
                reason = "digit_miss"
            elif not (min_trim <= best_any["trimmed_sec"] <= max_trim):
                reason = "dur_out_of_range"
            else:
                reason = "low_asr_sim"
            flagged.append({
                "id": lid,
                "reason": reason,
                "best_sim": best_any.get("asr_sim"),
                "voicing_ratio": best_any.get("voicing_ratio"),
                "spectral_flatness": best_any.get("spectral_flatness"),
                "hi_4k_ratio": best_any.get("hi_4k_ratio"),
                "trimmed_sec": best_any["trimmed_sec"],
            })
        else:
            winner = max(passing, key=_take_rank_score)

        shutil.copy2(out_dir / winner["file_name"], voices_dir / f"{lid}.wav")
        winners.append(
            {
                "id": lid,
                "chosen_take": winner["take_name"],
                "asr_sim": winner.get("asr_sim", 0.0),
                "digit_hit": winner.get("digit_hit", True),
                "trimmed_sec": winner["trimmed_sec"],
                "voicing_ratio": winner["voicing_ratio"],
                "breath_air_db": winner["breath_air_db"],
                "hi_4k_ratio": winner.get("hi_4k_ratio", 0.0),
                "spectral_flatness": winner.get("spectral_flatness", 0.0),
                "f0_std_st": winner.get("f0_std_st", 0.0),
                "whisper_hyp": winner.get("whisper_hyp", ""),
            }
        )
        print(
            f"  [WIN] {lid} -> {winner['take_name']} sim={winner.get('asr_sim', 0):.2f} "
            f"dur={winner['trimmed_sec']:.2f}s voice={winner['voicing_ratio']:.3f} | hyp={winner.get('whisper_hyp', '')}"
        )

    flagged_ids = [f["id"] for f in flagged]
    report = {
        "total_lines": len(speech_lines),
        "flagged_count": len(flagged_ids),
        "flagged": flagged,
        "mean_asr_sim": round(float(np.mean([w["asr_sim"] for w in winners])), 4),
        "mean_voicing_ratio": round(float(np.mean([w["voicing_ratio"] for w in winners])), 4),
        "mean_breath_air_db": round(float(np.mean([w["breath_air_db"] for w in winners])), 2),
        "winners": winners,
    }
    (voices_dir / "tw_voice_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "voice_flagged.json").write_text(json.dumps(flagged, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_ok_flag(out_dir, "qc_voices")
    print(f"[qc_voices] STAGE DONE: flagged={len(flagged_ids)} -> {flagged_ids}")


def _stage_regen_voices(script_json: Path, out_dir: Path, device: str) -> None:
    flagged = json.loads((out_dir / "voice_flagged.json").read_text(encoding="utf-8"))
    if not flagged:
        _write_ok_flag(out_dir, "regen_voices")
        return
    script = json.loads(script_json.read_text(encoding="utf-8"))
    refs = json.loads((out_dir / "selected_refs.json").read_text(encoding="utf-8"))
    line_map = {l["id"]: l for l in _get_speech_lines(script)}

    cands = json.loads((out_dir / "candidates_meta.json").read_text(encoding="utf-8"))
    existing_rounds = sum(1 for c in cands if c["take_name"].startswith("r") and c["line_id"] == flagged[0]["id"]) // 5
    r_tag = f"r{existing_rounds + 1}_"

    def _override_for_regen(f_item: dict[str, Any]) -> dict[str, Any]:
        ln = dict(line_map[f_item["id"]])
        if f_item.get("reason") in ("ref_text_leak", "low_asr_sim", "dur_out_of_range"):
            ln["ref_tier"] = "gentle"
        return ln

    too_long = [_override_for_regen(f) for f in flagged if f["reason"] == "dur_out_of_range" and f["trimmed_sec"] > 3.8]
    too_long_ids = {ln["id"] for ln in too_long}
    others = [_override_for_regen(f) for f in flagged if f["id"] not in too_long_ids]
    if too_long:
        _synthesize_batch(too_long, refs, out_dir, device=device, round_tag=r_tag, speed_mult=1.06)
    if others:
        _synthesize_batch(others, refs, out_dir, device=device, round_tag=r_tag, speed_mult=0.95)
    _write_ok_flag(out_dir, "regen_voices")
    print(f"[regen_voices] STAGE DONE ({len(flagged)} lines regenerated as {r_tag}*).")


def _build_bed_blueprints(s2: Any, bed_duration_sec: float = 182.0) -> list[tuple[str, str, int, list[str]]]:
    if bed_duration_sec >= 240.0:
        prompts = [
            s2._P_GENTLE, s2._P_WARM, s2._P_TEASE_MED, s2._P_TEASE_MED,
            s2._P_SENSUAL_MED, s2._P_SENSUAL_MED, s2._P_SENSUAL_FAST, s2._P_SENSUAL_FAST,
        ]
        return [
            ("bed_L", "L", 25101, prompts),
            ("bed_R", "R", 25201, prompts),
        ]
    prompts = [s2._P_GENTLE, s2._P_WARM, s2._P_TEASE_MED, s2._P_SENSUAL_MED, s2._P_SENSUAL_FAST]
    return [
        ("bed_L", "L", 15101, prompts),
        ("bed_R", "R", 15201, prompts),
    ]


def _stage_gen_bed(
    out_dir: Path, lora_dir: Path, device: str, amp_dtype: torch.dtype, infer_steps: int, bed_duration_sec: float = 182.0,
) -> None:
    import step2_train_v3_and_gen20min as s2

    if not (lora_dir / "adapter_model.safetensors").exists():
        raise FileNotFoundError(f"Missing LoRA v3 weights in {lora_dir}")

    blueprints = _build_bed_blueprints(s2, bed_duration_sec=bed_duration_sec)
    uniq_bp = sorted({p for _, _, _, plist in blueprints for p in plist})
    all_prompts = [p for bp in uniq_bp for p in (s2._prompt_for_side(bp, "L"), s2._prompt_for_side(bp, "R"))]

    pipe, encoded_prompts, sr, hop, stride_frames, overlap_frames, _ = s2._load_lora_inference_pipe(
        lora_dir, all_prompts, device=device, amp_dtype=amp_dtype
    )
    total_frames = stride_frames + overlap_frames
    chunks_dir = out_dir / "bed_chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)

    chunks_meta: list[dict[str, Any]] = []
    for stream_name, target_side, base_seed, prompt_list in blueprints:
        z_prev = None
        stream_native_side = None
        for q_idx, base_prompt in enumerate(prompt_list):
            seed_now = base_seed + q_idx * 23
            wav, next_z, metrics, ac_retries, used_repaint, used_prompt = s2._gen_chunk_with_guard(
                pipe=pipe,
                encoded_prompts=encoded_prompts,
                base_prompt=base_prompt,
                desired_native_side=stream_native_side if q_idx > 0 else None,
                z_prefix=z_prev if q_idx > 0 else None,
                base_seed=seed_now,
                sr=sr,
                stride_frames=stride_frames,
                overlap_frames=overlap_frames,
                total_frames=total_frames,
                infer_steps=infer_steps,
                device=device,
                amp_dtype=amp_dtype,
                force_no_repaint=(q_idx == 0),
            )
            if q_idx == 0 or not used_repaint:
                stream_native_side = "L" if metrics["ild_mean_db"] >= 0.0 else "R"

            cid = len(chunks_meta)
            rel_name = f"bed_chunks/chunk_{cid:02d}.wav"
            sf.write(str(out_dir / rel_name), wav, sr, subtype="FLOAT", format="WAV")
            chunks_meta.append(
                {
                    "chunk_id": cid,
                    "stream": stream_name,
                    "target_side": target_side,
                    "q_idx": q_idx,
                    "base_prompt": base_prompt,
                    "prompt": used_prompt,
                    "stream_native_side": stream_native_side,
                    "repainted": bool(used_repaint),
                    "seed": seed_now,
                    "acoustic_retries": ac_retries,
                    "retries": 0,
                    "qc_checked": False,
                    "speech_flagged": False,
                    "whisper_text": "",
                    "whisper_lang": "",
                    "native_metrics": metrics,
                    "file_name": rel_name,
                }
            )
            print(f"  Bed Chunk {cid:02d} [{stream_name}] ILD={metrics['ild_mean_db']:+.1f}dB RMS={metrics['rms_db']:.1f}dB")
            z_prev = next_z

    meta_payload = {
        "sample_rate": sr,
        "hop_length": hop,
        "stride_frames": stride_frames,
        "overlap_frames": overlap_frames,
        "infer_steps": infer_steps,
        "chunks": chunks_meta,
    }
    (out_dir / "bed_chunks_meta.json").write_text(json.dumps(meta_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_ok_flag(out_dir, "gen_bed")
    print("[gen_bed] STAGE DONE.")


def _stage_qc_bed(out_dir: Path, device: str) -> None:
    import whisper as whisper_mod
    import step2_train_v3_and_gen20min as s2

    meta_path = out_dir / "bed_chunks_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    sr = int(meta["sample_rate"])
    chunks = meta["chunks"]
    pending = [c for c in chunks if not c.get("qc_checked", False)]
    print(f"[qc_bed] Checking {len(pending)}/{len(chunks)} bed chunks with Whisper turbo...")
    if pending:
        w_model = whisper_mod.load_model("turbo", device=device)
        use_fp16 = device == "cuda"
        for item in pending:
            wav, _ = sf.read(str(out_dir / item["file_name"]), dtype="float32", always_2d=True)
            a16 = s2._prepare_16k_for_whisper(wav, sr)
            w_res = s2._transcribe_cjk_auto(w_model, whisper_mod, a16, use_fp16=use_fp16)
            hit, w_txt = s2._is_whisper_real_speech(w_res)
            item["speech_flagged"] = hit
            item["whisper_text"] = w_txt
            item["whisper_lang"] = str(w_res.get("language", ""))
            item["qc_checked"] = True
            print(f"  Bed Chunk {item['chunk_id']:02d}: {'FLAGGED ' + repr(w_txt) if hit else 'OK'}")
        del w_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    flagged_ids = [int(c["chunk_id"]) for c in chunks if c.get("speech_flagged") and int(c.get("retries", 0)) < 2]
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "bed_qc_flagged.json").write_text(json.dumps(flagged_ids, indent=2), encoding="utf-8")
    _write_ok_flag(out_dir, "qc_bed")
    print(f"[qc_bed] STAGE DONE: flagged={flagged_ids}")


def _stage_regen_bed(
    out_dir: Path, lora_dir: Path, device: str, amp_dtype: torch.dtype, infer_steps: int, bed_duration_sec: float = 182.0,
) -> None:
    import step2_train_v3_and_gen20min as s2

    flagged_ids = set(json.loads((out_dir / "bed_qc_flagged.json").read_text(encoding="utf-8")))
    if not flagged_ids:
        _write_ok_flag(out_dir, "regen_bed")
        return
    meta_path = out_dir / "bed_chunks_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    chunks = meta["chunks"]
    sr = int(meta["sample_rate"])
    stride_frames = int(meta["stride_frames"])
    overlap_frames = int(meta["overlap_frames"])
    total_frames = stride_frames + overlap_frames

    blueprints = _build_bed_blueprints(s2, bed_duration_sec=bed_duration_sec)
    uniq_bp = sorted({p for _, _, _, plist in blueprints for p in plist})
    all_prompts = [p for bp in uniq_bp for p in (s2._prompt_for_side(bp, "L"), s2._prompt_for_side(bp, "R"))]
    pipe, encoded_prompts, _, _, _, _, _ = s2._load_lora_inference_pipe(lora_dir, all_prompts, device=device, amp_dtype=amp_dtype)

    for item in chunks:
        cid = int(item["chunk_id"])
        if cid not in flagged_ids:
            continue
        new_retry = int(item.get("retries", 0)) + 1
        new_seed = int(item["seed"]) + new_retry * 1307
        wav, _, metrics, _, _, used_prompt = s2._gen_chunk_with_guard(
            pipe=pipe,
            encoded_prompts=encoded_prompts,
            base_prompt=item["base_prompt"],
            desired_native_side=item.get("stream_native_side"),
            z_prefix=None,
            base_seed=new_seed,
            sr=sr,
            stride_frames=stride_frames,
            overlap_frames=overlap_frames,
            total_frames=total_frames,
            infer_steps=infer_steps,
            device=device,
            amp_dtype=amp_dtype,
            force_no_repaint=True,
        )
        sf.write(str(out_dir / item["file_name"]), wav, sr, subtype="FLOAT", format="WAV")
        item["repainted"] = False
        item["retries"] = new_retry
        item["seed"] = new_seed
        item["prompt"] = used_prompt
        item["qc_checked"] = False
        item["speech_flagged"] = False
        item["native_metrics"] = metrics
        print(f"  [REGEN_BED] Chunk {cid:02d} retry={new_retry} ILD={metrics['ild_mean_db']:+.1f}dB")

    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_ok_flag(out_dir, "regen_bed")


def _stage_stitch_bed(out_dir: Path, bed_duration_sec: float = 182.0, bed_prefix: str = "bed_3min") -> None:
    import step2_train_v3_and_gen20min as s2

    meta = json.loads((out_dir / "bed_chunks_meta.json").read_text(encoding="utf-8"))
    sr = int(meta["sample_rate"])
    hop = int(meta["hop_length"])
    stride_samples = int(meta["stride_frames"]) * hop
    overlap_samples = int(meta["overlap_frames"]) * hop
    bed_samples = int(round(bed_duration_sec * sr))

    streams: dict[str, list[dict[str, Any]]] = {}
    qc_rows: list[dict[str, Any]] = []
    for item in sorted(meta["chunks"], key=lambda x: int(x["chunk_id"])):
        wav, _ = sf.read(str(out_dir / item["file_name"]), dtype="float32", always_2d=True)
        aligned = s2._align_polarity(wav, item["target_side"])
        streams.setdefault(item["stream"], []).append(
            {
                "chunk_id": item["chunk_id"],
                "q_idx": item["q_idx"],
                "repainted": bool(item.get("repainted", False)),
                "retries": int(item.get("retries", 0)),
                "wav_aligned": aligned,
            }
        )
        qc_rows.append(
            {
                "chunk_id": item["chunk_id"],
                "stream": item["stream"],
                "speech_flagged": bool(item.get("speech_flagged", False)),
                "whisper_text": item.get("whisper_text", ""),
                "aligned_metrics": s2._compute_chunk_metrics(aligned, sr),
            }
        )

    for sname in streams:
        streams[sname].sort(key=lambda x: int(x["q_idx"]))

    l_key = next(k for k in streams if k.endswith("_L"))
    r_key = next(k for k in streams if k.endswith("_R"))
    bed_l = s2._stitch_stream(streams[l_key], stride_samples, overlap_samples, sr, out_len_samples=bed_samples)
    bed_r = s2._stitch_stream(streams[r_key], stride_samples, overlap_samples, sr, out_len_samples=bed_samples)
    sf.write(str(out_dir / f"{bed_prefix}_L.flac"), bed_l, sr, subtype="PCM_16", format="FLAC")
    sf.write(str(out_dir / f"{bed_prefix}_R.flac"), bed_r, sr, subtype="PCM_16", format="FLAC")

    bed_qc = {
        "duration_sec": round(bed_samples / sr, 3),
        "sample_rate": sr,
        "speech_flagged_chunks": sum(1 for r in qc_rows if r["speech_flagged"]),
        "chunks": qc_rows,
    }
    (out_dir / f"{bed_prefix}_qc.json").write_text(json.dumps(bed_qc, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_ok_flag(out_dir, "stitch_bed")
    print(f"[stitch_bed] Saved {bed_duration_sec:.0f}s {bed_prefix}_L/R.flac (speech_flagged={bed_qc['speech_flagged_chunks']})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Staged Colab GPU script for F5-TTS fine-tuning & binaural ASMR synthesis")
    parser.add_argument(
        "--stage",
        choices=["transcribe", "train_f5", "gen_voices", "qc_voices", "regen_voices", "gen_bed", "qc_bed", "regen_bed", "stitch_bed"],
        required=True,
    )
    parser.add_argument("--dataset-dir", default=os.environ.get("ASMR_DATASET_DIR", "/content/dataset_tw_whisper_raw"))
    parser.add_argument("--f5-dir", default="/content/F5-TTS")
    parser.add_argument("--lora-dir", default="/content/lora_v3_out/lora_ema")
    parser.add_argument("--script-json", default=os.environ.get("ASMR_SCRIPT_PATH", "/content/tw_3min_script.json"))
    parser.add_argument("--out-dir", default=os.environ.get("ASMR_OUT_DIR", "/content/tw_3min_out"))
    parser.add_argument("--refs-override-dir", default=os.environ.get("ASMR_REFS_OVERRIDE_DIR", "/content/curated_refs"))
    parser.add_argument("--bed-duration-sec", type=float, default=float(os.environ.get("ASMR_BED_SEC", "182.0")))
    parser.add_argument("--bed-prefix", default=os.environ.get("ASMR_BED_PREFIX", "bed_3min"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    flag_file = out_dir / f"stage_{args.stage}_ok.flag"
    if flag_file.exists():
        flag_file.unlink()

    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if hf_token:
        from huggingface_hub import login
        login(token=hf_token, add_to_git_credential=False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0.0
    amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    infer_steps = 50 if vram_gb < 20.0 else 85

    print(f"[STAGE={args.stage}] Device={device} | VRAM={vram_gb:.1f} GB")

    refs_ov_dir = Path(args.refs_override_dir) if args.refs_override_dir else None

    if args.stage == "transcribe":
        _stage_transcribe(Path(args.dataset_dir), Path(args.f5_dir), out_dir, device, refs_override_dir=refs_ov_dir)
    elif args.stage == "train_f5":
        _stage_train_f5(Path(args.f5_dir), out_dir, device)
    elif args.stage == "gen_voices":
        _stage_gen_voices(Path(args.script_json), out_dir, device)
    elif args.stage == "qc_voices":
        _stage_qc_voices(Path(args.script_json), out_dir, device)
    elif args.stage == "regen_voices":
        _stage_regen_voices(Path(args.script_json), out_dir, device)
    elif args.stage == "gen_bed":
        _stage_gen_bed(out_dir, Path(args.lora_dir), device, amp_dtype, infer_steps, bed_duration_sec=args.bed_duration_sec)
    elif args.stage == "qc_bed":
        _stage_qc_bed(out_dir, device)
    elif args.stage == "regen_bed":
        _stage_regen_bed(out_dir, Path(args.lora_dir), device, amp_dtype, infer_steps, bed_duration_sec=args.bed_duration_sec)
    elif args.stage == "stitch_bed":
        _stage_stitch_bed(out_dir, bed_duration_sec=args.bed_duration_sec, bed_prefix=args.bed_prefix)


if __name__ == "__main__":
    main()
