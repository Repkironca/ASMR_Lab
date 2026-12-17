"""Standalone binaural ASMR transcriber with L/R ear tagging, gap timelines, and style profiling."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import site
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from dotenv import load_dotenv
from opencc import OpenCC
from rich.console import Console
from rich.table import Table
from scipy.signal import butter, resample_poly, sosfilt
from silero_vad_lite import SileroVAD

from .build_tw_whisper_dataset import (
    _compute_whisper_acoustics,
    _find_speech_segments,
    _isolate_dominant_ear,
    _resample_1d,
)
from .config_loader import get_ffmpeg_exe
from .speech_filter import _WHISPER_BOILERPLATE, _run_channel_vad
from .tw_g2p import MODAL_PARTICLES_FOR_DENSITY

console = Console()

SUPPORTED_MEDIA_EXTS: set[str] = {
    ".flac", ".wav", ".ogg", ".opus", ".mp3", ".m4a", ".aac", ".wma",
    ".mp4", ".mkv", ".mov", ".webm",
}
_DIRECT_SF_EXTS: set[str] = {".flac", ".wav", ".ogg"}

_WHISPER_PROMPT_TW = "以下是台灣繁體中文耳語。"
_BOILERPLATE_EXTRA: tuple[str, ...] = (
    "字幕", "請不吝點讚", "訂閱", "小鈴鐺", "謝謝收看", "感謝收看", "點贊", "轉發", "投幣",
    "請幫忙點讚", "歡迎訂閱", "優優獨播劇場",
    "對話，保留自然停頓", "保留自然停頓", "與語氣詞", "台灣繁體中文",
    "初音ミク", "作詞", "作曲", "編曲",
)
_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
_S2TW = OpenCC("s2tw")


def _bootstrap_env_and_cuda() -> list[str]:
    """Load HF_TOKEN from .env, disable stalled XET transfers, and register pip NVIDIA CUDA DLL dirs."""
    load_dotenv(".env", override=False)
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

    candidates: list[Path] = [Path(sys.prefix) / "Lib" / "site-packages"]
    try:
        candidates.extend(Path(p) for p in site.getsitepackages())
    except Exception:
        pass

    added: list[str] = []
    seen: set[str] = set()
    for sp in candidates:
        nv_root = sp / "nvidia"
        if not nv_root.is_dir():
            continue
        for bin_dir in sorted(nv_root.glob("*/bin")):
            s = str(bin_dir.resolve())
            if s in seen:
                continue
            seen.add(s)
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(s)
            os.environ["PATH"] = s + os.pathsep + os.environ.get("PATH", "")
            added.append(s)
    return added


def _find_cached_whisper_dir(model_name: str) -> Path | None:
    """Return local cached HuggingFace snapshot directory if model.bin is complete (>100 MB)."""
    p_direct = Path(model_name)
    if p_direct.is_dir() and (p_direct / "model.bin").exists():
        return p_direct

    hub_dirs: list[Path] = [Path.home() / ".cache" / "huggingface" / "hub"]
    for env_k in ("HF_HUB_CACHE", "HF_HOME"):
        v = os.getenv(env_k, "").strip()
        if v:
            p = Path(v)
            hub_dirs.append(p / "hub" if env_k == "HF_HOME" else p)

    key = model_name.lower().replace("/", "--")
    for hub in hub_dirs:
        if not hub.is_dir():
            continue
        for repo_dir in sorted(hub.glob("models--*")):
            if key not in repo_dir.name.lower():
                continue
            for mb in sorted(repo_dir.glob("snapshots/*/model.bin"), key=lambda x: x.stat().st_mtime, reverse=True):
                try:
                    if mb.stat().st_size > 100 * 1024 * 1024 and (mb.parent / "config.json").exists():
                        return mb.parent
                except OSError:
                    continue
    return None


def load_whisper_model(
    model_name: str = "large-v3-turbo",
    device: str = "auto",
    compute_type: str = "auto",
) -> tuple[Any, dict[str, str]]:
    """Load faster-whisper WhisperModel with CUDA DLL registration and 4GB-VRAM safe fallback."""
    _bootstrap_env_and_cuda()
    import ctranslate2
    from faster_whisper import WhisperModel

    cuda_count = 0
    try:
        cuda_count = int(ctranslate2.get_cuda_device_count())
    except Exception:
        cuda_count = 0

    if device == "auto" and compute_type == "auto":
        attempts: list[tuple[str, str, str]] = []
        if cuda_count > 0:
            attempts.extend([
                (model_name, "cuda", "int8"),
                ("medium", "cuda", "int8"),
                ("small", "cuda", "int8"),
            ])
        attempts.append((model_name, "cpu", "int8"))
    elif device == "cuda":
        ct = "int8" if compute_type == "auto" else compute_type
        attempts = [(model_name, "cuda", ct), ("medium", "cuda", ct), ("small", "cuda", ct)]
    else:
        ct = "int8" if compute_type == "auto" else compute_type
        attempts = [(model_name, device, ct)]

    last_err: Exception | None = None
    for m_name, dev, ct in attempts:
        cached_dir = _find_cached_whisper_dir(m_name)
        load_target = str(cached_dir) if cached_dir is not None else m_name
        local_only = cached_dir is not None
        try:
            console.print(
                f"[cyan]載入 faster-whisper 模型：{m_name} "
                f"({'cache' if local_only else 'hub'}, device={dev}, compute_type={ct})...[/cyan]"
            )
            model = WhisperModel(load_target, device=dev, compute_type=ct, local_files_only=local_only)
            return model, {"model": m_name, "device": dev, "compute_type": ct}
        except Exception as exc:
            last_err = exc
            console.print(f"[yellow]模型載入失敗 ({m_name}, {dev}, {ct})：{exc}[/yellow]")

    raise RuntimeError(f"無法載入 faster-whisper 模型：{last_err}") from last_err


def _clean_transcript_text(raw: str) -> str:
    txt = unicodedata.normalize("NFKC", raw.strip())
    txt = _S2TW.convert(txt)
    txt = txt.replace("~", "，").replace("～", "，").replace("...", "……").replace("…", "……")
    txt = txt.replace(",", "，").replace("!", "！").replace("?", "？").replace(";", "，").replace("、", "、")
    while "…………" in txt:
        txt = txt.replace("…………", "……")
    txt = re.sub(r"[♡♥♪♫★☆※◆◇●○◎■□▲△▼▽Ａ-Ｚａ-ｚ﹏﹌＿ˉ]+", "", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    txt = re.sub(r"([\u4e00-\u9fff])\1{3,}", r"\1\1", txt)
    txt = re.sub(r"(.{1,3})\1{3,}", r"\1\1", txt)
    return txt.strip(" ，,")


def _format_mmss(sec: float) -> str:
    m = int(sec // 60)
    s = sec - m * 60.0
    return f"{m:02d}:{s:04.1f}"


def _format_srt_time(sec: float) -> str:
    ms_total = max(0, int(round(sec * 1000.0)))
    h = ms_total // 3_600_000
    ms_total %= 3_600_000
    m = ms_total // 60_000
    ms_total %= 60_000
    s = ms_total // 1000
    ms = ms_total % 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _signed_ild_db(seg_stereo: np.ndarray, sos_bp: np.ndarray) -> float:
    l_bp = sosfilt(sos_bp, seg_stereo[:, 0].astype(np.float64, copy=False))
    r_bp = sosfilt(sos_bp, seg_stereo[:, 1].astype(np.float64, copy=False))
    db_l = 10.0 * math.log10(float(np.mean(l_bp * l_bp)) + 1e-12)
    db_r = 10.0 * math.log10(float(np.mean(r_bp * r_bp)) + 1e-12)
    return round(db_l - db_r, 2)


def _stream_vad_and_rms100(
    snd_path: Path,
    vad: SileroVAD,
) -> tuple[int, int, float, np.ndarray, np.ndarray, np.ndarray]:
    """Stream any soundfile-readable audio into per-ear 16kHz VAD probabilities + 100ms stereo RMS."""
    win_samples = int(vad.window_size_samples)  # 512 @ 16kHz (32ms)
    probs_l_chunks: list[np.ndarray] = []
    probs_r_chunks: list[np.ndarray] = []
    rms100_chunks: list[np.ndarray] = []

    with sf.SoundFile(str(snd_path), mode="r") as f:
        sr = int(f.samplerate)
        channels = int(f.channels)
        total_sec = len(f) / max(sr, 1)
        hop100 = max(int(round(0.10 * sr)), 1)
        # Align block size cleanly to hop100
        block_frames = max(hop100 * 300, hop100)  # 30s per streaming block

        rem_l = np.zeros(0, dtype=np.float32)
        rem_r = np.zeros(0, dtype=np.float32)
        vad_l = SileroVAD(16000)
        vad_r = SileroVAD(16000)
        vad_l.reset()
        vad_r.reset()

        buf_l_chunk = np.empty(win_samples, dtype=np.float32)
        buf_r_chunk = np.empty(win_samples, dtype=np.float32)
        view_l = memoryview(buf_l_chunk.data)
        view_r = memoryview(buf_r_chunk.data)

        g = math.gcd(16000, sr)
        up, down = 16000 // g, sr // g

        for blk in f.blocks(blocksize=block_frames, dtype="float32", always_2d=True):
            l_raw = blk[:, 0]
            r_raw = blk[:, 1] if blk.shape[1] >= 2 else l_raw

            nw = len(blk) // hop100
            if nw > 0:
                l_w = l_raw[: nw * hop100].reshape(nw, hop100)
                r_w = r_raw[: nw * hop100].reshape(nw, hop100)
                rms_b = np.sqrt(0.5 * (np.mean(l_w * l_w, axis=1) + np.mean(r_w * r_w, axis=1)) + 1e-12)
                rms100_chunks.append(rms_b.astype(np.float32))

            l16 = l_raw if up == down else resample_poly(l_raw, up, down).astype(np.float32)
            r16 = r_raw if up == down else resample_poly(r_raw, up, down).astype(np.float32)
            l16 = np.concatenate([rem_l, np.clip(l16, -1.0, 1.0)])
            r16 = np.concatenate([rem_r, np.clip(r16, -1.0, 1.0)])

            nf = min(len(l16), len(r16)) // win_samples
            rem_l = l16[nf * win_samples :].astype(np.float32)
            rem_r = r16[nf * win_samples :].astype(np.float32)
            if nf == 0:
                continue

            pl = np.empty(nf, dtype=np.float32)
            pr = np.empty(nf, dtype=np.float32)
            for i in range(nf):
                np.copyto(buf_l_chunk, l16[i * win_samples : (i + 1) * win_samples])
                np.copyto(buf_r_chunk, r16[i * win_samples : (i + 1) * win_samples])
                pl[i] = float(vad_l.process(view_l))
                pr[i] = float(vad_r.process(view_r))
            probs_l_chunks.append(pl)
            probs_r_chunks.append(pr)

    p_l = np.concatenate(probs_l_chunks) if probs_l_chunks else np.zeros(0, dtype=np.float32)
    p_r = np.concatenate(probs_r_chunks) if probs_r_chunks else np.zeros(0, dtype=np.float32)
    rms100 = np.concatenate(rms100_chunks) if rms100_chunks else np.zeros(0, dtype=np.float32)
    return sr, channels, total_sec, p_l, p_r, rms100


def _split_long_span_by_rms(rms100: np.ndarray, t0: float, t1: float, min_dur_sec: float = 0.6, max_dur_sec: float = 22.0) -> list[tuple[float, float]]:
    if (t1 - t0) <= max_dur_sec or len(rms100) < 10:
        return [(t0, t1)]
    cuts: list[float] = [t0]
    cur = t0
    while (t1 - cur) > max_dur_sec:
        lo_t = cur + max(min_dur_sec + 1.0, max_dur_sec * 0.45)
        hi_t = min(t1 - min_dur_sec, cur + max_dur_sec - 0.25)
        if hi_t <= lo_t:
            nxt = min(t1, cur + max_dur_sec)
        else:
            w0 = max(0, min(len(rms100) - 1, int(round(lo_t / 0.10))))
            w1 = max(w0 + 1, min(len(rms100), int(round(hi_t / 0.10))))
            best_w = w0 + int(np.argmin(rms100[w0:w1]))
            nxt = (best_w + 0.5) * 0.10
        cuts.append(nxt)
        cur = nxt
    cuts.append(t1)
    out: list[tuple[float, float]] = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b - a > max_dur_sec:
            b = a + max_dur_sec
        if b - a >= min_dur_sec:
            out.append((a, b))
    return out


def _decode_to_temp_wav(src: Path, tmp_dir: Path) -> Path:
    ffmpeg_exe = get_ffmpeg_exe()
    tmp_wav = tmp_dir / f"{hashlib.sha1(str(src).encode('utf-8')).hexdigest()[:12]}.wav"
    cmd = [
        ffmpeg_exe, "-y", "-v", "error", "-i", str(src), "-vn",
        "-ac", "2", "-ar", "44100", "-sample_fmt", "s16", str(tmp_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    if proc.returncode != 0 or not tmp_wav.exists():
        raise RuntimeError(f"FFmpeg 解碼失敗 ({src.name}): {proc.stderr.strip()}")
    return tmp_wav


def transcribe_file(
    src_path: Path,
    out_base: Path,
    model: Any,
    model_meta: dict[str, str],
    language: str = "zh",
    resume: bool = False,
) -> dict[str, Any]:
    """Transcribe one binaural ASMR file into .txt timeline, .srt, .jsonl, and .meta.json."""
    txt_out = out_base.with_suffix(".txt")
    srt_out = out_base.with_suffix(".srt")
    jsonl_out = out_base.with_suffix(".jsonl")
    meta_out = out_base.with_suffix(".meta.json")

    if resume and jsonl_out.exists() and meta_out.exists() and txt_out.exists() and srt_out.exists():
        return json.loads(meta_out.read_text(encoding="utf-8"))

    out_base.parent.mkdir(parents=True, exist_ok=True)
    vad = SileroVAD(16000)
    vad_frame_sec = int(vad.window_size_samples) / 16000.0

    tmp_ctx: tempfile.TemporaryDirectory[str] | None = None
    work_path = src_path
    if src_path.suffix.lower() not in _DIRECT_SF_EXTS:
        tmp_ctx = tempfile.TemporaryDirectory()
        work_path = _decode_to_temp_wav(src_path, Path(tmp_ctx.name))

    try:
        sr, channels, total_sec, p_l, p_r, rms100 = _stream_vad_and_rms100(work_path, vad)
        n_v = min(len(p_l), len(p_r))
        if n_v < 5:
            rows: list[dict[str, Any]] = []
        else:
            p_max = np.maximum(p_l[:n_v], p_r[:n_v])
            spans = _find_speech_segments(
                p_max, frame_sec=vad_frame_sec, total_sec=total_sec,
                vad_thr=0.28, merge_gap_sec=0.55, pad_sec=0.12, min_dur_sec=0.60,
            )
            pieces: list[tuple[float, float]] = []
            for a, b in spans:
                pieces.extend(_split_long_span_by_rms(rms100, a, b, min_dur_sec=0.60, max_dur_sec=22.0))

            sos_bp = butter(2, [150.0, 4000.0], btype="bandpass", fs=sr, output="sos")
            rows = []
            prev_end_sec = 0.0

            with sf.SoundFile(str(work_path), mode="r") as sf_obj:
                total_frames = len(sf_obj)
                for p_idx, (a_sec, b_sec) in enumerate(pieces, start=1):
                    if p_idx == 1 or p_idx % 80 == 0 or p_idx == len(pieces):
                        console.print(f"    [dim]進度 {p_idx}/{len(pieces)} 段 ({_format_mmss(a_sec)} / {_format_mmss(total_sec)})...[/dim]")
                    i0 = max(0, min(total_frames - 1, int(round(a_sec * sr))))
                    i1 = min(total_frames, int(round(b_sec * sr)))
                    if i1 <= i0 + int(0.30 * sr):
                        continue
                    sf_obj.seek(i0)
                    seg_st = sf_obj.read(i1 - i0, dtype="float32", always_2d=True)
                    if seg_st.shape[1] == 1:
                        seg_st = np.repeat(seg_st, 2, axis=1)

                    mono_span, _, _, _ = _isolate_dominant_ear(seg_st, sos_bp)
                    sig_16k = _resample_1d(mono_span, sr, 16000)
                    pk = max(float(np.max(np.abs(sig_16k))), 1e-6)
                    if pk > 0.01:
                        sig_16k = np.clip(sig_16k / pk * 0.70, -1.0, 1.0)

                    segs_iter, _ = model.transcribe(
                        sig_16k,
                        language=language,
                        initial_prompt=_WHISPER_PROMPT_TW,
                        beam_size=5,
                        temperature=0.0,
                        condition_on_previous_text=False,
                        vad_filter=False,
                        repetition_penalty=1.15,
                        no_repeat_ngram_size=3,
                    )
                    segs = list(segs_iter)
                    if not segs:
                        continue

                    for s in segs:
                        raw_txt = str(getattr(s, "text", "") or "").strip()
                        if not raw_txt:
                            continue
                        if any(b in raw_txt for b in _WHISPER_BOILERPLATE) or any(b in raw_txt for b in _BOILERPLATE_EXTRA):
                            continue
                        avg_lp = float(getattr(s, "avg_logprob", -5.0))
                        nsp = float(getattr(s, "no_speech_prob", 1.0))
                        cr = float(getattr(s, "compression_ratio", 1.0))
                        if nsp > 0.72 or avg_lp < -0.95 or cr > 2.0:
                            continue

                        clean_txt = _clean_transcript_text(raw_txt)
                        n_cjk = len(_CJK_RE.findall(clean_txt))
                        if language == "zh":
                            if n_cjk < 1:
                                continue
                            non_punct_len = len(re.sub(r"[\s，。？！、；：…—\-\.,?!「」『』（）()]+", "", clean_txt))
                            if non_punct_len > 0 and (n_cjk / non_punct_len) < 0.65:
                                continue
                        if len(clean_txt) < 1:
                            continue

                        s_loc0 = max(0.0, float(getattr(s, "start", 0.0)))
                        s_loc1 = min((i1 - i0) / max(sr, 1), max(s_loc0 + 0.20, float(getattr(s, "end", (i1 - i0) / sr))))
                        abs_t0 = max(prev_end_sec, min(total_sec, a_sec + s_loc0))
                        abs_t1 = min(total_sec, max(abs_t0 + 0.15, a_sec + s_loc1))

                        j0 = max(0, min(len(seg_st) - 1, int(round(s_loc0 * sr))))
                        j1 = min(len(seg_st), max(j0 + int(0.15 * sr), int(round(s_loc1 * sr))))
                        sub_st = seg_st[j0:j1]
                        if len(sub_st) < int(0.15 * sr):
                            continue

                        mono_sub, ear, _, _ = _isolate_dominant_ear(sub_st, sos_bp)
                        signed_ild = _signed_ild_db(sub_st, sos_bp)
                        mono_24k = _resample_1d(mono_sub, sr, 24000)
                        ac = _compute_whisper_acoustics(mono_24k, sr=24000)

                        gap_before = max(0.0, round(abs_t0 - prev_end_sec, 3))
                        dur = round(abs_t1 - abs_t0, 3)
                        if rows:
                            rows[-1]["gap_after_sec"] = gap_before

                        rows.append({
                            "utt_id": len(rows) + 1,
                            "source_file": src_path.name,
                            "source_stem": src_path.stem,
                            "source_folder": src_path.parent.name,
                            "start_sec": round(abs_t0, 3),
                            "end_sec": round(abs_t1, 3),
                            "duration_sec": dur,
                            "gap_before_sec": gap_before,
                            "gap_after_sec": max(0.0, round(total_sec - abs_t1, 3)),
                            "ear": "C" if channels < 2 else ear,
                            "ild_db": 0.0 if channels < 2 else signed_ild,
                            "text": clean_txt,
                            "cjk_chars": n_cjk,
                            "avg_logprob": round(avg_lp, 4),
                            "no_speech_prob": round(nsp, 4),
                            "voicing_ratio": ac["voicing_ratio"],
                            "breath_air_db": ac["breath_air_db"],
                            "noise_floor_db": ac["noise_floor_db"],
                        })
                        prev_end_sec = abs_t1
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    speech_sec = sum(r["duration_sec"] for r in rows)
    gap_sec = max(0.0, total_sec - speech_sec)
    speech_pct = round(100.0 * speech_sec / max(total_sec, 1e-6), 2)
    cjk_counts = [r["cjk_chars"] for r in rows]
    gaps = [r["gap_before_sec"] for r in rows[1:]]
    meta = {
        "source_file": str(src_path),
        "source_name": src_path.name,
        "source_folder": src_path.parent.name,
        "duration_sec": round(total_sec, 2),
        "speech_sec": round(speech_sec, 2),
        "non_speech_sec": round(gap_sec, 2),
        "speech_ratio_pct": speech_pct,
        "non_speech_ratio_pct": round(100.0 - speech_pct, 2),
        "utterance_count": len(rows),
        "median_cjk_chars": round(float(np.median(cjk_counts)), 1) if cjk_counts else 0.0,
        "median_gap_sec": round(float(np.median(gaps)), 2) if gaps else 0.0,
        "whisper_backend": model_meta,
    }

    # Write structured outputs
    jsonl_out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    meta_out.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    srt_lines: list[str] = []
    txt_lines: list[str] = [
        f"# 檔案：{src_path.name}",
        f"# 總長：{_format_mmss(total_sec)} ({total_sec:.1f}s) | 說話佔比：{speech_pct:.1f}% ({speech_sec:.1f}s) | 留白/動作：{100.0 - speech_pct:.1f}% ({gap_sec:.1f}s)",
        f"# 句數：{len(rows)} | 中位句長：{meta['median_cjk_chars']:.1f} 字 | 中位句間留白：{meta['median_gap_sec']:.2f}s",
        "=" * 78,
    ]
    for idx_r, r in enumerate(rows, start=1):
        srt_lines.append(
            f"{idx_r}\n{_format_srt_time(r['start_sec'])} --> {_format_srt_time(r['end_sec'])}\n[{r['ear']}] {r['text']}\n"
        )
        if r["gap_before_sec"] >= 1.5:
            txt_lines.append(f"--- [留白/動作 {r['gap_before_sec']:.1f}s] ---")
        txt_lines.append(
            f"[{_format_mmss(r['start_sec'])} - {_format_mmss(r['end_sec'])}] "
            f"[{r['ear']} | {r['ild_db']:+5.1f}dB] {r['text']}"
        )
    if rows and rows[-1]["gap_after_sec"] >= 1.5:
        txt_lines.append(f"--- [尾奏留白/動作 {rows[-1]['gap_after_sec']:.1f}s] ---")

    srt_out.write_text("\n".join(srt_lines), encoding="utf-8")
    txt_out.write_text("\n".join(txt_lines) + "\n", encoding="utf-8")
    return meta


def analyze_transcript_dir(out_dir: Path) -> dict[str, Any]:
    """Aggregate all transcribed .jsonl + .meta.json files into style profile statistics & reference pool."""
    jsonl_files = sorted(out_dir.rglob("*.jsonl"))
    all_rows: list[dict[str, Any]] = []
    file_metas: list[dict[str, Any]] = []

    for jf in jsonl_files:
        mf = jf.with_suffix(".meta.json")
        if mf.exists():
            file_metas.append(json.loads(mf.read_text(encoding="utf-8")))
        for line in jf.read_text(encoding="utf-8").splitlines():
            if line.strip():
                all_rows.append(json.loads(line))

    if not all_rows:
        raise RuntimeError(f"找不到任何轉錄結果 (.jsonl)：{out_dir}")

    total_dur = sum(float(m.get("duration_sec", 0.0)) for m in file_metas) or sum(r["duration_sec"] + r["gap_before_sec"] for r in all_rows)
    total_speech = sum(float(r["duration_sec"]) for r in all_rows)
    speech_pct = round(100.0 * total_speech / max(total_dur, 1e-6), 2)

    durs = np.array([r["duration_sec"] for r in all_rows], dtype=np.float64)
    cjks = np.array([r["cjk_chars"] for r in all_rows], dtype=np.float64)

    # Collect genuine intra-file gaps across utterances
    gaps: list[float] = []
    ear_switches = 0
    dwell_runs: list[float] = []
    by_stem: dict[str, list[dict[str, Any]]] = {}
    for r in all_rows:
        by_stem.setdefault(r.get("source_stem", r["source_file"]), []).append(r)

    for stem_rows in by_stem.values():
        stem_rows.sort(key=lambda x: x["start_sec"])
        cur_ear = None
        run_start = 0.0
        for idx, r in enumerate(stem_rows):
            if idx > 0:
                gaps.append(float(r["gap_before_sec"]))
            if r["ear"] in ("L", "R"):
                if cur_ear is None:
                    cur_ear = r["ear"]
                    run_start = float(r["start_sec"])
                elif r["ear"] != cur_ear:
                    ear_switches += 1
                    dwell_runs.append(max(0.5, float(r["start_sec"]) - run_start))
                    cur_ear = r["ear"]
                    run_start = float(r["start_sec"])
        if cur_ear is not None and stem_rows:
            dwell_runs.append(max(0.5, float(stem_rows[-1]["end_sec"]) - run_start))

    gaps_arr = np.array(gaps, dtype=np.float64) if gaps else np.zeros(1, dtype=np.float64)
    dwell_arr = np.array(dwell_runs, dtype=np.float64) if dwell_runs else np.zeros(1, dtype=np.float64)

    # Authentic Taiwanese clause-final modal particle frequency per 100 CJK chars
    total_cjk_chars = int(np.sum(cjks))
    particle_counts: dict[str, int] = {}
    for p in sorted(set(MODAL_PARTICLES_FOR_DENSITY)):
        cnt = sum(len(re.findall(rf"{re.escape(p)}(?=[，。？！、…～~\s]|$)", r["text"])) for r in all_rows)
        particle_counts[p] = cnt
    total_particles = sum(particle_counts.values())
    particle_rates_per_100 = {p: round(100.0 * c / max(total_cjk_chars, 1), 3) for p, c in sorted(particle_counts.items(), key=lambda kv: -kv[1])}

    # Short intimate phrases (2-8 chars) frequency
    short_counts: dict[str, int] = {}
    for r in all_rows:
        if 2 <= int(r["cjk_chars"]) <= 8:
            t = r["text"].strip("，。？！… ")
            if t:
                short_counts[t] = short_counts.get(t, 0) + 1
    top_short = [{"text": k, "count": v} for k, v in sorted(short_counts.items(), key=lambda kv: -kv[1])[:40]]

    # Top whisper-friendly candidate references per source folder
    refs_by_folder: dict[str, list[dict[str, Any]]] = {}
    has_ascii = re.compile(r"[A-Za-z0-9]")
    for r in all_rows:
        if 3.5 <= r["duration_sec"] <= 8.2 and r["noise_floor_db"] <= -45.0 and r["voicing_ratio"] <= 0.65 and r["avg_logprob"] >= -0.45 and not has_ascii.search(r["text"]):
            refs_by_folder.setdefault(r.get("source_folder", "root"), []).append({
                "source_file": r["source_file"],
                "start_sec": r["start_sec"],
                "end_sec": r["end_sec"],
                "duration_sec": r["duration_sec"],
                "ear": r["ear"],
                "voicing_ratio": r["voicing_ratio"],
                "breath_air_db": r["breath_air_db"],
                "noise_floor_db": r["noise_floor_db"],
                "avg_logprob": r["avg_logprob"],
                "text": r["text"],
            })
    for folder, cand_list in refs_by_folder.items():
        cand_list.sort(key=lambda x: (-x["breath_air_db"], x["voicing_ratio"], x["noise_floor_db"]))
        refs_by_folder[folder] = cand_list[:25]

    profile = {
        "files_count": len(file_metas) or len(by_stem),
        "total_duration_sec": round(total_dur, 2),
        "total_duration_min": round(total_dur / 60.0, 2),
        "total_speech_sec": round(total_speech, 2),
        "speech_ratio_pct": speech_pct,
        "non_speech_ratio_pct": round(100.0 - speech_pct, 2),
        "utterance_count": len(all_rows),
        "total_cjk_chars": total_cjk_chars,
        "utterance_duration_sec_quantiles": {q: round(float(np.percentile(durs, p)), 2) for q, p in (("p25", 25), ("p50", 50), ("p75", 75), ("p90", 90))},
        "utterance_cjk_quantiles": {q: round(float(np.percentile(cjks, p)), 1) for q, p in (("p25", 25), ("p50", 50), ("p75", 75), ("p90", 90))},
        "inter_utterance_gap_sec_quantiles": {q: round(float(np.percentile(gaps_arr, p)), 2) for q, p in (("p25", 25), ("p50", 50), ("p75", 75), ("p90", 90))},
        "gap_share_ge_3s_pct": round(float(np.mean(gaps_arr >= 3.0)) * 100.0, 2),
        "gap_share_ge_6s_pct": round(float(np.mean(gaps_arr >= 6.0)) * 100.0, 2),
        "gap_share_ge_10s_pct": round(float(np.mean(gaps_arr >= 10.0)) * 100.0, 2),
        "ear_switches_per_min": round(ear_switches / max(total_dur / 60.0, 1e-6), 2),
        "median_ear_dwell_sec": round(float(np.median(dwell_arr)), 2),
        "modal_particle_total_per_100_cjk": round(100.0 * total_particles / max(total_cjk_chars, 1), 3),
        "modal_particle_rates_per_100_cjk": particle_rates_per_100,
        "top_short_phrases": top_short,
        "per_file_summary": sorted(file_metas, key=lambda x: x.get("source_name", "")),
        "whisper_ref_candidates_by_folder": refs_by_folder,
    }
    (out_dir / "_style_profile.json").write_text(json.dumps(profile, indent=2, ensure_ascii=False), encoding="utf-8")

    tbl = Table(title=f"台V ASMR 真實節奏與台本統計（共 {profile['files_count']} 檔 / {profile['total_duration_min']:.1f} 分鐘）")
    tbl.add_column("檔案名稱", style="cyan", max_width=44)
    tbl.add_column("時長(分)", justify="right")
    tbl.add_column("說話佔比%", justify="right")
    tbl.add_column("留白佔比%", justify="right")
    tbl.add_column("句數", justify="right")
    tbl.add_column("中位字數", justify="right")
    tbl.add_column("中位留白(s)", justify="right")
    for m in profile["per_file_summary"]:
        tbl.add_row(
            m["source_name"][:44],
            f"{m['duration_sec']/60.0:.1f}",
            f"{m['speech_ratio_pct']:.1f}%",
            f"{m['non_speech_ratio_pct']:.1f}%",
            str(m["utterance_count"]),
            f"{m['median_cjk_chars']:.1f}",
            f"{m['median_gap_sec']:.2f}",
        )
    console.print(tbl)
    console.print(
        f"[bold green]總體分布：[/bold green]說話 {speech_pct:.1f}% vs 留白/動作 {100.0 - speech_pct:.1f}% | "
        f"中位句長 {profile['utterance_cjk_quantiles']['p50']} 字 ({profile['utterance_duration_sec_quantiles']['p50']}s) | "
        f"中位留白 {profile['inter_utterance_gap_sec_quantiles']['p50']}s | "
        f"句末語助詞密度 {profile['modal_particle_total_per_100_cjk']:.2f}/100字"
    )
    return profile


def _collect_inputs(inputs: list[str]) -> list[tuple[Path, Path]]:
    """Expand --input files/directories into (src_file, rel_out_base_stem) pairs."""
    pairs: list[tuple[Path, Path]] = []
    seen: set[Path] = set()
    for raw in inputs:
        p = Path(raw).resolve()
        if not p.exists():
            raise FileNotFoundError(f"找不到輸入路徑：{raw}")
        if p.is_file():
            if p not in seen and p.suffix.lower() in SUPPORTED_MEDIA_EXTS:
                seen.add(p)
                pairs.append((p, Path(p.parent.name) / p.stem))
        else:
            for f in sorted(p.rglob("*")):
                if not f.is_file() or f.suffix.lower() not in SUPPORTED_MEDIA_EXTS:
                    continue
                rf = f.resolve()
                if rf in seen:
                    continue
                seen.add(rf)
                rel = rf.relative_to(p)
                if len(rel.parts) == 1:
                    rel_stem = Path(p.name) / rf.stem
                else:
                    rel_stem = rel.with_suffix("")
                pairs.append((rf, rel_stem))
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description="獨立雙耳 ASMR 音檔轉時間軸台本與節奏統計工具")
    parser.add_argument("--input", action="append", default=[], help="輸入音檔／影片或資料夾路徑（可重複指定）")
    parser.add_argument("--out-dir", default="data/transcripts", help="輸出資料夾（預設 data/transcripts）")
    parser.add_argument("--model", default="large-v3-turbo", help="faster-whisper 模型名稱")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="推論裝置")
    parser.add_argument("--compute-type", default="auto", help="量化精確度（如 int8, int8_float16, auto）")
    parser.add_argument("--language", default="zh", help="目標語言代碼")
    parser.add_argument("--resume", action="store_true", help="跳過已完成轉錄的檔案")
    parser.add_argument("--analyze", action="store_true", help="轉錄完成後彙整 _style_profile.json 風格統計")
    parser.add_argument("--analyze-only", action="store_true", help="僅彙整既有 data/transcripts 下所有 .jsonl 結果")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.analyze_only:
        analyze_transcript_dir(out_dir)
        return

    if not args.input:
        raise SystemExit("請指定至少一個 --input 或使用 --analyze-only。")

    items = _collect_inputs(args.input)
    if not items:
        raise SystemExit("輸入路徑中找不到支援的音訊或影片檔案。")

    pending_check = [
        (src, out_dir / rel_stem)
        for src, rel_stem in items
        if not (args.resume and (out_dir / rel_stem).with_suffix(".jsonl").exists() and (out_dir / rel_stem).with_suffix(".meta.json").exists())
    ]

    if pending_check:
        model, model_meta = load_whisper_model(args.model, device=args.device, compute_type=args.compute_type)
        for idx, (src, rel_stem) in enumerate(items, start=1):
            out_base = out_dir / rel_stem
            console.print(f"[{idx}/{len(items)}] 轉錄 {src.name}...")
            meta = transcribe_file(src, out_base, model=model, model_meta=model_meta, language=args.language, resume=args.resume)
            console.print(
                f"  -> {meta['utterance_count']} 句 | 說話 {meta['speech_ratio_pct']:.1f}% | "
                f"中位 {meta['median_cjk_chars']:.1f} 字 / 留白 {meta['median_gap_sec']:.2f}s"
            )
    else:
        console.print(f"[green]所有 {len(items)} 個檔案皆已存在轉錄結果 (--resume 跳過)。[/green]")

    if args.analyze or args.analyze_only:
        analyze_transcript_dir(out_dir)


if __name__ == "__main__":
    main()
