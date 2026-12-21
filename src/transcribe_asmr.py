"""High-accuracy multilingual binaural ASMR transcriber with isolated per-language databases."""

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
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from dotenv import load_dotenv
from opencc import OpenCC
from rich.console import Console
from rich.table import Table
from scipy.signal import butter, resample_poly, sosfilt, sosfiltfilt
from scipy.ndimage import uniform_filter1d

from .build_tw_whisper_dataset import _compute_whisper_acoustics, _resample_1d
from .config_loader import get_ffmpeg_exe
from .speech_filter import _WHISPER_BOILERPLATE
from .tw_g2p import MODAL_PARTICLES_FOR_DENSITY

console = Console()

SUPPORTED_LANGUAGES: tuple[str, ...] = ("zh", "ja", "ko", "en")
SUPPORTED_MEDIA_EXTS: set[str] = {
    ".flac", ".wav", ".ogg", ".opus", ".mp3", ".m4a", ".aac", ".wma",
    ".mp4", ".mkv", ".mov", ".webm",
}
_DIRECT_SF_EXTS: set[str] = {".flac", ".wav", ".ogg"}
_S2TW = OpenCC("s2tw")


@dataclass(frozen=True)
class LanguageConfig:
    code: str
    initial_prompt: str
    prompt_leak_phrases: tuple[str, ...]
    boilerplate: tuple[str, ...]
    use_opencc_s2tw: bool
    valid_char_re: re.Pattern[str]
    strip_noise_re: re.Pattern[str]


_COMMON_SYMBOLS = r"♡♥♪♫★☆※◆◇●○◎■□▲△▼▽﹏﹌＿ˉ"

LANG_CONFIGS: dict[str, LanguageConfig] = {
    "zh": LanguageConfig(
        code="zh",
        initial_prompt=(
            "以下為親密近距離繁體中文對話與耳語，請完整保留自然語氣詞與短句標點。"
        ),
        prompt_leak_phrases=(
            "以下為親密近距離",
            "繁體中文對話",
            "短句標點",
            "自然語氣詞",
            "台灣繁體中文耳語",
            "保留自然停頓",
            "以下是台灣繁體中文",
        ),
        boilerplate=(
            "字幕", "請不吝點讚", "訂閱", "小鈴鐺", "謝謝收看", "感謝收看", "謝謝大家的收看",
            "點贊", "轉發", "投幣", "請幫忙點讚", "歡迎訂閱", "優優獨播劇場",
            "初音ミク", "作詞", "作曲", "編曲", "明鏡與點點", "中文字幕",
            "謝謝觀看", "感謝觀看", "字幕提供", "Amara",
        ),
        use_opencc_s2tw=True,
        valid_char_re=re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]"),
        strip_noise_re=re.compile(rf"[{_COMMON_SYMBOLS}]+"),
    ),
    "ja": LanguageConfig(
        code="ja",
        initial_prompt=(
            "以下は近距離バイノーラルのささやき音声です。自然な日本語で正確に書き起こしてください。"
        ),
        prompt_leak_phrases=(
            "以下は近距離バイノーラルのささやき音声です",
            "自然な日本語で正確に書き起こしてください",
        ),
        boilerplate=(
            "ご視聴ありがとう", "チャンネル登録", "高評価", "字幕作成",
            "最後までご視聴", "字幕提供", "Amara", "おやすみなさいませ。",
            "作詞", "作曲", "編曲",
        ),
        use_opencc_s2tw=False,
        valid_char_re=re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]"),
        strip_noise_re=re.compile(rf"[{_COMMON_SYMBOLS}]+"),
    ),
    "ko": LanguageConfig(
        code="ko",
        initial_prompt=(
            "다음은 가까운 바이노럴 속삭임 음성입니다. 자연스러운 한국어로 정확하게 받아쓰세요."
        ),
        prompt_leak_phrases=(
            "다음은 가까운 바이노럴 속삭임 음성입니다",
            "자연스러운 한국어로 정확하게 받아쓰세요",
        ),
        boilerplate=(
            "시청해 주셔서 감사합니다", "구독과 좋아요", "한글자막",
            "자막 제공", "MBC 뉴스", "Amara",
        ),
        use_opencc_s2tw=False,
        valid_char_re=re.compile(r"[\uac00-\ud7af\u1100-\u11ff\u3130-\u318f]"),
        strip_noise_re=re.compile(rf"[{_COMMON_SYMBOLS}]+"),
    ),
    "en": LanguageConfig(
        code="en",
        initial_prompt=(
            "Close-mic whispered binaural dialogue. Transcribe naturally with accurate punctuation."
        ),
        prompt_leak_phrases=(
            "Close-mic whispered binaural dialogue",
            "Transcribe naturally with accurate punctuation",
        ),
        boilerplate=(
            "thanks for watching", "thank you for watching", "subscribe",
            "like and subscribe", "amara.org", "subtitles by", "captioned by",
        ),
        use_opencc_s2tw=False,
        valid_char_re=re.compile(r"[A-Za-z]"),
        strip_noise_re=re.compile(rf"[{_COMMON_SYMBOLS}]+"),
    ),
}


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
    # Prevent "large-v3" from accidentally matching "large-v3-turbo"
    exact_repo = f"faster-whisper-{key}"
    for hub in hub_dirs:
        if not hub.is_dir():
            continue
        for repo_dir in sorted(hub.glob("models--*")):
            rn = repo_dir.name.lower()
            if exact_repo not in rn and not rn.endswith(f"--{key}"):
                continue
            if key == "large-v3" and "turbo" in rn:
                continue
            for mb in sorted(
                repo_dir.glob("snapshots/*/model.bin"),
                key=lambda x: x.stat().st_mtime,
                reverse=True,
            ):
                try:
                    if mb.stat().st_size > 100 * 1024 * 1024 and (mb.parent / "config.json").exists():
                        return mb.parent
                except OSError:
                    continue
    return None


def load_whisper_model(
    model_name: str = "large-v3",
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
            attempts.append((model_name, "cuda", "int8"))
            if model_name != "large-v3-turbo":
                attempts.append(("large-v3-turbo", "cuda", "int8"))
            attempts.extend([("medium", "cuda", "int8"), ("small", "cuda", "int8")])
        attempts.append((model_name, "cpu", "int8"))
    elif device == "cuda":
        ct = "int8" if compute_type == "auto" else compute_type
        attempts = [(model_name, "cuda", ct)]
        if model_name != "large-v3-turbo":
            attempts.append(("large-v3-turbo", "cuda", ct))
        attempts.extend([("medium", "cuda", ct), ("small", "cuda", ct)])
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


def _clean_text_for_lang(raw: str, cfg: LanguageConfig) -> str:
    txt = unicodedata.normalize("NFKC", (raw or "").strip())
    if cfg.use_opencc_s2tw:
        txt = _S2TW.convert(txt)
    if cfg.code in ("zh", "ja"):
        txt = txt.replace("~", "，").replace("～", "，").replace("...", "……").replace("…", "……")
        txt = txt.replace(",", "，").replace("!", "！").replace("?", "？").replace(";", "，")
        while "…………" in txt:
            txt = txt.replace("…………", "……")
    elif cfg.code == "ko":
        txt = txt.replace("...", "…")
    txt = cfg.strip_noise_re.sub("", txt).replace("\ufffd", "")
    txt = re.sub(r"\s+", " ", txt).strip()
    # Collapse pathological character/phrase loops (5+ repeats) while keeping natural laughter like 哈哈哈
    txt = re.sub(r"(.)\1{4,}", r"\1\1", txt)
    txt = re.sub(r"(.{2,6}?)\1{3,}", r"\1\1", txt)
    return txt.strip(" ，,。")


def _norm_for_compare(txt: str, lang: str) -> str:
    t = txt.lower()
    if lang == "en":
        return re.sub(r"[^a-z0-9]+", "", t)
    return re.sub(r"[\s\W_]+", "", t)


def _is_boilerplate_or_leak(txt: str, cfg: LanguageConfig) -> bool:
    low = txt.lower()
    for bp in (*cfg.boilerplate, *_WHISPER_BOILERPLATE):
        if bp.lower() in low:
            return True
    norm_txt = _norm_for_compare(txt, cfg.code)
    if not norm_txt:
        return True
    for leak in cfg.prompt_leak_phrases:
        norm_leak = _norm_for_compare(leak, cfg.code)
        if norm_leak and (norm_leak in norm_txt or (len(norm_txt) >= 6 and norm_txt in norm_leak)):
            return True
    return False


def _has_excessive_repetition(txt: str, lang: str) -> bool:
    norm = _norm_for_compare(txt, lang)
    if len(norm) >= 12 and len(set(norm)) <= 2:
        return True
    if len(norm) >= 24:
        # Check repeated 2..6 char n-gram >= 5 times
        for n in (2, 3, 4, 5):
            if len(norm) >= n * 5:
                counts: dict[str, int] = {}
                for i in range(0, len(norm) - n + 1):
                    g = norm[i : i + n]
                    counts[g] = counts.get(g, 0) + 1
                    if counts[g] >= 5:
                        return True
    return False


def _count_units(txt: str, cfg: LanguageConfig) -> int:
    if cfg.code == "en":
        return len(re.findall(r"[A-Za-z0-9']+", txt))
    return len(cfg.valid_char_re.findall(txt))


def _condition_for_whisper(mono_16k: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Apply 75Hz HPF + speech-band-gated upward AGC (max +14 dB) while keeping silences quiet."""
    if len(mono_16k) < 128:
        return mono_16k.astype(np.float32)

    x = mono_16k.astype(np.float64, copy=False)
    sos_hp = butter(2, 75.0, btype="highpass", fs=sr, output="sos")
    x = sosfiltfilt(sos_hp, x)

    # Measure speech-band (200-4000 Hz) energy so low cloth/massage rubs aren't boosted into fake speech
    sos_sp = butter(2, [200.0, min(4000.0, sr * 0.45)], btype="bandpass", fs=sr, output="sos")
    x_sp = sosfiltfilt(sos_sp, x)

    hop = max(int(round(0.05 * sr)), 1)
    n_win = max(1, len(x_sp) // hop)
    padded = x_sp[: n_win * hop].reshape(n_win, hop)
    env_rms = np.sqrt(np.mean(padded * padded, axis=1) + 1e-12)
    env_db = 20.0 * np.log10(env_rms + 1e-12)

    floor_db = float(np.percentile(env_db, 10))
    # Only boost clear vocal/whisper activity; attenuate deep silence smoothly by -12 dB
    boost_low = max(-46.0, floor_db + 8.0)
    boost_high = boost_low + 8.0
    boost_act = np.clip((env_db - boost_low) / max(boost_high - boost_low, 1.0), 0.0, 1.0)

    sil_gate = max(-54.0, floor_db + 3.0)
    sil_mask = np.clip((sil_gate - env_db) / 6.0, 0.0, 1.0)

    target_db = -23.0
    raw_gain_db = np.clip(target_db - env_db, -6.0, 14.0)
    desired_gain_db = raw_gain_db * boost_act - 12.0 * sil_mask
    desired_gain_db = uniform_filter1d(desired_gain_db, size=7, mode="nearest")

    centers = (np.arange(n_win, dtype=np.float64) + 0.5) * hop
    gain_lin = 10.0 ** (np.interp(np.arange(len(x), dtype=np.float64), centers, desired_gain_db) / 20.0)
    y = x * gain_lin
    y = 0.88 * np.tanh(y / 0.88)
    return y.astype(np.float32)


def _plan_context_windows(
    stereo_raw: np.ndarray,
    sr: int,
    max_window_sec: float = 45.0,
    min_silence_sec: float = 1.8,
    pad_sec: float = 0.65,
    overlap_sec: float = 3.5,
) -> list[tuple[float, float]]:
    """Split audio at true deep-silence boundaries into 25-45s context windows to prevent drift."""
    n_samples = len(stereo_raw)
    total_sec = n_samples / max(sr, 1)
    if total_sec <= max_window_sec:
        return [(0.0, total_sec)]

    if sr > 16000:
        g = math.gcd(16000, sr)
        low_l = resample_poly(stereo_raw[:, 0], 16000 // g, sr // g).astype(np.float32)
        low_r = resample_poly(stereo_raw[:, 1], 16000 // g, sr // g).astype(np.float32) if stereo_raw.shape[1] >= 2 else low_l
        fs_e = 16000
    else:
        low_l = stereo_raw[:, 0].astype(np.float32)
        low_r = stereo_raw[:, 1].astype(np.float32) if stereo_raw.shape[1] >= 2 else low_l
        fs_e = sr

    sos_bp = butter(2, [180.0, min(5500.0, fs_e * 0.45)], btype="bandpass", fs=fs_e, output="sos")
    bl = sosfilt(sos_bp, low_l)
    br = sosfilt(sos_bp, low_r)

    hop_sec = 0.10
    hop = max(int(round(hop_sec * fs_e)), 1)
    n_win = min(len(bl), len(br)) // hop
    if n_win < 20:
        return [(0.0, total_sec)]

    rms_l = np.sqrt(np.mean(bl[: n_win * hop].reshape(n_win, hop) ** 2, axis=1) + 1e-12)
    rms_r = np.sqrt(np.mean(br[: n_win * hop].reshape(n_win, hop) ** 2, axis=1) + 1e-12)
    db = 20.0 * np.log10(np.maximum(rms_l, rms_r) + 1e-12)

    floor_db = float(np.percentile(db, 10))
    sil_thr = max(-48.0, floor_db + 6.0)
    is_sil = db < sil_thr

    # Find contiguous deep-silence stretches >= min_silence_sec
    min_sil_w = int(round(min_silence_sec / hop_sec))
    cuts: list[float] = [0.0]
    i = 0
    while i < n_win:
        if not is_sil[i]:
            i += 1
            continue
        j = i
        while j < n_win and is_sil[j]:
            j += 1
        if (j - i) >= min_sil_w:
            mid_sec = 0.5 * (i + j) * hop_sec
            cuts.append(mid_sec)
        i = j
    cuts.append(total_sec)

    # Greedily merge segments between deep silences up to max_window_sec
    raw_spans: list[tuple[float, float]] = []
    cur_s = cuts[0]
    cur_e = cuts[1]
    for nxt_e in cuts[2:]:
        if (nxt_e - cur_s) <= max_window_sec:
            cur_e = nxt_e
        else:
            raw_spans.append((cur_s, cur_e))
            cur_s = cur_e
            cur_e = nxt_e
    raw_spans.append((cur_s, cur_e))

    # Split any single span longer than max_window_sec at local energy minima with overlap
    final_wins: list[tuple[float, float]] = []
    for s0, s1 in raw_spans:
        span_len = s1 - s0
        if span_len <= max_window_sec:
            t0 = max(0.0, s0 - (pad_sec if s0 > 0 else 0.0))
            t1 = min(total_sec, s1 + (pad_sec if s1 < total_sec else 0.0))
            final_wins.append((t0, t1))
            continue

        pos = s0
        while pos < s1 - 1.0:
            if (s1 - pos) <= max_window_sec:
                final_wins.append((max(0.0, pos - overlap_sec * 0.5 if pos > s0 else pos), min(total_sec, s1)))
                break
            target_end = pos + max_window_sec
            w0 = max(0, int((target_end - 3.5) / hop_sec))
            w1 = min(n_win - 1, int((target_end + 3.5) / hop_sec))
            best_w = int(w0 + np.argmin(db[w0 : w1 + 1])) if w1 > w0 else int(target_end / hop_sec)
            cut_t = min(s1, max(pos + 20.0, best_w * hop_sec))
            final_wins.append((max(0.0, pos - (overlap_sec * 0.5 if pos > s0 else 0.0)), min(total_sec, cut_t + overlap_sec * 0.5)))
            pos = cut_t
    return final_wins


def _detect_and_strip_cross_seg_loops(segs: list[dict[str, Any]], lang: str) -> tuple[list[dict[str, Any]], bool]:
    """Detect repeated identical or prefix+suffix hallucination runs across consecutive segments."""
    if len(segs) < 3:
        return segs, False
    drop_idx: set[int] = set()
    had_loop = False
    i = 0
    while i < len(segs):
        ni = _norm_for_compare(segs[i]["text"], lang)
        # Check exact repeats OR shared >=2-char prefix + >=2-char suffix within 18s (e.g. "在芳X的過程")
        run = [i]
        j = i + 1
        while j < len(segs) and (segs[j]["start_sec"] - segs[run[-1]]["end_sec"]) <= 10.0 and (segs[j]["end_sec"] - segs[i]["start_sec"]) <= 35.0:
            nj = _norm_for_compare(segs[j]["text"], lang)
            same_exact = bool(ni and nj and ni == nj)
            same_skel = (
                len(ni) >= 5 and len(nj) >= 5
                and (
                    (ni[:2] == nj[:2] and ni[-2:] == nj[-2:])
                    or (ni[:2] == nj[:2] and SequenceMatcher(None, ni, nj).ratio() >= 0.45)
                    or SequenceMatcher(None, ni, nj).ratio() >= 0.72
                )
            )
            if same_exact or same_skel:
                run.append(j)
                j += 1
            else:
                break
        if len(run) >= 3:
            had_loop = True
            # Drop the hallucinated tail (keep first only if exact duplicate of real line, drop all if skeleton drift)
            exact_all = len({_norm_for_compare(segs[k]["text"], lang) for k in run}) == 1
            start_drop = 1 if exact_all else 0
            for k in run[start_drop:]:
                drop_idx.add(k)
            i = run[-1] + 1
        else:
            i += 1
    return [s for idx, s in enumerate(segs) if idx not in drop_idx], had_loop


def _char_containment(short_norm: str, long_norm: str) -> float:
    if not short_norm:
        return 1.0
    if short_norm in long_norm:
        return 1.0
    sm = SequenceMatcher(None, short_norm, long_norm)
    matched = sum(b.size for b in sm.get_matching_blocks())
    return matched / max(len(short_norm), 1)


def _decode_window_single_channel(
    model: Any,
    sig_cond_16k: np.ndarray,
    sig_raw_16k: np.ndarray,
    raw_floor_db: float,
    win_start_sec: float,
    cfg: LanguageConfig,
    channel_tag: str,
    include_words: bool = False,
) -> list[dict[str, Any]]:
    """Decode one conditioned mono channel window with physical energy gating and anti-loop retry."""
    sos_raw_bp = butter(2, [180.0, min(5500.0, 16000 * 0.45)], btype="bandpass", fs=16000, output="sos")
    raw_bp = sosfilt(sos_raw_bp, sig_raw_16k.astype(np.float64, copy=False))
    raw_gate_db = max(-54.0, raw_floor_db + 4.0)

    def _run(cond_prev: bool) -> list[Any]:
        segs_it, _ = model.transcribe(
            sig_cond_16k,
            language=cfg.code,
            initial_prompt=cfg.initial_prompt,
            task="transcribe",
            beam_size=5,
            best_of=5,
            temperature=(0.0, 0.2, 0.4, 0.6),
            condition_on_previous_text=cond_prev,
            word_timestamps=True,
            vad_filter=False,
            hallucination_silence_threshold=1.2,
            repetition_penalty=1.12,
            no_repeat_ngram_size=4,
            compression_ratio_threshold=2.2,
            log_prob_threshold=-1.45,
            no_speech_threshold=0.88,
        )
        return list(segs_it)

    def _filter_segs(segs: list[Any]) -> tuple[list[dict[str, Any]], int, bool]:
        kept: list[dict[str, Any]] = []
        tot_units = 0
        had_loop = False
        for seg in segs:
            txt_raw = str(getattr(seg, "text", "") or "")
            avg_lp = float(getattr(seg, "avg_logprob", -2.0))
            nsp = float(getattr(seg, "no_speech_prob", 0.0))
            cr = float(getattr(seg, "compression_ratio", 1.0))

            if cr > 2.20:
                had_loop = True
                continue
            if nsp > 0.88 and avg_lp < -1.45:
                continue

            clean_txt = _clean_text_for_lang(txt_raw, cfg)
            if not clean_txt or _is_boilerplate_or_leak(clean_txt, cfg):
                continue
            if _has_excessive_repetition(clean_txt, cfg.code):
                had_loop = True
                continue

            n_units = _count_units(clean_txt, cfg)
            if n_units == 0:
                continue

            t0 = max(0.0, float(getattr(seg, "start", 0.0)))
            t1 = max(t0 + 0.08, float(getattr(seg, "end", t0 + 0.08)))
            words_payload: list[dict[str, Any]] = []
            ws = getattr(seg, "words", None) or []
            if ws:
                w_starts = [float(w.start) for w in ws if getattr(w, "start", None) is not None]
                w_ends = [float(w.end) for w in ws if getattr(w, "end", None) is not None]
                if w_starts and w_ends:
                    t0 = max(0.0, min(w_starts) - 0.04)
                    t1 = max(t0 + 0.08, max(w_ends) + 0.05)
                if include_words:
                    words_payload = [
                        {
                            "start": round(win_start_sec + float(w.start), 3),
                            "end": round(win_start_sec + float(w.end), 3),
                            "word": _clean_text_for_lang(str(w.word), cfg) if cfg.use_opencc_s2tw else str(w.word).strip(),
                            "prob": round(float(getattr(w, "probability", 1.0)), 3),
                        }
                        for w in ws
                    ]

            # Physical raw-energy gate: kills silence hallucinations with zero risk to real whispers
            ri0 = max(0, min(len(raw_bp) - 1, int(round(t0 * 16000))))
            ri1 = max(ri0 + 1, min(len(raw_bp), int(round(t1 * 16000))))
            seg_bp = raw_bp[ri0:ri1]
            raw_rms_db = 20.0 * math.log10(math.sqrt(float(np.mean(seg_bp * seg_bp)) + 1e-12) + 1e-12)
            # Also check 90th-percentile 50ms frame energy so brief crisp words inside padded spans survive
            hop50 = 800
            if len(seg_bp) >= hop50 * 2:
                nw = len(seg_bp) // hop50
                f_db = 20.0 * np.log10(np.sqrt(np.mean(seg_bp[: nw * hop50].reshape(nw, hop50) ** 2, axis=1) + 1e-12) + 1e-12)
                raw_p90_db = float(np.percentile(f_db, 90))
            else:
                raw_p90_db = raw_rms_db
            if max(raw_rms_db, raw_p90_db) < raw_gate_db:
                continue

            rec: dict[str, Any] = {
                "start_sec": round(win_start_sec + t0, 3),
                "end_sec": round(win_start_sec + t1, 3),
                "text": clean_txt,
                "units": n_units,
                "avg_logprob": round(avg_lp, 4),
                "no_speech_prob": round(nsp, 4),
                "compression_ratio": round(cr, 3),
                "decoded_channel": channel_tag,
                "win_start_sec": round(win_start_sec, 3),
                "win_end_sec": round(win_start_sec + len(sig_cond_16k) / 16000.0, 3),
            }
            if include_words:
                rec["words"] = words_payload
            kept.append(rec)
            tot_units += n_units

        kept, cross_loop = _detect_and_strip_cross_seg_loops(kept, cfg.code)
        tot_units = sum(r["units"] for r in kept)
        return kept, tot_units, (had_loop or cross_loop)

    kept_a, units_a, loop_a = _filter_segs(_run(cond_prev=True))
    if loop_a:
        kept_b, units_b, loop_b = _filter_segs(_run(cond_prev=False))
        if (not loop_b) or (units_b >= units_a * 0.85):
            return kept_b
    return kept_a


def _dedup_channel_overlaps(segs: list[dict[str, Any]], lang: str) -> list[dict[str, Any]]:
    """Deduplicate identical utterances decoded inside adjacent overlapping windows."""
    if len(segs) <= 1:
        return segs
    segs_s = sorted(segs, key=lambda x: (x["start_sec"], x["end_sec"]))
    out: list[dict[str, Any]] = []
    for cur in segs_s:
        if not out:
            out.append(cur)
            continue
        prev = out[-1]
        ov = min(prev["end_sec"], cur["end_sec"]) - max(prev["start_sec"], cur["start_sec"])
        min_d = max(0.08, min(prev["end_sec"] - prev["start_sec"], cur["end_sec"] - cur["start_sec"]))
        if ov >= 0.45 * min_d:
            n1 = _norm_for_compare(prev["text"], lang)
            n2 = _norm_for_compare(cur["text"], lang)
            sim = SequenceMatcher(None, n1, n2).ratio() if (n1 and n2) else 0.0
            if sim >= 0.60 or (n1 in n2) or (n2 in n1):
                # Prefer segment closer to its window center / higher avg_logprob
                p_margin = min(prev["start_sec"] - prev["win_start_sec"], prev["win_end_sec"] - prev["end_sec"])
                c_margin = min(cur["start_sec"] - cur["win_start_sec"], cur["win_end_sec"] - cur["end_sec"])
                if (c_margin, cur["avg_logprob"]) > (p_margin, prev["avg_logprob"]):
                    out[-1] = cur
                continue
        out.append(cur)
    return out


def _compute_segment_ild(
    stereo_raw: np.ndarray,
    sr: int,
    sos_speech: np.ndarray,
    start_sec: float,
    end_sec: float,
    base_offset_sec: float = 0.0,
) -> tuple[str, float]:
    if stereo_raw.shape[1] < 2:
        return "C", 0.0
    i0 = max(0, int(round((start_sec - base_offset_sec) * sr)))
    i1 = min(len(stereo_raw), int(round((end_sec - base_offset_sec) * sr)))
    if i1 - i0 < 64:
        return "C", 0.0
    seg = stereo_raw[i0:i1]
    bl = sosfilt(sos_speech, seg[:, 0])
    br = sosfilt(sos_speech, seg[:, 1])
    l_db = 20.0 * math.log10(math.sqrt(float(np.mean(bl * bl)) + 1e-12) + 1e-12)
    r_db = 20.0 * math.log10(math.sqrt(float(np.mean(br * br)) + 1e-12) + 1e-12)
    ild = round(l_db - r_db, 2)
    if ild >= 3.5:
        return "L", ild
    if ild <= -3.5:
        return "R", ild
    return "C", ild


def _merge_binaural_segments(
    segs_l: list[dict[str, Any]],
    segs_r: list[dict[str, Any]],
    stereo_raw: np.ndarray,
    sr: int,
    lang: str,
    base_offset_sec: float = 0.0,
) -> list[dict[str, Any]]:
    """Many-to-one containment deduplication across L and R decodes with per-utterance ILD tagging."""
    sos_speech = butter(2, [250.0, min(3800.0, sr * 0.45)], btype="bandpass", fs=sr, output="sos")

    cands: list[dict[str, Any]] = []
    for s in (*segs_l, *segs_r):
        ear, ild = _compute_segment_ild(stereo_raw, sr, sos_speech, s["start_sec"], s["end_sec"], base_offset_sec)
        cands.append({**s, "ear": ear, "ild_db": ild, "_norm": _norm_for_compare(s["text"], lang)})

    # Prefer dominant-ear decodes first, then longer complete utterances, then higher avg_logprob
    def _rank(rec: dict[str, Any]) -> tuple[int, int, float]:
        is_dom = 1 if (
            rec["ear"] == "C"
            or (rec["ear"] == "L" and rec["decoded_channel"] == "L")
            or (rec["ear"] == "R" and rec["decoded_channel"] == "R")
        ) else 0
        return (is_dom, int(rec["units"]), float(rec["avg_logprob"]))

    cands.sort(key=_rank, reverse=True)
    accepted: list[dict[str, Any]] = []

    for b in cands:
        b_dur = max(0.08, b["end_sec"] - b["start_sec"])
        b_norm = b["_norm"]
        suppressed = False
        for a in accepted:
            ov = min(a["end_sec"], b["end_sec"]) - max(a["start_sec"], b["start_sec"])
            if ov <= 0.0:
                continue
            ov_frac_b = ov / b_dur
            if ov_frac_b < 0.35:
                continue

            # Rule 1: Drop opposite-ear bleed decode whenever strongly lateralized
            if (
                abs(a["ild_db"]) >= 3.5
                and a["decoded_channel"] != b["decoded_channel"]
                and (
                    (a["ear"] == "L" and b["decoded_channel"] == "R")
                    or (a["ear"] == "R" and b["decoded_channel"] == "L")
                )
                and ov_frac_b >= 0.40
            ):
                suppressed = True
                break

            # Rule 2: Many-to-one containment suppression absorbs split sub-fragments
            if ov_frac_b >= 0.50:
                contain = _char_containment(b_norm, a["_norm"])
                if contain >= 0.55 or len(b_norm) <= 2:
                    suppressed = True
                    break
                # Different text on same-channel overlap or strongly lateralized ear
                if a["decoded_channel"] == b["decoded_channel"] or abs(0.5 * (a["ild_db"] + b["ild_db"])) >= 4.5:
                    suppressed = True
                    break
                # Genuine simultaneous dual-ear whispers: keep only if very distinct & >= 3 chars
                if contain >= 0.35 or len(b_norm) < 3:
                    suppressed = True
                    break
        if not suppressed:
            accepted.append(b)

    for rec in accepted:
        rec.pop("_norm", None)
    accepted.sort(key=lambda x: (x["start_sec"], x["end_sec"]))
    return accepted


def _prepare_audio_file(src_path: Path, tmp_dir: Path) -> tuple[Path, bool]:
    if src_path.suffix.lower() in _DIRECT_SF_EXTS:
        try:
            sf.info(str(src_path))
            return src_path, False
        except Exception:
            pass
    ffmpeg = get_ffmpeg_exe()
    wav_path = tmp_dir / f"{hashlib.sha1(src_path.as_posix().encode('utf-8')).hexdigest()[:12]}.wav"
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(src_path), "-vn", "-acodec", "pcm_s16le", str(wav_path),
    ]
    subprocess.run(cmd, check=True)
    return wav_path, True


def _format_mmss(sec: float) -> str:
    s = max(0, int(round(sec)))
    m, r = divmod(s, 60)
    h, m = divmod(m, 60)
    return f"{h:d}:{m:02d}:{r:02d}" if h > 0 else f"{m:02d}:{r:02d}"


def _format_srt_time(sec: float) -> str:
    ms_tot = max(0, int(round(sec * 1000.0)))
    h, rem = divmod(ms_tot, 3600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def transcribe_file(
    src_path: Path,
    out_base: Path,
    model: Any,
    model_meta: dict[str, str],
    language: str,
    resume: bool = False,
    start_sec: float | None = None,
    end_sec: float | None = None,
    include_word_timestamps: bool = False,
    max_window_sec: float = 45.0,
) -> dict[str, Any]:
    """Transcribe a stereo/mono ASMR file using dual-ear conditioned decoding and per-utterance ILD."""
    if language not in LANG_CONFIGS:
        raise ValueError(f"不支援的語言代碼：{language}（僅支援 {', '.join(SUPPORTED_LANGUAGES)}）")
    cfg = LANG_CONFIGS[language]

    out_base.parent.mkdir(parents=True, exist_ok=True)
    jsonl_out = out_base.with_suffix(".jsonl")
    txt_out = out_base.with_suffix(".txt")
    srt_out = out_base.with_suffix(".srt")
    meta_out = out_base.with_suffix(".meta.json")

    if resume and jsonl_out.exists() and meta_out.exists():
        return json.loads(meta_out.read_text(encoding="utf-8"))

    tmp_ctx: tempfile.TemporaryDirectory[str] | None = None
    try:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="asmr_tr_")
        read_path, _ = _prepare_audio_file(src_path, Path(tmp_ctx.name))
        info = sf.info(str(read_path))
        sr = int(info.samplerate)
        total_frames = int(info.frames)
        full_dur_sec = total_frames / max(sr, 1)
        channels = int(info.channels)

        s0 = max(0.0, float(start_sec)) if start_sec is not None else 0.0
        s1 = min(full_dur_sec, float(end_sec)) if end_sec is not None else full_dur_sec
        if s1 <= s0 + 0.2:
            raise ValueError(f"無效時間範圍：{s0:.2f}s..{s1:.2f}s（總長 {full_dur_sec:.2f}s）")
        seg_dur_sec = s1 - s0

        f0 = int(round(s0 * sr))
        f1 = min(total_frames, int(round(s1 * sr)))
        stereo_raw, _ = sf.read(str(read_path), start=f0, stop=f1, dtype="float32", always_2d=True)
        if stereo_raw.shape[1] == 1:
            stereo_raw = stereo_raw[:, :1]
        else:
            stereo_raw = stereo_raw[:, :2]

        windows = _plan_context_windows(stereo_raw, sr, max_window_sec=max_window_sec)
        n_ch = stereo_raw.shape[1]
        console.print(
            f"  [dim]{src_path.name} ({_format_mmss(s0)}-{_format_mmss(s1)}, {n_ch}ch, lang={language}): "
            f"{len(windows)} context windows[/dim]"
        )

        # Estimate track-wide speech-band noise floor per channel for physical energy gating
        def _ch_floor_db(arr1d: np.ndarray, fs_in: int) -> float:
            step_s = max(1, fs_in // 8000)
            sub = arr1d[::step_s]
            fs_s = fs_in / step_s
            sos_f = butter(2, [180.0, min(3500.0, fs_s * 0.45)], btype="bandpass", fs=fs_s, output="sos")
            fb = sosfilt(sos_f, sub.astype(np.float64, copy=False))
            h = max(1, int(0.10 * fs_s))
            nw = len(fb) // h
            if nw < 5:
                return -60.0
            dbs = 20.0 * np.log10(np.sqrt(np.mean(fb[: nw * h].reshape(nw, h) ** 2, axis=1) + 1e-12) + 1e-12)
            return float(np.percentile(dbs, 10))

        floor_l_db = _ch_floor_db(stereo_raw[:, 0], sr)
        floor_r_db = _ch_floor_db(stereo_raw[:, 1], sr) if n_ch >= 2 else floor_l_db

        # Decode L and R channels independently across 25-45s context windows
        raw_l: list[dict[str, Any]] = []
        raw_r: list[dict[str, Any]] = []
        for wi, (wt0, wt1) in enumerate(windows, start=1):
            i0 = max(0, int(round(wt0 * sr)))
            i1 = min(len(stereo_raw), int(round(wt1 * sr)))
            if i1 - i0 < int(0.35 * sr):
                continue
            chunk = stereo_raw[i0:i1]
            abs_w0 = s0 + wt0

            l_16k = _resample_1d(chunk[:, 0], sr, 16000)
            l_peak_db = 20.0 * math.log10(max(float(np.max(np.abs(l_16k))), 1e-9))
            if l_peak_db > -52.0:
                l_cond = _condition_for_whisper(l_16k, sr=16000)
                raw_l.extend(_decode_window_single_channel(
                    model, l_cond, l_16k, floor_l_db, abs_w0, cfg, "L" if n_ch >= 2 else "C", include_words=include_word_timestamps,
                ))

            if n_ch >= 2:
                r_16k = _resample_1d(chunk[:, 1], sr, 16000)
                r_peak_db = 20.0 * math.log10(max(float(np.max(np.abs(r_16k))), 1e-9))
                l_rms = math.sqrt(float(np.mean(l_16k * l_16k)) + 1e-12)
                r_rms = math.sqrt(float(np.mean(r_16k * r_16k)) + 1e-12)
                is_mono_dup = False
                if l_rms > 1e-5 and r_rms > 1e-5 and abs(20.0 * math.log10(l_rms / r_rms)) < 0.4:
                    step = max(1, len(l_16k) // 16000)
                    lc = l_16k[::step] - float(np.mean(l_16k[::step]))
                    rc = r_16k[::step] - float(np.mean(r_16k[::step]))
                    den = math.sqrt(float(np.dot(lc, lc)) * float(np.dot(rc, rc)))
                    if den > 1e-12 and (float(np.dot(lc, rc)) / den) > 0.992:
                        is_mono_dup = True
                if r_peak_db > -52.0 and not is_mono_dup:
                    r_cond = _condition_for_whisper(r_16k, sr=16000)
                    raw_r.extend(_decode_window_single_channel(
                        model, r_cond, r_16k, floor_r_db, abs_w0, cfg, "R", include_words=include_word_timestamps,
                    ))

        dedup_l = _dedup_channel_overlaps(raw_l, language)
        if n_ch >= 2 and raw_r:
            dedup_r = _dedup_channel_overlaps(raw_r, language)
            merged = _merge_binaural_segments(dedup_l, dedup_r, stereo_raw, sr, language, base_offset_sec=s0)
        else:
            sos_speech = butter(2, [250.0, min(3800.0, sr * 0.45)], btype="bandpass", fs=sr, output="sos")
            merged = []
            for seg in dedup_l:
                ear, ild = _compute_segment_ild(stereo_raw, sr, sos_speech, seg["start_sec"], seg["end_sec"], s0)
                merged.append({**seg, "ear": "C" if n_ch < 2 else ear, "ild_db": 0.0 if n_ch < 2 else ild})

        # Enrich with acoustics & gap timeline
        rows: list[dict[str, Any]] = []
        prev_end = s0
        for seg in merged:
            t0 = max(s0, min(s1, float(seg["start_sec"])))
            t1 = max(t0 + 0.05, min(s1, float(seg["end_sec"])))
            dur = round(t1 - t0, 3)
            i0 = max(0, int(round((t0 - s0) * sr)))
            i1 = min(len(stereo_raw), int(round((t1 - s0) * sr)))
            sl_arr = stereo_raw[i0:i1]
            if sl_arr.shape[1] >= 2:
                dom = sl_arr[:, 0] if seg["ear"] == "L" else (sl_arr[:, 1] if seg["ear"] == "R" else sl_arr.mean(axis=1))
            else:
                dom = sl_arr[:, 0]
            mono_24k = _resample_1d(dom, sr, 24000) if len(dom) >= 32 else np.zeros(128, dtype=np.float32)
            ac = _compute_whisper_acoustics(mono_24k, sr=24000) if len(mono_24k) >= 128 else {
                "voicing_ratio": 0.5, "breath_air_db": -10.0, "noise_floor_db": -60.0
            }

            gap_before = max(0.0, round(t0 - prev_end, 3))
            row: dict[str, Any] = {
                "language": language,
                "source_file": str(src_path),
                "source_stem": src_path.stem,
                "source_folder": src_path.parent.name,
                "start_sec": round(t0, 3),
                "end_sec": round(t1, 3),
                "duration_sec": dur,
                "gap_before_sec": gap_before,
                "gap_after_sec": max(0.0, round(s1 - t1, 3)),
                "ear": seg["ear"],
                "ild_db": seg["ild_db"],
                "text": seg["text"],
                "cjk_chars": seg["units"] if language in ("zh", "ja") else 0,
                "units": seg["units"],
                "avg_logprob": seg["avg_logprob"],
                "no_speech_prob": seg["no_speech_prob"],
                "voicing_ratio": ac["voicing_ratio"],
                "breath_air_db": ac["breath_air_db"],
                "noise_floor_db": ac["noise_floor_db"],
            }
            if include_word_timestamps and "words" in seg:
                row["words"] = seg["words"]
            rows.append(row)
            prev_end = max(prev_end, t1)
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    speech_sec = sum(r["duration_sec"] for r in rows)
    gap_sec = max(0.0, seg_dur_sec - speech_sec)
    speech_pct = round(100.0 * speech_sec / max(seg_dur_sec, 1e-6), 2)
    unit_counts = [r["units"] for r in rows]
    gaps = [r["gap_before_sec"] for r in rows[1:]]
    meta = {
        "language": language,
        "source_file": str(src_path),
        "source_name": src_path.name,
        "source_folder": src_path.parent.name,
        "range_start_sec": round(s0, 2),
        "range_end_sec": round(s1, 2),
        "duration_sec": round(seg_dur_sec, 2),
        "full_duration_sec": round(full_dur_sec, 2),
        "speech_sec": round(speech_sec, 2),
        "non_speech_sec": round(gap_sec, 2),
        "speech_ratio_pct": speech_pct,
        "non_speech_ratio_pct": round(100.0 - speech_pct, 2),
        "utterance_count": len(rows),
        "total_units": int(sum(unit_counts)),
        "median_cjk_chars": round(float(np.median(unit_counts)), 1) if unit_counts else 0.0,
        "median_gap_sec": round(float(np.median(gaps)), 2) if gaps else 0.0,
        "whisper_backend": model_meta,
    }

    jsonl_out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    meta_out.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    srt_lines: list[str] = []
    txt_lines: list[str] = [
        f"# 檔案：{src_path.name} (language={language})",
        f"# 區間：{_format_mmss(s0)} - {_format_mmss(s1)} ({seg_dur_sec:.1f}s) | 說話佔比：{speech_pct:.1f}% ({speech_sec:.1f}s) | 留白/動作：{100.0 - speech_pct:.1f}% ({gap_sec:.1f}s)",
        f"# 句數：{len(rows)} | 總字/詞數：{meta['total_units']} | 中位句長：{meta['median_cjk_chars']:.1f} | 中位句間留白：{meta['median_gap_sec']:.2f}s | 模型：{model_meta.get('model')}",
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


def analyze_transcript_dir(lang_dir: Path, language: str) -> dict[str, Any]:
    """Aggregate one isolated language transcript directory into corpus_summary.json."""
    jsonl_files = sorted(lang_dir.rglob("*.jsonl"))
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
        raise RuntimeError(f"找不到任何語言 [{language}] 的轉錄結果 (.jsonl)：{lang_dir}")

    total_dur = sum(float(m.get("duration_sec", 0.0)) for m in file_metas) or 1.0
    total_speech = sum(float(r["duration_sec"]) for r in all_rows)
    speech_pct = round(100.0 * total_speech / max(total_dur, 1e-6), 2)

    durs = np.array([r["duration_sec"] for r in all_rows], dtype=np.float64)
    units = np.array([r.get("units", r.get("cjk_chars", 0)) for r in all_rows], dtype=np.float64)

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

    total_units = int(np.sum(units))
    particle_rates_per_100: dict[str, float] = {}
    total_particles = 0
    if language == "zh":
        p_counts: dict[str, int] = {}
        for p in sorted(set(MODAL_PARTICLES_FOR_DENSITY)):
            p_counts[p] = sum(len(re.findall(rf"{re.escape(p)}(?=[，。？！、…～~\s]|$)", r["text"])) for r in all_rows)
        total_particles = sum(p_counts.values())
        particle_rates_per_100 = {
            p: round(100.0 * c / max(total_units, 1), 3)
            for p, c in sorted(p_counts.items(), key=lambda kv: -kv[1])
        }

    summary = {
        "language": language,
        "files_count": len(file_metas) or len(by_stem),
        "total_duration_sec": round(total_dur, 2),
        "total_duration_min": round(total_dur / 60.0, 2),
        "total_speech_sec": round(total_speech, 2),
        "speech_ratio_pct": speech_pct,
        "non_speech_ratio_pct": round(100.0 - speech_pct, 2),
        "utterance_count": len(all_rows),
        "total_units": total_units,
        "utterance_duration_sec_quantiles": {q: round(float(np.percentile(durs, p)), 2) for q, p in (("p25", 25), ("p50", 50), ("p75", 75), ("p90", 90))},
        "utterance_unit_quantiles": {q: round(float(np.percentile(units, p)), 1) for q, p in (("p25", 25), ("p50", 50), ("p75", 75), ("p90", 90))},
        "inter_utterance_gap_sec_quantiles": {q: round(float(np.percentile(gaps_arr, p)), 2) for q, p in (("p25", 25), ("p50", 50), ("p75", 75), ("p90", 90))},
        "gap_share_ge_3s_pct": round(float(np.mean(gaps_arr >= 3.0)) * 100.0, 2),
        "gap_share_ge_6s_pct": round(float(np.mean(gaps_arr >= 6.0)) * 100.0, 2),
        "ear_switches_per_min": round(ear_switches / max(total_dur / 60.0, 1e-6), 2),
        "median_ear_dwell_sec": round(float(np.median(dwell_arr)), 2),
        "modal_particle_total_per_100": round(100.0 * total_particles / max(total_units, 1), 3) if language == "zh" else 0.0,
        "modal_particle_rates_per_100": particle_rates_per_100,
        "per_file_summary": sorted(file_metas, key=lambda x: x.get("source_name", "")),
    }
    (lang_dir / "corpus_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    tbl = Table(title=f"[{language}] 語料轉錄統計（{summary['files_count']} 檔 / {summary['total_duration_min']:.1f} 分鐘）")
    tbl.add_column("檔案名稱", style="cyan", max_width=44)
    tbl.add_column("時長(分)", justify="right")
    tbl.add_column("說話%", justify="right")
    tbl.add_column("句數", justify="right")
    tbl.add_column("總字/詞", justify="right")
    tbl.add_column("中位留白(s)", justify="right")
    for m in summary["per_file_summary"]:
        tbl.add_row(
            m["source_name"][:44],
            f"{m['duration_sec']/60.0:.1f}",
            f"{m['speech_ratio_pct']:.1f}%",
            str(m["utterance_count"]),
            str(m.get("total_units", 0)),
            f"{m['median_gap_sec']:.2f}",
        )
    console.print(tbl)
    return summary


def _collect_inputs(inputs: list[str]) -> list[tuple[Path, Path]]:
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
                rel_stem = (Path(p.name) / rf.stem) if len(rel.parts) == 1 else rel.with_suffix("")
                pairs.append((rf, rel_stem))
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description="多語言雙耳 ASMR 轉時間軸台本工具（嚴格依語言隔離資料庫）")
    parser.add_argument("--input", action="append", default=[], help="輸入音檔／影片或資料夾路徑（可重複）")
    parser.add_argument("--out-dir", default="data/transcripts", help="輸出根目錄（實際輸出至 <out-dir>/<language>/）")
    parser.add_argument("--language", required=True, choices=list(SUPPORTED_LANGUAGES), help="明確指定音訊語言（必填，嚴格分庫）")
    parser.add_argument("--model", default="large-v3", help="faster-whisper 模型名稱（預設 large-v3）")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="推論裝置")
    parser.add_argument("--compute-type", default="auto", help="量化精確度（如 int8, float16, auto）")
    parser.add_argument("--start-sec", type=float, default=None, help="可選：起始秒數")
    parser.add_argument("--end-sec", type=float, default=None, help="可選：結束秒數")
    parser.add_argument("--max-window-sec", type=float, default=45.0, help="長上下文視窗上限秒數")
    parser.add_argument("--include-word-timestamps", action="store_true", help="於 jsonl 保存詞級時間戳")
    parser.add_argument("--resume", action="store_true", help="跳過已完成轉錄的檔案")
    parser.add_argument("--analyze", action="store_true", help="完成後產生該語言 corpus_summary.json")
    parser.add_argument("--analyze-only", action="store_true", help="僅彙整該語言既有 jsonl 結果")
    args = parser.parse_args()

    # Enforce strict per-language database separation
    lang_dir = Path(args.out_dir) / args.language
    lang_dir.mkdir(parents=True, exist_ok=True)

    if args.analyze_only:
        analyze_transcript_dir(lang_dir, args.language)
        return

    if not args.input:
        raise SystemExit("請指定至少一個 --input 或使用 --analyze-only。")

    items = _collect_inputs(args.input)
    if not items:
        raise SystemExit("輸入路徑中找不到支援的音訊或影片檔案。")

    pending = [
        (src, lang_dir / rel_stem)
        for src, rel_stem in items
        if not (args.resume and (lang_dir / rel_stem).with_suffix(".jsonl").exists() and (lang_dir / rel_stem).with_suffix(".meta.json").exists())
    ]

    if pending:
        model, model_meta = load_whisper_model(args.model, device=args.device, compute_type=args.compute_type)
        for idx, (src, rel_stem) in enumerate(items, start=1):
            out_base = lang_dir / rel_stem
            console.print(f"[{idx}/{len(items)}] [{args.language}] 轉錄 {src.name}...")
            meta = transcribe_file(
                src,
                out_base,
                model=model,
                model_meta=model_meta,
                language=args.language,
                resume=args.resume,
                start_sec=args.start_sec,
                end_sec=args.end_sec,
                include_word_timestamps=args.include_word_timestamps,
                max_window_sec=args.max_window_sec,
            )
            console.print(
                f"  -> {meta['utterance_count']} 句 / {meta['total_units']} 字詞 | "
                f"說話 {meta['speech_ratio_pct']:.1f}% | 中位留白 {meta['median_gap_sec']:.2f}s"
            )
    else:
        console.print(f"[green][{args.language}] 所有 {len(items)} 檔皆已存在轉錄結果 (--resume 跳過)。[/green]")

    if args.analyze or args.analyze_only:
        analyze_transcript_dir(lang_dir, args.language)


if __name__ == "__main__":
    main()
