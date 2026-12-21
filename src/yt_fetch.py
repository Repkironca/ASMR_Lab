"""Generic YouTube audio, subtitle, and chapter metadata fetcher for local ASMR corpora."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from .config_loader import get_ffmpeg_exe

console = Console()


def _sanitize_filename(name: str, max_len: int = 80) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", name).strip(" ._")
    cleaned = re.sub(r"\s+", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned)
    return (cleaned[:max_len].rstrip(" ._")) or "audio"


def _detect_js_runtimes() -> dict[str, dict[str, str]]:
    runtimes: dict[str, dict[str, str]] = {}
    node_candidates = [
        Path(r"C:\Program Files\nodejs\node.exe"),
        Path(r"C:\Program Files (x86)\nodejs\node.exe"),
    ]
    for cand in node_candidates:
        if cand.exists():
            runtimes["node"] = {"path": str(cand)}
            return runtimes
    import shutil

    for name in ("deno", "node", "bun"):
        found = shutil.which(name)
        if found:
            runtimes[name] = {"path": found}
            return runtimes
    return runtimes


def _convert_to_stereo_flac(src_path: Path, dst_path: Path, sample_rate: int = 44100) -> Path:
    ffmpeg = get_ffmpeg_exe()
    tmp_path = dst_path.with_suffix(".tmp.flac")
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src_path),
        "-vn",
        "-ac",
        "2",
        "-ar",
        str(sample_rate),
        "-sample_fmt",
        "s16",
        "-c:a",
        "flac",
        str(tmp_path),
    ]
    subprocess.run(cmd, check=True)
    tmp_path.replace(dst_path)
    return dst_path


def _parse_start_time_from_url(url: str) -> float | None:
    m = re.search(r"[?&#]t=(\d+(?:h)?\d*(?:m)?\d*s?|\d+)", url)
    if not m:
        return None
    raw = m.group(1)
    if raw.isdigit():
        return float(raw)
    total = 0.0
    for val, unit in re.findall(r"(\d+)([hms])", raw):
        mult = {"h": 3600.0, "m": 60.0, "s": 1.0}[unit]
        total += float(val) * mult
    return total if total > 0 else None


def fetch_youtube_item(
    url: str,
    out_dir: Path,
    sub_langs: list[str] | None = None,
    sample_rate: int = 44100,
    tag: str = "",
    keep_raw: bool = False,
    cookies_from_browser: str | None = None,
) -> dict[str, Any]:
    """Download best stereo audio as FLAC, manual/auto VTT subs, and chapter metadata JSON."""
    load_dotenv(".env", override=False)
    import yt_dlp

    out_dir.mkdir(parents=True, exist_ok=True)
    subs_dir = out_dir / "subs"
    subs_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "_raw_tmp"
    raw_dir.mkdir(parents=True, exist_ok=True)

    ffmpeg = get_ffmpeg_exe()
    js_runtimes = _detect_js_runtimes()
    langs = sub_langs or ["zh-Hant", "zh-TW", "zh-HK", "zh-Hans", "zh", "ja", "ko", "en"]

    base_opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "ffmpeg_location": ffmpeg,
        "js_runtimes": js_runtimes,
        "retries": 5,
        "fragment_retries": 5,
        "socket_timeout": 30,
    }
    if cookies_from_browser:
        base_opts["cookiesfrombrowser"] = (cookies_from_browser,)

    # Step 1: Probe metadata (chapters, available subtitles, duration, id)
    with yt_dlp.YoutubeDL(base_opts) as ydl:
        info = ydl.extract_info(url, download=False)
    if not info:
        raise RuntimeError(f"無法取得影片資訊：{url}")

    vid_id = str(info.get("id") or "unknown")
    title = str(info.get("title") or vid_id)
    duration = float(info.get("duration") or 0.0)
    language = str(info.get("language") or "")
    chapters_raw = info.get("chapters") or []
    chapters = [
        {
            "start_time": float(ch.get("start_time") or 0.0),
            "end_time": float(ch.get("end_time") or duration),
            "title": str(ch.get("title") or ""),
        }
        for ch in chapters_raw
    ]
    url_start_sec = _parse_start_time_from_url(url)

    prefix = f"{tag}_" if tag else ""
    safe_title = _sanitize_filename(title, max_len=60)
    final_flac = out_dir / f"{prefix}{vid_id}_{safe_title}.flac"
    meta_path = out_dir / f"{prefix}{vid_id}.meta.json"

    # Step 2: Download best audio (skip if valid FLAC already exists)
    if final_flac.exists() and final_flac.stat().st_size > 100_000:
        console.print(f"[green]已存在音訊檔案，跳過下載：{final_flac.name}[/green]")
    else:
        audio_opts = {
            **base_opts,
            "format": "bestaudio/best",
            "outtmpl": str(raw_dir / f"{vid_id}.%(ext)s"),
            "quiet": False,
        }
        console.print(f"[cyan]下載音訊：{vid_id} ({title[:48]})...[/cyan]")
        with yt_dlp.YoutubeDL(audio_opts) as ydl:
            ydl.download([url])

        candidates = [
            p for p in raw_dir.glob(f"{vid_id}.*")
            if p.suffix.lower() not in (".vtt", ".srt", ".json", ".part", ".ytdl")
        ]
        if not candidates:
            raise FileNotFoundError(f"下載完成但找不到原始音訊檔：{vid_id}")
        raw_audio = max(candidates, key=lambda p: p.stat().st_size)

        console.print(f"[cyan]轉碼為 {sample_rate}Hz 立體聲 FLAC：{final_flac.name}...[/cyan]")
        _convert_to_stereo_flac(raw_audio, final_flac, sample_rate=sample_rate)
        if not keep_raw:
            for p in candidates:
                p.unlink(missing_ok=True)

    # Step 3: Download manual CC and auto-generated VTT subtitles (non-fatal if absent)
    downloaded_subs: list[str] = []
    avail_manual = set((info.get("subtitles") or {}).keys())
    avail_auto = set((info.get("automatic_captions") or {}).keys())
    wanted_langs = [lg for lg in langs if (lg in avail_manual or lg in avail_auto)]
    if not wanted_langs and (avail_manual or avail_auto):
        # Match prefixes such as zh-Hant-TW or ja-orig
        for lg in sorted(avail_manual | avail_auto):
            if any(lg.lower().startswith(w.lower()) for w in ("zh", "ja", "ko", "en")):
                wanted_langs.append(lg)
                if len(wanted_langs) >= 4:
                    break

    if wanted_langs:
        sub_opts = {
            **base_opts,
            "skip_download": True,
            "writesubtitles": True,
            "writeautomaticsub": True,
            "subtitleslangs": wanted_langs,
            "subtitlesformat": "vtt",
            "outtmpl": str(subs_dir / f"{vid_id}.%(ext)s"),
        }
        try:
            with yt_dlp.YoutubeDL(sub_opts) as ydl:
                ydl.download([url])
        except Exception as exc:
            console.print(f"[yellow]字幕下載部分失敗 ({vid_id})：{exc}[/yellow]")

    downloaded_subs = sorted(p.name for p in subs_dir.glob(f"{vid_id}*.vtt"))

    if not any(raw_dir.iterdir()):
        raw_dir.rmdir()

    meta: dict[str, Any] = {
        "id": vid_id,
        "url": url,
        "title": title,
        "duration_sec": duration,
        "language": language,
        "url_start_sec": url_start_sec,
        "audio_file": final_flac.name,
        "audio_path": str(final_flac.resolve()),
        "sample_rate": sample_rate,
        "chapters": chapters,
        "manual_sub_langs": sorted(avail_manual),
        "auto_sub_langs": sorted(k for k in avail_auto if any(k.startswith(p) for p in ("zh", "ja", "ko", "en"))),
        "downloaded_subs": downloaded_subs,
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="下載音訊為立體聲 FLAC，並擷取字幕 (.vtt) 與章節資訊 JSON")
    parser.add_argument("--url", action="append", default=[], help="目標影片 URL（可重複）")
    parser.add_argument("--url-file", default=None, help="包含每行一個 URL 的文字檔")
    parser.add_argument("--out-dir", required=True, help="輸出資料夾")
    parser.add_argument("--tag", default="", help="檔名前綴標籤")
    parser.add_argument(
        "--lang-subs",
        default="zh-Hant,zh-TW,zh-HK,zh-Hans,zh,ja,ko,en",
        help="優先下載的字幕語言清單（逗號分隔）",
    )
    parser.add_argument("--sample-rate", type=int, default=44100, help="輸出 FLAC 取樣率")
    parser.add_argument("--keep-raw", action="store_true", help="保留原始下載容器檔")
    parser.add_argument("--cookies-from-browser", default=None, help="可選：從瀏覽器讀取 cookies")
    args = parser.parse_args()

    urls = list(args.url)
    if args.url_file:
        for line in Path(args.url_file).read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s and not s.startswith("#"):
                urls.append(s)
    if not urls:
        parser.error("至少須提供 --url 或 --url-file")

    sub_langs = [x.strip() for x in args.lang_subs.split(",") if x.strip()]
    out_dir = Path(args.out_dir)

    results: list[dict[str, Any]] = []
    for u in urls:
        res = fetch_youtube_item(
            url=u,
            out_dir=out_dir,
            sub_langs=sub_langs,
            sample_rate=args.sample_rate,
            tag=args.tag,
            keep_raw=args.keep_raw,
            cookies_from_browser=args.cookies_from_browser,
        )
        results.append(res)

    tbl = Table(title=f"下載完成（共 {len(results)} 筆 -> {out_dir}）")
    tbl.add_column("ID", style="cyan")
    tbl.add_column("長度(s)", justify="right")
    tbl.add_column("章節", justify="right")
    tbl.add_column("字幕(.vtt)", style="green")
    tbl.add_column("音訊檔案")
    for r in results:
        tbl.add_row(
            r["id"],
            f"{r['duration_sec']:.1f}",
            str(len(r["chapters"])),
            ",".join(r["downloaded_subs"]) or "(none)",
            r["audio_file"],
        )
    console.print(tbl)


if __name__ == "__main__":
    main()
