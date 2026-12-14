"""Telegram ASMR fetcher with tag inheritance, archive unpacking, and audio audit."""

from __future__ import annotations

import argparse
import asyncio
import re
import shutil
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import py7zr
from rich.console import Console
from rich.table import Table
from telethon import TelegramClient
from telethon.errors import FloodWaitError

from .audio_audit import audit_stereo_flac, convert_to_standard_flac, probe_audio_stream
from .auth_telegram import require_authorized_client
from .config_loader import (
    ensure_storage_dirs,
    get_dir_size_gb,
    get_free_disk_gb,
    load_config,
)
from .db import exists_source_key, init_db, insert_item
from .list_channels import resolve_channel_entity

console = Console()
_ILLEGAL_WIN_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


@dataclass
class CandidateItem:
    """Matched Telegram media message ready for inspection or download."""

    msg: Any
    orig_filename: str
    orig_ext: str
    orig_size_bytes: int
    file_unique_id: str
    matched_tags: list[str]
    caption_snippet: str


def _sanitize_name(text: str, max_len: int = 80) -> str:
    cleaned = _ILLEGAL_WIN_CHARS_RE.sub("_", text).strip().strip(".")
    cleaned = re.sub(r"\s+", "_", cleaned)
    if not cleaned:
        cleaned = "untitled"
    return cleaned[:max_len]


def _extract_media_meta(msg: Any, channel_id: int) -> tuple[str, str, int, str] | None:
    """Return (orig_filename, orig_ext, size_bytes, file_unique_id) if msg has a file."""
    if not getattr(msg, "file", None):
        return None
    f = msg.file
    name = f.name or ""
    ext = Path(name).suffix.lower() if name else ""
    if not ext and f.ext:
        ext = f.ext.lower()
    if not name:
        name = f"tg_{channel_id}_{msg.id}{ext}"
    size_bytes = int(f.size or 0)
    doc = getattr(msg, "document", None)
    unique_id = str(getattr(doc, "id", "") or getattr(f, "id", "") or f"{channel_id}_{msg.id}")
    return name, ext, size_bytes, unique_id


def _match_tags(
    effective_text: str,
    include_tags: list[str],
    exclude_tags: list[str],
) -> list[str] | None:
    """Return matched tags list if message passes filters, else None."""
    text_lower = effective_text.lower()
    for bad in exclude_tags:
        if bad and bad.lower() in text_lower:
            return None

    if not include_tags:
        return ["(all)"]

    matched = [tag for tag in include_tags if tag and tag.lower() in text_lower]
    return matched if matched else None


def _check_disk_guard(cfg: dict[str, Any]) -> str | None:
    storage = cfg["storage"]
    output_dir = Path(storage["output_dir"])
    min_free_gb = float(storage.get("min_free_disk_gb", 20.0))
    max_dataset_gb = float(storage.get("max_dataset_gb", 40.0))

    free_gb = get_free_disk_gb(output_dir)
    if free_gb < min_free_gb:
        return f"磁碟剩餘空間 ({free_gb:.2f} GB) 低於安全門檻 {min_free_gb:.1f} GB，已自動停止。"

    used_gb = get_dir_size_gb(output_dir)
    if used_gb >= max_dataset_gb:
        return f"資料集容量 ({used_gb:.2f} GB) 已達設定上限 {max_dataset_gb:.1f} GB，已自動停止。"
    return None


async def _scan_job_candidates(
    client: TelegramClient,
    entity: Any,
    job: dict[str, Any],
    cfg: dict[str, Any],
) -> tuple[int, list[CandidateItem]]:
    """Scan channel messages, apply album/reply/header tag inheritance, return matches."""
    storage = cfg["storage"]
    tg_cfg = cfg.get("telegram", {})
    supported_exts = set(
        ext.lower()
        for ext in (
            storage.get("supported_audio_exts", [])
            + storage.get("supported_video_exts", [])
            + storage.get("supported_archive_exts", [])
        )
    )
    inherit_album = bool(tg_cfg.get("inherit_album_tags", True))
    inherit_reply = bool(tg_cfg.get("inherit_reply_tags", True))
    follow_headers = int(tg_cfg.get("follow_after_header_msgs", 0) or 0)

    include_tags: list[str] = list(job.get("include_tags") or [])
    exclude_tags: list[str] = list(job.get("exclude_tags") or [])
    limit_messages = job.get("limit_messages")
    search_query = job.get("search_query")
    msg_ids = job.get("msg_ids")
    channel_id = int(getattr(entity, "id", 0))

    if msg_ids:
        target_ids = [int(x) for x in msg_ids]
        fetched_msgs = await client.get_messages(entity, ids=target_ids)
        if not isinstance(fetched_msgs, list):
            fetched_msgs = [fetched_msgs]
        curated_candidates: list[CandidateItem] = []
        matched_tags = include_tags or ["(curated_msg_id)"]
        for msg in fetched_msgs:
            if msg is None:
                continue
            meta = _extract_media_meta(msg, channel_id)
            if meta is None or meta[1] not in supported_exts:
                continue
            orig_filename, orig_ext, orig_size, unique_id = meta
            snippet = re.sub(r"\s+", " ", (msg.raw_text or "")).strip()[:240]
            curated_candidates.append(
                CandidateItem(
                    msg=msg,
                    orig_filename=orig_filename,
                    orig_ext=orig_ext,
                    orig_size_bytes=orig_size,
                    file_unique_id=unique_id,
                    matched_tags=matched_tags,
                    caption_snippet=snippet,
                )
            )
        return channel_id, curated_candidates

    scanned: list[tuple[Any, str, tuple[str, str, int, str] | None]] = []
    text_by_id: dict[int, str] = {}
    album_texts: dict[int, list[str]] = {}

    iter_kwargs: dict[str, Any] = {"limit": limit_messages}
    if search_query:
        iter_kwargs["search"] = str(search_query)

    async for msg in client.iter_messages(entity, **iter_kwargs):
        text = msg.raw_text or ""
        text_by_id[msg.id] = text
        grouped_id = getattr(msg, "grouped_id", None)
        if inherit_album and grouped_id and text.strip():
            album_texts.setdefault(grouped_id, []).append(text)
        meta = _extract_media_meta(msg, channel_id)
        scanned.append((msg, text, meta))

    # Chronological order (oldest -> newest) for sequential header inheritance
    scanned.sort(key=lambda item: item[0].id)

    # Fetch missing reply targets if needed and include_tags is active
    if inherit_reply and include_tags:
        missing_reply_ids: set[int] = set()
        for msg, _, meta in scanned:
            if meta is None or meta[1] not in supported_exts:
                continue
            reply_id = getattr(msg, "reply_to_msg_id", None)
            if reply_id and reply_id not in text_by_id:
                missing_reply_ids.add(reply_id)
        if missing_reply_ids:
            ids_list = list(missing_reply_ids)
            for idx in range(0, len(ids_list), 100):
                replied_msgs = await client.get_messages(entity, ids=ids_list[idx : idx + 100])
                if not isinstance(replied_msgs, list):
                    replied_msgs = [replied_msgs]
                for rmsg in replied_msgs:
                    if rmsg is not None:
                        text_by_id[rmsg.id] = rmsg.raw_text or ""

    candidates: list[CandidateItem] = []
    active_header_text = ""
    header_remaining = 0

    for msg, text, meta in scanned:
        is_supported_media = meta is not None and meta[1] in supported_exts

        # Track non-media tagged header posts (e.g. cover photo + tags) followed by N+1..N+k audio files
        if follow_headers > 0 and not is_supported_media:
            if text.strip():
                active_header_text = text
                header_remaining = follow_headers
            elif header_remaining > 0:
                header_remaining -= 1
            continue

        if not is_supported_media or meta is None:
            continue

        orig_filename, orig_ext, orig_size, unique_id = meta
        text_parts = [text]

        grouped_id = getattr(msg, "grouped_id", None)
        if inherit_album and grouped_id and grouped_id in album_texts:
            text_parts.extend(album_texts[grouped_id])

        reply_id = getattr(msg, "reply_to_msg_id", None)
        if inherit_reply and reply_id and reply_id in text_by_id:
            text_parts.append(text_by_id[reply_id])

        if follow_headers > 0 and header_remaining > 0:
            if active_header_text:
                text_parts.append(active_header_text)
            header_remaining -= 1

        effective_text = "\n".join(p for p in text_parts if p.strip())
        matched = _match_tags(effective_text, include_tags, exclude_tags)
        if matched is None:
            continue

        snippet = re.sub(r"\s+", " ", effective_text).strip()[:240]
        candidates.append(
            CandidateItem(
                msg=msg,
                orig_filename=orig_filename,
                orig_ext=orig_ext,
                orig_size_bytes=orig_size,
                file_unique_id=unique_id,
                matched_tags=matched,
                caption_snippet=snippet,
            )
        )

    # Process newest matched items first
    candidates.sort(key=lambda c: c.msg.id, reverse=True)
    return channel_id, candidates


def _safe_extract_archive(archive_path: Path, unpack_dir: Path) -> None:
    """Extract .zip or .7z into unpack_dir with path-traversal protection."""
    unpack_dir.mkdir(parents=True, exist_ok=True)
    unpack_resolved = unpack_dir.resolve()
    ext = archive_path.suffix.lower()

    if ext == ".zip":
        with zipfile.ZipFile(archive_path, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                target = (unpack_dir / member.filename).resolve()
                if not str(target).startswith(str(unpack_resolved)):
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member, "r") as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
    elif ext == ".7z":
        with py7zr.SevenZipFile(archive_path, mode="r") as sz:
            for name in sz.getnames():
                target = (unpack_dir / name).resolve()
                if not str(target).startswith(str(unpack_resolved)):
                    raise RuntimeError(f"壓縮檔含不安全路徑：{name}")
            sz.extractall(path=unpack_dir)
    else:
        raise RuntimeError(f"不支援的壓縮格式：{ext}")


def _process_single_media_file(
    raw_file: Path,
    source_key: str,
    meta_ctx: dict[str, Any],
    cfg: dict[str, Any],
    conn: Any,
    sub_idx: int | None = None,
) -> dict[str, Any]:
    """Probe, convert to stereo FLAC, audit quality, store or reject, and record in DB."""
    storage = cfg["storage"]
    audit_cfg = cfg.get("audio_audit", {})
    sample_rate = int(storage.get("sample_rate", 44100))
    comp_level = int(storage.get("flac_compression_level", 6))
    keep_quarantine = bool(storage.get("keep_quarantine", False))
    min_duration = float(audit_cfg.get("min_duration_sec", 30.0))

    lang_pool = _sanitize_name(meta_ctx["language_pool"], 32)
    job_name = _sanitize_name(meta_ctx["job_name"], 48)
    channel_id = meta_ctx["channel_id"]
    msg_id = meta_ctx["msg_id"]
    stem_source = raw_file.stem if sub_idx is not None else Path(meta_ctx["orig_filename"]).stem
    stem_base = _sanitize_name(stem_source, 56)
    prefix = f"{channel_id}_{msg_id}" + (f"_{sub_idx:02d}" if sub_idx is not None else "")
    flac_filename = f"{prefix}_{stem_base}.flac"

    output_path = Path(storage["output_dir"]) / lang_pool / job_name / flac_filename
    quarantine_path = Path(storage["quarantine_dir"]) / lang_pool / job_name / flac_filename

    base_record = {
        "source_key": source_key,
        "channel_ref": meta_ctx["channel_ref"],
        "channel_id": channel_id,
        "msg_id": msg_id,
        "file_unique_id": meta_ctx["file_unique_id"],
        "job_name": meta_ctx["job_name"],
        "language_pool": meta_ctx["language_pool"],
        "matched_tags": meta_ctx["matched_tags"],
        "caption_snippet": meta_ctx["caption_snippet"],
        "orig_filename": meta_ctx["orig_filename"],
        "orig_ext": raw_file.suffix.lower(),
        "orig_size_bytes": raw_file.stat().st_size if raw_file.exists() else 0,
        "local_path": None,
        "flac_size_bytes": 0,
    }

    try:
        probe = probe_audio_stream(raw_file)
        if probe["channels"] == 1:
            if keep_quarantine:
                quarantine_path.parent.mkdir(parents=True, exist_ok=True)
                q_raw = quarantine_path.with_suffix(raw_file.suffix)
                shutil.copy2(raw_file, q_raw)
                base_record["local_path"] = str(q_raw)
            record = {
                **base_record,
                "duration_sec": round(probe["duration_sec"], 3),
                "sample_rate": probe["sample_rate"],
                "channels": 1,
                "rms_db": None,
                "peak_db": None,
                "lr_correlation": 1.0,
                "side_mid_db": -120.0,
                "ild_std_db": 0.0,
                "hf_16k_20k_db": None,
                "quality_tier": "REJECT_mono_or_corrupt",
            }
            insert_item(conn, record)
            return record

        if probe["duration_sec"] > 0 and probe["duration_sec"] < min_duration:
            record = {
                **base_record,
                "duration_sec": round(probe["duration_sec"], 3),
                "sample_rate": probe["sample_rate"],
                "channels": probe["channels"],
                "rms_db": None,
                "peak_db": None,
                "lr_correlation": None,
                "side_mid_db": None,
                "ild_std_db": None,
                "hf_16k_20k_db": None,
                "quality_tier": "REJECT_too_short",
            }
            insert_item(conn, record)
            return record

        convert_to_standard_flac(
            raw_file, output_path, sample_rate=sample_rate, compression_level=comp_level
        )
        metrics = audit_stereo_flac(output_path, audit_cfg)
        tier = metrics["quality_tier"]

        if tier.startswith("REJECT_"):
            if keep_quarantine:
                quarantine_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(output_path), str(quarantine_path))
                final_path = str(quarantine_path)
                final_size = quarantine_path.stat().st_size
            else:
                output_path.unlink(missing_ok=True)
                final_path = None
                final_size = 0
        else:
            final_path = str(output_path)
            final_size = output_path.stat().st_size

        record = {
            **base_record,
            "local_path": final_path,
            "flac_size_bytes": final_size,
            **metrics,
            "_probe_info": f"{probe['sample_rate']}Hz {probe['channels']}ch {probe['duration_sec']:.0f}s",
        }
        insert_item(conn, record)
        return record
    except Exception as exc:
        output_path.unlink(missing_ok=True)
        record = {
            **base_record,
            "duration_sec": 0.0,
            "sample_rate": 0,
            "channels": 0,
            "quality_tier": "ERROR",
            "caption_snippet": f"{meta_ctx['caption_snippet']} | ERR: {exc}"[:240],
        }
        insert_item(conn, record)
        return record


async def _download_with_retry(
    client: TelegramClient, msg: Any, target_path: Path
) -> tuple[Path, float]:
    while True:
        try:
            start_t = time.monotonic()
            last_log_t = start_t

            def _progress(received: int, total: int) -> None:
                nonlocal last_log_t
                now = time.monotonic()
                if now - last_log_t >= 5.0 or (total > 0 and received >= total):
                    elapsed = max(now - start_t, 1e-3)
                    mb_done = received / (1024**2)
                    mb_total = total / (1024**2) if total > 0 else 0.0
                    pct = (received / total * 100.0) if total > 0 else 0.0
                    speed = mb_done / elapsed
                    console.print(
                        f"    進度: {mb_done:.1f} / {mb_total:.1f} MB ({pct:.0f}%) | {speed:.2f} MB/s"
                    )
                    last_log_t = now

            saved = await client.download_media(
                msg, file=str(target_path), progress_callback=_progress
            )
            if not saved:
                raise RuntimeError("Telegram 未回傳檔案資料。")
            elapsed = max(time.monotonic() - start_t, 1e-3)
            file_mb = Path(saved).stat().st_size / (1024**2)
            return Path(saved), file_mb / elapsed
        except FloodWaitError as exc:
            wait_sec = int(exc.seconds) + 2
            console.print(f"[yellow]觸發 Telegram FloodWait，等待 {wait_sec} 秒後重試...[/yellow]")
            await asyncio.sleep(wait_sec)


async def _run_fetch(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    ensure_storage_dirs(cfg)
    storage = cfg["storage"]
    tg_cfg = cfg.get("telegram", {})
    delay_sec = float(tg_cfg.get("download_delay_sec", 1.5))

    jobs: list[dict[str, Any]] = list(cfg.get("jobs") or [])
    if args.job:
        jobs = [j for j in jobs if j.get("name") in args.job]
    else:
        jobs = [j for j in jobs if j.get("enabled", True)]

    if not jobs:
        console.print(
            "[yellow]沒有可執行的任務。請在 config.yaml 設定 jobs 並將 enabled 設為 true，或使用 --job 指定任務名稱。[/yellow]"
        )
        return

    media_exts = set(
        ext.lower()
        for ext in (storage.get("supported_audio_exts", []) + storage.get("supported_video_exts", []))
    )
    archive_exts = set(ext.lower() for ext in storage.get("supported_archive_exts", []))

    client = await require_authorized_client(args.env)
    conn = init_db(storage["manifest_db"])
    tier_counts: dict[str, int] = {}

    try:
        for job in jobs:
            job_name = job.get("name", "unnamed_job")
            channel_ref = job["channel"]
            lang_pool = job.get("language_pool", "unknown")
            max_files = args.max_files if args.max_files is not None else job.get("max_files")

            console.print(f"\n[bold cyan]== 任務：{job_name} ({channel_ref}) ==[/bold cyan]")
            entity = await resolve_channel_entity(client, channel_ref)
            channel_id, candidates = await _scan_job_candidates(client, entity, job, cfg)

            pending = [
                c
                for c in candidates
                if c.orig_ext in archive_exts
                or not exists_source_key(conn, f"tg:{channel_id}:{c.msg.id}:{c.orig_filename}")
            ]
            if args.sort == "smallest":
                pending.sort(key=lambda c: c.orig_size_bytes)
            if max_files is not None:
                pending_capped = pending[: int(max_files)]
            else:
                pending_capped = pending

            done_cnt = len(candidates) - len(pending)
            console.print(
                f"總符合 [cyan]{len(candidates)}[/cyan] 筆 | 已處理 {done_cnt} 筆 | 待抓 {len(pending)} 筆 | 本次預計執行 [bold]{len(pending_capped)}[/bold] 筆"
            )

            est_gb = sum(c.orig_size_bytes for c in pending_capped) / (1024**3)
            if args.dry_run:
                ext_summary: dict[str, int] = {}
                for c in pending_capped:
                    ext_summary[c.orig_ext] = ext_summary.get(c.orig_ext, 0) + 1
                table = Table(title=f"Dry-Run 掃描預覽：{job_name}")
                table.add_column("總符合筆數", justify="right")
                table.add_column("待抓取上限後筆數", justify="right")
                table.add_column("副檔名分佈")
                table.add_column("預估原始容量 (GB)", justify="right")
                table.add_row(
                    str(len(candidates)),
                    str(len(pending_capped)),
                    ", ".join(f"{k}:{v}" for k, v in sorted(ext_summary.items())),
                    f"{est_gb:.2f}",
                )
                console.print(table)
                continue

            processed_msgs = 0
            for idx_item, cand in enumerate(pending_capped, start=1):
                guard_msg = _check_disk_guard(cfg)
                if guard_msg:
                    console.print(f"[red]{guard_msg}[/red]")
                    break

                tmp_root = Path(storage["tmp_dir"])
                tmp_file = tmp_root / f"dl_{channel_id}_{cand.msg.id}_{_sanitize_name(cand.orig_filename, 64)}{cand.orig_ext}"
                unpack_dir = tmp_root / f"unpack_{channel_id}_{cand.msg.id}"

                try:
                    console.print(
                        f"[{idx_item}/{len(pending_capped)}] 下載中 msg={cand.msg.id} ({cand.orig_filename}, {cand.orig_size_bytes / (1024**2):.1f} MB)..."
                    )
                    downloaded, avg_mb_s = await _download_with_retry(client, cand.msg, tmp_file)
                    console.print(f"    下載完成 (平均 {avg_mb_s:.2f} MB/s)，轉檔與雙耳體檢中...")

                    meta_ctx = {
                        "channel_ref": str(channel_ref),
                        "channel_id": channel_id,
                        "msg_id": cand.msg.id,
                        "file_unique_id": cand.file_unique_id,
                        "job_name": job_name,
                        "language_pool": lang_pool,
                        "matched_tags": cand.matched_tags,
                        "caption_snippet": cand.caption_snippet,
                        "orig_filename": cand.orig_filename,
                    }

                    if cand.orig_ext in archive_exts:
                        try:
                            _safe_extract_archive(downloaded, unpack_dir)
                        except Exception as exc:
                            console.print(f"[red]解壓失敗 ({cand.orig_filename})：{exc}[/red]")
                            src_key = f"tg:{channel_id}:{cand.msg.id}:{cand.orig_filename}"
                            insert_item(
                                conn,
                                {
                                    "source_key": src_key,
                                    "channel_ref": str(channel_ref),
                                    "channel_id": channel_id,
                                    "msg_id": cand.msg.id,
                                    "file_unique_id": cand.file_unique_id,
                                    "job_name": job_name,
                                    "language_pool": lang_pool,
                                    "matched_tags": cand.matched_tags,
                                    "caption_snippet": f"解壓失敗: {exc}"[:240],
                                    "orig_filename": cand.orig_filename,
                                    "orig_ext": cand.orig_ext,
                                    "orig_size_bytes": cand.orig_size_bytes,
                                    "quality_tier": "ERROR",
                                },
                            )
                            tier_counts["ERROR"] = tier_counts.get("ERROR", 0) + 1
                            continue

                        extracted_files = sorted(
                            p
                            for p in unpack_dir.rglob("*")
                            if p.is_file() and p.suffix.lower() in media_exts
                        )
                        for idx, ef in enumerate(extracted_files, start=1):
                            rel_sub = ef.relative_to(unpack_dir).as_posix()
                            src_key = f"tg:{channel_id}:{cand.msg.id}:{rel_sub}"
                            if exists_source_key(conn, src_key):
                                continue
                            rec = _process_single_media_file(
                                ef,
                                src_key,
                                {**meta_ctx, "orig_filename": f"{cand.orig_filename}/{rel_sub}"},
                                cfg,
                                conn,
                                sub_idx=idx,
                            )
                            t = rec["quality_tier"]
                            tier_counts[t] = tier_counts.get(t, 0) + 1
                            console.print(
                                f"  -> {ef.name} ({rec.get('_probe_info', '-')}): [bold]{t}[/bold] (ILD={rec.get('ild_std_db')}dB, HF={rec.get('hf_16k_20k_db')}dB)"
                            )
                    else:
                        src_key = f"tg:{channel_id}:{cand.msg.id}:{cand.orig_filename}"
                        rec = _process_single_media_file(downloaded, src_key, meta_ctx, cfg, conn)
                        t = rec["quality_tier"]
                        tier_counts[t] = tier_counts.get(t, 0) + 1
                        console.print(
                            f"  -> 體檢結果 ({rec.get('_probe_info', '-')}): [bold]{t}[/bold] (ILD={rec.get('ild_std_db')}dB, HF={rec.get('hf_16k_20k_db')}dB)"
                        )

                    processed_msgs += 1
                    if delay_sec > 0:
                        await asyncio.sleep(delay_sec)
                finally:
                    tmp_file.unlink(missing_ok=True)
                    if unpack_dir.exists():
                        shutil.rmtree(unpack_dir, ignore_errors=True)

        if not args.dry_run:
            summary = Table(title="本次抓取與音質體檢摘要")
            summary.add_column("Quality Tier", style="bold")
            summary.add_column("Count", justify="right", style="cyan")
            for k, v in sorted(tier_counts.items()):
                summary.add_row(k, str(v))
            console.print(summary)
    finally:
        conn.close()
        await client.disconnect()


def main() -> None:
    parser = argparse.ArgumentParser(description="從 Telegram 抓取指定標籤 ASMR 並自動無損轉檔與雙耳體檢")
    parser.add_argument("--config", default="config.yaml", help="YAML 設定檔路徑（預設 config.yaml）")
    parser.add_argument("--env", default=None, help=".env 路徑")
    parser.add_argument(
        "--job",
        action="append",
        default=None,
        help="指定執行的 job 名稱（可重複傳入多次；省略時執行所有 enabled: true 任務）",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只掃描標籤並估算檔案數量與容量，不實際下載",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="覆蓋設定檔中每個 job 的 max_files 上限",
    )
    parser.add_argument(
        "--sort",
        choices=["newest", "smallest"],
        default="newest",
        help="待抓檔案排序方式（newest=最新優先；smallest=最小優先，適合快速測試）",
    )
    args = parser.parse_args()

    try:
        asyncio.run(_run_fetch(args))
    except Exception as exc:
        console.print(f"[red]抓取流程發生錯誤：[/red]{exc}")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
