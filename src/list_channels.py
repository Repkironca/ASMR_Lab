"""List accessible Telegram channels/groups and scan hashtags & file types."""

from __future__ import annotations

import argparse
import asyncio
import re
from collections import Counter
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table
from telethon import TelegramClient

from .auth_telegram import require_authorized_client

console = Console()
_HASHTAG_RE = re.compile(r"#[^\s#@.,!?;:()\[\]{}\"'<>]+")


async def resolve_channel_entity(client: TelegramClient, channel_ref: str | int) -> Any:
    """Resolve channel @username, t.me link, or numeric ID into a Telethon entity."""
    if isinstance(channel_ref, int) or (
        isinstance(channel_ref, str) and channel_ref.lstrip("-").isdigit()
    ):
        target_id = int(channel_ref)
        try:
            return await client.get_entity(target_id)
        except Exception:
            # Fallback: scan dialogs so bare channel IDs or -100 IDs resolve reliably
            async for dialog in client.iter_dialogs():
                if dialog.id == target_id or getattr(dialog.entity, "id", None) == target_id:
                    return dialog.entity
            raise ValueError(f"找不到頻道 ID：{channel_ref}，請確認該帳號已加入此頻道/群組。")

    return await client.get_entity(str(channel_ref).strip())


async def _list_channels(client: TelegramClient) -> None:
    table = Table(title="已加入的 Telegram 頻道與群組")
    table.add_column("Index", justify="right", style="cyan")
    table.add_column("Title", style="bold")
    table.add_column("Username", style="green")
    table.add_column("Channel ID", justify="right", style="yellow")
    table.add_column("Type")

    idx = 0
    async for dialog in client.iter_dialogs():
        if not (dialog.is_channel or dialog.is_group):
            continue
        idx += 1
        entity = dialog.entity
        username = f"@{entity.username}" if getattr(entity, "username", None) else "-"
        if dialog.is_channel and not getattr(entity, "megagroup", False):
            kind = "Channel"
        elif getattr(entity, "megagroup", False):
            kind = "Supergroup"
        else:
            kind = "Group"
        table.add_row(str(idx), dialog.name or "(未命名)", username, str(dialog.id), kind)

    console.print(table)
    if idx == 0:
        console.print("[yellow]未偵測到任何頻道或群組。[/yellow]")


async def _scan_channel_tags(client: TelegramClient, channel_ref: str, limit: int) -> None:
    entity = await resolve_channel_entity(client, channel_ref)
    title = getattr(entity, "title", None) or getattr(entity, "username", None) or str(channel_ref)
    console.print(f"[cyan]正在掃描頻道：[/cyan]{title}（最近 {limit} 則訊息）...")

    tag_counter: Counter[str] = Counter()
    ext_counter: Counter[str] = Counter()
    msg_count = 0
    media_count = 0

    async for msg in client.iter_messages(entity, limit=limit):
        msg_count += 1
        text = msg.raw_text or ""
        for tag in _HASHTAG_RE.findall(text):
            tag_counter[tag] += 1

        if msg.file:
            media_count += 1
            ext = (Path(msg.file.name).suffix if msg.file.name else (msg.file.ext or "")).lower()
            if not ext and msg.file.ext:
                ext = msg.file.ext.lower()
            ext_counter[ext or "(unknown)"] += 1

    console.print(f"已掃描 {msg_count} 則訊息，其中 {media_count} 則含檔案附件。\n")

    tag_table = Table(title="常見標籤 Top 30")
    tag_table.add_column("Hashtag", style="green")
    tag_table.add_column("Count", justify="right", style="cyan")
    for tag, cnt in tag_counter.most_common(30):
        tag_table.add_row(tag, str(cnt))
    console.print(tag_table)

    ext_table = Table(title="檔案副檔名分佈")
    ext_table.add_column("Extension", style="yellow")
    ext_table.add_column("Count", justify="right", style="cyan")
    for ext, cnt in ext_counter.most_common():
        ext_table.add_row(ext, str(cnt))
    console.print(ext_table)


async def _run(args: argparse.Namespace) -> None:
    client = await require_authorized_client(args.env)
    try:
        if args.scan_tags:
            await _scan_channel_tags(client, args.scan_tags, args.limit)
        else:
            await _list_channels(client)
    finally:
        await client.disconnect()


def main() -> None:
    parser = argparse.ArgumentParser(description="列出 Telegram 頻道並掃描常用標籤與檔案格式")
    parser.add_argument("--env", default=None, help="指定 .env 路徑")
    parser.add_argument(
        "--scan-tags",
        default=None,
        help="掃描指定頻道 (@username 或 Channel ID) 的高頻 #標籤 與副檔名",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=300,
        help="搭配 --scan-tags 使用，最多掃描幾則最新訊息（預設 300）",
    )
    args = parser.parse_args()

    try:
        asyncio.run(_run(args))
    except Exception as exc:
        console.print(f"[red]執行失敗：[/red]{exc}")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
