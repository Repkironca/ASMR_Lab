"""Interactive Telegram authentication helper using Telethon."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from rich.console import Console
from telethon import TelegramClient

from .config_loader import get_telegram_credentials

console = Console()


def build_client(env_path: str | Path | None = None) -> TelegramClient:
    """Create a Telethon TelegramClient from .env credentials."""
    api_id, api_hash, session_path = get_telegram_credentials(env_path)
    return TelegramClient(str(session_path), api_id, api_hash)


async def require_authorized_client(env_path: str | Path | None = None) -> TelegramClient:
    """Connect TelegramClient and verify an authorized session exists."""
    client = build_client(env_path)
    await client.connect()
    if not await client.is_user_authorized():
        await client.disconnect()
        raise RuntimeError(
            "尚未完成 Telegram 登入授權。請先在終端機執行：\n"
            "  .\\.venv\\Scripts\\python.exe -m src.auth_telegram"
        )
    return client


async def _run_auth(env_path: str | Path | None) -> None:
    _, _, session_path = get_telegram_credentials(env_path)
    console.print("[cyan]正在啟動 Telegram 官方 API 授權流程...[/cyan]")
    console.print("請依提示輸入手機號碼（含國碼，如 +886912345678）、Telegram Desktop 收到的驗證碼，以及兩步驟密碼（若有）。")

    client = build_client(env_path)
    await client.start()
    try:
        me = await client.get_me()
        display_name = " ".join(
            part for part in (getattr(me, "first_name", ""), getattr(me, "last_name", "")) if part
        ).strip()
        username = f"@{me.username}" if getattr(me, "username", None) else "(無 username)"
        console.print(
            f"[green]授權成功！[/green] 已登入：{display_name} {username} (ID: {me.id})"
        )
        console.print(f"Session 檔案已儲存於：{session_path}.session")
    finally:
        await client.disconnect()


def main() -> None:
    parser = argparse.ArgumentParser(description="登入並建立本機 Telegram Telethon Session")
    parser.add_argument("--env", default=None, help="指定 .env 檔案路徑（預設為專案根目錄 .env）")
    args = parser.parse_args()

    try:
        asyncio.run(_run_auth(args.env))
    except Exception as exc:
        console.print(f"[red]授權失敗：[/red]{exc}")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
