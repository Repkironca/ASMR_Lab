"""Configuration, credential, path, and disk-space utilities."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

import imageio_ffmpeg
import yaml
from dotenv import load_dotenv


def get_project_root() -> Path:
    """Return the ASMR_Lab workspace root directory."""
    return Path(__file__).resolve().parent.parent


def resolve_path(path_value: str | Path, base_dir: Path | None = None) -> Path:
    """Resolve a possibly relative path against base_dir or project root."""
    p = Path(path_value)
    if p.is_absolute():
        return p
    root = base_dir if base_dir is not None else get_project_root()
    return (root / p).resolve()


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration and resolve standard storage paths."""
    root = get_project_root()
    cfg_file = resolve_path(config_path, root) if config_path else (root / "config.yaml")
    if not cfg_file.exists():
        raise FileNotFoundError(f"找不到設定檔：{cfg_file}")

    with cfg_file.open("r", encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f) or {}

    base_dir = cfg_file.parent
    storage = cfg.setdefault("storage", {})
    for key, default_rel in (
        ("output_dir", "data/audio"),
        ("tmp_dir", "data/tmp"),
        ("quarantine_dir", "data/quarantine"),
        ("manifest_db", "data/manifest.db"),
    ):
        storage[key] = str(resolve_path(storage.get(key, default_rel), base_dir))

    cfg["_config_path"] = str(cfg_file)
    cfg["_project_root"] = str(base_dir)
    return cfg


def ensure_storage_dirs(cfg: dict[str, Any]) -> None:
    """Ensure all configured runtime directories exist."""
    storage = cfg["storage"]
    for key in ("output_dir", "tmp_dir", "quarantine_dir"):
        Path(storage[key]).mkdir(parents=True, exist_ok=True)
    Path(storage["manifest_db"]).parent.mkdir(parents=True, exist_ok=True)


def get_telegram_credentials(env_path: str | Path | None = None) -> tuple[int, str, Path]:
    """Load and validate Telegram API credentials from .env."""
    root = get_project_root()
    dotenv_file = resolve_path(env_path, root) if env_path else (root / ".env")
    if dotenv_file.exists():
        load_dotenv(dotenv_path=dotenv_file, override=False)
    else:
        load_dotenv(override=False)

    api_id_raw = os.getenv("TG_API_ID", "").strip()
    api_hash = os.getenv("TG_API_HASH", "").strip()
    session_name = os.getenv("TG_SESSION_NAME", "asmr_lab").strip() or "asmr_lab"

    if not api_id_raw or api_id_raw == "12345678":
        raise RuntimeError(
            "尚未設定有效的 TG_API_ID。請複製 .env.example 為 .env，"
            "並前往 https://my.telegram.org 取得 api_id 與 api_hash 填入。"
        )
    if not api_hash or api_hash == "your_api_hash_here":
        raise RuntimeError(
            "尚未設定有效的 TG_API_HASH。請前往 https://my.telegram.org 取得後填入 .env。"
        )

    try:
        api_id = int(api_id_raw)
    except ValueError as exc:
        raise RuntimeError(f"TG_API_ID 必須為整數，目前值為：{api_id_raw!r}") from exc

    session_path = resolve_path(session_name, root)
    return api_id, api_hash, session_path


def get_ffmpeg_exe() -> str:
    """Return system ffmpeg path if available, else bundled imageio-ffmpeg binary."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def get_free_disk_gb(path: str | Path) -> float:
    """Return free disk space in GB for the drive containing path."""
    target = Path(path)
    probe = target if target.exists() else target.parent
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    return usage.free / (1024**3)


def get_dir_size_gb(path: str | Path) -> float:
    """Return cumulative size in GB of all files under path."""
    target = Path(path)
    if not target.exists():
        return 0.0
    total_bytes = 0
    for dirpath, _, filenames in os.walk(target):
        for name in filenames:
            fp = Path(dirpath) / name
            try:
                total_bytes += fp.stat().st_size
            except OSError:
                continue
    return total_bytes / (1024**3)
