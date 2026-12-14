"""SQLite manifest store for downloaded and audited audio items."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_key TEXT UNIQUE NOT NULL,
    channel_ref TEXT,
    channel_id INTEGER,
    msg_id INTEGER,
    file_unique_id TEXT,
    job_name TEXT,
    language_pool TEXT,
    matched_tags TEXT,
    caption_snippet TEXT,
    orig_filename TEXT,
    orig_ext TEXT,
    orig_size_bytes INTEGER,
    local_path TEXT,
    flac_size_bytes INTEGER,
    duration_sec REAL,
    sample_rate INTEGER,
    channels INTEGER,
    rms_db REAL,
    peak_db REAL,
    lr_correlation REAL,
    side_mid_db REAL,
    ild_std_db REAL,
    hf_16k_20k_db REAL,
    quality_tier TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_items_tier ON items (quality_tier);
CREATE INDEX IF NOT EXISTS idx_items_lang ON items (language_pool);
CREATE INDEX IF NOT EXISTS idx_items_job ON items (job_name);
"""


def connect_db(db_path: str | Path) -> sqlite3.Connection:
    """Open SQLite connection with row factory and WAL mode enabled."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def init_db(db_path: str | Path) -> sqlite3.Connection:
    """Initialize manifest schema and return an open connection."""
    conn = connect_db(db_path)
    conn.executescript(SCHEMA_SQL)
    conn.commit()
    return conn


def exists_source_key(conn: sqlite3.Connection, source_key: str) -> bool:
    """Return True if source_key has already been recorded in items."""
    row = conn.execute(
        "SELECT 1 FROM items WHERE source_key = ? LIMIT 1", (source_key,)
    ).fetchone()
    return row is not None


def insert_item(conn: sqlite3.Connection, item: dict[str, Any]) -> None:
    """Insert or replace an audio manifest record."""
    matched_tags = item.get("matched_tags", [])
    if not isinstance(matched_tags, str):
        matched_tags = json.dumps(matched_tags, ensure_ascii=False)

    created_at = item.get("created_at") or datetime.now(timezone.utc).isoformat()
    payload = {
        "source_key": item["source_key"],
        "channel_ref": item.get("channel_ref"),
        "channel_id": item.get("channel_id"),
        "msg_id": item.get("msg_id"),
        "file_unique_id": item.get("file_unique_id"),
        "job_name": item.get("job_name"),
        "language_pool": item.get("language_pool"),
        "matched_tags": matched_tags,
        "caption_snippet": item.get("caption_snippet"),
        "orig_filename": item.get("orig_filename"),
        "orig_ext": item.get("orig_ext"),
        "orig_size_bytes": item.get("orig_size_bytes"),
        "local_path": item.get("local_path"),
        "flac_size_bytes": item.get("flac_size_bytes"),
        "duration_sec": item.get("duration_sec"),
        "sample_rate": item.get("sample_rate"),
        "channels": item.get("channels"),
        "rms_db": item.get("rms_db"),
        "peak_db": item.get("peak_db"),
        "lr_correlation": item.get("lr_correlation"),
        "side_mid_db": item.get("side_mid_db"),
        "ild_std_db": item.get("ild_std_db"),
        "hf_16k_20k_db": item.get("hf_16k_20k_db"),
        "quality_tier": item.get("quality_tier"),
        "created_at": created_at,
    }
    conn.execute(
        """
        INSERT OR REPLACE INTO items (
            source_key, channel_ref, channel_id, msg_id, file_unique_id,
            job_name, language_pool, matched_tags, caption_snippet,
            orig_filename, orig_ext, orig_size_bytes, local_path, flac_size_bytes,
            duration_sec, sample_rate, channels, rms_db, peak_db,
            lr_correlation, side_mid_db, ild_std_db, hf_16k_20k_db,
            quality_tier, created_at
        ) VALUES (
            :source_key, :channel_ref, :channel_id, :msg_id, :file_unique_id,
            :job_name, :language_pool, :matched_tags, :caption_snippet,
            :orig_filename, :orig_ext, :orig_size_bytes, :local_path, :flac_size_bytes,
            :duration_sec, :sample_rate, :channels, :rms_db, :peak_db,
            :lr_correlation, :side_mid_db, :ild_std_db, :hf_16k_20k_db,
            :quality_tier, :created_at
        )
        """,
        payload,
    )
    conn.commit()


def get_summary_stats(db_path: str | Path) -> dict[str, Any]:
    """Aggregate dataset counts, durations, sizes, and top tags from manifest.db."""
    conn = init_db(db_path)
    try:
        overall = conn.execute(
            """
            SELECT
                COUNT(*) AS total_items,
                COALESCE(SUM(duration_sec), 0.0) AS total_duration_sec,
                COALESCE(SUM(flac_size_bytes), 0) AS total_flac_bytes,
                AVG(ild_std_db) AS avg_ild_std_db
            FROM items
            """
        ).fetchone()

        by_lang = [
            dict(r)
            for r in conn.execute(
                """
                SELECT
                    COALESCE(language_pool, 'unknown') AS language_pool,
                    COUNT(*) AS count,
                    COALESCE(SUM(duration_sec), 0.0) AS duration_sec,
                    COALESCE(SUM(flac_size_bytes), 0) AS flac_bytes,
                    AVG(ild_std_db) AS avg_ild_std_db
                FROM items
                GROUP BY language_pool
                ORDER BY duration_sec DESC
                """
            ).fetchall()
        ]

        by_tier = [
            dict(r)
            for r in conn.execute(
                """
                SELECT
                    COALESCE(quality_tier, 'UNKNOWN') AS quality_tier,
                    COUNT(*) AS count,
                    COALESCE(SUM(duration_sec), 0.0) AS duration_sec,
                    COALESCE(SUM(flac_size_bytes), 0) AS flac_bytes,
                    AVG(ild_std_db) AS avg_ild_std_db,
                    AVG(hf_16k_20k_db) AS avg_hf_db
                FROM items
                GROUP BY quality_tier
                ORDER BY count DESC
                """
            ).fetchall()
        ]

        tag_counts: dict[str, int] = {}
        for row in conn.execute("SELECT matched_tags FROM items").fetchall():
            raw = row["matched_tags"]
            if not raw:
                continue
            try:
                tags = json.loads(raw)
            except json.JSONDecodeError:
                continue
            for t in tags:
                tag_counts[t] = tag_counts.get(t, 0) + 1

        top_tags = sorted(tag_counts.items(), key=lambda kv: kv[1], reverse=True)[:20]

        return {
            "overall": dict(overall) if overall else {},
            "by_language": by_lang,
            "by_tier": by_tier,
            "top_tags": top_tags,
        }
    finally:
        conn.close()
