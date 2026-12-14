"""Inspect ASMR_Lab manifest.db statistics and disk budget."""

from __future__ import annotations

import argparse
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .config_loader import get_dir_size_gb, get_free_disk_gb, load_config
from .db import get_summary_stats

console = Console()


def main() -> None:
    parser = argparse.ArgumentParser(description="檢視本地 ASMR 資料集統計報表")
    parser.add_argument("--config", default="config.yaml", help="YAML 設定檔路徑")
    parser.add_argument("--db", default=None, help="直接指定 manifest.db 路徑（覆蓋 config.yaml）")
    args = parser.parse_args()

    cfg = load_config(args.config)
    storage = cfg["storage"]
    db_path = Path(args.db) if args.db else Path(storage["manifest_db"])
    output_dir = Path(storage["output_dir"])

    stats = get_summary_stats(db_path)
    overall = stats["overall"]
    total_hours = float(overall.get("total_duration_sec") or 0.0) / 3600.0
    total_gb = float(overall.get("total_flac_bytes") or 0) / (1024**3)
    avg_ild = overall.get("avg_ild_std_db")
    avg_ild_str = f"{avg_ild:.2f} dB" if avg_ild is not None else "-"

    free_gb = get_free_disk_gb(output_dir)
    used_gb = get_dir_size_gb(output_dir)
    cap_gb = float(storage.get("max_dataset_gb", 40.0))

    console.print(
        Panel(
            f"總音檔數：[bold cyan]{overall.get('total_items', 0)}[/bold cyan]\n"
            f"總時長：[bold green]{total_hours:.2f} 小時[/bold green]\n"
            f"FLAC 總容量：[bold yellow]{total_gb:.3f} GB[/bold yellow]（資料夾實佔 {used_gb:.3f} / 上限 {cap_gb:.1f} GB）\n"
            f"平均雙耳 ILD 標準差：[bold]{avg_ild_str}[/bold]\n"
            f"硬碟剩餘空間：[bold]{free_gb:.1f} GB[/bold]",
            title="ASMR_Lab 資料集總覽",
        )
    )

    lang_table = Table(title="依語系池分佈 (language_pool)")
    lang_table.add_column("Language Pool", style="green")
    lang_table.add_column("Count", justify="right")
    lang_table.add_column("Hours", justify="right", style="cyan")
    lang_table.add_column("Size (GB)", justify="right", style="yellow")
    lang_table.add_column("Avg ILD Std (dB)", justify="right")
    for row in stats["by_language"]:
        ild_v = row["avg_ild_std_db"]
        lang_table.add_row(
            row["language_pool"],
            str(row["count"]),
            f"{row['duration_sec'] / 3600.0:.2f}",
            f"{row['flac_bytes'] / (1024**3):.3f}",
            f"{ild_v:.2f}" if ild_v is not None else "-",
        )
    console.print(lang_table)

    tier_table = Table(title="依音質分級 (quality_tier)")
    tier_table.add_column("Quality Tier", style="bold")
    tier_table.add_column("Count", justify="right")
    tier_table.add_column("Hours", justify="right", style="cyan")
    tier_table.add_column("Size (GB)", justify="right", style="yellow")
    tier_table.add_column("Avg ILD (dB)", justify="right")
    tier_table.add_column("Avg 16-20kHz (dB)", justify="right")
    for row in stats["by_tier"]:
        ild_v = row["avg_ild_std_db"]
        hf_v = row["avg_hf_db"]
        tier_table.add_row(
            row["quality_tier"],
            str(row["count"]),
            f"{row['duration_sec'] / 3600.0:.2f}",
            f"{row['flac_bytes'] / (1024**3):.3f}",
            f"{ild_v:.2f}" if ild_v is not None else "-",
            f"{hf_v:.2f}" if hf_v is not None else "-",
        )
    console.print(tier_table)

    if stats["top_tags"]:
        tag_table = Table(title="常見標籤 Top 20")
        tag_table.add_column("Tag", style="green")
        tag_table.add_column("Count", justify="right", style="cyan")
        for tag, cnt in stats["top_tags"]:
            tag_table.add_row(tag, str(cnt))
        console.print(tag_table)


if __name__ == "__main__":
    main()
