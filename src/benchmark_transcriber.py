"""Ground-truth CER, recall, and precision benchmark for ASMR transcript accuracy."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from opencc import OpenCC
from rich.console import Console
from rich.table import Table

console = Console()
_S2TW = OpenCC("s2tw")


def _normalize_text(txt: str, language: str) -> str:
    t = txt.strip()
    if language == "zh":
        t = _S2TW.convert(t)
        return re.sub(r"[^\u4e00-\u9fff\u3400-\u4dbf0-9]+", "", t)
    if language == "ja":
        return re.sub(r"[^\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff0-9]+", "", t)
    if language == "ko":
        return re.sub(r"[^\uac00-\ud7af0-9]+", "", t)
    return re.sub(r"[^a-z0-9]+", "", t.lower())


def _edit_stats(ref: str, hyp: str) -> dict[str, int]:
    """Levenshtein edit-distance breakdown (substitutions, deletions, insertions)."""
    n, m = len(ref), len(hyp)
    if n == 0:
        return {"sub": 0, "del": 0, "ins": m, "hit": 0}
    if m == 0:
        return {"sub": 0, "del": n, "ins": 0, "hit": 0}

    # Memory-efficient DP with backpointer matrix
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        ri = ref[i - 1]
        row_prev = dp[i - 1]
        row_cur = dp[i]
        for j in range(1, m + 1):
            cost = 0 if ri == hyp[j - 1] else 1
            a = row_prev[j] + 1
            b = row_cur[j - 1] + 1
            c = row_prev[j - 1] + cost
            row_cur[j] = a if (a <= b and a <= c) else (b if b <= c else c)

    i, j = n, m
    sub = dele = ins = hit = 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1):
            if ref[i - 1] == hyp[j - 1]:
                hit += 1
            else:
                sub += 1
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            dele += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return {"sub": sub, "del": dele, "ins": ins, "hit": hit}


def _extract_hyp_from_jsonl(jsonl_path: Path) -> tuple[str, int]:
    texts: list[str] = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        texts.append(str(r.get("text", "")))
    return "".join(texts), len(texts)


def _best_prefix_alignment_ref(ref_full: str, hyp_norm: str) -> str:
    """When hyp covers only the first N seconds of a track, align to the optimal prefix length of ref."""
    if not hyp_norm or not ref_full:
        return ref_full
    # Quick anchor search using the last 10 chars of hyp inside ref_full
    anchor_len = min(12, max(6, len(hyp_norm) // 8))
    best_end = len(ref_full)
    if len(ref_full) > int(len(hyp_norm) * 1.15):
        # Binary-like local scan over prefix ratios around len(hyp)
        lo = max(1, int(len(hyp_norm) * 0.70))
        hi = min(len(ref_full), int(len(hyp_norm) * 1.45))
        tail = hyp_norm[-anchor_len:]
        # Search best matching window for tail in [lo - anchor_len, hi]
        best_score = -1
        for pos in range(max(0, lo - anchor_len), max(1, hi - anchor_len + 1)):
            cand = ref_full[pos : pos + anchor_len]
            sc = sum(1 for a, b in zip(tail, cand) if a == b)
            if sc > best_score:
                best_score = sc
                best_end = pos + anchor_len
        if best_score < max(3, anchor_len // 2):
            best_end = min(len(ref_full), len(hyp_norm))
    return ref_full[:best_end]


def score_transcript(
    ref_text: str,
    hyp_jsonl: Path,
    language: str,
    prefix_align: bool = False,
) -> dict[str, Any]:
    ref_norm = _normalize_text(ref_text, language)
    hyp_raw, n_utts = _extract_hyp_from_jsonl(hyp_jsonl)
    hyp_norm = _normalize_text(hyp_raw, language)

    if prefix_align:
        ref_eval = _best_prefix_alignment_ref(ref_norm, hyp_norm)
    else:
        ref_eval = ref_norm

    stats = _edit_stats(ref_eval, hyp_norm)
    ref_len = max(1, len(ref_eval))
    hyp_len = max(1, len(hyp_norm))
    cer = (stats["sub"] + stats["del"] + stats["ins"]) / ref_len
    recall = stats["hit"] / ref_len
    precision = stats["hit"] / hyp_len
    return {
        "language": language,
        "utterances": n_utts,
        "ref_chars": len(ref_eval),
        "hyp_chars": len(hyp_norm),
        "hit": stats["hit"],
        "sub": stats["sub"],
        "del": stats["del"],
        "ins": stats["ins"],
        "cer_pct": round(100.0 * cer, 2),
        "recall_pct": round(100.0 * recall, 2),
        "precision_pct": round(100.0 * precision, 2),
        "ref_preview": ref_eval[:80],
        "hyp_preview": hyp_norm[:80],
    }


def _strip_script_headers(raw: str, start_marker: str | None = None, end_marker: str | None = None) -> str:
    txt = raw
    if start_marker and start_marker in txt:
        txt = txt.split(start_marker, 1)[1]
    if end_marker and end_marker in txt:
        txt = txt.split(end_marker, 1)[0]
    lines: list[str] = []
    for ln in txt.splitlines():
        s = ln.strip()
        if not s:
            continue
        if s.startswith("http") or s.startswith("WEBVTT") or "-->" in s or re.fullmatch(r"\d+", s):
            continue
        # Remove bracketed stage directions such as (輕笑) or （舔耳）
        s = re.sub(r"[（(][^）)]*[）)]", "", s)
        s = re.sub(r"[♪♡♥～~]", "", s).strip()
        if s:
            lines.append(s)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="計算轉錄逐字稿對照官方台本之 CER / Recall / Precision")
    parser.add_argument("--ref-file", required=True, help="官方台本 .txt / .vtt 路徑")
    parser.add_argument("--hyp-jsonl", action="append", required=True, help="待評測轉錄結果 .jsonl（格式可為 label=path 或 path）")
    parser.add_argument("--language", default="zh", choices=["zh", "ja", "ko", "en"])
    parser.add_argument("--start-marker", default=None, help="截斷起始標記字串")
    parser.add_argument("--end-marker", default=None, help="截斷結束標記字串")
    parser.add_argument("--prefix-align", action="store_true", help="當待評測檔案僅轉錄前段時自動對齊台本前綴")
    parser.add_argument("--out-json", default=None, help="可選：輸出評測 JSON")
    args = parser.parse_args()

    ref_raw = Path(args.ref_file).read_text(encoding="utf-8", errors="replace")
    ref_clean = _strip_script_headers(ref_raw, args.start_marker, args.end_marker)

    results: list[dict[str, Any]] = []
    tbl = Table(title=f"轉錄準確度評測（{Path(args.ref_file).name} | lang={args.language}）")
    tbl.add_column("版本", style="bold cyan")
    tbl.add_column("句數", justify="right")
    tbl.add_column("參考字數", justify="right")
    tbl.add_column("辨識字數", justify="right")
    tbl.add_column("CER ↓", justify="right")
    tbl.add_column("Recall ↑", justify="right")
    tbl.add_column("Precision ↑", justify="right")
    tbl.add_column("S / D / I", justify="right")

    for spec in args.hyp_jsonl:
        if "=" in spec and not Path(spec).exists():
            label, path_s = spec.split("=", 1)
        else:
            p = Path(spec)
            label, path_s = p.stem, spec
        res = score_transcript(ref_clean, Path(path_s), args.language, prefix_align=args.prefix_align)
        res["label"] = label
        results.append(res)
        tbl.add_row(
            label,
            str(res["utterances"]),
            str(res["ref_chars"]),
            str(res["hyp_chars"]),
            f"{res['cer_pct']:.2f}%",
            f"{res['recall_pct']:.2f}%",
            f"{res['precision_pct']:.2f}%",
            f"{res['sub']}/{res['del']}/{res['ins']}",
        )
    console.print(tbl)
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
