"""Colab T4 worker: extract LAION-CLAP embeddings & zero-shot category scores for ASMR clips."""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import ClapModel, ClapProcessor


def _extract_tensor(out: object) -> torch.Tensor:
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    if isinstance(out, (tuple, list)):
        return out[0]
    return out  # type: ignore[return-value]


def _l2_normalize_np(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    return mat / np.maximum(norms, 1e-12)


def _split_windows_10s(wave: np.ndarray, sr: int = 48000) -> list[np.ndarray]:
    win = 10 * sr  # 480,000 samples = LAION-CLAP native 10s window
    n = wave.shape[0]
    if n <= int(11.5 * sr):
        return [wave[:win]]
    windows = [wave[:win]]
    if n >= int(18.0 * sr):
        mid0 = max(0, (n - win) // 2)
        windows.append(wave[mid0 : mid0 + win])
    windows.append(wave[-win:])
    return windows


def _read_audio_48k_mono(path: Path) -> tuple[np.ndarray, int]:
    try:
        wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = np.mean(wav, axis=1).astype(np.float32)
        if sr == 48000:
            return wav, 48000
    except Exception:
        pass
    proc = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "-ac",
            "1",
            "-ar",
            "48000",
            "-",
        ],
        capture_output=True,
        check=True,
    )
    return np.frombuffer(proc.stdout, dtype=np.float32).copy(), 48000


def main() -> None:
    t0 = time.time()
    clips_root = Path(os.environ.get("ASMR_CLAP_PACK_DIR", "/content/clap_pack_48k"))
    out_dir = Path(os.environ.get("ASMR_CLAP_OUT_DIR", "/content/clap_out"))
    out_dir.mkdir(parents=True, exist_ok=True)

    meta_path = clips_root / "metadata.jsonl"
    bank_path = clips_root / "candidate_bank.json"
    if not meta_path.exists() or not bank_path.exists():
        raise FileNotFoundError(f"找不到 {meta_path} 或 {bank_path}")

    records = [json.loads(l) for l in meta_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    bank = json.loads(bank_path.read_text(encoding="utf-8"))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = os.environ.get("ASMR_CLAP_MODEL", "laion/larger_clap_general")
    print(f"Loading {model_id} on {device} (clips={len(records)}, categories={len(bank)})...", flush=True)

    processor = ClapProcessor.from_pretrained(model_id)
    model = ClapModel.from_pretrained(model_id).to(device)
    model.eval()

    # 1. Encode candidate category prompt ensembles into (C, 512) normalized text embeddings
    cat_ids: list[str] = []
    cat_zh: dict[str, str] = {}
    text_vecs: list[np.ndarray] = []
    with torch.no_grad():
        for cat in bank:
            cid = str(cat["id"])
            cat_ids.append(cid)
            cat_zh[cid] = str(cat["zh_name"])
            prompts = [str(p) for p in cat["prompts"]]
            t_in = processor.tokenizer(prompts, padding=True, truncation=True, return_tensors="pt")
            t_in = {k: v.to(device) for k, v in t_in.items()}
            t_out = _extract_tensor(model.get_text_features(**t_in)).detach().cpu().numpy().astype(np.float32)
            t_out = _l2_normalize_np(t_out)
            mean_v = np.mean(t_out, axis=0, keepdims=True)
            mean_v = _l2_normalize_np(mean_v)[0]
            text_vecs.append(mean_v)
    text_embeds = _l2_normalize_np(np.stack(text_vecs, axis=0)).astype(np.float32)

    # 2. Extract batched multi-window audio embeddings
    win_waves: list[np.ndarray] = []
    clip_win_spans: list[tuple[int, int, str]] = []
    for rec in records:
        p = clips_root / rec["pack_file"]
        if not p.exists():
            continue
        wav, sr = _read_audio_48k_mono(p)
        wins = _split_windows_10s(wav, sr=sr)
        start_i = len(win_waves)
        win_waves.extend(wins)
        end_i = len(win_waves)
        clip_win_spans.append((start_i, end_i, rec["file_name"]))

    print(f"Prepared {len(win_waves)} deterministic 10s windows across {len(clip_win_spans)} clips.", flush=True)

    batch_size = int(os.environ.get("ASMR_CLAP_BATCH", "16"))
    all_win_vecs: list[np.ndarray] = []
    with torch.no_grad():
        for b0 in range(0, len(win_waves), batch_size):
            batch = win_waves[b0 : b0 + batch_size]
            a_in = processor.feature_extractor(batch, sampling_rate=48000, return_tensors="pt")
            a_in = {k: v.to(device) for k, v in a_in.items()}
            a_out = _extract_tensor(model.get_audio_features(**a_in)).detach().cpu().numpy().astype(np.float32)
            all_win_vecs.append(_l2_normalize_np(a_out))
            done_n = min(b0 + batch_size, len(win_waves))
            if done_n % 160 == 0 or done_n == len(win_waves):
                print(f"  CLAP window progress: {done_n}/{len(win_waves)} ({time.time() - t0:.1f}s)", flush=True)

    win_mat = np.concatenate(all_win_vecs, axis=0) if all_win_vecs else np.zeros((0, text_embeds.shape[1]), dtype=np.float32)

    file_names: list[str] = []
    clip_vecs: list[np.ndarray] = []
    zeroshot_lines: list[str] = []
    tau = 0.045

    for s_i, e_i, fname in clip_win_spans:
        sub = win_mat[s_i:e_i]
        cvec = np.mean(sub, axis=0)
        cvec = (cvec / max(float(np.linalg.norm(cvec)), 1e-12)).astype(np.float32)
        file_names.append(fname)
        clip_vecs.append(cvec)

        cos = cvec @ text_embeds.T
        scaled = (cos - np.max(cos)) / tau
        probs = np.exp(scaled)
        probs /= max(float(np.sum(probs)), 1e-12)
        top_idx = np.argsort(probs)[::-1][:5]
        top5 = [
            {
                "id": cat_ids[int(ti)],
                "zh_name": cat_zh[cat_ids[int(ti)]],
                "prob_pct": round(float(probs[int(ti)] * 100.0), 1),
                "raw_cos": round(float(cos[int(ti)]), 4),
            }
            for ti in top_idx
        ]
        zeroshot_lines.append(json.dumps({"file_name": fname, "top5": top5}, ensure_ascii=False))

    audio_embeds = np.stack(clip_vecs, axis=0).astype(np.float32)
    np.savez(
        str(out_dir / "clap_embeddings.npz"),
        file_names=np.array(file_names),
        audio_embeds=audio_embeds,
        text_embeds=text_embeds,
        category_ids=np.array(cat_ids),
    )
    (out_dir / "clap_zeroshot.jsonl").write_text("\n".join(zeroshot_lines) + "\n", encoding="utf-8")
    print(f"CLAP_DONE clips={len(file_names)} shape={audio_embeds.shape} elapsed={time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
