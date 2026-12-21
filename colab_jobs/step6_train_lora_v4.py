"""Staged Colab GPU script: Train LoRA v4 (clean wet licking + rapid ear rubbing) and generate 5-min dual bed + 30s rub test."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from diffusers import StableAudioPipeline
from diffusers.models.embeddings import get_1d_rotary_pos_embed
from huggingface_hub import login
from peft import LoraConfig

import step2_train_v3_and_gen20min as s2

_NEG_PROMPT_V4 = (
    "human speech, talking, whispering words, voice, singing, ear cleaning, cotton swab, "
    "music, BGM, melody, mic hiss, white noise, static, loud click, water balloon thump, harsh distortion"
)

_P4_GENTLE = (
    "binaural close-up ASMR, authentic wet close-mic tongue ear licking, crisp delicate saliva micro-texture, "
    "left ear dominant, slow pace, delicate soft close-mic texture, with natural breathing pauses, ultra clean silent background"
)
_P4_WARM = (
    "binaural close-up ASMR, authentic wet close-mic tongue ear licking, crisp delicate saliva micro-texture, "
    "left ear dominant, medium pace, moist rhythmic saliva texture, with natural breathing pauses, ultra clean silent background"
)
_P4_TEASE = (
    "binaural close-up ASMR, authentic wet close-mic tongue ear licking, crisp delicate saliva micro-texture, "
    "left ear dominant, medium pace, wet intense saliva texture, continuous steady flow, ultra clean silent background"
)
_P4_CLIMAX = (
    "binaural close-up ASMR, intense deep enveloping wet ear licking and suction, rich warm ear pressure, sensual erotic climax, "
    "left ear dominant, fast pace, wet intense saliva texture, continuous steady flow, ultra clean silent background"
)
_P4_RAPID_RUB = (
    "binaural close-up ASMR, rapid fast ear rubbing and gentle skin massage, enveloping warm binaural friction, fast rhythmic texture, "
    "both ears simultaneously, dual binaural, fast pace, crisp warm continuous skin friction, continuous steady flow, ultra clean silent background"
)


def _blueprints_v4() -> list[tuple[str, str, int, list[str]]]:
    # 8 chunks x 38.3s stride -> ~306s dual-stream bed + 1 standalone 38s rapid ear-rubbing skill sample
    bed_prompts = [
        _P4_GENTLE,
        _P4_GENTLE,
        _P4_WARM,
        _P4_WARM,
        _P4_TEASE,
        _P4_TEASE,
        _P4_CLIMAX,
        _P4_CLIMAX,
    ]
    return [
        ("bed_L", "L", 4101, bed_prompts),
        ("bed_R", "R", 4201, bed_prompts),
        ("rub_test", "C", 4901, [_P4_RAPID_RUB]),
    ]


def _stage_train_v4(args: argparse.Namespace, out_dir: Path, lora_save_dir: Path, device: str, vram_gb: float, amp_dtype: torch.dtype, infer_steps: int) -> None:
    dataset_dir = Path(args.dataset_dir)
    meta_path = dataset_dir / "metadata.jsonl"
    records = [json.loads(l) for l in meta_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"[v4 train] Loaded {len(records)} records from {meta_path}")

    pipe = StableAudioPipeline.from_pretrained("stabilityai/stable-audio-open-1.0", torch_dtype=torch.float32)
    sr = int(pipe.vae.config.sampling_rate)
    hop = int(pipe.vae.hop_length)
    latent_len = int(pipe.transformer.config.sample_size)
    target_samples = latent_len * hop

    cache_path = out_dir / "cached_latents_v4.pt"
    if cache_path.exists():
        cached_items = torch.load(str(cache_path), weights_only=False)
        pipe.transformer.to("cpu")
        print(f"[v4 train] Loaded cached latents: {len(cached_items)}")
    else:
        pipe.vae.to(device).eval()
        pipe.text_encoder.to(device).eval()
        pipe.projection_model.to(device).eval()
        pipe.transformer.to("cpu")

        cond_cache: dict[tuple[str, float], tuple[torch.Tensor, torch.Tensor]] = {}
        cached_items = []
        batch_buf: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        use_fp16_vae: bool | None = None if device == "cuda" else False

        def _get_cond(prompt_txt: str, sec_val: float) -> tuple[torch.Tensor, torch.Tensor]:
            min_v = max(1.0, float(pipe.projection_model.config.min_value))
            max_v = min(47.5, float(pipe.projection_model.config.max_value))
            sc = round(max(min_v, min(max_v, sec_val)), 1)
            k = (prompt_txt, sc)
            if k not in cond_cache:
                with torch.no_grad():
                    pe = pipe.encode_prompt(prompt_txt, device=device, do_classifier_free_guidance=False)
                    ss, se = pipe.encode_duration(0.0, sc, device=device, do_classifier_free_guidance=False, batch_size=1)
                    cond_cache[k] = (
                        torch.cat([pe, ss, se], dim=1)[0].half().cpu(),
                        torch.cat([ss, se], dim=2)[0].half().cpu(),
                    )
            return cond_cache[k]

        def _flush() -> None:
            nonlocal use_fp16_vae
            if not batch_buf:
                return
            bw = torch.stack([x[0] for x in batch_buf]).to(device)
            if use_fp16_vae is None:
                d32 = pipe.vae.encode(bw).latent_dist
                use_fast = False
                try:
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        d16 = pipe.vae.encode(bw).latent_dist
                    if torch.isfinite(d16.mean).all() and float((d16.mean.float() - d32.mean.float()).abs().max().item()) < 0.05:
                        use_fast = True
                except Exception:
                    use_fast = False
                use_fp16_vae = use_fast
                dist = d16 if use_fp16_vae else d32
            elif use_fp16_vae:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    dist = pipe.vae.encode(bw).latent_dist
                if not torch.isfinite(dist.mean).all():
                    dist = pipe.vae.encode(bw).latent_dist
            else:
                dist = pipe.vae.encode(bw).latent_dist
            mc, sc = dist.mean.half().cpu(), dist.std.half().cpu()
            for bi, (_, eh, gh) in enumerate(batch_buf):
                cached_items.append({"mean": mc[bi], "std": sc[bi], "enc_h": eh, "glob_h": gh})
            batch_buf.clear()

        with torch.no_grad():
            for idx, rec in enumerate(records, start=1):
                cp = dataset_dir / rec["file_name"]
                if not cp.exists():
                    continue
                arr, fs = sf.read(str(cp), dtype="float32", always_2d=True)
                if arr.shape[1] < 2 or fs != sr:
                    continue
                orig_sec = min(arr.shape[0] / sr, target_samples / sr)
                wav = torch.from_numpy(arr[:target_samples, :2].T.copy())
                wav = s2._apply_tail_fade(wav, sr, fade_ms=20.0)
                if wav.shape[1] < target_samples:
                    wav = F.pad(wav, (0, target_samples - wav.shape[1]))
                variants = [(wav, rec["prompt"])]
                if rec.get("ear_side") in ("left_ear", "right_ear", "alternating_binaural"):
                    variants.append((wav[[1, 0], :], s2._swap_prompt_lr(rec["prompt"])))
                for vw, vp in variants:
                    eh, gh = _get_cond(vp, orig_sec)
                    batch_buf.append((vw, eh, gh))
                    if len(batch_buf) >= 2:
                        _flush()
                if idx % 100 == 0 or idx == len(records):
                    if idx == len(records):
                        _flush()
                    print(f"  Cached {idx}/{len(records)} -> {len(cached_items)} samples")
            _flush()

        pipe.vae.to("cpu")
        pipe.text_encoder.to("cpu")
        pipe.projection_model.to("cpu")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        torch.save(cached_items, str(cache_path))

    pipe.transformer.to(device=device, dtype=amp_dtype)
    targets = s2._discover_lora_targets(pipe.transformer)
    lora_cfg = LoraConfig(r=args.lora_rank, lora_alpha=args.lora_rank * 2, lora_dropout=0.05, bias="none", target_modules=targets)
    from peft import get_peft_model
    transformer = get_peft_model(pipe.transformer, lora_cfg)
    transformer.print_trainable_parameters()
    for p in transformer.parameters():
        p.data = p.data.float() if p.requires_grad else p.data.to(amp_dtype)

    trainable = [p for p in transformer.parameters() if p.requires_grad]
    ema_decay = 0.995
    ema_shadow = [p.detach().clone().float() for p in trainable]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-2)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    warmup = min(100, max(10, args.steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda st: (st + 1) / warmup if st < warmup else max(0.08, 0.5 * (1.0 + math.cos(math.pi * (st - warmup) / max(1, args.steps - warmup)))),
    )
    rotary = get_1d_rotary_pos_embed(pipe.rotary_embed_dim, latent_len + 1, use_real=True, repeat_interleave_real=False)
    rotary = tuple(r.to(device=device, dtype=amp_dtype) for r in rotary) if isinstance(rotary, tuple) else rotary.to(device=device, dtype=amp_dtype)

    mb, ga, use_gc = (4, 2, False) if vram_gb >= 22.0 else (1, 8, True)
    if vram_gb >= 22.0:
        mb, ga, use_gc = 4, 2, False
    else:
        mb, ga, use_gc = 1, 8, True
    if use_gc:
        pipe.transformer.enable_gradient_checkpointing()
    print(f"[v4 train] Config: mb={mb}, ga={ga}, grad_ckpt={use_gc}, steps={args.steps}")
    transformer.train()

    indices = list(range(len(cached_items)))
    ptr = len(indices)
    loss_hist: list[dict[str, float]] = []
    t0 = time.time()

    def _next(bs: int):
        nonlocal ptr
        ms, ss, es, gs = [], [], [], []
        for _ in range(bs):
            if ptr >= len(indices):
                random.shuffle(indices)
                ptr = 0
            it = cached_items[indices[ptr]]
            ptr += 1
            ms.append(it["mean"]); ss.append(it["std"]); es.append(it["enc_h"]); gs.append(it["glob_h"])
        mb_t = torch.stack(ms).float().to(device)
        sb_t = torch.stack(ss).float().to(device)
        return mb_t + sb_t * torch.randn_like(sb_t), torch.stack(es).to(device), torch.stack(gs).to(device)

    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        acc = 0.0
        for _ in range(ga):
            x0, eb, gb = _next(mb)
            t = torch.sigmoid(torch.randn(mb, device=device)).clamp(1e-4, 1.0 - 1e-4)
            phi = t * (0.5 * math.pi)
            al = torch.cos(phi).view(mb, 1, 1)
            sg = torch.sin(phi).view(mb, 1, 1)
            eps = torch.randn_like(x0)
            nl = al * x0 + sg * eps
            vt = al * eps - sg * x0
            dm = torch.rand(mb, device=device) < 0.10
            if torch.any(dm):
                eb = eb.clone(); eb[dm] = 0.0
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                li = nl.to(amp_dtype)
                if use_gc:
                    li = li.requires_grad_(True)
                vp = transformer(li, t, encoder_hidden_states=eb.to(amp_dtype), global_hidden_states=gb.to(amp_dtype), rotary_embedding=rotary, return_dict=False)[0]
                loss = F.mse_loss(vp.float(), vt.float()) / float(ga)
            scaler.scale(loss).backward()
            acc += float(loss.item())
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        with torch.no_grad():
            for sp, p in zip(ema_shadow, trainable):
                sp.mul_(ema_decay).add_(p.detach().float(), alpha=1.0 - ema_decay)
        if step == 1 or step % 50 == 0 or step == args.steps:
            el = max(time.time() - t0, 1e-6)
            eta = (args.steps - step) * (el / step) / 60.0
            print(f"  [v4 step {step:4d}/{args.steps}] loss={acc:.5f} lr={sched.get_last_lr()[0]:.2e} (ETA={eta:.1f}m)")
            loss_hist.append({"step": step, "loss": round(acc, 5), "lr": sched.get_last_lr()[0]})

    with torch.no_grad():
        for p, sp in zip(trainable, ema_shadow):
            p.copy_(sp.to(p.dtype))
    transformer.eval()
    transformer.save_pretrained(str(lora_save_dir))
    (out_dir / "train_metrics.json").write_text(json.dumps({"train_steps": args.steps, "loss_history": loss_hist, "vram_gb": round(vram_gb, 2)}, indent=2), encoding="utf-8")
    s2._write_ok_flag(out_dir, "train")
    print("[v4 train] STAGE DONE.")


def _stage_generate_v4(out_dir: Path, lora_save_dir: Path, device: str, amp_dtype: torch.dtype, infer_steps: int) -> None:
    bps = _blueprints_v4()
    base_ps = sorted({p for _, _, _, pl in bps for p in pl})
    all_ps = [p for bp in base_ps for p in (s2._prompt_for_side(bp, "L"), s2._prompt_for_side(bp, "R"))]
    pipe = StableAudioPipeline.from_pretrained("stabilityai/stable-audio-open-1.0", torch_dtype=torch.float32)
    from peft import PeftModel
    sr = int(pipe.vae.config.sampling_rate)
    hop = int(pipe.vae.hop_length)
    stride_f, overlap_f = 808, 128
    total_f = stride_f + overlap_f
    audio_end = float(total_f * hop) / float(sr)
    tr = PeftModel.from_pretrained(pipe.transformer, str(lora_save_dir))
    tr.to(device=device, dtype=amp_dtype).eval()
    pipe.transformer = tr
    enc = s2._preencode_prompts(pipe, all_ps, _NEG_PROMPT_V4, audio_end, 6.5, device)
    pipe.text_encoder = None; pipe.projection_model = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    pipe.vae.to(device=device, dtype=torch.float32).eval()

    chunks_dir = out_dir / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    chunks_meta = []
    for sname, tside, bseed, plist in bps:
        z_prev = None
        nside = None
        for q_idx, bp in enumerate(plist):
            seed_now = bseed + q_idx * 23
            if tside == "C":
                # Centered dual-ear rapid ear-rubbing sample
                t_cpu, d_cpu = enc[bp]
                wav, _ = s2._generate_chunk(pipe, t_cpu, d_cpu, total_f, overlap_f, None, seed_now, infer_steps, 6.5, device, amp_dtype)
                m = s2._compute_chunk_metrics(wav, sr)
                used_p = bp
                used_rep = False
                ac_ret = 0
                nside = "C"
            else:
                wav, nxt_z, m, ac_ret, used_rep, used_p = s2._gen_chunk_with_guard(
                    pipe, enc, bp, nside if q_idx > 0 else None, z_prev if q_idx > 0 else None,
                    seed_now, sr, stride_f, overlap_f, total_f, infer_steps, device, amp_dtype,
                    force_no_repaint=(q_idx == 0),
                )
                if q_idx == 0 or not used_rep:
                    nside = "L" if m["ild_mean_db"] >= 0 else "R"
                z_prev = nxt_z
            cid = len(chunks_meta)
            rel = f"chunks/chunk_{cid:02d}.wav"
            sf.write(str(out_dir / rel), wav, sr, subtype="FLOAT", format="WAV")
            chunks_meta.append({
                "chunk_id": cid, "stream": sname, "target_side": tside, "q_idx": q_idx,
                "base_prompt": bp, "prompt": used_p, "stream_native_side": nside,
                "repainted": bool(used_rep), "seed": seed_now, "acoustic_retries": ac_ret,
                "retries": 0, "qc_checked": False, "speech_flagged": False,
                "whisper_text": "", "whisper_lang": "", "native_metrics": m, "file_name": rel,
            })
            print(f"  [v4 gen] {cid:02d} {sname}->{tside} ILD={m['ild_mean_db']:+.1f}dB RMS={m['rms_db']:.1f}dB")

    (out_dir / "chunks_meta.json").write_text(json.dumps({"sample_rate": sr, "hop_length": hop, "stride_frames": stride_f, "overlap_frames": overlap_f, "infer_steps": infer_steps, "chunks": chunks_meta}, indent=2, ensure_ascii=False), encoding="utf-8")
    s2._write_ok_flag(out_dir, "generate")
    print("[v4 generate] STAGE DONE.")


def _stage_stitch_v4(out_dir: Path) -> None:
    meta = json.loads((out_dir / "chunks_meta.json").read_text(encoding="utf-8"))
    sr = int(meta["sample_rate"])
    hop = int(meta["hop_length"])
    stride_s = int(meta["stride_frames"]) * hop
    overlap_s = int(meta["overlap_frames"]) * hop

    by_st: dict[str, list[dict[str, Any]]] = {}
    qc_rows = []
    for it in sorted(meta["chunks"], key=lambda x: int(x["chunk_id"])):
        wav, _ = sf.read(str(out_dir / it["file_name"]), dtype="float32", always_2d=True)
        aligned = wav if it["target_side"] == "C" else s2._align_polarity(wav, it["target_side"])
        by_st.setdefault(it["stream"], []).append({**it, "wav_aligned": aligned})
        qc_rows.append({"chunk_id": it["chunk_id"], "stream": it["stream"], "speech_flagged": bool(it.get("speech_flagged", False)), "whisper_text": it.get("whisper_text", ""), "retries": it.get("retries", 0), "metrics": s2._compute_chunk_metrics(aligned, sr)})

    bed_len = int(round(304.0 * sr))
    bed_l = s2._stitch_stream(sorted(by_st["bed_L"], key=lambda x: x["q_idx"]), stride_s, overlap_s, sr, bed_len)
    bed_r = s2._stitch_stream(sorted(by_st["bed_R"], key=lambda x: x["q_idx"]), stride_s, overlap_s, sr, bed_len)
    sf.write(str(out_dir / "bed_5min_v2_L.flac"), bed_l, sr, subtype="PCM_16", format="FLAC")
    sf.write(str(out_dir / "bed_5min_v2_R.flac"), bed_r, sr, subtype="PCM_16", format="FLAC")

    rub_wav = by_st["rub_test"][0]["wav_aligned"][: int(round(30.0 * sr))]
    sf.write(str(out_dir / "test_rapid_ear_rubbing_30s.flac"), rub_wav, sr, subtype="PCM_16", format="FLAC")

    speech_cnt = sum(1 for r in qc_rows if r["speech_flagged"])
    (out_dir / "v4_bed_qc.json").write_text(json.dumps({"pipeline": "lora_lick_v4", "bed_sec": 304.0, "rub_test_sec": 30.0, "total_chunks": len(qc_rows), "speech_flagged_chunks": speech_cnt, "chunks": qc_rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    s2._write_ok_flag(out_dir, "stitch")
    print(f"[v4 stitch] DONE! speech_flagged_chunks={speech_cnt}")


def _stage_regen_v4(out_dir: Path, lora_save_dir: Path, device: str, amp_dtype: torch.dtype, infer_steps: int) -> None:
    flagged_p = out_dir / "qc_flagged.json"
    flagged_ids = set(json.loads(flagged_p.read_text(encoding="utf-8"))) if flagged_p.exists() else set()
    if not flagged_ids:
        s2._write_ok_flag(out_dir, "regen_flagged")
        return
    meta_p = out_dir / "chunks_meta.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    by_id = {int(c["chunk_id"]): c for c in meta["chunks"]}
    needed_ps = []
    for cid in sorted(flagged_ids):
        c = by_id[cid]
        if c["target_side"] == "C":
            needed_ps.append(c["base_prompt"])
        else:
            side = c.get("stream_native_side") or c["target_side"]
            needed_ps.append(s2._prompt_for_side(c["base_prompt"], side))
    pipe, enc, sr, _, stride_f, overlap_f, _ = s2._load_lora_inference_pipe(lora_save_dir, needed_ps, device=device, amp_dtype=amp_dtype)
    total_f = stride_f + overlap_f
    for cid in sorted(flagged_ids):
        it = by_id[cid]
        nr = int(it.get("retries", 0)) + 1
        ns = int(it["seed"]) + nr * 1009
        if it["target_side"] == "C":
            t_cpu, d_cpu = enc[it["base_prompt"]]
            wav, _ = s2._generate_chunk(pipe, t_cpu, d_cpu, total_f, overlap_f, None, ns, infer_steps, 6.5, device, amp_dtype)
            m = s2._compute_chunk_metrics(wav, sr)
            ac_r, used_p = 0, it["base_prompt"]
        else:
            side = it.get("stream_native_side") or it["target_side"]
            wav, _, m, ac_r, _, used_p = s2._gen_chunk_with_guard(pipe, enc, it["base_prompt"], side, None, ns, sr, stride_f, overlap_f, total_f, infer_steps, device, amp_dtype, force_no_repaint=True)
        sf.write(str(out_dir / it["file_name"]), wav, sr, subtype="FLOAT", format="WAV")
        it.update({"seed": ns, "prompt": used_p, "repainted": False, "retries": nr, "acoustic_retries": ac_r, "qc_checked": False, "speech_flagged": False, "whisper_text": "", "whisper_lang": "", "native_metrics": m})
        print(f"  [v4 REGEN {nr}/3] Chunk {cid:02d} ({it['stream']}) seed={ns} ILD={m['ild_mean_db']:+.1f}dB")
    meta_p.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    s2._write_ok_flag(out_dir, "regen_flagged")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["train", "generate", "qc", "regen_flagged", "stitch"], default=os.environ.get("ASMR_STAGE", "train"))
    parser.add_argument("--dataset-dir", default=os.environ.get("ASMR_DATASET_DIR", "/content/dataset_v4_asmr_train"))
    parser.add_argument("--out-dir", default=os.environ.get("ASMR_LORA_OUT_DIR", "/content/lora_v4_out"))
    parser.add_argument("--steps", type=int, default=int(os.environ.get("ASMR_TRAIN_STEPS", "1400")))
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--seed", type=int, default=108)
    args, _ = parser.parse_known_args()

    out_dir = Path(args.out_dir)
    lora_save_dir = out_dir / "lora_ema"
    out_dir.mkdir(parents=True, exist_ok=True)
    lora_save_dir.mkdir(parents=True, exist_ok=True)

    flag_f = out_dir / f"stage_{args.stage}_ok.flag"
    if flag_f.exists():
        flag_f.unlink()

    if args.stage in ("train", "generate", "regen_flagged"):
        hf_token = os.environ.get("HF_TOKEN", "").strip()
        if not hf_token:
            sys.exit("ERROR: HF_TOKEN missing")
        login(token=hf_token, add_to_git_credential=False)

    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    device, vram_gb, amp_dtype, infer_steps = s2._get_hw_profile()
    print(f"[v4 STAGE={args.stage}] Device={device} VRAM={vram_gb:.1f}GB AMP={amp_dtype} infer_steps={infer_steps}")

    if args.stage == "train":
        _stage_train_v4(args, out_dir, lora_save_dir, device, vram_gb, amp_dtype, infer_steps)
    elif args.stage == "generate":
        _stage_generate_v4(out_dir, lora_save_dir, device, amp_dtype, infer_steps)
    elif args.stage == "qc":
        s2._stage_qc(out_dir, device)
    elif args.stage == "regen_flagged":
        _stage_regen_v4(out_dir, lora_save_dir, device, amp_dtype, infer_steps)
    elif args.stage == "stitch":
        _stage_stitch_v4(out_dir)


if __name__ == "__main__":
    main()
