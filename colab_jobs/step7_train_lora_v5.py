"""Staged Colab GPU script: Train pure wet ear-licking LoRA v5 (r=16, alpha=16, 5 canonical prompts) and generate 5-min dual bed."""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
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
from peft import LoraConfig, PeftModel, get_peft_model
from scipy.signal import welch

import step2_train_v3_and_gen20min as s2

# Exact canonical prompts shared verbatim with src/build_v5_pure_lick.py
_P5_GENTLE_L = (
    "binaural close-up ASMR, pure wet close-mic tongue ear licking, "
    "silky saliva texture, left ear only, slow steady rhythm, clean studio"
)
_P5_GENTLE_R = (
    "binaural close-up ASMR, pure wet close-mic tongue ear licking, "
    "silky saliva texture, right ear only, slow steady rhythm, clean studio"
)
_P5_INTENSE_L = (
    "binaural close-up ASMR, intense deep wet ear licking and sensual suction, "
    "rich wet saliva clicks, left ear only, fast erotic rhythm, clean studio"
)
_P5_INTENSE_R = (
    "binaural close-up ASMR, intense deep wet ear licking and sensual suction, "
    "rich wet saliva clicks, right ear only, fast erotic rhythm, clean studio"
)

_NEG_PROMPT_V5 = (
    "human speech, talking, whispering words, voice, singing, wind, blowing air, "
    "tapping, knocking, drumming, bubbling water, underwater motor, music, BGM, hiss, static, harsh distortion"
)


def _blueprints_v5() -> list[tuple[str, str, int, list[str]]]:
    return [
        ("bed_L", "L", 5101, [_P5_GENTLE_L] * 4 + [_P5_INTENSE_L] * 4),
        ("bed_R", "R", 5201, [_P5_GENTLE_R] * 4 + [_P5_INTENSE_R] * 4),
    ]


def _wet_lick_metrics(wav: np.ndarray, sr: int, target_side: str) -> dict[str, Any]:
    m = s2._compute_chunk_metrics(wav, sr)
    dom_ch = wav[:, 0].astype(np.float64) if target_side == "L" else wav[:, 1].astype(np.float64)
    if target_side == "L" and m["left_db"] < m["right_db"]:
        dom_ch = wav[:, 1].astype(np.float64)
    elif target_side == "R" and m["right_db"] < m["left_db"]:
        dom_ch = wav[:, 0].astype(np.float64)

    nperseg = min(4096, max(len(dom_ch), 256))
    freqs, pxx = welch(dom_ch, fs=sr, nperseg=nperseg)
    e_tot = float(np.sum(pxx)) + 1e-18
    e_sub120 = float(np.sum(pxx[freqs < 120.0]))
    e_mid = float(np.sum(pxx[(freqs >= 300.0) & (freqs < 2000.0)])) + 1e-18
    e_saliva = float(np.sum(pxx[(freqs >= 2000.0) & (freqs <= 8000.0)])) + 1e-18
    e_band = float(np.sum(pxx[(freqs >= 300.0) & (freqs <= 8000.0)]))
    df_hz = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 1.0
    mid_rms = math.sqrt(max(e_band * df_hz, 1e-18))

    sub120_ratio = e_sub120 / e_tot
    mid_rms_db = 20.0 * math.log10(max(mid_rms, 1e-9))
    saliva_rel_db = 10.0 * math.log10(e_saliva / e_mid)
    abs_ild = abs(m["ild_mean_db"])

    ok = (
        sub120_ratio <= 0.90
        and mid_rms_db >= -40.0
        and (-20.0 <= saliva_rel_db <= -1.0)
        and abs_ild >= 6.5
    )
    # Continuous score used only when all 5 retries fail hard threshold
    penalty = 0.0
    if sub120_ratio > 0.90:
        penalty += 30.0 * (sub120_ratio - 0.90)
    if mid_rms_db < -40.0:
        penalty += (-40.0 - mid_rms_db)
    if saliva_rel_db < -20.0:
        penalty += (-20.0 - saliva_rel_db)
    elif saliva_rel_db > -1.0:
        penalty += (saliva_rel_db - (-1.0)) * 2.0
    if abs_ild < 6.5:
        penalty += (6.5 - abs_ild) * 0.5
    score = (10.0 if ok else 0.0) - penalty - 0.15 * abs(saliva_rel_db - (-11.0))

    return {
        **m,
        "sub120_ratio": round(sub120_ratio, 4),
        "mid_rms_db": round(mid_rms_db, 2),
        "saliva_rel_db": round(saliva_rel_db, 2),
        "sanity_ok": bool(ok),
        "sanity_score": round(score, 3),
    }


def _gen_chunk_v5_guarded(
    pipe: StableAudioPipeline,
    enc: dict[str, tuple[torch.Tensor, torch.Tensor]],
    prompt: str,
    target_side: str,
    base_seed: int,
    sr: int,
    total_f: int,
    overlap_f: int,
    infer_steps: int,
    device: str,
    amp_dtype: torch.dtype,
    max_attempts: int = 5,
) -> tuple[np.ndarray, dict[str, Any], int]:
    t_cpu, d_cpu = enc[prompt]
    best_wav: np.ndarray | None = None
    best_m: dict[str, Any] = {}
    best_att = 0

    for att in range(max_attempts):
        seed_now = base_seed + att * 131
        wav, _ = s2._generate_chunk(
            pipe, t_cpu, d_cpu, total_f, overlap_f,
            z_prefix=None,  # No multi-hop latent repainting to avoid drift
            seed=seed_now,
            num_inference_steps=infer_steps,
            guidance_scale=6.5,
            device=device,
            amp_dtype=amp_dtype,
        )
        wav = s2._align_polarity(wav, target_side)
        m = _wet_lick_metrics(wav, sr, target_side)
        if best_wav is None or m["sanity_score"] > best_m["sanity_score"]:
            best_wav = wav
            best_m = m
            best_att = att
        if m["sanity_ok"]:
            return wav, m, att
        print(
            f"    [v5 guard retry {att+1}/{max_attempts}] seed={seed_now} "
            f"sub120={m['sub120_ratio']:.2f} mid={m['mid_rms_db']:.1f}dB "
            f"sal={m['saliva_rel_db']:+.1f}dB ILD={m['ild_mean_db']:+.1f}dB"
        )
    assert best_wav is not None
    return best_wav, best_m, best_att


def _stage_train_v5(
    args: argparse.Namespace,
    out_dir: Path,
    lora_save_dir: Path,
    device: str,
    vram_gb: float,
    amp_dtype: torch.dtype,
) -> None:
    dataset_dir = Path(args.dataset_dir)
    meta_path = dataset_dir / "metadata.jsonl"
    records = [json.loads(l) for l in meta_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"[v5 train] Loaded {len(records)} records from {meta_path}")

    pipe = StableAudioPipeline.from_pretrained("stabilityai/stable-audio-open-1.0", torch_dtype=torch.float32)
    sr = int(pipe.vae.config.sampling_rate)
    hop = int(pipe.vae.hop_length)
    latent_len = int(pipe.transformer.config.sample_size)
    target_samples = latent_len * hop

    cache_path = out_dir / "cached_latents_v5.pt"
    if cache_path.exists():
        cached_items = torch.load(str(cache_path), weights_only=False)
        pipe.transformer.to("cpu")
        print(f"[v5 train] Loaded cached latents: {len(cached_items)}")
    else:
        pipe.vae.to(device).eval()
        pipe.text_encoder.to(device).eval()
        pipe.projection_model.to(device).eval()
        pipe.transformer.to("cpu")

        cond_cache: dict[tuple[str, float], tuple[torch.Tensor, torch.Tensor]] = {}
        cached_items = []
        batch_buf: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]] = []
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

        def _swap_v5_lr(p: str) -> str:
            if "left ear only" in p:
                return p.replace("left ear only", "right ear only")
            if "right ear only" in p:
                return p.replace("right ear only", "left ear only")
            return p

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
            for bi, (_, eh, gh, role_tag) in enumerate(batch_buf):
                cached_items.append({"mean": mc[bi], "std": sc[bi], "enc_h": eh, "glob_h": gh, "role": role_tag})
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
                role_tag = str(rec.get("role", "gentle_wet"))
                variants = [(wav, rec["prompt"])]
                if rec.get("ear_side") in ("left_ear", "right_ear"):
                    variants.append((wav[[1, 0], :], _swap_v5_lr(rec["prompt"])))
                for vw, vp in variants:
                    eh, gh = _get_cond(vp, orig_sec)
                    batch_buf.append((vw, eh, gh, role_tag))
                    if len(batch_buf) >= 2:
                        _flush()
                if idx % 100 == 0 or idx == len(records):
                    if idx == len(records):
                        _flush()
                    print(f"  Cached {idx}/{len(records)} -> {len(cached_items)} samples ({len(cond_cache)} unique conds)")
            _flush()

        pipe.vae.to("cpu")
        pipe.text_encoder.to("cpu")
        pipe.projection_model.to("cpu")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        torch.save(cached_items, str(cache_path))

    # Deterministic 8-sample validation holdout (4 gentle_wet, 4 intense_wet)
    gentle_idxs = [i for i, it in enumerate(cached_items) if it.get("role") == "gentle_wet"]
    intense_idxs = [i for i, it in enumerate(cached_items) if it.get("role") == "intense_wet"]
    rng_val = random.Random(2026)
    rng_val.shuffle(gentle_idxs)
    rng_val.shuffle(intense_idxs)
    val_idxs = gentle_idxs[:4] + intense_idxs[:4]
    val_set = set(val_idxs)
    train_idxs = [i for i in range(len(cached_items)) if i not in val_set]
    print(f"[v5 train] Train samples={len(train_idxs)}, Val holdout={len(val_idxs)}")

    pipe.transformer.to(device=device, dtype=amp_dtype)
    targets = s2._discover_lora_targets(pipe.transformer)
    lora_cfg = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_rank,  # scale = 1.0 (stable)
        lora_dropout=0.05,
        bias="none",
        target_modules=targets,
    )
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

    # Fixed validation noise for deterministic val loss curve at t = 0.5
    gen_val = torch.Generator(device="cpu").manual_seed(777)
    val_tensors = []
    for vi in val_idxs:
        it = cached_items[vi]
        eps_s = torch.randn(it["std"].shape, generator=gen_val)
        x0_v = it["mean"].float() + it["std"].float() * eps_s
        eps_n = torch.randn(x0_v.shape, generator=gen_val)
        t_v = torch.tensor(0.5)
        phi_v = t_v * (0.5 * math.pi)
        al_v, sg_v = math.cos(float(phi_v)), math.sin(float(phi_v))
        nl_v = al_v * x0_v + sg_v * eps_n
        vt_v = al_v * eps_n - sg_v * x0_v
        val_tensors.append((nl_v, vt_v, it["enc_h"], it["glob_h"]))

    def _eval_val_loss() -> float:
        transformer.eval()
        losses = []
        with torch.no_grad():
            t_v = torch.full((1,), 0.5, device=device, dtype=torch.float32)
            for nl_v, vt_v, eh_v, gh_v in val_tensors:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    vp = transformer(
                        nl_v.unsqueeze(0).to(device=device, dtype=amp_dtype),
                        t_v,
                        encoder_hidden_states=eh_v.unsqueeze(0).to(device=device, dtype=amp_dtype),
                        global_hidden_states=gh_v.unsqueeze(0).to(device=device, dtype=amp_dtype),
                        rotary_embedding=rotary,
                        return_dict=False,
                    )[0]
                    losses.append(float(F.mse_loss(vp.float(), vt_v.unsqueeze(0).to(device=device)).item()))
        transformer.train()
        return round(float(np.mean(losses)), 5) if losses else 0.0

    if vram_gb >= 22.0:
        mb, ga, use_gc = 4, 2, False
    else:
        mb, ga, use_gc = 1, 8, True
    if use_gc:
        pipe.transformer.enable_gradient_checkpointing()
    print(f"[v5 train] Config: r={args.lora_rank}, alpha={args.lora_rank}, lr={args.lr}, mb={mb}, ga={ga}, grad_ckpt={use_gc}, steps={args.steps}")

    val_hist: list[dict[str, float]] = [{"step": 0, "val_loss": _eval_val_loss()}]
    print(f"  [v5 val step    0/{args.steps}] val_loss={val_hist[0]['val_loss']:.5f}")

    indices = list(train_idxs)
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

    transformer.train()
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
            print(f"  [v5 step {step:4d}/{args.steps}] loss={acc:.5f} lr={sched.get_last_lr()[0]:.2e} (ETA={eta:.1f}m)")
            loss_hist.append({"step": step, "loss": round(acc, 5), "lr": sched.get_last_lr()[0]})
        if step % 100 == 0 or step == args.steps:
            vl = _eval_val_loss()
            val_hist.append({"step": step, "val_loss": vl})
            print(f"  [v5 val step {step:4d}/{args.steps}] val_loss={vl:.5f}")

    with torch.no_grad():
        for p, sp in zip(trainable, ema_shadow):
            p.copy_(sp.to(p.dtype))
    transformer.eval()
    transformer.save_pretrained(str(lora_save_dir))
    (out_dir / "train_metrics.json").write_text(
        json.dumps(
            {
                "train_steps": args.steps,
                "lora_rank": args.lora_rank,
                "lora_alpha": args.lora_rank,
                "lr": args.lr,
                "train_samples": len(train_idxs),
                "val_samples": len(val_idxs),
                "loss_history": loss_hist,
                "val_loss_history": val_hist,
                "vram_gb": round(vram_gb, 2),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    s2._write_ok_flag(out_dir, "train")
    print("[v5 train] STAGE DONE.")


def _stage_generate_v5(
    out_dir: Path,
    lora_save_dir: Path,
    device: str,
    amp_dtype: torch.dtype,
    infer_steps: int,
) -> None:
    bps = _blueprints_v5()
    all_ps = sorted({p for _, _, _, pl in bps for p in pl})
    pipe = StableAudioPipeline.from_pretrained("stabilityai/stable-audio-open-1.0", torch_dtype=torch.float32)
    sr = int(pipe.vae.config.sampling_rate)
    hop = int(pipe.vae.hop_length)
    stride_f, overlap_f = 824, 64  # ~38.3s stride, ~3.0s valley crossfade overlap
    total_f = stride_f + overlap_f
    audio_end = float(total_f * hop) / float(sr)

    tr = PeftModel.from_pretrained(pipe.transformer, str(lora_save_dir))
    tr.to(device=device, dtype=amp_dtype).eval()
    pipe.transformer = tr
    enc = s2._preencode_prompts(pipe, all_ps, _NEG_PROMPT_V5, audio_end, 6.5, device)
    pipe.text_encoder = None
    pipe.projection_model = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    pipe.vae.to(device=device, dtype=torch.float32).eval()

    chunks_dir = out_dir / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    chunks_meta = []
    for sname, tside, bseed, plist in bps:
        for q_idx, p_txt in enumerate(plist):
            seed_now = bseed + q_idx * 29
            wav, m, retries = _gen_chunk_v5_guarded(
                pipe, enc, p_txt, tside, seed_now, sr, total_f, overlap_f, infer_steps, device, amp_dtype
            )
            cid = len(chunks_meta)
            rel = f"chunks/chunk_{cid:02d}.wav"
            sf.write(str(out_dir / rel), wav, sr, subtype="FLOAT", format="WAV")
            chunks_meta.append({
                "chunk_id": cid,
                "stream": sname,
                "target_side": tside,
                "q_idx": q_idx,
                "prompt": p_txt,
                "seed": seed_now,
                "acoustic_retries": retries,
                "retries": 0,
                "qc_checked": False,
                "speech_flagged": False,
                "whisper_text": "",
                "whisper_lang": "",
                "native_metrics": m,
                "file_name": rel,
            })
            print(
                f"  [v5 gen] {cid:02d} {sname}->{tside} ok={m['sanity_ok']} "
                f"sub120={m['sub120_ratio']:.2f} mid={m['mid_rms_db']:.1f}dB "
                f"sal={m['saliva_rel_db']:+.1f}dB ILD={m['ild_mean_db']:+.1f}dB"
            )

    (out_dir / "chunks_meta.json").write_text(
        json.dumps(
            {
                "sample_rate": sr,
                "hop_length": hop,
                "stride_frames": stride_f,
                "overlap_frames": overlap_f,
                "infer_steps": infer_steps,
                "chunks": chunks_meta,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    s2._write_ok_flag(out_dir, "generate")
    print("[v5 generate] STAGE DONE.")


def _stage_qc_v5(out_dir: Path, device: str) -> None:
    import whisper as whisper_mod

    meta_path = out_dir / "chunks_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    sr = int(meta["sample_rate"])
    pending = [c for c in meta["chunks"] if not c.get("qc_checked", False)]
    print(f"[v5 qc] Checking {len(pending)}/{len(meta['chunks'])} chunks with Whisper turbo...")
    if pending:
        wm = whisper_mod.load_model("turbo", device=device)
        use_fp16 = device == "cuda"
        for c in pending:
            arr, _ = sf.read(str(out_dir / c["file_name"]), dtype="float32", always_2d=True)
            aud16 = s2._prepare_16k_for_whisper(arr, sr)
            res = s2._transcribe_cjk_auto(wm, whisper_mod, aud16, use_fp16)
            flagged, txt = s2._is_whisper_real_speech(res)
            c["qc_checked"] = True
            c["speech_flagged"] = bool(flagged)
            c["whisper_text"] = txt
            c["whisper_lang"] = str(res.get("language", ""))
        del wm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    bad_ids = [
        c["chunk_id"] for c in meta["chunks"]
        if (c["speech_flagged"] or not c["native_metrics"].get("sanity_ok", True)) and c["retries"] < 2
    ]
    (out_dir / "flagged_chunks.json").write_text(json.dumps(bad_ids, indent=2), encoding="utf-8")
    s2._write_ok_flag(out_dir, "qc")
    print(f"[v5 qc] STAGE DONE: flagged_for_regen={bad_ids}")


def _stage_regen_v5(
    out_dir: Path,
    lora_save_dir: Path,
    device: str,
    amp_dtype: torch.dtype,
    infer_steps: int,
) -> None:
    bad_ids = json.loads((out_dir / "flagged_chunks.json").read_text(encoding="utf-8"))
    if not bad_ids:
        s2._write_ok_flag(out_dir, "regen")
        return
    meta_path = out_dir / "chunks_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    sr = int(meta["sample_rate"])
    hop = int(meta["hop_length"])
    stride_f = int(meta["stride_frames"])
    overlap_f = int(meta["overlap_frames"])
    total_f = stride_f + overlap_f
    audio_end = float(total_f * hop) / float(sr)

    bad_set = set(bad_ids)
    prompts = sorted({c["prompt"] for c in meta["chunks"] if c["chunk_id"] in bad_set})
    pipe = StableAudioPipeline.from_pretrained("stabilityai/stable-audio-open-1.0", torch_dtype=torch.float32)
    tr = PeftModel.from_pretrained(pipe.transformer, str(lora_save_dir))
    tr.to(device=device, dtype=amp_dtype).eval()
    pipe.transformer = tr
    enc = s2._preencode_prompts(pipe, prompts, _NEG_PROMPT_V5, audio_end, 6.5, device)
    pipe.text_encoder = None
    pipe.projection_model = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    pipe.vae.to(device=device, dtype=torch.float32).eval()

    for c in meta["chunks"]:
        if c["chunk_id"] not in bad_set:
            continue
        new_seed = int(c["seed"]) + (int(c["retries"]) + 1) * 709
        wav, m, ac_ret = _gen_chunk_v5_guarded(
            pipe, enc, c["prompt"], c["target_side"], new_seed, sr, total_f, overlap_f, infer_steps, device, amp_dtype
        )
        sf.write(str(out_dir / c["file_name"]), wav, sr, subtype="FLOAT", format="WAV")
        c["seed"] = new_seed
        c["retries"] = int(c["retries"]) + 1
        c["acoustic_retries"] = ac_ret
        c["qc_checked"] = False
        c["speech_flagged"] = False
        c["whisper_text"] = ""
        c["native_metrics"] = m
        print(
            f"  [v5 regen] {c['chunk_id']:02d} r{c['retries']} ok={m['sanity_ok']} "
            f"sub120={m['sub120_ratio']:.2f} mid={m['mid_rms_db']:.1f}dB sal={m['saliva_rel_db']:+.1f}dB"
        )

    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    s2._write_ok_flag(out_dir, "regen")
    print("[v5 regen] STAGE DONE.")


def _stitch_valley_equal_power(chunks: list[np.ndarray], stride_s: int, sr: int, target_len: int) -> np.ndarray:
    """Stitch independent chunks smoothly using 2.5s equal-power cosine crossfades anchored near energy valleys."""
    out = chunks[0].copy()
    xf_len = int(round(2.5 * sr))
    search_pad = int(round(0.9 * sr))
    curve_a = np.cos(np.linspace(0.0, 0.5 * math.pi, xf_len, dtype=np.float32))[:, None]
    curve_b = np.sin(np.linspace(0.0, 0.5 * math.pi, xf_len, dtype=np.float32))[:, None]

    for idx in range(1, len(chunks)):
        nxt = chunks[idx]
        nom_start = max(xf_len, len(out) - xf_len - search_pad)
        # Pick lowest energy 200ms point near the end of `out` for clean seam
        w_n = max(int(0.2 * sr), 1)
        best_pos = max(0, len(out) - xf_len)
        best_e = float("inf")
        for pos in range(nom_start, max(nom_start + 1, len(out) - xf_len), max(w_n // 2, 1)):
            e = float(np.mean(out[pos : pos + w_n] ** 2))
            if e < best_e:
                best_e = e
                best_pos = pos
        blended = out[best_pos : best_pos + xf_len] * curve_a + nxt[:xf_len] * curve_b
        out = np.concatenate([out[:best_pos], blended, nxt[xf_len:]], axis=0)
        if len(out) > target_len + stride_s:
            out = out[: target_len + stride_s]

    if len(out) < target_len:
        out = np.pad(out, ((0, target_len - len(out)), (0, 0)))
    return out[:target_len].astype(np.float32)


def _stage_stitch_v5(out_dir: Path) -> None:
    meta = json.loads((out_dir / "chunks_meta.json").read_text(encoding="utf-8"))
    sr = int(meta["sample_rate"])
    hop = int(meta["hop_length"])
    stride_s = int(meta["stride_frames"]) * hop

    by_st: dict[str, list[dict[str, Any]]] = {}
    qc_rows = []
    for c in meta["chunks"]:
        arr, _ = sf.read(str(out_dir / c["file_name"]), dtype="float32", always_2d=True)
        arr = s2._align_polarity(arr, c["target_side"])
        by_st.setdefault(c["stream"], []).append((c["q_idx"], arr))
        qc_rows.append({
            "chunk_id": c["chunk_id"],
            "stream": c["stream"],
            "speech_flagged": bool(c["speech_flagged"]),
            "whisper_text": c["whisper_text"],
            "retries": int(c["retries"]),
            "acoustic_retries": int(c["acoustic_retries"]),
            "metrics": c["native_metrics"],
        })

    bed_s = int(304.0 * sr)
    for sname, fname in (("bed_L", "bed_5min_v5_L.flac"), ("bed_R", "bed_5min_v5_R.flac")):
        ordered = [a for _, a in sorted(by_st[sname], key=lambda x: x[0])]
        stitched = _stitch_valley_equal_power(ordered, stride_s, sr, bed_s)
        sf.write(str(out_dir / fname), stitched, sr, subtype="PCM_16", format="FLAC")
        print(f"  Stitched {fname}: {len(stitched)/sr:.2f}s")

    report = {
        "pipeline": "lora_lick_v5",
        "bed_sec": 304.0,
        "total_chunks": len(qc_rows),
        "speech_flagged_chunks": sum(1 for r in qc_rows if r["speech_flagged"]),
        "sanity_failed_chunks": sum(1 for r in qc_rows if not r["metrics"].get("sanity_ok", False)),
        "chunks": qc_rows,
    }
    (out_dir / "v5_bed_qc.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    s2._write_ok_flag(out_dir, "stitch")
    print("[v5 stitch] STAGE DONE.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["train", "generate", "qc", "regen", "stitch"])
    parser.add_argument("--dataset-dir", default="/content/dataset_v5_pure_lick")
    parser.add_argument("--out-dir", default="/content/lora_v5_out")
    parser.add_argument("--hf-token", default="")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--infer-steps", type=int, default=50)
    args = parser.parse_args()

    if args.hf_token:
        login(token=args.hf_token)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if device == "cuda" else 0.0
    is_ampere = device == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8
    amp_dtype = torch.bfloat16 if is_ampere else (torch.float16 if device == "cuda" else torch.float32)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lora_save_dir = out_dir / "lora_ema"
    lora_save_dir.mkdir(parents=True, exist_ok=True)
    print(f"[STAGE={args.stage}] Device={device} | VRAM={vram_gb:.1f} GB | amp={amp_dtype}")

    if args.stage == "train":
        _stage_train_v5(args, out_dir, lora_save_dir, device, vram_gb, amp_dtype)
    elif args.stage == "generate":
        _stage_generate_v5(out_dir, lora_save_dir, device, amp_dtype, args.infer_steps)
    elif args.stage == "qc":
        _stage_qc_v5(out_dir, device)
    elif args.stage == "regen":
        _stage_regen_v5(out_dir, lora_save_dir, device, amp_dtype, args.infer_steps)
    elif args.stage == "stitch":
        _stage_stitch_v5(out_dir)


if __name__ == "__main__":
    main()
