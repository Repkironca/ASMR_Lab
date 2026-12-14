"""Headless Colab GPU script: Pure Diffusers + PEFT LoRA training & 10-min neural ASMR generation."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import whisper
from diffusers import StableAudioPipeline
from diffusers.models.embeddings import get_1d_rotary_pos_embed
from huggingface_hub import login
from peft import LoraConfig, get_peft_model
from scipy.signal import resample_poly

_WHISPER_BOILERPLATE: tuple[str, ...] = (
    "字幕志愿者",
    "李宗盛",
    "杨茜茜",
    "楊茜茜",
    "请不吝点赞",
    "明镜与点点",
    "明镜需要您的支持",
    "欢迎订阅明镜",
    "优优独播剧场",
    "YoYo Television",
    "中文字幕提供",
    "中文字幕",
    "Amara",
    "谢谢观看",
    "謝謝觀看",
    "感谢观看",
)


def _swap_prompt_lr(prompt: str) -> str:
    if "left ear dominant" in prompt:
        return prompt.replace("left ear dominant", "right ear dominant")
    if "right ear dominant" in prompt:
        return prompt.replace("right ear dominant", "left ear dominant")
    return prompt


def _apply_tail_fade(wav: torch.Tensor, sr: int, fade_ms: float = 20.0) -> torch.Tensor:
    fade_len = min(int(sr * fade_ms / 1000.0), wav.shape[1] // 4)
    if fade_len <= 1:
        return wav
    out = wav.clone()
    t = torch.linspace(0.0, 0.5 * math.pi, fade_len, dtype=out.dtype)
    out[:, -fade_len:] *= torch.cos(t).unsqueeze(0)
    return out


def _discover_lora_targets(transformer: torch.nn.Module) -> list[str]:
    preferred_suffixes = ("to_q", "to_k", "to_v", "to_out.0", "net.0.proj", "net.2")
    targets: set[str] = set()
    for name, mod in transformer.named_modules():
        if isinstance(mod, torch.nn.Linear) and "transformer_blocks" in name:
            for suf in preferred_suffixes:
                if name.endswith(suf):
                    targets.add(suf)
    if not targets:
        # Fallback: match any Linear inside transformer_blocks attention/FFN
        for name, mod in transformer.named_modules():
            if isinstance(mod, torch.nn.Linear) and "transformer_blocks" in name:
                targets.add(name.split(".")[-1])
    return sorted(targets)


def _compute_chunk_metrics(arr: np.ndarray, sr: int) -> dict[str, float]:
    """Compute ILD, LR correlation, and RMS metrics for (N, 2) stereo audio."""
    left = arr[:, 0].astype(np.float64, copy=False)
    right = arr[:, 1].astype(np.float64, copy=False)
    l_rms = math.sqrt(float(np.mean(left * left)) + 1e-12)
    r_rms = math.sqrt(float(np.mean(right * right)) + 1e-12)
    l_db = 20.0 * math.log10(l_rms + 1e-12)
    r_db = 20.0 * math.log10(r_rms + 1e-12)
    ild_mean_db = l_db - r_db
    overall_db = 20.0 * math.log10(math.sqrt(0.5 * (l_rms * l_rms + r_rms * r_rms)) + 1e-12)

    l_c = left - np.mean(left)
    r_c = right - np.mean(right)
    denom = math.sqrt(float(np.dot(l_c, l_c)) * float(np.dot(r_c, r_c)))
    lr_corr = float(max(-1.0, min(1.0, np.dot(l_c, r_c) / denom))) if denom > 1e-18 else 1.0

    # 1s ILD std on active windows
    win = sr
    n_win = arr.shape[0] // win
    ild_std_db = 0.0
    if n_win >= 2:
        lw = np.sqrt(np.mean(left[: n_win * win].reshape(n_win, win) ** 2, axis=1) + 1e-12)
        rw = np.sqrt(np.mean(right[: n_win * win].reshape(n_win, win) ** 2, axis=1) + 1e-12)
        act = (20.0 * np.log10(np.sqrt(0.5 * (lw**2 + rw**2)) + 1e-12)) > -55.0
        if np.any(act):
            ilds = 20.0 * np.log10((lw[act] + 1e-6) / (rw[act] + 1e-6))
            ild_std_db = float(np.std(ilds))

    return {
        "rms_db": round(overall_db, 2),
        "left_db": round(l_db, 2),
        "right_db": round(r_db, 2),
        "ild_mean_db": round(ild_mean_db, 2),
        "ild_std_db": round(ild_std_db, 2),
        "lr_corr": round(lr_corr, 4),
    }


def _prepare_16k_for_whisper(arr: np.ndarray, sr: int) -> np.ndarray:
    """Peak-normalize L & R independently before mixing to 16kHz mono."""
    norm_chs: list[np.ndarray] = []
    for idx in range(min(2, arr.shape[1])):
        ch = arr[:, idx]
        ch_16k = resample_poly(ch, 160, 441).astype(np.float32) if sr == 44100 else ch.astype(np.float32)
        rms = math.sqrt(float(np.mean(ch_16k * ch_16k)) + 1e-12)
        if rms > 5e-4:
            peak = float(np.max(np.abs(ch_16k)))
            ch_16k = ch_16k / max(peak, 1e-4) * 0.75
        norm_chs.append(ch_16k)
    mix = 0.5 * (norm_chs[0] + norm_chs[1]) if len(norm_chs) >= 2 else norm_chs[0]
    return np.clip(mix, -1.0, 1.0).astype(np.float32)


def _is_whisper_real_speech(res: dict[str, Any]) -> tuple[bool, str]:
    for seg in res.get("segments", []):
        txt = str(seg.get("text", "")).strip()
        if len(txt) < 2:
            continue
        if any(b in txt for b in _WHISPER_BOILERPLATE):
            continue
        lp = float(seg.get("avg_logprob", -5.0))
        cr = float(seg.get("compression_ratio", 1.0))
        nsp = float(seg.get("no_speech_prob", 1.0))
        if nsp >= 0.78 or lp < -1.25 or cr >= 1.9:
            continue
        clean_chars = re.sub(r"[\s\W_]+", "", txt)
        if len(clean_chars) < 2:
            continue
        if len(clean_chars) >= 4 and len(set(clean_chars)) <= 3:
            continue
        return True, str(res.get("text", txt)).strip()
    return False, ""


def _generate_chunk(
    pipe: StableAudioPipeline,
    prompt: str,
    negative_prompt: str,
    audio_end_in_s: float,
    total_frames: int,
    overlap_frames: int,
    z_prefix: torch.Tensor | None,
    seed: int,
    num_inference_steps: int,
    guidance_scale: float,
    device: str,
) -> tuple[np.ndarray, torch.Tensor]:
    """Generate one stereo audio chunk in float32 using RePaint outpainting if z_prefix given."""
    sr = int(pipe.vae.config.sampling_rate)
    hop = int(pipe.vae.hop_length)
    latent_len = int(pipe.transformer.config.sample_size)
    in_channels = int(pipe.transformer.config.in_channels)
    do_cfg = guidance_scale > 1.0

    with torch.no_grad():
        prompt_embeds = pipe.encode_prompt(
            prompt,
            device=device,
            do_classifier_free_guidance=do_cfg,
            negative_prompt=negative_prompt if do_cfg else None,
        )
        s_start, s_end = pipe.encode_duration(
            0.0,
            audio_end_in_s,
            device=device,
            do_classifier_free_guidance=do_cfg,
            batch_size=1,
        )
        text_dur_embeds = torch.cat([prompt_embeds, s_start, s_end], dim=1)
        dur_embeds = torch.cat([s_start, s_end], dim=2)

        pipe.scheduler.set_timesteps(num_inference_steps, device=device)
        timesteps = pipe.scheduler.timesteps

        gen = torch.Generator(device=device).manual_seed(seed)
        latents = (
            torch.randn(
                (1, in_channels, latent_len),
                generator=gen,
                device=device,
                dtype=torch.float32,
            )
            * float(pipe.scheduler.init_noise_sigma)
        )

        rotary_embedding = get_1d_rotary_pos_embed(
            pipe.rotary_embed_dim,
            latent_len + dur_embeds.shape[1],
            use_real=True,
            repeat_interleave_real=False,
        )
        if isinstance(rotary_embedding, tuple):
            rotary_embedding = tuple(r.to(device) for r in rotary_embedding)

        prefix_noise = None
        feather_mask = None
        if z_prefix is not None and overlap_frames > 0:
            z_prefix = z_prefix.to(device=device, dtype=torch.float32)
            prefix_noise = torch.randn(
                z_prefix.shape, generator=gen, device=device, dtype=torch.float32
            )
            feather_len = min(20, max(4, overlap_frames // 5))
            flat_len = overlap_frames - feather_len
            ramp = 0.5 * (1.0 + torch.cos(torch.linspace(0.0, math.pi, feather_len, device=device)))
            feather_mask = torch.cat(
                [torch.ones(flat_len, device=device), ramp]
            ).view(1, 1, overlap_frames)

        transformer_dtype = next(pipe.transformer.parameters()).dtype
        extra_kwargs = pipe.prepare_extra_step_kwargs(gen, eta=0.0)
        repaint_stop = max(0, num_inference_steps - 5)

        for i, t in enumerate(timesteps):
            if z_prefix is not None and i < repaint_stop and prefix_noise is not None and feather_mask is not None:
                sigma_i = pipe.scheduler.sigmas[i].to(device=device, dtype=torch.float32)
                noisy_prefix = z_prefix + sigma_i * prefix_noise
                latents[:, :, :overlap_frames] = (
                    feather_mask * noisy_prefix + (1.0 - feather_mask) * latents[:, :, :overlap_frames]
                )

            latent_model_input = torch.cat([latents] * 2) if do_cfg else latents
            latent_model_input = pipe.scheduler.scale_model_input(latent_model_input, t)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                noise_pred = pipe.transformer(
                    latent_model_input.to(torch.bfloat16),
                    t.unsqueeze(0),
                    encoder_hidden_states=text_dur_embeds.to(torch.bfloat16),
                    global_hidden_states=dur_embeds.to(torch.bfloat16),
                    rotary_embedding=tuple(r.to(device=device, dtype=torch.bfloat16) for r in rotary_embedding) if isinstance(rotary_embedding, tuple) else rotary_embedding.to(device=device, dtype=torch.bfloat16),
                    return_dict=False,
                )[0]

            noise_pred = noise_pred.float()
            if do_cfg:
                uncond_pred, text_pred = noise_pred.chunk(2)
                noise_pred = uncond_pred + guidance_scale * (text_pred - uncond_pred)

            latents = pipe.scheduler.step(noise_pred, t, latents, **extra_kwargs).prev_sample

        wav_t = pipe.vae.decode(latents.float()).sample
        target_samples = total_frames * hop
        wav_np = wav_t[0, :, :target_samples].detach().cpu().numpy().T.astype(np.float32)
        latents_cpu = latents.detach().cpu()

    return wav_np, latents_cpu


def _stitch_chunks(chunks: list[dict[str, Any]], stride_samples: int, overlap_samples: int, sr: int) -> np.ndarray:
    """Stitch 16 chunks cleanly into 600s stereo waveform."""
    out = chunks[0]["wav"].copy()
    fade_len = min(int(round(2.5 * sr)), overlap_samples // 2)
    t_curve = np.linspace(0.0, 0.5 * math.pi, fade_len, dtype=np.float32)[:, None]

    for idx in range(1, len(chunks)):
        nxt = chunks[idx]["wav"]
        use_repaint_seam = chunks[idx]["repainted"] and chunks[idx - 1].get("retries", 0) == 0
        if use_repaint_seam:
            # Overlap occupies tail overlap_samples of current buffer; center crossfade inside locked region [1.2s..3.7s]
            offset_in_overlap = int(round(1.2 * sr))
            cf_start = len(out) - overlap_samples + offset_in_overlap
            cf_end = cf_start + fade_len
            blended = out[cf_start:cf_end] * np.cos(t_curve) + nxt[offset_in_overlap : offset_in_overlap + fade_len] * np.sin(t_curve)
            out = np.concatenate([out[:cf_start], blended, nxt[offset_in_overlap + fade_len :]], axis=0)
        else:
            # Section boundary: aligned crossfade starting right at idx * stride_samples
            sec_fade = min(int(round(4.0 * sr)), overlap_samples)
            t_sec = np.linspace(0.0, 0.5 * math.pi, sec_fade, dtype=np.float32)[:, None]
            cf_start = idx * stride_samples
            prev_tail = out[cf_start : cf_start + sec_fade]
            blended = prev_tail * np.cos(t_sec) + nxt[:sec_fade] * np.sin(t_sec)
            out = np.concatenate([out[:cf_start], blended, nxt[sec_fade:]], axis=0)

        expected_len = idx * stride_samples + nxt.shape[0]
        if len(out) > expected_len:
            out = out[:expected_len]

    max_len = int(round(600.0 * sr))
    if out.shape[0] > max_len:
        out = out[:max_len]
    return out.astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pure Diffusers + PEFT LoRA trainer & 10-min neural ASMR generator")
    parser.add_argument("--dataset-dir", default=os.environ.get("ASMR_DATASET_DIR", "/content/dataset_v2_train"))
    parser.add_argument("--out-dir", default=os.environ.get("ASMR_LORA_OUT_DIR", "/content/lora_out"))
    parser.add_argument("--steps", type=int, default=int(os.environ.get("ASMR_TRAIN_STEPS", "1600")))
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args, _ = parser.parse_known_args()

    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if not hf_token:
        print("ERROR: HF_TOKEN is missing.", file=sys.stderr)
        sys.exit(1)
    login(token=hf_token, add_to_git_credential=False)

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if torch.cuda.is_available()
        else 0.0
    )
    print(f"Device: {device} | Total VRAM: {vram_gb:.1f} GB")

    dataset_dir = Path(args.dataset_dir)
    meta_path = dataset_dir / "metadata.jsonl"
    out_dir = Path(args.out_dir)
    lora_save_dir = out_dir / "lora_ema"
    chunks_dir = out_dir / "chunks"
    for d in (out_dir, lora_save_dir, chunks_dir):
        d.mkdir(parents=True, exist_ok=True)

    records = [
        json.loads(line)
        for line in meta_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    print(f"Loaded {len(records)} dataset records from {meta_path}")

    # Load full StableAudioPipeline in float32 for exact VAE encoding
    pipe = StableAudioPipeline.from_pretrained(
        "stabilityai/stable-audio-open-1.0",
        torch_dtype=torch.float32,
    )
    sr = int(pipe.vae.config.sampling_rate)
    hop = int(pipe.vae.hop_length)
    latent_len = int(pipe.transformer.config.sample_size)
    target_samples = latent_len * hop  # 2,097,152 = 47.554s

    pipe.vae.to(device).eval()
    pipe.text_encoder.to(device).eval()
    pipe.projection_model.to(device).eval()
    pipe.transformer.to("cpu")

    # 1. Pre-cache latents and deduplicated conditioning tensors on CPU
    cond_cache: dict[tuple[str, float], tuple[torch.Tensor, torch.Tensor]] = {}
    cached_items: list[dict[str, Any]] = []

    def _get_cond(prompt_txt: str, sec_val: float) -> tuple[torch.Tensor, torch.Tensor]:
        min_v = max(1.0, float(pipe.projection_model.config.min_value))
        max_v = min(47.5, float(pipe.projection_model.config.max_value))
        sec_clamped = round(max(min_v, min(max_v, sec_val)), 1)
        key = (prompt_txt, sec_clamped)
        if key not in cond_cache:
            with torch.no_grad():
                p_emb = pipe.encode_prompt(
                    prompt_txt, device=device, do_classifier_free_guidance=False
                )
                s_st, s_en = pipe.encode_duration(
                    0.0,
                    sec_clamped,
                    device=device,
                    do_classifier_free_guidance=False,
                    batch_size=1,
                )
                enc_h = torch.cat([p_emb, s_st, s_en], dim=1)[0].half().cpu()
                glob_h = torch.cat([s_st, s_en], dim=2)[0].half().cpu()
                cond_cache[key] = (enc_h, glob_h)
        return cond_cache[key]

    print("Pre-caching VAE latents + T5 embeddings...")
    with torch.no_grad():
        for idx, rec in enumerate(records, start=1):
            clip_path = dataset_dir / rec["file_name"]
            if not clip_path.exists():
                continue
            arr, file_sr = sf.read(str(clip_path), dtype="float32", always_2d=True)
            if arr.shape[1] < 2:
                continue
            if file_sr != sr:
                continue

            orig_sec = arr.shape[0] / sr
            wav = torch.from_numpy(arr[:, :2].T.copy())  # (2, N)
            if wav.shape[1] > target_samples:
                wav = wav[:, :target_samples]
                orig_sec = target_samples / sr
            wav = _apply_tail_fade(wav, sr, fade_ms=20.0)
            if wav.shape[1] < target_samples:
                wav = F.pad(wav, (0, target_samples - wav.shape[1]))

            variants: list[tuple[torch.Tensor, str]] = [(wav, rec["prompt"])]
            if rec.get("ear_side") in ("left_ear", "right_ear", "alternating_binaural"):
                variants.append((wav[[1, 0], :], _swap_prompt_lr(rec["prompt"])))

            for v_wav, v_prompt in variants:
                dist = pipe.vae.encode(v_wav.unsqueeze(0).to(device)).latent_dist
                enc_h, glob_h = _get_cond(v_prompt, orig_sec)
                cached_items.append(
                    {
                        "mean": dist.mean[0].half().cpu(),
                        "std": dist.std[0].half().cpu(),
                        "enc_h": enc_h,
                        "glob_h": glob_h,
                    }
                )

            if idx % 100 == 0 or idx == len(records):
                print(f"  Cached clips: {idx}/{len(records)} -> {len(cached_items)} training samples ({len(cond_cache)} unique prompts)")

    # Move encoders back to CPU to dedicate GPU VRAM exclusively to DiT LoRA training
    pipe.vae.to("cpu")
    pipe.text_encoder.to("cpu")
    pipe.projection_model.to("cpu")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if len(cached_items) < 10:
        raise RuntimeError(f"Too few cached samples ({len(cached_items)})")

    # 2. Cast base transformer to bfloat16 & enable gradient checkpointing BEFORE wrapping with PEFT LoRA
    pipe.transformer.to(device=device, dtype=torch.bfloat16)
    use_grad_ckpt = vram_gb < 32.0
    if use_grad_ckpt:
        pipe.transformer.enable_gradient_checkpointing()
        micro_batch = 2
        grad_accum = 4
    else:
        micro_batch = 4
        grad_accum = 2

    target_modules = _discover_lora_targets(pipe.transformer)
    print(f"Injecting LoRA (r={args.lora_rank}, grad_ckpt={use_grad_ckpt}) on targets: {target_modules}")
    lora_cfg = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_rank,
        lora_dropout=0.05,
        bias="none",
        target_modules=target_modules,
    )
    transformer = get_peft_model(pipe.transformer, lora_cfg)
    transformer.print_trainable_parameters()

    for p in transformer.parameters():
        if p.requires_grad:
            p.data = p.data.float()
        else:
            p.data = p.data.to(torch.bfloat16)

    trainable_params = [p for p in transformer.parameters() if p.requires_grad]
    if not trainable_params:
        raise RuntimeError("No trainable LoRA parameters found!")

    ema_decay = 0.995
    ema_shadow = [p.detach().clone().float() for p in trainable_params]

    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-2)
    warmup_steps = min(100, max(10, args.steps // 10))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, args.steps - warmup_steps))
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler_lr = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    rotary_embedding = get_1d_rotary_pos_embed(
        pipe.rotary_embed_dim,
        latent_len + 1,
        use_real=True,
        repeat_interleave_real=False,
    )
    if isinstance(rotary_embedding, tuple):
        rotary_embedding = tuple(r.to(device=device, dtype=torch.bfloat16) for r in rotary_embedding)
    else:
        rotary_embedding = rotary_embedding.to(device=device, dtype=torch.bfloat16)

    # 3. Cosine V-Prediction LoRA Training Loop
    print(f"Training DiT LoRA for {args.steps} steps (micro_batch={micro_batch}, grad_accum={grad_accum})...")
    transformer.train()
    indices = list(range(len(cached_items)))
    ptr = len(indices)
    loss_history: list[dict[str, float]] = []

    def _next_batch(bs: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        nonlocal ptr
        means, stds, encs, globs = [], [], [], []
        for _ in range(bs):
            if ptr >= len(indices):
                random.shuffle(indices)
                ptr = 0
            it = cached_items[indices[ptr]]
            ptr += 1
            means.append(it["mean"])
            stds.append(it["std"])
            encs.append(it["enc_h"])
            globs.append(it["glob_h"])
        mean_b = torch.stack(means).float().to(device)
        std_b = torch.stack(stds).float().to(device)
        x0 = mean_b + std_b * torch.randn_like(std_b)
        enc_b = torch.stack(encs).to(device)
        glob_b = torch.stack(globs).to(device)
        return x0, enc_b, glob_b

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0

        for _ in range(grad_accum):
            x0, enc_b, glob_b = _next_batch(micro_batch)
            # Logit-normal timestep sampling in (0, 1) matching Stable Audio Open
            t = torch.sigmoid(torch.randn(micro_batch, device=device, dtype=torch.float32)).clamp(1e-4, 1.0 - 1e-4)
            phi = t * (0.5 * math.pi)
            alpha = torch.cos(phi).view(micro_batch, 1, 1)
            sigma_v = torch.sin(phi).view(micro_batch, 1, 1)

            eps = torch.randn_like(x0)
            noisy_latents = alpha * x0 + sigma_v * eps
            v_target = alpha * eps - sigma_v * x0

            # 10% CFG prompt dropout
            drop_mask = torch.rand(micro_batch, device=device) < 0.10
            if torch.any(drop_mask):
                enc_b = enc_b.clone()
                enc_b[drop_mask] = 0.0

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lat_in = noisy_latents.to(torch.bfloat16)
                if use_grad_ckpt:
                    lat_in = lat_in.requires_grad_(True)
                v_pred = transformer(
                    lat_in,
                    t,
                    encoder_hidden_states=enc_b.to(torch.bfloat16),
                    global_hidden_states=glob_b.to(torch.bfloat16),
                    rotary_embedding=rotary_embedding,
                    return_dict=False,
                )[0]
                loss = F.mse_loss(v_pred.float(), v_target.float()) / float(grad_accum)

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss encountered at step {step}: {loss.item()}")
            loss.backward()
            accum_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()
        scheduler_lr.step()

        with torch.no_grad():
            for s_p, p in zip(ema_shadow, trainable_params):
                s_p.mul_(ema_decay).add_(p.detach().float(), alpha=(1.0 - ema_decay))

        if step == 1 or step % 50 == 0 or step == args.steps:
            lr_now = scheduler_lr.get_last_lr()[0]
            print(f"  [step {step:4d}/{args.steps}] loss={accum_loss:.5f} lr={lr_now:.2e}")
            loss_history.append({"step": step, "loss": round(accum_loss, 5), "lr": lr_now})

    # Apply EMA weights and save PEFT adapter
    with torch.no_grad():
        for p, s_p in zip(trainable_params, ema_shadow):
            p.copy_(s_p.to(p.dtype))
    del ema_shadow, cached_items, cond_cache
    gc.collect()
    torch.cuda.empty_cache()

    transformer.eval()
    transformer.save_pretrained(str(lora_save_dir))
    pipe.transformer = transformer

    # Move full pipeline onto GPU for generation
    pipe.vae.to(device=device, dtype=torch.float32).eval()
    pipe.text_encoder.to(device).eval()
    pipe.projection_model.to(device).eval()

    # 4. 10-Minute Choreography Blueprint (4 sections x 4 chunks = 16 chunks)
    stride_frames = 808     # 808 * 2048 / 44100 = 37.5234s
    overlap_frames = 128    # 128 * 2048 / 44100 = 5.9443s
    total_frames = stride_frames + overlap_frames  # 936 frames = 43.4678s
    audio_end_in_s = float(total_frames * hop) / float(sr)
    stride_samples = stride_frames * hop
    overlap_samples = overlap_frames * hop

    neg_prompt = (
        "human speech, talking, whispering words, voice, singing, "
        "music, BGM, melody, mic hiss, white noise, static, loud click, harsh distortion"
    )

    tiers = [
        ("tier1_weak", "ear licking, breathy exhale", "slow pace, soft breathy texture, with natural breathing pauses"),
        ("tier2_warm", "ear licking", "slow pace, moist rhythmic texture, with natural breathing pauses"),
        ("tier3_med", "ear licking", "medium pace, moist rhythmic texture, continuous steady flow"),
        ("tier4_strong", "ear licking, ear sucking", "fast pace, wet intense saliva texture, continuous steady flow"),
    ]
    sections = [
        ("sec1_left", "left_ear", "left ear dominant"),
        ("sec2_right", "right_ear", "right ear dominant"),
        ("sec3_alt", "alternating_binaural", "alternating left and right ears"),
        ("sec4_dual", "both_ears_simultaneous", "both ears simultaneously, dual binaural licking"),
    ]

    choreography: list[dict[str, Any]] = []
    chunk_id = 0
    for sec_idx, (sec_name, sec_mode, ear_phrase) in enumerate(sections):
        for q_idx, (tier_name, style_phrase, intens_phrase) in enumerate(tiers):
            prompt = (
                f"binaural close-up ASMR, {style_phrase}, {ear_phrase}, "
                f"{intens_phrase}, ultra clean silent background"
            )
            choreography.append(
                {
                    "chunk_id": chunk_id,
                    "section_idx": sec_idx,
                    "section": sec_name,
                    "section_mode": sec_mode,
                    "tier": tier_name,
                    "repainted": q_idx > 0,
                    "style_phrase": style_phrase,
                    "intens_phrase": intens_phrase,
                    "prompt": prompt,
                }
            )
            chunk_id += 1

    print(f"Generating 16 neural chunks ({audio_end_in_s:.2f}s window, stride={stride_samples/sr:.2f}s)...")
    generated_chunks: list[dict[str, Any]] = []
    z_prev_main: torch.Tensor | None = None
    z_prev_dual_l: torch.Tensor | None = None
    z_prev_dual_r: torch.Tensor | None = None

    def _synthesize_single_slot(slot: dict[str, Any], seed_val: int, z_prefix_main: torch.Tensor | None, z_prefix_l: torch.Tensor | None, z_prefix_r: torch.Tensor | None) -> tuple[np.ndarray, torch.Tensor, torch.Tensor | None, torch.Tensor | None, str]:
        if slot["section_mode"] != "both_ears_simultaneous":
            wav, lat = _generate_chunk(
                pipe,
                prompt=slot["prompt"],
                negative_prompt=neg_prompt,
                audio_end_in_s=audio_end_in_s,
                total_frames=total_frames,
                overlap_frames=overlap_frames,
                z_prefix=z_prefix_main if slot["repainted"] else None,
                seed=seed_val,
                num_inference_steps=90,
                guidance_scale=6.5,
                device=device,
            )
            return wav, lat[:, :, stride_frames : stride_frames + overlap_frames], None, None, "native"

        # Dual-Ear section: try native dual prompt first, fallback to independent neural L+R dual mix if collapsed
        wav_native, lat_native = _generate_chunk(
            pipe,
            prompt=slot["prompt"],
            negative_prompt=neg_prompt,
            audio_end_in_s=audio_end_in_s,
            total_frames=total_frames,
            overlap_frames=overlap_frames,
            z_prefix=z_prefix_main if slot["repainted"] else None,
            seed=seed_val,
            num_inference_steps=90,
            guidance_scale=6.5,
            device=device,
        )
        m_nat = _compute_chunk_metrics(wav_native, sr)
        if abs(m_nat["lr_corr"]) <= 0.35 and abs(m_nat["left_db"] - m_nat["right_db"]) <= 4.5:
            return wav_native, lat_native[:, :, stride_frames : stride_frames + overlap_frames], None, None, "native_dual"

        print(f"    Dual fallback triggered on chunk {slot['chunk_id']} (corr={m_nat['lr_corr']}, ild={m_nat['ild_mean_db']}dB) -> L+R independent neural synthesis")
        p_left = f"binaural close-up ASMR, {slot['style_phrase']}, left ear dominant, {slot['intens_phrase']}, ultra clean silent background"
        p_right = f"binaural close-up ASMR, {slot['style_phrase']}, right ear dominant, {slot['intens_phrase']}, ultra clean silent background"
        wav_l, lat_l = _generate_chunk(
            pipe, p_left, neg_prompt, audio_end_in_s, total_frames, overlap_frames,
            z_prefix_l if slot["repainted"] else None, seed_val + 101, 90, 6.5, device,
        )
        wav_r, lat_r = _generate_chunk(
            pipe, p_right, neg_prompt, audio_end_in_s, total_frames, overlap_frames,
            z_prefix_r if slot["repainted"] else None, seed_val + 202, 90, 6.5, device,
        )
        # Level-balance L and R slightly before natural binaural summing
        l_ch = wav_l[:, 0]
        r_ch = wav_r[:, 1]
        l_rms = math.sqrt(float(np.mean(l_ch * l_ch)) + 1e-12)
        r_rms = math.sqrt(float(np.mean(r_ch * r_ch)) + 1e-12)
        ratio = max(0.5, min(2.0, l_rms / max(r_rms, 1e-6)))
        wav_dual = 0.72 * wav_l + (0.72 * ratio) * wav_r
        pk = float(np.max(np.abs(wav_dual)))
        if pk > 0.90:
            wav_dual *= 0.90 / pk
        return (
            wav_dual.astype(np.float32),
            lat_native[:, :, stride_frames : stride_frames + overlap_frames],
            lat_l[:, :, stride_frames : stride_frames + overlap_frames],
            lat_r[:, :, stride_frames : stride_frames + overlap_frames],
            "lr_dual_fallback",
        )

    for slot in choreography:
        if not slot["repainted"]:
            z_prev_main = None
            z_prev_dual_l = None
            z_prev_dual_r = None
        seed_now = args.seed + slot["chunk_id"] * 37
        wav, next_z_main, next_z_l, next_z_r, path_used = _synthesize_single_slot(
            slot, seed_now, z_prev_main, z_prev_dual_l, z_prev_dual_r
        )
        metrics = _compute_chunk_metrics(wav, sr)
        print(f"  Chunk {slot['chunk_id']:02d} [{slot['section']}/{slot['tier']}] path={path_used} ILD={metrics['ild_mean_db']:+.1f}dB corr={metrics['lr_corr']:+.3f} RMS={metrics['rms_db']:.1f}dB")
        generated_chunks.append(
            {
                **slot,
                "wav": wav,
                "seed": seed_now,
                "path_used": path_used,
                "metrics": metrics,
                "z_prefix_main_used": z_prev_main,
                "z_prefix_l_used": z_prev_dual_l,
                "z_prefix_r_used": z_prev_dual_r,
            }
        )
        z_prev_main = next_z_main
        if next_z_l is not None:
            z_prev_dual_l = next_z_l
        if next_z_r is not None:
            z_prev_dual_r = next_z_r

    # 5. Built-in Whisper turbo QC Loop across all 16 generated neural chunks
    pipe.to("cpu")
    torch.cuda.empty_cache()
    whisper_model = whisper.load_model("turbo", device=device)

    qc_rows: list[dict[str, Any]] = []
    for item in generated_chunks:
        c_idx = item["chunk_id"]
        attempt = 0
        while True:
            audio_16k = _prepare_16k_for_whisper(item["wav"], sr)
            w_res = whisper_model.transcribe(
                audio_16k,
                language="zh",
                fp16=(device == "cuda"),
                temperature=0.0,
                beam_size=2,
                condition_on_previous_text=False,
                no_speech_threshold=0.75,
                logprob_threshold=-1.2,
                verbose=False,
            )
            hit, w_txt = _is_whisper_real_speech(w_res)
            if not hit or attempt >= 3:
                if hit:
                    print(f"  [WARN] Chunk {c_idx:02d} still flagged after 3 retries: {w_txt!r}")
                else:
                    print(f"  [QC OK] Chunk {c_idx:02d} clean (whisper={w_txt!r})")
                qc_rows.append(
                    {
                        "chunk_id": c_idx,
                        "section": item["section"],
                        "tier": item["tier"],
                        "path_used": item["path_used"],
                        "retries": attempt,
                        "speech_flagged": hit,
                        "whisper_text": w_txt,
                        "metrics": item["metrics"],
                    }
                )
                break

            attempt += 1
            print(f"  [QC RETRY {attempt}/3] Chunk {c_idx:02d} detected speech/whisper: {w_txt!r} -> regenerating...")
            whisper_model.to("cpu")
            torch.cuda.empty_cache()
            pipe.vae.to(device=device, dtype=torch.float32)
            pipe.text_encoder.to(device)
            pipe.projection_model.to(device)
            pipe.transformer.to(device)

            new_seed = item["seed"] + attempt * 1009
            new_wav, _, _, _, new_path = _synthesize_single_slot(
                item,
                new_seed,
                item["z_prefix_main_used"],
                item["z_prefix_l_used"],
                item["z_prefix_r_used"],
            )
            item["wav"] = new_wav
            item["seed"] = new_seed
            item["path_used"] = new_path
            item["retries"] = attempt
            item["metrics"] = _compute_chunk_metrics(new_wav, sr)

            pipe.to("cpu")
            torch.cuda.empty_cache()
            whisper_model.to(device)

    del whisper_model
    gc.collect()
    torch.cuda.empty_cache()

    # Save raw stitched 10-minute waveform + metadata
    full_raw = _stitch_chunks(generated_chunks, stride_samples=stride_samples, overlap_samples=overlap_samples, sr=sr)
    peak_raw = max(float(np.max(np.abs(full_raw))), 1e-6)
    if peak_raw > 0.90:
        full_raw *= 0.90 / peak_raw

    raw_flac_path = out_dir / "asmr_10min_raw.flac"
    sf.write(str(raw_flac_path), full_raw, sr, subtype="PCM_16", format="FLAC")

    speech_count = sum(1 for r in qc_rows if r["speech_flagged"])
    qc_summary = {
        "train_steps": args.steps,
        "loss_history": loss_history,
        "duration_sec": round(full_raw.shape[0] / sr, 3),
        "sample_rate": sr,
        "total_chunks": len(qc_rows),
        "speech_flagged_chunks": speech_count,
        "chunks": qc_rows,
    }
    (out_dir / "asmr_10min_qc.json").write_text(
        json.dumps(qc_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"DONE! Saved 10-min neural audio: {raw_flac_path} ({qc_summary['duration_sec']}s, speech_chunks={speech_count})")


if __name__ == "__main__":
    main()
