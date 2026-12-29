#!/usr/bin/env python3
"""Generic SDXL + IP-Adapter visual asset batch generator for Colab GPU.

Loads an anime SDXL Diffusers pipeline plus IP-Adapter Plus ViT-H to preserve
character identity and illustration polish from reference anchor portraits
while rendering arbitrary aspect ratios, poses, and lighting moods.
"""

from __future__ import annotations

import argparse
import json
import os
import traceback
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKL, EulerAncestralDiscreteScheduler, StableDiffusionXLPipeline
from PIL import Image
from transformers import CLIPVisionModelWithProjection


def _crop_reference(img: Image.Image, crop_top_frac: float) -> Image.Image:
    img = img.convert("RGB")
    if 0.25 <= crop_top_frac < 0.99:
        w, h = img.size
        img = img.crop((0, 0, w, int(round(h * crop_top_frac))))
    return img


def _is_bad_image(img: Image.Image) -> bool:
    arr = np.asarray(img, dtype=np.float32)
    if not np.isfinite(arr).all():
        return True
    return float(arr.std()) < 3.0 or float(arr.mean()) < 2.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch-generate character-consistent anime visuals.")
    parser.add_argument("--spec", required=True, help="JSON spec file listing generation jobs.")
    parser.add_argument("--anchors-dir", required=True, help="Directory holding reference anchor PNGs.")
    parser.add_argument("--out-dir", required=True, help="Output directory for generated PNGs.")
    parser.add_argument("--hf-token", default="", help="Optional Hugging Face token.")
    parser.add_argument("--model-id", default="John6666/wai-nsfw-illustrious-sdxl-v140-sdxl")
    parser.add_argument("--ip-repo", default="h94/IP-Adapter")
    parser.add_argument("--ip-weight", default="ip-adapter_sdxl_vit-h.safetensors")
    parser.add_argument("--ip-encoder-subfolder", default="models/image_encoder")
    parser.add_argument("--vae-id", default="madebyollin/sdxl-vae-fp16-fix")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    anchors_dir = Path(args.anchors_dir)
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    jobs = spec.get("jobs", [])
    defaults = spec.get("defaults", {})
    tok = args.hf_token or os.environ.get("HF_TOKEN") or None

    print(f"[GEN_VIS] jobs={len(jobs)} model={args.model_id} cuda={torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        print(f"[GEN_VIS] gpu={torch.cuda.get_device_name(0)}", flush=True)

    use_ip = any(float(j.get("ip_scale", defaults.get("ip_scale", 0.0))) > 0.0 for j in jobs)
    image_encoder = None
    if use_ip:
        print(f"[GEN_VIS] Loading image encoder ({args.ip_encoder_subfolder})...", flush=True)
        image_encoder = CLIPVisionModelWithProjection.from_pretrained(
            args.ip_repo,
            subfolder=args.ip_encoder_subfolder,
            dtype=torch.float16,
            token=tok,
        )

    vae = None
    if args.vae_id:
        print(f"[GEN_VIS] Loading fixed fp16 VAE ({args.vae_id})...", flush=True)
        vae = AutoencoderKL.from_pretrained(args.vae_id, dtype=torch.float16, token=tok)

    print("[GEN_VIS] Loading SDXL pipeline...", flush=True)
    kw = {"dtype": torch.float16, "use_safetensors": True, "token": tok}
    if image_encoder is not None:
        kw["image_encoder"] = image_encoder
    if vae is not None:
        kw["vae"] = vae
    pipe = StableDiffusionXLPipeline.from_pretrained(args.model_id, **kw)
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe.to("cuda")
    if hasattr(pipe.vae, "enable_slicing"):
        pipe.vae.enable_slicing()

    if use_ip:
        print(f"[GEN_VIS] Loading IP-Adapter ({args.ip_weight})...", flush=True)
        pipe.load_ip_adapter(
            args.ip_repo,
            subfolder="sdxl_models",
            weight_name=args.ip_weight,
            token=tok,
        )

    # Verify fp16 VAE doesn't produce NaN/black frames; keep fp32 fallback ready
    vae_promoted = False
    ref_cache: dict[tuple[str, float], Image.Image] = {}
    default_neg = defaults.get("negative_prompt", "")

    for idx, job in enumerate(jobs, 1):
        rel = job["out_rel_path"]
        dst = out_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() and dst.stat().st_size > 10_000 and not defaults.get("overwrite", True):
            print(f"[{idx}/{len(jobs)}] skip existing {rel}", flush=True)
            continue

        anchor_file = job["anchor_file"]
        crop_top = float(job.get("ip_crop_top_frac", defaults.get("ip_crop_top_frac", 0.58)))
        cache_key = (anchor_file, round(crop_top, 3))
        if cache_key not in ref_cache:
            ref_cache[cache_key] = _crop_reference(Image.open(anchors_dir / anchor_file), crop_top)
        ref_img = ref_cache[cache_key]

        ip_scale = float(job.get("ip_scale", defaults.get("ip_scale", 0.0)))
        width = int(job.get("width", defaults.get("width", 1344)))
        height = int(job.get("height", defaults.get("height", 768)))
        steps = int(job.get("steps", defaults.get("steps", 28)))
        cfg = float(job.get("cfg", defaults.get("cfg", 5.0)))
        clip_skip = int(job.get("clip_skip", defaults.get("clip_skip", 2)))
        seed = int(job.get("seed", 1000 + idx))
        prompt = job["prompt"]
        neg_prompt = job.get("negative_prompt", default_neg)

        call_kw = dict(
            prompt=prompt,
            negative_prompt=neg_prompt,
            width=width,
            height=height,
            num_inference_steps=steps,
            guidance_scale=cfg,
            clip_skip=clip_skip,
        )
        if use_ip:
            pipe.set_ip_adapter_scale(ip_scale)
            call_kw["ip_adapter_image"] = ref_img

        gen = torch.Generator(device="cuda").manual_seed(seed)
        img = pipe(**call_kw, generator=gen).images[0]

        if _is_bad_image(img) and not vae_promoted:
            print("[GEN_VIS] Detected dark/NaN image — promoting VAE to float32 and retrying!", flush=True)
            if hasattr(pipe, "upcast_vae"):
                pipe.upcast_vae()
            else:
                pipe.vae.to(dtype=torch.float32)
            vae_promoted = True
            gen = torch.Generator(device="cuda").manual_seed(seed)
            img = pipe(**call_kw, generator=gen).images[0]

        arr = np.asarray(img, dtype=np.float32)
        img.save(dst, "PNG")
        print(
            f"[{idx}/{len(jobs)}] saved {rel} ({width}x{height} ip={ip_scale:.2f} "
            f"seed={seed} mean={arr.mean():.1f} std={arr.std():.1f})",
            flush=True,
        )

    (out_dir / "done.flag").write_text("ok\n", encoding="utf-8")
    print(f"[GEN_VIS] ALL_DONE count={len(jobs)}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
