#!/usr/bin/env python3
"""Generic multi-model SDXL & Lumina2 visual asset generator for Colab GPU.

Supports:
- SDXL checkpoints (epsilon-prediction and v-prediction), optional IP-Adapter,
  and fp16-safe VAE decoding without tiling artifacts.
- Lumina2Pipeline DiT checkpoints (e.g., anime FlowMatch models) using bfloat16
  with model CPU offload so large Gemma2 encoders fit cleanly on 15GB+ GPUs.
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
import traceback
from pathlib import Path

import numpy as np
import torch
from diffusers import (
    AutoencoderKL,
    EulerAncestralDiscreteScheduler,
    EulerDiscreteScheduler,
    StableDiffusionXLPipeline,
)
from PIL import Image
from transformers import CLIPVisionModelWithProjection

try:
    from diffusers import Lumina2Pipeline
except ImportError:
    Lumina2Pipeline = None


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


def _load_sdxl(
    model_id: str,
    vpred: bool,
    vae_id: str,
    use_ip: bool,
    ip_repo: str,
    ip_weight: str,
    ip_encoder_subfolder: str,
    tok: str | None,
) -> StableDiffusionXLPipeline:
    image_encoder = None
    if use_ip:
        print(f"[GEN_VIS] Loading image encoder ({ip_encoder_subfolder})...", flush=True)
        image_encoder = CLIPVisionModelWithProjection.from_pretrained(
            ip_repo,
            subfolder=ip_encoder_subfolder,
            dtype=torch.float16,
            token=tok,
        )

    vae = None
    if vae_id:
        print(f"[GEN_VIS] Loading VAE ({vae_id})...", flush=True)
        vae = AutoencoderKL.from_pretrained(vae_id, dtype=torch.float16, token=tok)

    print(f"[GEN_VIS] Loading SDXL pipeline: {model_id} (vpred={vpred})...", flush=True)
    kw: dict = {"dtype": torch.float16, "use_safetensors": True, "token": tok}
    if image_encoder is not None:
        kw["image_encoder"] = image_encoder
    if vae is not None:
        kw["vae"] = vae
    pipe = StableDiffusionXLPipeline.from_pretrained(model_id, **kw)

    if vpred:
        pipe.scheduler = EulerDiscreteScheduler.from_config(
            pipe.scheduler.config,
            prediction_type="v_prediction",
            rescale_betas_zero_snr=True,
            timestep_spacing="trailing",
        )
    else:
        pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)

    pipe.to("cuda")
    if hasattr(pipe.vae, "enable_slicing"):
        pipe.vae.enable_slicing()

    if use_ip:
        print(f"[GEN_VIS] Loading IP-Adapter ({ip_weight})...", flush=True)
        pipe.load_ip_adapter(
            ip_repo,
            subfolder="sdxl_models",
            weight_name=ip_weight,
            token=tok,
        )
    return pipe


def _load_lumina2(model_id: str, tok: str | None):
    if Lumina2Pipeline is None:
        raise RuntimeError("Lumina2Pipeline unavailable — upgrade diffusers>=0.34.0.")
    print(f"[GEN_VIS] Loading Lumina2 pipeline: {model_id} (bf16 + CPU offload)...", flush=True)
    pipe = Lumina2Pipeline.from_pretrained(model_id, dtype=torch.bfloat16, token=tok)
    if torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if vram_gb >= 22.0:
            pipe.to("cuda")
        else:
            pipe.enable_model_cpu_offload()
    return pipe


def _filter_kwargs(fn, kw: dict) -> dict:
    sig = inspect.signature(fn)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return kw
    return {k: v for k, v in kw.items() if k in sig.parameters}


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch-generate anime visuals across SDXL/Lumina2 checkpoints.")
    parser.add_argument("--spec", required=True, help="JSON spec file listing generation jobs.")
    parser.add_argument("--anchors-dir", default="", help="Optional directory holding reference anchor PNGs.")
    parser.add_argument("--out-dir", required=True, help="Output directory for generated PNGs.")
    parser.add_argument("--hf-token", default="", help="Optional Hugging Face token.")
    parser.add_argument("--model-id", default="cagliostrolab/animagine-xl-4.0")
    parser.add_argument("--ip-repo", default="h94/IP-Adapter")
    parser.add_argument("--ip-weight", default="ip-adapter_sdxl_vit-h.safetensors")
    parser.add_argument("--ip-encoder-subfolder", default="models/image_encoder")
    parser.add_argument("--vae-id", default="madebyollin/sdxl-vae-fp16-fix")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    anchors_dir = Path(args.anchors_dir) if args.anchors_dir else None
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    jobs = spec.get("jobs", [])
    defaults = spec.get("defaults", {})
    tok = args.hf_token or os.environ.get("HF_TOKEN") or None

    print(f"[GEN_VIS] jobs={len(jobs)} default_model={args.model_id} cuda={torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"[GEN_VIS] gpu={torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB)", flush=True)

    # Group jobs by (pipeline_type, model_id, vpred, use_ip) to minimize reloads
    grouped: dict[tuple[str, str, bool, bool], list[dict]] = {}
    for job in jobs:
        mid = str(job.get("model_id", defaults.get("model_id", args.model_id)))
        ptype = str(job.get("pipeline", defaults.get("pipeline", "lumina2" if "lumina" in mid.lower() else "sdxl"))).lower()
        vp = bool(job.get("vpred", defaults.get("vpred", False))) if ptype == "sdxl" else False
        uip = (float(job.get("ip_scale", defaults.get("ip_scale", 0.0))) > 0.0) if ptype == "sdxl" else False
        grouped.setdefault((ptype, mid, vp, uip), []).append(job)

    ref_cache: dict[tuple[str, float], Image.Image] = {}
    default_neg = defaults.get("negative_prompt", "")
    done_idx = 0

    for (ptype, mid, vp, use_ip), group_jobs in grouped.items():
        if ptype == "lumina2":
            pipe = _load_lumina2(mid, tok)
        else:
            if use_ip and (anchors_dir is None or not anchors_dir.is_dir()):
                raise ValueError(f"Model group {mid} requires IP-Adapter but --anchors-dir is missing.")
            pipe = _load_sdxl(
                model_id=mid,
                vpred=vp,
                vae_id=str(defaults.get("vae_id", args.vae_id)),
                use_ip=use_ip,
                ip_repo=args.ip_repo,
                ip_weight=args.ip_weight,
                ip_encoder_subfolder=args.ip_encoder_subfolder,
                tok=tok,
            )

        vae_promoted = False

        for job in group_jobs:
            done_idx += 1
            rel = job["out_rel_path"]
            dst = out_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists() and dst.stat().st_size > 10_000 and not defaults.get("overwrite", True):
                print(f"[{done_idx}/{len(jobs)}] skip existing {rel}", flush=True)
                continue

            width = int(job.get("width", defaults.get("width", 1344)))
            height = int(job.get("height", defaults.get("height", 768)))
            steps = int(job.get("steps", defaults.get("steps", 28)))
            cfg = float(job.get("cfg", defaults.get("cfg", 5.0)))
            seed = int(job.get("seed", 1000 + done_idx))
            prompt = job["prompt"]
            neg_prompt = job.get("negative_prompt", default_neg)

            gen = torch.Generator(device="cuda").manual_seed(seed)
            if ptype == "lumina2":
                sys_prompt = str(
                    job.get(
                        "system_prompt",
                        defaults.get(
                            "system_prompt",
                            "You are an assistant designed to generate anime images based on textual prompts.",
                        ),
                    )
                )
                call_kw = _filter_kwargs(
                    pipe.__call__,
                    {
                        "prompt": prompt,
                        "negative_prompt": neg_prompt,
                        "system_prompt": sys_prompt,
                        "width": width,
                        "height": height,
                        "guidance_scale": cfg,
                        "num_inference_steps": steps,
                        "cfg_trunc_ratio": float(job.get("cfg_trunc_ratio", defaults.get("cfg_trunc_ratio", 1.0))),
                        "cfg_normalization": bool(job.get("cfg_normalization", defaults.get("cfg_normalization", False))),
                        "generator": gen,
                    },
                )
                img = pipe(**call_kw).images[0]
            else:
                clip_skip = int(job.get("clip_skip", defaults.get("clip_skip", 2)))
                call_kw = {
                    "prompt": prompt,
                    "negative_prompt": neg_prompt,
                    "width": width,
                    "height": height,
                    "num_inference_steps": steps,
                    "guidance_scale": cfg,
                    "clip_skip": clip_skip,
                }
                ip_scale = float(job.get("ip_scale", defaults.get("ip_scale", 0.0)))
                if use_ip and anchors_dir is not None:
                    anchor_file = job["anchor_file"]
                    crop_top = float(job.get("ip_crop_top_frac", defaults.get("ip_crop_top_frac", 0.50)))
                    ck = (anchor_file, round(crop_top, 3))
                    if ck not in ref_cache:
                        ref_cache[ck] = _crop_reference(Image.open(anchors_dir / anchor_file), crop_top)
                    pipe.set_ip_adapter_scale(ip_scale)
                    call_kw["ip_adapter_image"] = ref_cache[ck]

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
                f"[{done_idx}/{len(jobs)}] saved {rel} ({ptype}:{mid.split('/')[-1]} "
                f"{width}x{height} steps={steps} cfg={cfg:.1f} seed={seed} "
                f"mean={arr.mean():.1f} std={arr.std():.1f})",
                flush=True,
            )

        del pipe
        gc.collect()
        torch.cuda.empty_cache()

    (out_dir / "done.flag").write_text("ok\n", encoding="utf-8")
    print(f"[GEN_VIS] ALL_DONE count={len(jobs)}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
