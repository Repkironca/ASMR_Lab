#!/usr/bin/env python3
"""Seamless looping animated ASMR background renderer & fast audio muxer.

Takes a 1920x1080 static PNG illustration and produces a calm, seamless-looping
H.264 MP4 (yuv420p) featuring:
- Exact periodic breathing zoom & gentle micro-sway (invisible loop seam)
- Multi-layer drifting luminous white/warm-ivory dust motes and soft bokeh orbs
- Subtle edge vignette & optional minimalist bottom-right watermark
- Optional `--mux-audio` mode to loop the video under a full-length audio track
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    import imageio_ffmpeg
except ImportError:
    imageio_ffmpeg = None


def _find_ffmpeg() -> str:
    if imageio_ffmpeg is not None:
        return imageio_ffmpeg.get_ffmpeg_exe()
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    raise RuntimeError("找不到 ffmpeg，請安裝 imageio-ffmpeg 或將 ffmpeg 加入 PATH。")


def _make_orb_sprite(radius: int, softness: float = 2.6) -> np.ndarray:
    """Return float32 radial glow mask in [0..1] of shape (2*r+1, 2*r+1)."""
    d = 2 * radius + 1
    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1].astype(np.float32)
    dist = np.sqrt(xx * xx + yy * yy) / max(1.0, float(radius))
    # Soft luminous center + smooth Gaussian-like falloff
    mask = np.clip(1.0 - dist, 0.0, 1.0) ** softness
    core = np.exp(-((dist / 0.36) ** 2)) * 0.45
    return np.clip(mask + core, 0.0, 1.0).astype(np.float32)


def _make_vignette(w: int, h: int, strength: float = 0.20) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx / w - 0.5) * 2.0
    ny = (yy / h - 0.5) * 2.0
    r2 = nx * nx * 0.85 + ny * ny * 1.15
    vig = 1.0 - strength * np.clip((r2 - 0.35) / 1.15, 0.0, 1.0)
    return vig[:, :, None].astype(np.float32)


def _make_watermark_overlay(w: int, h: int, text: str) -> tuple[np.ndarray, np.ndarray] | None:
    if not text:
        return None
    font_paths = [
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\GOTHIC.TTF",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    font = ImageFont.load_default()
    for fp in font_paths:
        if os.path.exists(fp):
            font = ImageFont.truetype(fp, 24)
            break
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    px, py = w - tw - 44, h - th - 34
    # Tiny luminous dot beside watermark
    draw.ellipse((px - 18, py + th // 2 - 4, px - 10, py + th // 2 + 4), fill=(255, 225, 236, 170))
    draw.text((px + 1, py + 2), text, font=font, fill=(0, 0, 0, 110))
    draw.text((px, py), text, font=font, fill=(255, 248, 250, 165))
    arr = np.asarray(layer, dtype=np.float32) / 255.0
    return arr[:, :, :3], arr[:, :, 3:4]


def render_loop(
    image_path: Path,
    out_mp4: Path,
    width: int = 1920,
    height: int = 1080,
    fps: int = 30,
    duration_sec: float = 10.0,
    seed: int = 42,
    dust_count: int = 46,
    bokeh_count: int = 10,
    zoom_amp: float = 0.015,
    dim_factor: float = 0.80,
    watermark: str = "",
) -> None:
    """Render seamless periodic looping MP4 with drifting white luminous particles."""
    ffmpeg_exe = _find_ffmpeg()
    n_frames = int(round(fps * duration_sec))
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    # Upscale source slightly once for clean Lanczos breathing zoom without black borders
    pad_scale = 1.0 + zoom_amp * 2.0 + 0.02
    src = Image.open(image_path).convert("RGB")
    sw, sh = src.size
    cov_scale = max(width / sw, height / sh) * pad_scale
    base_w, base_h = int(round(sw * cov_scale)), int(round(sh * cov_scale))
    base_img = src.resize((base_w, base_h), Image.Resampling.LANCZOS)

    rng = np.random.default_rng(seed)
    vig = _make_vignette(width, height, strength=0.18)
    wm = _make_watermark_overlay(width, height, watermark)

    # Precompute periodic dust motes & bokeh orbs
    sprite_cache: dict[tuple[int, int], np.ndarray] = {}
    particles: list[dict] = []

    for i in range(dust_count):
        radius = int(rng.integers(3, 9))
        key = (radius, 28)
        if key not in sprite_cache:
            sprite_cache[key] = _make_orb_sprite(radius, softness=2.8)
        tint = np.array([1.0, float(rng.uniform(0.95, 1.0)), float(rng.uniform(0.93, 1.0))], dtype=np.float32)
        particles.append({
            "x0": float(rng.uniform(0.0, width)),
            "y0": float(rng.uniform(0.0, height)),
            "ky": -int(rng.choice([1, 1, 2])),  # exact integer cycles => seamless loop
            "kx": int(rng.choice([-1, 0, 0, 1])),
            "sway_x": float(rng.uniform(8.0, 26.0)),
            "sway_phase": float(rng.uniform(0.0, 2.0 * math.pi)),
            "twinkle_k": int(rng.choice([1, 2, 3])),
            "twinkle_phase": float(rng.uniform(0.0, 2.0 * math.pi)),
            "alpha": float(rng.uniform(0.28, 0.72)),
            "radius": radius,
            "sprite": sprite_cache[key],
            "color": tint,
        })

    for i in range(bokeh_count):
        radius = int(rng.integers(24, 58))
        key = (radius, 20)
        if key not in sprite_cache:
            sprite_cache[key] = _make_orb_sprite(radius, softness=2.0)
        tint = np.array([1.0, float(rng.uniform(0.92, 0.99)), float(rng.uniform(0.90, 1.0))], dtype=np.float32)
        particles.append({
            "x0": float(rng.uniform(0.0, width)),
            "y0": float(rng.uniform(0.0, height)),
            "ky": -1,
            "kx": int(rng.choice([-1, 0, 1])),
            "sway_x": float(rng.uniform(14.0, 34.0)),
            "sway_phase": float(rng.uniform(0.0, 2.0 * math.pi)),
            "twinkle_k": int(rng.choice([1, 2])),
            "twinkle_phase": float(rng.uniform(0.0, 2.0 * math.pi)),
            "alpha": float(rng.uniform(0.07, 0.16)),
            "radius": radius,
            "sprite": sprite_cache[key],
            "color": tint,
        })

    # Stream raw RGB24 directly to ffmpeg
    cmd = [
        ffmpeg_exe, "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{width}x{height}",
        "-pix_fmt", "rgb24",
        "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-loglevel", "error",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    max_dx = (base_w - width) * 0.5
    max_dy = (base_h - height) * 0.5

    try:
        for fi in range(n_frames):
            t = fi / float(n_frames)  # [0, 1) exact periodic parameter
            ang = 2.0 * math.pi * t

            # Gentle breathing zoom + subtle float sway
            z = 1.0 + zoom_amp * (0.5 - 0.5 * math.cos(ang))
            crop_w = width / z
            crop_h = height / z
            # Compute box in base_img coordinate space
            cx = base_w * 0.5 + math.sin(ang) * min(max_dx * 0.25, 6.0)
            cy = base_h * 0.5 + math.cos(ang) * min(max_dy * 0.30, 5.0)
            box = (cx - crop_w * 0.5, cy - crop_h * 0.5, cx + crop_w * 0.5, cy + crop_h * 0.5)
            frame_img = base_img.transform(
                (width, height),
                Image.Transform.EXTENT,
                box,
                resample=Image.Resampling.BILINEAR,
            )
            frame = np.asarray(frame_img, dtype=np.float32) / 255.0

            # Soft cozy late-night dimming + subtle luminance breathe & vignette
            breathe = dim_factor * (1.0 + 0.018 * math.sin(ang))
            frame *= vig * breathe

            # Additive luminous white dust & bokeh particles
            overlay = np.zeros((height, width, 3), dtype=np.float32)
            for p in particles:
                r = p["radius"]
                sp = p["sprite"]
                px = (p["x0"] + p["kx"] * width * t + math.sin(ang + p["sway_phase"]) * p["sway_x"]) % width
                py = (p["y0"] + p["ky"] * height * t) % height
                tw = 0.55 + 0.45 * math.sin(ang * p["twinkle_k"] + p["twinkle_phase"])
                a = p["alpha"] * tw
                ix, iy = int(round(px)), int(round(py))

                # Stamp with toroidal wrap for seamless edges
                for ox in (0, -width, width):
                    cx_p = ix + ox
                    if cx_p + r < 0 or cx_p - r >= width:
                        continue
                    for oy in (0, -height, height):
                        cy_p = iy + oy
                        if cy_p + r < 0 or cy_p - r >= height:
                            continue
                        x0 = max(0, cx_p - r)
                        x1 = min(width, cx_p + r + 1)
                        y0 = max(0, cy_p - r)
                        y1 = min(height, cy_p + r + 1)
                        sx0 = x0 - (cx_p - r)
                        sx1 = sx0 + (x1 - x0)
                        sy0 = y0 - (cy_p - r)
                        sy1 = sy0 + (y1 - y0)
                        m = sp[sy0:sy1, sx0:sx1, None] * a
                        overlay[y0:y1, x0:x1] += m * p["color"]

            # Screen blend keeps highlights silky instead of clipping harshly
            frame = 1.0 - (1.0 - np.clip(frame, 0.0, 1.0)) * (1.0 - np.clip(overlay, 0.0, 1.0))

            if wm is not None:
                wm_rgb, wm_a = wm
                frame = frame * (1.0 - wm_a) + wm_rgb * wm_a

            rgb_u8 = np.clip(frame * 255.0 + 0.5, 0, 255).astype(np.uint8)
            proc.stdin.write(rgb_u8.tobytes())

        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg 編碼失敗 (code={rc}): {stderr}")
    except Exception:
        proc.kill()
        raise


def mux_audio(loop_mp4: Path, audio_path: Path, out_mp4: Path) -> None:
    """Fast stream-copy loop of background MP4 over full-length audio."""
    ffmpeg_exe = _find_ffmpeg()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_exe, "-y",
        "-stream_loop", "-1",
        "-i", str(loop_mp4),
        "-i", str(audio_path),
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "copy",
        "-c:a", "aac",
        "-b:a", "320k",
        "-shortest",
        "-movflags", "+faststart",
        "-loglevel", "error",
        str(out_mp4),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"mux 失敗: {r.stderr}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render seamless animated ASMR background loops.")
    parser.add_argument("--image", help="Input 1920x1080 PNG image.")
    parser.add_argument("--out", required=True, help="Output MP4 path.")
    parser.add_argument("--duration", type=float, default=10.0, help="Loop duration in seconds.")
    parser.add_argument("--fps", type=int, default=30, help="Frames per second.")
    parser.add_argument("--seed", type=int, default=42, help="Particle random seed.")
    parser.add_argument("--dust", type=int, default=46, help="Number of fine luminous dust motes.")
    parser.add_argument("--bokeh", type=int, default=10, help="Number of soft large bokeh orbs.")
    parser.add_argument("--dim", type=float, default=0.80, help="Evening ambient dimmer multiplier (0..1).")
    parser.add_argument("--watermark", default="", help="Optional small bottom-right watermark text.")
    parser.add_argument("--mux-audio", help="Optional audio file to mux with --loop-video.")
    parser.add_argument("--loop-video", help="Pre-rendered loop MP4 for --mux-audio.")
    args = parser.parse_args()

    out_path = Path(args.out).resolve()
    if args.mux_audio:
        if not args.loop_video:
            raise ValueError("--mux-audio requires --loop-video.")
        mux_audio(Path(args.loop_video).resolve(), Path(args.mux_audio).resolve(), out_path)
        print(f"MUX_OK: {out_path}")
    else:
        if not args.image:
            raise ValueError("--image is required when rendering a loop.")
        render_loop(
            Path(args.image).resolve(),
            out_path,
            duration_sec=args.duration,
            fps=args.fps,
            seed=args.seed,
            dust_count=args.dust,
            bokeh_count=args.bokeh,
            dim_factor=args.dim,
            watermark=args.watermark,
        )
        print(f"RENDER_OK: {out_path} ({out_path.stat().st_size / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    main()
