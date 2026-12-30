#!/usr/bin/env python3
"""Generic YouTube channel visual asset compositor & local HTML gallery generator.

Reads a JSON manifest describing one or more character candidates and exports:
- avatars:    1024x1024 PNGs (cover-cropped with Lanczos resampling)
- banners:    2560x1440 PNGs with clean typography strictly inside YouTube's
              center 1546x423 safe zone (no collision with the focal subject)
- thumbnails: 1920x1080 PNG base images (clean negative space for episode titles)
- backgrounds: 1920x1080 PNG base images paired with optional looping MP4 previews
- gallery.html: self-contained dark-mode local visual comparison page
"""

from __future__ import annotations

import argparse
import html
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

AVATAR_SIZE = (1024, 1024)
BANNER_SIZE = (2560, 1440)
SAFE_RECT = (507, 508, 2053, 931)  # YouTube desktop/mobile safe zone (1546x423)
VIDEO_SIZE = (1920, 1080)

FONT_CANDIDATES_DISPLAY = [
    r"C:\Windows\Fonts\BASKVILL.TTF",
    r"C:\Windows\Fonts\pala.ttf",
    r"C:\Windows\Fonts\GARA.TTF",
    r"C:\Windows\Fonts\georgia.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
]
FONT_CANDIDATES_SUB = [
    r"C:\Windows\Fonts\GOTHIC.TTF",
    r"C:\Windows\Fonts\Candara.ttf",
    r"C:\Windows\Fonts\corbel.ttf",
    r"C:\Windows\Fonts\segoeui.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]


def _pick_font(candidates: list[str], size: int, override: str | None = None) -> ImageFont.FreeTypeFont:
    paths = ([override] if override else []) + candidates
    for p in paths:
        if p and os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                continue
    return ImageFont.load_default()


def _hex_to_rgb(hx: str, default: tuple[int, int, int] = (255, 220, 232)) -> tuple[int, int, int]:
    s = hx.strip().lstrip("#")
    if len(s) == 6:
        try:
            return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
        except ValueError:
            pass
    return default


def _apply_illust_finish(img: Image.Image, strength: float = 0.014, seed: int = 7) -> Image.Image:
    """Apply subtle organic paper/film grain to remove sterile synthetic smoothness."""
    if strength <= 0.0:
        return img
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    rng = np.random.default_rng(seed)
    # Monochrome luminance grain with tiny organic spatial softness
    h, w, _ = arr.shape
    noise = rng.normal(0.0, strength, size=(h, w, 1)).astype(np.float32)
    out = np.clip(arr + noise, 0.0, 1.0)
    return Image.fromarray((out * 255.0 + 0.5).astype(np.uint8), mode="RGB")


def cover_crop(
    img: Image.Image,
    target_size: tuple[int, int],
    x_bias: float = 0.5,
    y_bias: float = 0.5,
) -> Image.Image:
    """Scale image to cover target_size preserving aspect ratio, cropped by bias [0..1]."""
    img = img.convert("RGB")
    tw, th = target_size
    sw, sh = img.size
    scale = max(tw / sw, th / sh)
    nw, nh = int(round(sw * scale)), int(round(sh * scale))
    resized = img.resize((nw, nh), Image.Resampling.LANCZOS)
    max_x = max(0, nw - tw)
    max_y = max(0, nh - th)
    x0 = int(round(max_x * max(0.0, min(1.0, x_bias))))
    y0 = int(round(max_y * max(0.0, min(1.0, y_bias))))
    return resized.crop((x0, y0, x0 + tw, y0 + th))


def _auto_text_side(banner_rgb: Image.Image) -> str:
    """Choose whichever half of the safe strip has lower visual energy/brightness."""
    x0, y0, x1, y1 = SAFE_RECT
    arr = np.asarray(banner_rgb.crop((x0, y0, x1, y1)), dtype=np.float32)
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    gx = np.abs(np.diff(lum, axis=1, prepend=lum[:, :1]))
    gy = np.abs(np.diff(lum, axis=0, prepend=lum[:1, :]))
    energy = 0.35 * lum + 2.0 * (gx + gy)
    w = energy.shape[1]
    left_score = float(np.mean(energy[:, : int(w * 0.40)]))
    right_score = float(np.mean(energy[:, int(w * 0.60) :]))
    return "left" if left_score <= right_score else "right"


def _draw_spaced_text(
    draw: ImageDraw.ImageDraw,
    pos: tuple[float, float],
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int, int],
    tracking: float = 0.0,
) -> float:
    x, y = pos
    for i, ch in enumerate(text):
        draw.text((x, y), ch, font=font, fill=fill)
        bbox = draw.textbbox((0, 0), ch, font=font)
        adv = font.getlength(ch) if hasattr(font, "getlength") else (bbox[2] - bbox[0])
        x += adv + (tracking if i < len(text) - 1 else 0.0)
    return x - pos[0]


def _measure_spaced_text(
    text: str,
    font: ImageFont.FreeTypeFont,
    tracking: float = 0.0,
) -> tuple[float, float]:
    tmp = ImageDraw.Draw(Image.new("RGBA", (16, 16)))
    w = 0.0
    max_h = 0.0
    for i, ch in enumerate(text):
        bbox = tmp.textbbox((0, 0), ch, font=font)
        adv = font.getlength(ch) if hasattr(font, "getlength") else (bbox[2] - bbox[0])
        w += adv + (tracking if i < len(text) - 1 else 0.0)
        max_h = max(max_h, bbox[3] - bbox[1])
    return w, max_h


def _make_side_scrim(size: tuple[int, int], side: str, tint: tuple[int, int, int], center_y_frac: float = 0.42) -> Image.Image:
    w, h = size
    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)
    if side == "left":
        alpha_x = np.clip((0.55 - xs) / 0.36, 0.0, 1.0) ** 1.35
    else:
        alpha_x = np.clip((xs - 0.45) / 0.36, 0.0, 1.0) ** 1.35
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)
    alpha_y = np.exp(-((ys - center_y_frac) / 0.24) ** 2) * 0.78 + 0.14
    alpha = (alpha_y[:, None] * alpha_x[None, :] * 155.0).clip(0, 255).astype(np.uint8)
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[:, :, 0] = int(tint[0] * 0.10)
    rgba[:, :, 1] = int(tint[1] * 0.09)
    rgba[:, :, 2] = int(tint[2] * 0.13)
    rgba[:, :, 3] = alpha
    return Image.fromarray(rgba, mode="RGBA")


def composite_banner(
    src_path: Path,
    dst_path: Path,
    title: str,
    subtitle: str,
    accent_hex: str,
    text_side: str = "left",
    x_bias: float = 0.5,
    y_bias: float = 0.5,
    text_y_offset: int = -110,
    illust_finish: bool = False,
    grain_strength: float = 0.014,
    display_font_path: str | None = None,
    sub_font_path: str | None = None,
) -> dict[str, Any]:
    """Export 2560x1440 banner with refined typography placed inside the safe zone."""
    base = cover_crop(Image.open(src_path), BANNER_SIZE, x_bias=x_bias, y_bias=y_bias)
    if illust_finish:
        base = _apply_illust_finish(base, grain_strength, seed=404)
    side = _auto_text_side(base) if text_side == "auto" else text_side
    accent = _hex_to_rgb(accent_hex)

    canvas = base.convert("RGBA")
    sx0, sy0, sx1, sy1 = SAFE_RECT
    w, h = BANNER_SIZE
    scrim_cy = ((sy0 + sy1) / 2.0 + text_y_offset) / float(h)
    scrim = _make_side_scrim(BANNER_SIZE, side, accent, center_y_frac=scrim_cy)
    canvas = Image.alpha_composite(canvas, scrim)

    # Subtle ambient dark top/bottom feather outside safe strip to harmonize TV/desktop view
    grad_y = np.linspace(0.0, 1.0, h, dtype=np.float32)
    tb = np.clip(np.maximum((0.18 - grad_y) / 0.18, (grad_y - 0.82) / 0.18), 0.0, 1.0)
    vig = np.zeros((h, w, 4), dtype=np.uint8)
    vig[:, :, 3] = (tb[:, None] * 65.0).astype(np.uint8)
    canvas = Image.alpha_composite(canvas, Image.fromarray(vig, mode="RGBA"))

    # Typography sizing to fit cleanly inside the upper safe strip without covering the character
    safe_w = sx1 - sx0
    max_block_w = safe_w * 0.44
    title_size = 82
    words = title.split()
    use_two_lines = len(words) == 2 and _measure_spaced_text(title, _pick_font(FONT_CANDIDATES_DISPLAY, 78, display_font_path), 1.5)[0] > max_block_w
    lines = words if use_two_lines else [title]

    if use_two_lines:
        title_size = 88
        while title_size > 56:
            f_try = _pick_font(FONT_CANDIDATES_DISPLAY, title_size, display_font_path)
            if max(_measure_spaced_text(ln, f_try, 2.0)[0] for ln in lines) <= max_block_w:
                break
            title_size -= 4
    else:
        while title_size > 52:
            f_try = _pick_font(FONT_CANDIDATES_DISPLAY, title_size, display_font_path)
            if _measure_spaced_text(title, f_try, 2.0)[0] <= max_block_w:
                break
            title_size -= 4

    f_title = _pick_font(FONT_CANDIDATES_DISPLAY, title_size, display_font_path)
    f_sub = _pick_font(FONT_CANDIDATES_SUB, 22, sub_font_path)
    tracking = 2.0 if not use_two_lines else 2.5
    sub_tracking = 8.0

    line_metrics = [_measure_spaced_text(ln, f_title, tracking) for ln in lines]
    block_w = max(m[0] for m in line_metrics)
    line_step = int(title_size * 1.04)
    title_block_h = line_step * len(lines)
    sub_w, sub_h = _measure_spaced_text(subtitle, f_sub, sub_tracking) if subtitle else (0.0, 0.0)
    total_h = title_block_h + (42 if subtitle else 0)

    safe_cy = (sy0 + sy1) / 2.0 + text_y_offset
    pad_x = 36
    if side == "left":
        block_x = sx0 + pad_x
    else:
        block_x = sx1 - pad_x - block_w
    start_y = max(sy0 + 4, min(sy1 - total_h - 12, int(round(safe_cy - total_h / 2.0))))

    # Build shadow, glow, and crisp foreground layers
    shadow_layer = Image.new("RGBA", BANNER_SIZE, (0, 0, 0, 0))
    glow_layer = Image.new("RGBA", BANNER_SIZE, (0, 0, 0, 0))
    fg_layer = Image.new("RGBA", BANNER_SIZE, (0, 0, 0, 0))
    ds = ImageDraw.Draw(shadow_layer)
    dg = ImageDraw.Draw(glow_layer)
    df = ImageDraw.Draw(fg_layer)

    for idx, (ln, (lw, _)) in enumerate(zip(lines, line_metrics)):
        lx = block_x if side == "left" else (block_x + block_w - lw)
        ly = start_y + idx * line_step
        _draw_spaced_text(ds, (lx + 3, ly + 5), ln, f_title, (8, 5, 16, 240), tracking=tracking)
        _draw_spaced_text(dg, (lx, ly), ln, f_title, (*accent, 155), tracking=tracking)
        _draw_spaced_text(df, (lx, ly), ln, f_title, (255, 251, 253, 255), tracking=tracking)

    if subtitle:
        div_y = start_y + title_block_h + 14
        line_len = max(140.0, min(block_w, sub_w + 64.0))
        dx0 = block_x if side == "left" else (block_x + block_w - line_len)
        dx1 = dx0 + line_len
        df.line([(dx0, div_y), (dx1, div_y)], fill=(*accent, 215), width=2)
        dg.line([(dx0, div_y), (dx1, div_y)], fill=(*accent, 180), width=5)

        sub_x = block_x if side == "left" else (block_x + block_w - sub_w)
        sub_y = div_y + 18
        _draw_spaced_text(ds, (sub_x + 2, sub_y + 2), subtitle, f_sub, (8, 5, 16, 200), tracking=sub_tracking)
        _draw_spaced_text(df, (sub_x, sub_y), subtitle, f_sub, (*[min(255, c + 45) for c in accent], 245), tracking=sub_tracking)

    # Subtle decorative 4-point sparkle accent near text block
    sp_x = (block_x + block_w + 26) if side == "left" else (block_x - 26)
    sp_y = start_y + 26
    r_big, r_sm = 14, 3
    star_pts = [
        (sp_x, sp_y - r_big), (sp_x + r_sm, sp_y - r_sm),
        (sp_x + r_big, sp_y), (sp_x + r_sm, sp_y + r_sm),
        (sp_x, sp_y + r_big), (sp_x - r_sm, sp_y + r_sm),
        (sp_x - r_big, sp_y), (sp_x - r_sm, sp_y - r_sm),
    ]
    dg.polygon(star_pts, fill=(*accent, 200))
    df.polygon(star_pts, fill=(255, 252, 255, 240))

    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=10))
    glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(radius=16))
    out = Image.alpha_composite(canvas, shadow_layer)
    out = Image.alpha_composite(out, glow_layer)
    out = Image.alpha_composite(out, fg_layer)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    out.convert("RGB").save(dst_path, "PNG", optimize=True)
    return {"side": side, "title_size": title_size, "lines": lines}


def generate_gallery(manifest: dict[str, Any], out_root: Path) -> Path:
    """Create a sleek self-contained dark-mode HTML comparison gallery."""
    channel_name = html.escape(manifest.get("channel_name", "Channel Visual Candidates"))
    cards_html: list[str] = []
    nav_links: list[str] = []

    for c in manifest.get("characters", []):
        cid = c["id"]
        label = html.escape(c.get("label", cid))
        hair = html.escape(c.get("hair", ""))
        eyes = html.escape(c.get("eyes", ""))
        vibe = html.escape(c.get("vibe", ""))
        outfit = html.escape(c.get("outfit", ""))
        accent = html.escape(c.get("accent_hex", "#f2a7c3"))
        rel = cid

        nav_links.append(f'<a href="#{html.escape(cid)}" style="--acc:{accent}">{label}</a>')

        # Check animated video availability
        bg_blocks = []
        for idx in (1, 2):
            mp4_rel = f"{rel}/backgrounds/bg_{idx}_animated.mp4"
            png_rel = f"{rel}/backgrounds/bg_{idx}.png"
            if (out_root / mp4_rel).exists():
                bg_blocks.append(f'''
                <div class="media-card">
                  <div class="media-label">動態影片背景 #{idx}（1080p 無縫循環）</div>
                  <video src="{mp4_rel}" poster="{png_rel}" autoplay loop muted playsinline controls></video>
                  <div class="media-actions">
                    <a href="{mp4_rel}" target="_blank">開啟 MP4</a>
                    <a href="{png_rel}" target="_blank">開啟原圖 PNG</a>
                  </div>
                </div>''')
            else:
                bg_blocks.append(f'''
                <div class="media-card">
                  <div class="media-label">影片背景底圖 #{idx}</div>
                  <img src="{png_rel}" alt="{label} bg {idx}" onclick="openModal(this.src)">
                  <div class="media-actions"><a href="{png_rel}" target="_blank">開啟原圖 PNG</a></div>
                </div>''')

        cards_html.append(f'''
        <section class="char-card" id="{html.escape(cid)}" style="--acc:{accent}">
          <div class="char-header">
            <div class="char-badge">{html.escape(cid)}</div>
            <div>
              <h2>{label}</h2>
              <p class="char-meta"><span>髮色：{hair}</span><span>瞳色：{eyes}</span><span>氣質：{vibe}</span></p>
              <p class="char-outfit">服裝：{outfit}</p>
            </div>
          </div>

          <div class="grid-avatars">
            <div class="avatar-pair">
              <img class="av-circle" src="{rel}/avatars/avatar_1.png" alt="{label} avatar 1 circle" onclick="openModal(this.src)">
              <img class="av-sq" src="{rel}/avatars/avatar_1.png" alt="{label} avatar 1 square" onclick="openModal(this.src)">
              <div class="media-label">大頭貼 #1（近臉高辨識｜圓框預覽＋原圖）</div>
            </div>
            <div class="avatar-pair">
              <img class="av-circle" src="{rel}/avatars/avatar_2.png" alt="{label} avatar 2 circle" onclick="openModal(this.src)">
              <img class="av-sq" src="{rel}/avatars/avatar_2.png" alt="{label} avatar 2 square" onclick="openModal(this.src)">
              <div class="media-label">大頭貼 #2（露腰肚臍版｜圓框預覽＋原圖）</div>
            </div>
          </div>

          <div class="row-label">YouTube 橫幅（2560×1440｜上方為電腦版安全裁切區預覽，下方為完整版）</div>
          <div class="grid-2">
            <div class="media-card">
              <div class="banner-strip"><img src="{rel}/banners/banner_1.png" alt="{label} banner 1 crop" onclick="openModal(this.src)"></div>
              <img class="banner-full" src="{rel}/banners/banner_1.png" alt="{label} banner 1 full" onclick="openModal(this.src)">
              <div class="media-actions"><span>橫幅 #1</span><a href="{rel}/banners/banner_1.png" target="_blank">開啟原圖 2560×1440</a></div>
            </div>
            <div class="media-card">
              <div class="banner-strip"><img src="{rel}/banners/banner_2.png" alt="{label} banner 2 crop" onclick="openModal(this.src)"></div>
              <img class="banner-full" src="{rel}/banners/banner_2.png" alt="{label} banner 2 full" onclick="openModal(this.src)">
              <div class="media-actions"><span>橫幅 #2</span><a href="{rel}/banners/banner_2.png" target="_blank">開啟原圖 2560×1440</a></div>
            </div>
          </div>

          <div class="row-label">影片封面底圖（1920×1080｜無文字，方便每集後製疊上標題）</div>
          <div class="grid-2">
            <div class="media-card">
              <img src="{rel}/thumbnails/thumb_base_1.png" alt="{label} thumb 1" onclick="openModal(this.src)">
              <div class="media-actions"><span>封面底圖 #1</span><a href="{rel}/thumbnails/thumb_base_1.png" target="_blank">開啟原圖</a></div>
            </div>
            <div class="media-card">
              <img src="{rel}/thumbnails/thumb_base_2.png" alt="{label} thumb 2" onclick="openModal(this.src)">
              <div class="media-actions"><span>封面底圖 #2</span><a href="{rel}/thumbnails/thumb_base_2.png" target="_blank">開啟原圖</a></div>
            </div>
          </div>

          <div class="row-label">影片動態背景（柔焦微光浮粒無縫循環）</div>
          <div class="grid-2">
            {''.join(bg_blocks)}
          </div>
        </section>''')

    page = f'''<!doctype html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{channel_name} — 角色形象與視覺候選總覽</title>
<style>
  :root {{
    --bg: #0c0c12;
    --panel: #151520;
    --panel-2: #1c1c2a;
    --border: rgba(255,255,255,0.08);
    --text: #f3f1f6;
    --muted: #a6a2b5;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: radial-gradient(circle at 20% 0%, #1c1629 0%, var(--bg) 55%);
    color: var(--text);
    font-family: "Microsoft JhengHei", "Segoe UI", system-ui, sans-serif;
    line-height: 1.5;
  }}
  header {{
    position: sticky;
    top: 0;
    z-index: 20;
    backdrop-filter: blur(14px);
    background: rgba(12,12,18,0.84);
    border-bottom: 1px solid var(--border);
    padding: 16px 28px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }}
  header h1 {{ margin: 0; font-size: 20px; letter-spacing: 0.5px; }}
  header p {{ margin: 2px 0 0; font-size: 13px; color: var(--muted); }}
  nav {{ display: flex; flex-wrap: wrap; gap: 8px; }}
  nav a {{
    text-decoration: none;
    color: var(--text);
    font-size: 13px;
    padding: 6px 12px;
    border-radius: 999px;
    border: 1px solid rgba(255,255,255,0.14);
    background: rgba(255,255,255,0.03);
    transition: all 0.15s ease;
  }}
  nav a:hover {{ border-color: var(--acc); background: rgba(255,255,255,0.09); }}
  main {{ max-width: 1440px; margin: 28px auto 64px; padding: 0 24px; display: grid; gap: 36px; }}
  .char-card {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-top: 3px solid var(--acc);
    border-radius: 18px;
    padding: 24px;
    box-shadow: 0 18px 40px rgba(0,0,0,0.42);
  }}
  .char-header {{ display: flex; gap: 16px; align-items: flex-start; margin-bottom: 20px; }}
  .char-badge {{
    padding: 6px 12px;
    border-radius: 10px;
    font-weight: 700;
    font-size: 13px;
    letter-spacing: 0.5px;
    color: #0e0d14;
    background: var(--acc);
    white-space: nowrap;
  }}
  .char-header h2 {{ margin: 0 0 6px; font-size: 22px; }}
  .char-meta {{ margin: 0; font-size: 13px; color: var(--muted); display: flex; flex-wrap: wrap; gap: 16px; }}
  .char-outfit {{ margin: 4px 0 0; font-size: 13px; color: #d6d2e4; }}
  .row-label {{
    margin: 22px 0 10px;
    font-size: 13px;
    font-weight: 600;
    color: var(--acc);
    letter-spacing: 0.3px;
  }}
  .grid-avatars {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 18px; }}
  .avatar-pair {{
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 16px;
    display: grid;
    grid-template-columns: 160px 1fr;
    gap: 14px;
    align-items: center;
  }}
  .avatar-pair .media-label {{ grid-column: 1 / -1; margin: 0; text-align: center; }}
  .av-circle {{ width: 160px; height: 160px; border-radius: 50%; object-fit: cover; border: 2px solid var(--acc); cursor: zoom-in; }}
  .av-sq {{ width: 100%; max-height: 220px; border-radius: 10px; object-fit: contain; background: #0c0c12; cursor: zoom-in; }}
  .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 16px; }}
  .media-card {{
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 14px;
    overflow: hidden;
    padding: 10px;
  }}
  .media-card img, .media-card video {{
    width: 100%;
    display: block;
    border-radius: 9px;
    background: #0a0a10;
    cursor: zoom-in;
  }}
  .banner-strip {{
    width: 100%;
    aspect-ratio: 1546 / 423;
    overflow: hidden;
    border-radius: 9px;
    border: 1px solid rgba(255,255,255,0.16);
    margin-bottom: 8px;
    position: relative;
  }}
  .banner-strip img {{
    width: 165.6%;
    max-width: none;
    height: auto;
    position: absolute;
    left: 50%;
    top: 50%;
    transform: translate(-50%, -50%);
    border-radius: 0;
  }}
  .banner-full {{ aspect-ratio: 16 / 9; object-fit: cover; opacity: 0.92; }}
  .media-label {{ font-size: 12px; color: var(--muted); margin-bottom: 8px; }}
  .media-actions {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 8px 4px 2px;
    font-size: 12px;
    color: var(--muted);
  }}
  .media-actions a {{ color: var(--acc); text-decoration: none; }}
  .media-actions a:hover {{ text-decoration: underline; }}
  .modal {{
    display: none;
    position: fixed;
    inset: 0;
    z-index: 99;
    background: rgba(5,5,9,0.92);
    align-items: center;
    justify-content: center;
    padding: 24px;
    cursor: zoom-out;
  }}
  .modal.open {{ display: flex; }}
  .modal img {{ max-width: 96vw; max-height: 94vh; border-radius: 10px; box-shadow: 0 20px 60px rgba(0,0,0,0.7); }}
</style>
</head>
<body>
<header>
  <div>
    <h1>{channel_name}｜角色形象候選總覽</h1>
    <p>點擊任一圖片可放大檢視；橫幅上方為 YouTube 電腦版安全顯示區，下方為完整 2560×1440 畫面。</p>
  </div>
  <nav>{''.join(nav_links)}</nav>
</header>
<main>{''.join(cards_html)}</main>
<div class="modal" id="modal" onclick="this.classList.remove('open')">
  <img id="modal-img" src="" alt="preview">
</div>
<script>
  function openModal(src) {{
    document.getElementById('modal-img').src = src;
    document.getElementById('modal').classList.add('open');
  }}
  document.addEventListener('keydown', e => {{
    if (e.key === 'Escape') document.getElementById('modal').classList.remove('open');
  }});
</script>
</body>
</html>'''

    out_path = out_root / "gallery.html"
    out_path.write_text(page, encoding="utf-8")
    return out_path


def process_manifest(manifest_path: Path) -> None:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    out_root = manifest_path.parent
    channel_name = manifest.get("channel_name", "Channel")
    subtitle = manifest.get("subtitle", "NO TALKING ASMR")
    report: list[dict[str, Any]] = []

    illust_finish = bool(manifest.get("illust_finish", False))
    grain_strength = float(manifest.get("grain_strength", 0.014))

    for ci, c in enumerate(manifest.get("characters", [])):
        cid = c["id"]
        cdir = out_root / cid
        raw = cdir / "raw"
        accent = c.get("accent_hex", "#f2a7c3")

        for k in (1, 2):
            av_src = raw / f"avatar_{k}.png"
            if av_src.exists():
                av_cfg = c.get(f"avatar_{k}", {})
                av_img = cover_crop(
                    Image.open(av_src),
                    AVATAR_SIZE,
                    x_bias=float(av_cfg.get("x_bias", 0.5)),
                    y_bias=float(av_cfg.get("y_bias", 0.25 if k == 1 else 0.45)),
                )
                if illust_finish:
                    av_img = _apply_illust_finish(av_img, grain_strength, seed=100 + ci * 10 + k)
                av_img.save(cdir / "avatars" / f"avatar_{k}.png", "PNG", optimize=True)

            bn_src = raw / f"banner_{k}.png"
            if bn_src.exists():
                bn_cfg = c.get(f"banner_{k}", {})
                info = composite_banner(
                    bn_src,
                    cdir / "banners" / f"banner_{k}.png",
                    title=channel_name,
                    subtitle=bn_cfg.get("subtitle", subtitle),
                    accent_hex=accent,
                    text_side=bn_cfg.get("text_side", "left"),
                    x_bias=float(bn_cfg.get("x_bias", 0.5)),
                    y_bias=float(bn_cfg.get("y_bias", 0.5)),
                    text_y_offset=int(bn_cfg.get("text_y_offset", -180)),
                    illust_finish=illust_finish,
                    grain_strength=grain_strength,
                    display_font_path=manifest.get("display_font"),
                    sub_font_path=manifest.get("sub_font"),
                )
                report.append({"id": cid, "banner": k, **info})

            th_src = raw / f"thumb_base_{k}.png"
            if th_src.exists():
                th_cfg = c.get(f"thumb_base_{k}", {})
                th_img = cover_crop(
                    Image.open(th_src),
                    VIDEO_SIZE,
                    x_bias=float(th_cfg.get("x_bias", 0.5)),
                    y_bias=float(th_cfg.get("y_bias", 0.5)),
                )
                if illust_finish:
                    th_img = _apply_illust_finish(th_img, grain_strength, seed=200 + ci * 10 + k)
                th_img.save(cdir / "thumbnails" / f"thumb_base_{k}.png", "PNG", optimize=True)

            bg_src = raw / f"bg_{k}.png"
            if bg_src.exists():
                bg_cfg = c.get(f"bg_{k}", {})
                bg_img = cover_crop(
                    Image.open(bg_src),
                    VIDEO_SIZE,
                    x_bias=float(bg_cfg.get("x_bias", 0.5)),
                    y_bias=float(bg_cfg.get("y_bias", 0.5)),
                )
                if illust_finish:
                    bg_img = _apply_illust_finish(bg_img, grain_strength, seed=300 + ci * 10 + k)
                bg_img.save(cdir / "backgrounds" / f"bg_{k}.png", "PNG", optimize=True)

    gal = generate_gallery(manifest, out_root)
    print(f"BUILT_ASSETS_OK: {len(manifest.get('characters', []))} characters -> {gal}")
    for r in report:
        print(f"  {r['id']} banner_{r['banner']}: side={r['side']} size={r['title_size']} lines={r['lines']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build YouTube visual assets and comparison gallery.")
    parser.add_argument("--manifest", required=True, help="Path to manifest JSON file.")
    args = parser.parse_args()
    process_manifest(Path(args.manifest).resolve())


if __name__ == "__main__":
    main()
