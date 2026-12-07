#!/usr/bin/env python3
"""Generate a high-resolution visual proof contact sheet for ComfyUI-WeaveGenEffect.

Synthesizes a crisp studio graphic test card, compiles & renders all 6 curated
Weave Gen Effect GLSL shaders live through `WeaveGenEffectCompile` +
`WeaveGenEffectRender` (real GPU ModernGL when available, NumPy fallback otherwise),
and composes a labeled dark-studio contact sheet at:
`artifacts/weave_effects_proof.png`.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from comfyui_weave_gen_effect import (  # noqa: E402
    PRESET_ORDER,
    SHADER_LIBRARY,
    WeaveGenEffectCompile,
    WeaveGenEffectRender,
    unwrap_node_output,
)


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/SFNSMono.ttf",
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def build_studio_test_card(width: int = 480, height: int = 360) -> np.ndarray:
    """Create a rich, high-contrast studio graphic test card `[H, W, 3]` float32."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    u = xx / float(width)
    v = yy / float(height)  # 0 at top, 1 at bottom

    # Architectural deep midnight-indigo gradient
    img = np.zeros((height, width, 3), dtype=np.float32)
    img[..., 0] = 0.045 + 0.085 * (1.0 - np.abs(u - 0.5) * 1.4) + 0.04 * (1.0 - v)
    img[..., 1] = 0.060 + 0.065 * v + 0.045 * u
    img[..., 2] = 0.145 + 0.140 * (1.0 - v) + 0.07 * u

    # Fine precision architectural grid
    grid_x = (xx.astype(np.int32) % 32 == 0).astype(np.float32)
    grid_y = (yy.astype(np.int32) % 32 == 0).astype(np.float32)
    grid = np.maximum(grid_x, grid_y)[..., None] * 0.07
    img = np.clip(img + grid * np.array([0.7, 0.85, 1.0], dtype=np.float32), 0.0, 1.0)

    # Radiant warm sun-gold orb (upper-right — triggers anamorphic bloom & film halation!)
    aspect = float(width) / float(height)
    dx_sun = (u - 0.74) * aspect
    dy_sun = v - 0.30
    d_sun = np.sqrt(dx_sun * dx_sun + dy_sun * dy_sun)
    core = np.clip(1.0 - d_sun / 0.13, 0.0, 1.0) ** 1.35
    halo = np.clip(1.0 - d_sun / 0.30, 0.0, 1.0) ** 2.6
    img += core[..., None] * np.array([1.15, 0.96, 0.78], dtype=np.float32)
    img += halo[..., None] * np.array([0.78, 0.28, 0.36], dtype=np.float32)

    # Sculpted lit editorial sphere (center-left — great for refraction, chrome, halftone!)
    dx_s = (u - 0.32) * aspect
    dy_s = v - 0.50
    r_s = 0.26
    d_s = np.sqrt(dx_s * dx_s + dy_s * dy_s)
    inside = d_s < r_s
    nz = np.sqrt(np.maximum(0.0, 1.0 - np.minimum(1.0, (d_s / r_s) ** 2)))
    nx = np.where(inside, dx_s / r_s, 0.0)
    ny = np.where(inside, -dy_s / r_s, 0.0)

    # Studio key light (top-left) + magenta rim light (bottom-right)
    key = np.clip(nx * (-0.55) + ny * 0.65 + nz * 0.52, 0.0, 1.0)
    spec = np.clip(nx * (-0.35) + ny * 0.45 + nz * 0.82, 0.0, 1.0) ** 28.0
    rim = np.clip(1.0 - nz, 0.0, 1.0) ** 2.4
    sphere_col = (
        np.array([0.09, 0.11, 0.28], dtype=np.float32)
        + key[..., None] * np.array([0.24, 0.68, 0.96], dtype=np.float32)
        + spec[..., None] * np.array([1.0, 1.0, 1.0], dtype=np.float32)
        + rim[..., None] * np.array([0.95, 0.25, 0.55], dtype=np.float32)
    )
    edge_aa = np.clip((r_s - d_s) / 0.008, 0.0, 1.0)[..., None]
    img = img * (1.0 - edge_aa) + sphere_col * edge_aa

    # Luminous electric-cyan orbit ring around sphere
    ring_band = np.clip(1.0 - np.abs(d_s - (r_s * 1.15)) / 0.011, 0.0, 1.0)
    ang = np.arctan2(dy_s, dx_s)
    ring_arc = ((ang > -0.9) & (ang < 2.2)).astype(np.float32)
    img += (ring_band * ring_arc)[..., None] * np.array([0.25, 0.92, 1.0], dtype=np.float32)

    img = np.clip(img, 0.0, 1.0)
    pil = Image.fromarray(np.rint(img * 255.0).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(pil)

    # High-contrast vertical stripe block (reveals fluted glass refraction & CRT convergence)
    bx0, by0 = int(width * 0.56), int(height * 0.53)
    bx1, by1 = int(width * 0.92), int(height * 0.76)
    stripe_palette = [
        (250, 245, 236),
        (255, 59, 92),
        (16, 20, 40),
        (255, 209, 102),
        (0, 187, 249),
        (16, 20, 40),
        (250, 245, 236),
        (155, 93, 229),
    ]
    sw = (bx1 - bx0) / len(stripe_palette)
    for idx, rgb in enumerate(stripe_palette):
        draw.rectangle([bx0 + idx * sw, by0, bx0 + (idx + 1) * sw, by1], fill=rgb)

    # Color calibration swatch bar
    swatches = [
        (255, 59, 92),
        (255, 159, 28),
        (255, 230, 109),
        (46, 196, 182),
        (58, 134, 255),
        (155, 93, 229),
        (248, 249, 250),
        (20, 22, 37),
    ]
    sy0, sy1 = int(height * 0.83), int(height * 0.92)
    sx0, sx1 = int(width * 0.07), int(width * 0.93)
    cw = (sx1 - sx0) / len(swatches)
    for idx, rgb in enumerate(swatches):
        draw.rectangle([sx0 + idx * cw, sy0, sx0 + (idx + 1) * cw, sy1], fill=rgb)

    # Crisp editorial typography
    font_title = _load_font(22)
    font_sub = _load_font(12)
    draw.text((int(width * 0.07), int(height * 0.07)), "WEAVE // GEN EFFECT", fill=(248, 250, 255), font=font_title)
    draw.text(
        (int(width * 0.07), int(height * 0.155)),
        "STUDIO TEST CARD · GLSL 300 ES",
        fill=(165, 225, 255),
        font=font_sub,
    )

    return np.asarray(pil, dtype=np.float32) / 255.0


def _to_pil(arr: np.ndarray) -> Image.Image:
    clipped = np.clip(arr, 0.0, 1.0)
    return Image.fromarray(np.rint(clipped * 255.0).astype(np.uint8), mode="RGB")


def main() -> None:
    tile_w, tile_h = 480, 360
    card = build_studio_test_card(tile_w, tile_h)
    batch = card[None, ...]

    # Render all 6 curated presets + one high-refraction parameter override comparison tile
    tiles: list[tuple[str, str, Image.Image, str]] = [
        ("00 · ORIGINAL INPUT", "Synthetic Studio Test Card (Before)", _to_pil(card), "SOURCE"),
    ]

    backend_used = "unknown"
    for idx, pid in enumerate(PRESET_ORDER, start=1):
        preset = SHADER_LIBRARY[pid]
        comp = WeaveGenEffectCompile.execute(
            prompt=pid,
            target_lang="glsl_webgl2",
            provider="offline_library",
            seed=idx,
        )
        (shader_code, params_json, validation_json), _ = unwrap_node_output(comp)
        val_rep = json.loads(validation_json)
        assert val_rep["valid"], f"Preset {pid} failed validation!"

        rend = WeaveGenEffectRender.execute(
            image=batch,
            shader_code=shader_code,
            params_json=params_json,
            overrides_json="{}",
            time_sec=0.65,
            output_width=tile_w,
            output_height=tile_h,
        )
        (out_batch,), ui = unwrap_node_output(rend)
        backend_used = ui["render_backend"][0] if ui else "auto"
        out_frame = out_batch[0]

        mae = float(np.mean(np.abs(out_frame - card)))
        std = float(out_frame.std())
        assert std > 0.05 and mae > 0.01, f"Preset {pid} produced degenerate output!"
        tiles.append(
            (
                f"0{idx} · {preset.title.upper()}",
                f"{pid} · {len(val_rep['params'])} params · MAE {mae:.3f}",
                _to_pil(out_frame),
                backend_used.upper(),
            )
        )

    # 8th tile: Chromatic Glass with High Dispersion + Warm Amber Tint override (proves live slider reactivity!)
    glass_src = SHADER_LIBRARY["chromatic_glass_refract"].glsl_webgl2
    glass_override = WeaveGenEffectRender.execute(
        image=batch,
        shader_code=glass_src,
        params_json="[]",
        overrides_json=json.dumps(
            {
                "u_refraction": 1.25,
                "u_dispersion": 1.35,
                "u_flutes": 28.0,
                "u_frosted": 0.12,
                "u_tint": "#ffb766",
            }
        ),
        time_sec=1.25,
        output_width=tile_w,
        output_height=tile_h,
    )
    (glass_hi,), _ = unwrap_node_output(glass_override)
    tiles.append(
        (
            "07 · PARAM OVERRIDE PROOF",
            "chromatic_glass_refract · flutes=28 disp=1.35 tint=#ffb766",
            _to_pil(glass_hi[0]),
            backend_used.upper(),
        )
    )

    # Compose sleek 4x2 contact sheet
    cols, rows = 4, 2
    pad = 24
    header_h = 74
    label_h = 46
    sheet_w = pad + cols * (tile_w + pad)
    sheet_h = header_h + pad + rows * (tile_h + label_h + pad)

    sheet = Image.new("RGB", (sheet_w, sheet_h), color=(11, 13, 20))
    draw = ImageDraw.Draw(sheet)

    font_h1 = _load_font(24)
    font_h2 = _load_font(13)
    font_lbl = _load_font(14)
    font_sub = _load_font(11)

    draw.rectangle([0, 0, sheet_w, header_h], fill=(17, 21, 33))
    draw.line([(0, header_h), (sheet_w, header_h)], fill=(45, 56, 82), width=2)
    draw.text(
        (pad, 14),
        "ComfyUI-WeaveGenEffect · Live Shader Visual Proof",
        fill=(240, 245, 255),
        font=font_h1,
    )
    draw.text(
        (pad, 46),
        f"ComfyUI V3 Schema + Nodes 2.0 · 6 Curated GLSL WebGL2 Presets + Override Proof · Backend: {backend_used}",
        fill=(147, 174, 220),
        font=font_h2,
    )

    for i, (title, subtitle, img_tile, badge_text) in enumerate(tiles):
        col = i % cols
        row = i // cols
        x = pad + col * (tile_w + pad)
        y = header_h + pad + row * (tile_h + label_h + pad)

        # Card frame
        draw.rounded_rectangle(
            [x - 2, y - 2, x + tile_w + 2, y + tile_h + label_h + 2],
            radius=8,
            fill=(20, 24, 38),
            outline=(52, 64, 92),
            width=1,
        )
        sheet.paste(img_tile, (x, y))

        # Label bar
        ly = y + tile_h + 7
        draw.text((x + 10, ly), title, fill=(235, 242, 255), font=font_lbl)
        draw.text((x + 10, ly + 19), subtitle, fill=(142, 160, 195), font=font_sub)

        # Mini backend pill
        bw = 78
        bx = x + tile_w - bw - 8
        by = ly + 3
        pill_fill = (25, 62, 46) if badge_text != "SOURCE" else (38, 48, 76)
        pill_text = (110, 231, 183) if badge_text != "SOURCE" else (180, 205, 250)
        draw.rounded_rectangle([bx, by, bx + bw, by + 18], radius=9, fill=pill_fill)
        draw.text((bx + 10, by + 3), badge_text, fill=pill_text, font=font_sub)

    out_path = REPO_ROOT / "artifacts" / "weave_effects_proof.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, format="PNG", optimize=True)
    print(f"Saved {out_path} ({sheet.size[0]}x{sheet.size[1]}) using backend={backend_used}")


if __name__ == "__main__":
    main()
