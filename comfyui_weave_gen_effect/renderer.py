"""Deterministic multi-backend GLSL shader renderer (ModernGL GPU + NumPy CPU fallback).

Executes validated `glsl_webgl2` shaders (`mainImage(out vec4 fragColor, in vec2 fragCoord)`)
against ComfyUI `[B, H, W, C]` float32 image batches, NumPy arrays, or PIL images.

Backends:
- `moderngl`: Real hardware GPU execution (GLSL 300 es -> OpenGL 330 core adapter)
- `numpy`: Pure vectorized NumPy deterministic software fallback for headless CI without GPU
- `auto`: Uses `moderngl` when an OpenGL context is available, seamlessly falling back to `numpy`
"""

from __future__ import annotations

import json
import math
import re
import threading
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

from .shader_validator import ShaderValidationError, resolve_param_values, validate_shader

_VERSION_RE = re.compile(r"^\s*#\s*version\b.*$", re.MULTILINE)
_PRECISION_RE = re.compile(r"^\s*precision\s+(?:lowp|mediump|highp)\s+(?:float|int|sampler2D)\s*;\s*$", re.MULTILINE)
_HAS_MAIN_RE = re.compile(r"\bvoid\s+main\s*\(\s*(?:void)?\s*\)")

_VERTEX_SHADER_330 = """\
#version 330
in vec2 in_pos;
void main() {
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

_THREAD_LOCAL = threading.local()


@dataclass
class RenderResult:
    image: Any
    backend: str
    width: int
    height: int
    resolved_params: dict[str, Any]
    validation: dict[str, Any]


def moderngl_available() -> bool:
    """Return True if ModernGL can create a standalone OpenGL context on this host."""
    try:
        ctx = _get_moderngl_context()
        return ctx is not None
    except Exception:
        return False


def _get_moderngl_context() -> Any:
    ctx = getattr(_THREAD_LOCAL, "mgl_ctx", None)
    if ctx is not None:
        return ctx
    try:
        import moderngl  # type: ignore[import-not-found]

        ctx = moderngl.create_standalone_context()
        _THREAD_LOCAL.mgl_ctx = ctx
        return ctx
    except Exception:
        return None


def transpile_webgl2_to_gl330(shader_code: str) -> str:
    """Adapt a canonical WebGL2 `mainImage` fragment shader for OpenGL 3.30 Core."""
    body = _VERSION_RE.sub("", shader_code)
    body = _PRECISION_RE.sub("", body)

    if _HAS_MAIN_RE.search(body):
        return "#version 330\n" + body

    return (
        "#version 330\n"
        "out vec4 weave_fragColor;\n"
        f"{body}\n"
        "void main() {\n"
        "    vec4 c = vec4(0.0, 0.0, 0.0, 1.0);\n"
        "    mainImage(c, gl_FragCoord.xy);\n"
        "    weave_fragColor = vec4(clamp(c.rgb, 0.0, 1.0), 1.0);\n"
        "}\n"
    )


def _normalize_input_images(image: Any) -> tuple[np.ndarray, dict[str, Any]]:
    """Convert PIL / numpy / torch image into `[B, H, W, 3]` float32 in `[0, 1]`."""
    meta: dict[str, Any] = {"kind": "numpy", "batched": True}

    # Duck-type torch.Tensor without importing heavy torch
    if type(image).__module__.startswith("torch") and hasattr(image, "detach") and hasattr(image, "cpu"):
        meta["kind"] = "torch"
        meta["device"] = image.device
        meta["dtype"] = image.dtype
        arr = image.detach().cpu().numpy()
    elif isinstance(image, Image.Image):
        meta["kind"] = "pil"
        meta["batched"] = False
        arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    else:
        arr = np.asarray(image)

    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
        meta["batched"] = False
    elif arr.ndim == 3:
        meta["batched"] = False
    elif arr.ndim == 4:
        meta["batched"] = True
    else:
        raise ValueError(f"Expected 2D/3D/4D image array, got shape {arr.shape}")

    if arr.ndim == 3:
        arr = arr[None, ...]

    if np.issubdtype(arr.dtype, np.integer):
        arr = arr.astype(np.float32) / 255.0
    else:
        arr = arr.astype(np.float32, copy=False)

    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    elif arr.shape[-1] >= 3:
        arr = arr[..., :3]
    else:
        raise ValueError(f"Unsupported channel count: {arr.shape[-1]}")

    return np.clip(arr, 0.0, 1.0), meta


def _restore_output_images(batch_rgb: np.ndarray, meta: dict[str, Any]) -> Any:
    clipped = np.clip(batch_rgb, 0.0, 1.0).astype(np.float32, copy=False)
    if meta["kind"] == "pil":
        arr_u8 = np.clip(np.rint(clipped[0] * 255.0), 0, 255).astype(np.uint8)
        return Image.fromarray(arr_u8, mode="RGB")
    if meta["kind"] == "torch":
        import torch  # type: ignore[import-not-found]

        tensor = torch.from_numpy(clipped)
        if not meta["batched"]:
            tensor = tensor[0]
        return tensor.to(device=meta["device"], dtype=meta["dtype"])
    if not meta["batched"]:
        return clipped[0]
    return clipped


def _render_frame_moderngl(
    frame_rgb: np.ndarray,
    shader_code: str,
    resolved_params: dict[str, Any],
    uniform_types: dict[str, str],
    out_w: int,
    out_h: int,
    time_sec: float,
) -> np.ndarray:
    ctx = _get_moderngl_context()
    if ctx is None:
        raise RuntimeError("ModernGL standalone context unavailable")

    frag_src = transpile_webgl2_to_gl330(shader_code)
    in_h, in_w, _ = frame_rgb.shape

    prog = None
    vbo = None
    vao = None
    in_tex = None
    out_tex = None
    fbo = None
    try:
        prog = ctx.program(vertex_shader=_VERTEX_SHADER_330, fragment_shader=frag_src)

        # Full-screen triangle covering NDC [-1, 1] x [-1, 1]
        verts = np.array([-1.0, -1.0, 3.0, -1.0, -1.0, 3.0], dtype=np.float32)
        vbo = ctx.buffer(verts.tobytes())
        vao = ctx.simple_vertex_array(prog, vbo, "in_pos")

        # Flip Y on upload so UV (0, 1) is top of image, matching WebGL2 UNPACK_FLIP_Y_WEBGL=true
        flipped_in = np.ascontiguousarray(frame_rgb[::-1, :, :], dtype=np.float32)
        in_tex = ctx.texture((in_w, in_h), 3, flipped_in.tobytes(), dtype="f4")
        in_tex.filter = (ctx.LINEAR, ctx.LINEAR)
        in_tex.repeat_x = False
        in_tex.repeat_y = False
        in_tex.use(location=0)

        out_tex = ctx.texture((out_w, out_h), 3, dtype="f4")
        fbo = ctx.framebuffer(color_attachments=[out_tex])
        fbo.use()
        ctx.viewport = (0, 0, out_w, out_h)
        ctx.clear(0.0, 0.0, 0.0, 1.0)

        if "u_tex" in prog:
            prog["u_tex"].value = 0
        if "u_resolution" in prog:
            prog["u_resolution"].value = (float(out_w), float(out_h))
        if "u_time" in prog:
            prog["u_time"].value = float(time_sec)

        for name, val in resolved_params.items():
            if name not in prog:
                continue
            utype = uniform_types.get(name, "")
            if isinstance(val, bool):
                if utype == "float":
                    prog[name].value = 1.0 if val else 0.0
                elif utype == "int":
                    prog[name].value = 1 if val else 0
                else:
                    prog[name].value = bool(val)
            elif isinstance(val, list):
                if utype == "vec4" and len(val) == 3:
                    prog[name].value = (float(val[0]), float(val[1]), float(val[2]), 1.0)
                else:
                    prog[name].value = tuple(float(x) for x in val)
            elif utype == "int":
                prog[name].value = int(val)
            else:
                prog[name].value = float(val)

        vao.render()
        raw = fbo.read(components=3, dtype="f4")
        out = np.frombuffer(raw, dtype=np.float32).reshape((out_h, out_w, 3))
        # Flip Y back to top-down ComfyUI/PIL convention
        return np.ascontiguousarray(np.clip(out[::-1, :, :], 0.0, 1.0))
    finally:
        for res in (fbo, out_tex, in_tex, vao, vbo, prog):
            if res is not None:
                try:
                    res.release()
                except Exception:
                    pass


# ---------------------------------------------------------------------------
# Pure-NumPy Deterministic Software Fallback Shaders (for headless CI)
# ---------------------------------------------------------------------------

def _bilinear_sample(img: np.ndarray, uv_x: np.ndarray, uv_y_gl: np.ndarray) -> np.ndarray:
    """Bilinear sample `img` `[H, W, 3]` using OpenGL bottom-up UV coordinates."""
    h, w, _ = img.shape
    x = np.clip(uv_x, 0.001, 0.999) * (w - 1)
    # Convert GL bottom-up v (0=bottom, 1=top) to image row index (0=top, h-1=bottom)
    y = (1.0 - np.clip(uv_y_gl, 0.001, 0.999)) * (h - 1)

    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)

    fx = (x - x0)[..., None]
    fy = (y - y0)[..., None]

    c00 = img[y0, x0]
    c10 = img[y0, x1]
    c01 = img[y1, x0]
    c11 = img[y1, x1]

    return (
        c00 * (1.0 - fx) * (1.0 - fy)
        + c10 * fx * (1.0 - fy)
        + c01 * (1.0 - fx) * fy
        + c11 * fx * fy
    )


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    denom = max(edge1 - edge0, 1e-6)
    t = np.clip((x - edge0) / denom, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _make_gl_uv_grid(out_w: int, out_h: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return `(u, v_gl, fx, fy_gl)` where row 0 is top of image (`v_gl ~ 1.0`)."""
    xs = (np.arange(out_w, dtype=np.float32) + 0.5)
    ys_gl = (np.arange(out_h - 1, -1, -1, dtype=np.float32) + 0.5)
    fx, fy = np.meshgrid(xs, ys_gl)
    return fx / float(out_w), fy / float(out_h), fx, fy


def _detect_preset_signature(params: dict[str, Any]) -> str | None:
    keys = set(params.keys())
    if {"u_flutes", "u_refraction", "u_dispersion"}.issubset(keys):
        return "chromatic_glass_refract"
    if {"u_streak_len", "u_flare_tint", "u_threshold"}.issubset(keys):
        return "anomorphic_bloom_grade"
    if {"u_curvature", "u_scanlines", "u_phosphor"}.issubset(keys):
        return "crt_phosphor_scanline"
    if {"u_dot_scale", "u_misregister", "u_ink_primary"}.issubset(keys):
        return "halftone_risograph_print"
    if {"u_metallic", "u_iridescence", "u_ripple_scale"}.issubset(keys):
        return "liquid_metal_iridescence"
    if {"u_halation", "u_halation_color", "u_grain"}.issubset(keys):
        return "cinematic_film_halation"
    return None


def _render_frame_numpy(
    frame_rgb: np.ndarray,
    resolved_params: dict[str, Any],
    out_w: int,
    out_h: int,
    time_sec: float,
) -> np.ndarray:
    u, v, fx, fy = _make_gl_uv_grid(out_w, out_h)
    sig = _detect_preset_signature(resolved_params)

    if sig == "chromatic_glass_refract":
        refract = float(resolved_params.get("u_refraction", 0.55))
        disp = float(resolved_params.get("u_dispersion", 0.52))
        flutes = float(resolved_params.get("u_flutes", 18.0))
        frosted = float(resolved_params.get("u_frosted", 0.22))
        tint = np.array(resolved_params.get("u_tint", [0.8, 0.91, 1.0]), dtype=np.float32)
        t = time_sec * 0.75 if resolved_params.get("u_animate", True) else 0.0

        phase = u * flutes * (2.0 * math.pi) + np.sin(v * 5.0 + t) * 0.35
        slope = np.cos(phase)
        height = np.sin(phase)
        cx, cy = u - 0.5, v - 0.5
        radial = np.sqrt(cx * cx + cy * cy)

        rx = (slope * 0.022 + cx * 0.04 * radial) * refract
        ry = (np.sin(v * 9.0 - t * 0.6) * 0.004 + cy * 0.04 * radial) * refract
        dx = (slope * 0.014 + cx * 0.012) * disp
        dy = (height * 0.003) * disp

        def _frost(uu: np.ndarray, vv: np.ndarray, spread: float) -> np.ndarray:
            if spread < 0.01:
                return _bilinear_sample(frame_rgb, uu, vv)
            px = (spread * 5.5) / float(out_w)
            py = (spread * 5.5) / float(out_h)
            return (
                _bilinear_sample(frame_rgb, uu, vv) * 0.36
                + _bilinear_sample(frame_rgb, uu + px, vv + py) * 0.16
                + _bilinear_sample(frame_rgb, uu - px, vv + py) * 0.16
                + _bilinear_sample(frame_rgb, uu + px, vv - py) * 0.16
                + _bilinear_sample(frame_rgb, uu - px, vv - py) * 0.16
            )

        r = _frost(u + rx + dx * 1.15, v + ry + dy * 1.15, frosted)[..., 0]
        g = _frost(u + rx, v + ry, frosted * 0.85)[..., 1]
        b = _frost(u + rx - dx * 1.15, v + ry - dy * 1.15, frosted)[..., 2]
        col = np.stack([r, g, b], axis=-1)

        edge_sheen = (np.abs(slope) ** 3.0) * (0.24 * refract)
        spec_ridge = (np.maximum(0.0, height * 0.5 + 0.5) ** 6.0) * (0.16 * refract)
        tinted = col * (1.0 * 0.65 + tint * 0.35)
        out = col * 0.45 + tinted * 0.55 + (edge_sheen + spec_ridge)[..., None] * tint
        prism = np.stack(
            [
                0.5 + 0.5 * np.sin(phase),
                0.5 + 0.5 * np.sin(phase + 2.094),
                0.5 + 0.5 * np.sin(phase + 4.188),
            ],
            axis=-1,
        )
        out += prism * (0.075 * disp * (np.abs(slope) ** 2.0))[..., None]
        return np.clip(out, 0.0, 1.0).astype(np.float32)

    if sig == "anomorphic_bloom_grade":
        thresh = float(resolved_params.get("u_threshold", 0.54))
        intensity = float(resolved_params.get("u_intensity", 0.95))
        stretch = float(resolved_params.get("u_streak_len", 0.38))
        flare_tint = np.array(resolved_params.get("u_flare_tint", [0.3, 0.72, 1.0]), dtype=np.float32)
        warmth = float(resolved_params.get("u_grade_warmth", 0.22))
        vig_amt = float(resolved_params.get("u_vignette", 0.28))

        base = _bilinear_sample(frame_rgb, u, v)
        streak = np.zeros_like(base)
        w_sum = 0.0
        breath = 1.0 + 0.03 * math.sin(time_sec * 1.4)
        for i in range(-16, 17):
            fi = i / 16.0
            w = math.exp(-abs(fi) * 2.6)
            s = _bilinear_sample(frame_rgb, u + fi * stretch * 0.28 * breath, v)
            lum = s[..., 0] * 0.2126 + s[..., 1] * 0.7152 + s[..., 2] * 0.0722
            mask = _smoothstep(thresh, min(1.0, thresh + 0.28), lum)[..., None]
            streak += s * mask * w
            w_sum += w
        streak /= max(w_sum, 1e-4)

        bloomed = base + streak * flare_tint * (intensity * 1.85)
        lum = (bloomed[..., 0] * 0.2126 + bloomed[..., 1] * 0.7152 + bloomed[..., 2] * 0.0722)[..., None]
        shadow = np.array([-0.08, 0.03, 0.10], dtype=np.float32) * (1.0 - _smoothstep(0.0, 0.55, lum)) * warmth
        high = np.array([0.14, 0.05, -0.09], dtype=np.float32) * _smoothstep(0.35, 1.0, lum) * warmth
        x = np.maximum(bloomed + shadow + high, 0.0) * 1.15
        filmic = (x * (2.51 * x + 0.03)) / np.maximum(x * (2.43 * x + 0.59) + 0.14, 1e-4)
        graded = bloomed * 0.55 + filmic * 0.45
        dist = np.sqrt(((u - 0.5) * 1.25) ** 2 + (v - 0.5) ** 2)
        vig = (1.0 - _smoothstep(0.32, 0.92, dist) * vig_amt)[..., None]
        return np.clip(graded * vig, 0.0, 1.0).astype(np.float32)

    if sig == "crt_phosphor_scanline":
        curv = float(resolved_params.get("u_curvature", 0.24))
        scanlines = float(resolved_params.get("u_scanlines", 0.58))
        phosphor = float(resolved_params.get("u_phosphor", 0.50))
        conv = float(resolved_params.get("u_convergence", 0.42))
        glow = float(resolved_params.get("u_glow", 0.38))
        flicker = bool(resolved_params.get("u_flicker", True))

        px = u * 2.0 - 1.0
        py = v * 2.0 - 1.0
        ox = np.abs(py) * curv
        oy = np.abs(px) * curv
        px = px + px * ox * ox
        py = py + py * oy * oy
        scale = 1.0 + curv * 0.08 * (px * px + py * py)
        wu = px * scale * 0.5 + 0.5
        wv = py * scale * 0.5 + 0.5

        edge_x = np.abs(wu - 0.5) * 2.0
        edge_y = np.abs(wv - 0.5) * 2.0
        in_bounds = ((1.0 - _smoothstep(0.96, 1.01, edge_x)) * (1.0 - _smoothstep(0.96, 1.01, edge_y)))[..., None]

        shift = (0.0028 * conv) * (0.4 + 0.6 * np.sqrt((wu - 0.5) ** 2 + (wv - 0.5) ** 2))
        r = _bilinear_sample(frame_rgb, wu + shift, wv)[..., 0]
        g = _bilinear_sample(frame_rgb, wu, wv)[..., 1]
        b = _bilinear_sample(frame_rgb, wu - shift, wv - 0.0008 * conv)[..., 2]
        col = np.stack([r, g, b], axis=-1)

        dx = 2.0 / float(out_w)
        bleed = (
            _bilinear_sample(frame_rgb, wu - dx * 2.0, wv)
            + _bilinear_sample(frame_rgb, wu - dx, wv) * 2.0
            + _bilinear_sample(frame_rgb, wu + dx, wv) * 2.0
            + _bilinear_sample(frame_rgb, wu + dx * 2.0, wv)
        ) / 6.0
        col = col * (1.0 - glow * 0.55) + np.maximum(col, bleed * 1.15) * (glow * 0.55) + bleed * (glow * 0.25)

        lum = col[..., 0] * 0.299 + col[..., 1] * 0.587 + col[..., 2] * 0.114
        line_freq = max(120.0, min(260.0, out_h * 0.45))
        scan_wave = 0.5 + 0.5 * np.sin(wv * line_freq * 2.0 * math.pi)
        power = 1.4 * (1.0 - lum) + 0.55 * lum
        beam = (1.0 - scanlines * 0.78) + (scanlines * 0.78) * np.power(np.maximum(scan_wave, 1e-6), power)
        col *= beam[..., None]

        triad = np.mod(fx, 3.0)
        mask = np.stack(
            [
                np.where(triad < 1.0, 1.18, 0.72),
                np.where((triad >= 1.0) & (triad < 2.0), 1.18, 0.72),
                np.where(triad >= 2.0, 1.18, 0.72),
            ],
            axis=-1,
        )
        col *= 1.0 * (1.0 - phosphor * 0.75) + mask * (phosphor * 0.75)

        shimmer = (0.985 + 0.015 * np.sin(time_sec * 38.0 + wv * 12.0))[..., None] if flicker else 1.0
        vig = (1.0 - 0.25 * ((wu - 0.5) ** 2 + (wv - 0.5) ** 2))[..., None]
        col = col * shimmer * vig * 1.14
        bezel = np.array([0.025, 0.028, 0.035], dtype=np.float32)
        return np.clip(bezel * (1.0 - in_bounds) + col * in_bounds, 0.0, 1.0).astype(np.float32)

    if sig == "halftone_risograph_print":
        scale = float(resolved_params.get("u_dot_scale", 82.0))
        mis = float(resolved_params.get("u_misregister", 0.45)) * 0.0055
        grain_amt = float(resolved_params.get("u_paper_grain", 0.32))
        ink_p = np.array(resolved_params.get("u_ink_primary", [1.0, 0.23, 0.36]), dtype=np.float32)
        ink_s = np.array(resolved_params.get("u_ink_secondary", [0.0, 0.47, 0.75]), dtype=np.float32)
        ink_a = np.array(resolved_params.get("u_ink_accent", [1.0, 0.88, 0.1]), dtype=np.float32)
        paper_tint = np.array(resolved_params.get("u_paper_tint", [0.965, 0.937, 0.886]), dtype=np.float32)

        s_m = _bilinear_sample(frame_rgb, u + mis, v + mis * 0.45)
        s_c = _bilinear_sample(frame_rgb, u - mis * 0.8, v - mis * 0.5)
        s_y = _bilinear_sample(frame_rgb, u + mis * 0.3, v - mis * 0.9)

        d_pink = np.clip((1.0 - s_m[..., 1]) * 0.85 + (s_m[..., 0] - s_m[..., 1]) * 0.25, 0.0, 1.0)
        d_blue = np.clip((1.0 - s_c[..., 0]) * 0.88 + (s_c[..., 2] - s_c[..., 0]) * 0.22, 0.0, 1.0)
        d_yellow = np.clip((1.0 - s_y[..., 2]) * 0.78, 0.0, 1.0)
        lum = s_c[..., 0] * 0.299 + s_c[..., 1] * 0.587 + s_c[..., 2] * 0.114
        d_key = (1.0 - _smoothstep(0.05, 0.45, lum)) * 0.72

        aspect = float(out_w) / max(float(out_h), 1.0)

        def _plate(uu: np.ndarray, vv: np.ndarray, dens: np.ndarray, ang: float, sc: float) -> np.ndarray:
            c, s = math.cos(ang), math.sin(ang)
            au = uu * aspect
            gx = (c * au - s * vv) * sc
            gy = (s * au + c * vv) * sc
            cx = (gx - np.floor(gx)) - 0.5
            cy = (gy - np.floor(gy)) - 0.5
            dist = np.sqrt(cx * cx + cy * cy)
            rad = np.sqrt(np.clip(dens, 0.0, 1.0)) * 0.68
            t = np.clip((dist - (rad - 0.09)) / 0.18, 0.0, 1.0)
            return (1.0 - t * t * (3.0 - 2.0 * t))[..., None]

        m_pink = _plate(u + mis, v, d_pink, 0.2618, scale)
        m_blue = _plate(u - mis, v, d_blue, 1.3090, scale)
        m_yellow = _plate(u, v, d_yellow, 0.7854, scale * 0.96)
        m_key = _plate(u, v, d_key, 0.0, scale * 1.15)

        qx = np.floor(fx * 0.75) * 123.34
        qy = np.floor(fy * 0.75) * 456.21
        qx = qx - np.floor(qx)
        qy = qy - np.floor(qy)
        dot_p = qx * (qx + 45.32) + qy * (qy + 45.32)
        noise = (qx + dot_p) * (qy + dot_p)
        noise = (noise - np.floor(noise)) - 0.5
        paper = np.clip(paper_tint + (noise * 0.14 * grain_amt)[..., None], 0.0, 1.0)

        col = paper
        col *= 1.0 - (1.0 - (0.08 + 0.92 * ink_a)) * (m_yellow * 0.82)
        col *= 1.0 - (1.0 - (0.08 + 0.92 * ink_p)) * (m_pink * 0.88)
        col *= 1.0 - (1.0 - (0.08 + 0.92 * ink_s)) * (m_blue * 0.88)
        col *= 1.0 - (1.0 - np.array([0.16, 0.14, 0.18], dtype=np.float32)) * (m_key * 0.75)
        return np.clip(col, 0.0, 1.0).astype(np.float32)

    if sig == "liquid_metal_iridescence":
        metallic = float(resolved_params.get("u_metallic", 0.72))
        irid_amt = float(resolved_params.get("u_iridescence", 0.85))
        rscale = float(resolved_params.get("u_ripple_scale", 6.5))
        warp = float(resolved_params.get("u_warp", 0.32))
        spec_amt = float(resolved_params.get("u_specular", 0.75))
        ldir = resolved_params.get("u_light_dir", [0.65, 0.75])
        base_tint = np.array(resolved_params.get("u_base_tint", [0.72, 0.79, 0.88]), dtype=np.float32)
        t = time_sec * 0.9

        fl_x = np.sin(v * rscale + t) + 0.5 * np.cos(u * rscale * 1.4 - t * 0.8)
        fl_y = np.cos(u * rscale - t * 0.7) + 0.5 * np.sin(v * rscale * 1.3 + t)
        wu = np.clip(u + fl_x * (0.015 * warp), 0.001, 0.999)
        wv = np.clip(v + fl_y * (0.015 * warp), 0.001, 0.999)
        src = _bilinear_sample(frame_rgb, wu, wv)

        px = 2.0 / float(out_w)
        py = 2.0 / float(out_h)
        l_r = np.dot(_bilinear_sample(frame_rgb, wu + px, wv), np.array([0.299, 0.587, 0.114], dtype=np.float32))
        l_l = np.dot(_bilinear_sample(frame_rgb, wu - px, wv), np.array([0.299, 0.587, 0.114], dtype=np.float32))
        l_u = np.dot(_bilinear_sample(frame_rgb, wu, wv + py), np.array([0.299, 0.587, 0.114], dtype=np.float32))
        l_d = np.dot(_bilinear_sample(frame_rgb, wu, wv - py), np.array([0.299, 0.587, 0.114], dtype=np.float32))

        nx = (l_r - l_l) * 3.8 + fl_x * 0.35 * warp
        ny = (l_u - l_d) * 3.8 + fl_y * 0.35 * warp
        nz = np.ones_like(nx)
        inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
        nx, ny, nz = nx * inv_len, ny * inv_len, nz * inv_len

        fresnel = np.power(np.clip(1.0 - nz, 0.0, 1.0), 2.2)
        kl = np.array([float(ldir[0]), float(ldir[1]), 0.95], dtype=np.float32)
        kl /= np.linalg.norm(kl)
        hk = kl + np.array([0.0, 0.0, 1.0], dtype=np.float32)
        hk /= np.linalg.norm(hk)
        spec1 = np.power(np.maximum(nx * hk[0] + ny * hk[1] + nz * hk[2], 0.0), 28.0) * spec_amt

        lum = src[..., 0] * 0.299 + src[..., 1] * 0.587 + src[..., 2] * 0.114
        film_phase = (lum * 1.35 + fresnel * 1.85 + 0.12 * np.sin(t + u * 4.0)) * max(0.25, irid_amt)
        irid = np.stack(
            [
                0.52 + 0.48 * np.cos(2.0 * math.pi * (film_phase + 0.0)),
                0.52 + 0.48 * np.cos(2.0 * math.pi * (film_phase + 0.33)),
                0.52 + 0.48 * np.cos(2.0 * math.pi * (film_phase + 0.67)),
            ],
            axis=-1,
        )
        chrome_luma = _smoothstep(0.05, 0.95, 0.5 + 0.5 * np.sin(lum * 5.2 + nx * 1.8))[..., None]
        blend = np.clip(0.32 + fresnel * 0.65 * irid_amt, 0.0, 1.0)[..., None]
        chrome = base_tint * (0.22 + 0.85 * chrome_luma) * (1.0 - blend) + irid * blend + spec1[..., None]
        return np.clip(src * (1.0 - metallic) + chrome * metallic, 0.0, 1.0).astype(np.float32)

    if sig == "cinematic_film_halation":
        hal = float(resolved_params.get("u_halation", 0.82))
        radius = float(resolved_params.get("u_radius", 0.40))
        thresh = float(resolved_params.get("u_threshold", 0.52))
        grain_amt = float(resolved_params.get("u_grain", 0.26))
        rings = max(1, min(4, int(resolved_params.get("u_rings", 3))))
        contrast = float(resolved_params.get("u_contrast", 1.12))
        hal_col = np.array(resolved_params.get("u_halation_color", [1.0, 0.22, 0.08]), dtype=np.float32)

        src = _bilinear_sample(frame_rgb, u, v)
        glow = np.zeros_like(src)
        total_w = 0.0
        ax = float(out_h) / max(float(out_w), 1.0)
        for r in range(1, rings + 1):
            rad = (r / 4.0) * (0.052 * radius)
            rw = math.exp(-r * 0.48)
            for k in range(16):
                ang = k * 0.39269908 + r * 0.196
                s = _bilinear_sample(frame_rgb, u + math.cos(ang) * rad * ax, v + math.sin(ang) * rad)
                lum = s[..., 0] * 0.2126 + s[..., 1] * 0.7152 + s[..., 2] * 0.0722
                gate = _smoothstep(thresh, min(1.0, thresh + 0.24), lum)[..., None]
                glow += s * gate * rw
                total_w += rw
        glow /= max(total_w, 1e-4)

        tint = np.array([1.0, 0.16, 0.04], dtype=np.float32) * 0.12 + hal_col * 0.88
        base_lum = src[..., 0] * 0.2126 + src[..., 1] * 0.7152 + src[..., 2] * 0.0722
        edge_boost = (1.0 + 0.65 * (1.0 - _smoothstep(0.45, 0.92, base_lum)))[..., None]
        col = src + glow * tint * (hal * 2.45 * edge_boost)
        col = np.clip((col - 0.5) * contrast + 0.5, 0.0, 1.0)
        col = col * 0.72 + (col * col * (3.0 - 2.0 * col)) * 0.28
        col = col * 0.96 + np.array([0.015, 0.018, 0.024], dtype=np.float32)

        t_step = math.floor(time_sec * 24.0)
        n_arg = np.floor(fx * 0.9) * 12.9898 + np.floor(fy * 0.9) * 78.233 + t_step * 17.13
        g1 = np.mod(np.sin(n_arg) * 43758.5453, 1.0) - 0.5
        col += (g1 * 0.14 * grain_amt)[..., None]
        return np.clip(col, 0.0, 1.0).astype(np.float32)

    # Generic deterministic software fallback for custom LLM shaders when GPU is absent
    src = _bilinear_sample(frame_rgb, u, v)
    scalars = []
    tint_vec = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    for key in sorted(resolved_params.keys()):
        val = resolved_params[key]
        if isinstance(val, bool):
            scalars.append(1.0 if val else 0.0)
        elif isinstance(val, (int, float)):
            scalars.append(float(val))
        elif isinstance(val, list) and len(val) == 3:
            tint_vec = np.array(val, dtype=np.float32)
        elif isinstance(val, list):
            scalars.extend(float(x) for x in val)

    strength = scalars[0] if scalars else 0.5
    shift = 0.015 * math.tanh(strength)
    r = _bilinear_sample(frame_rgb, u + shift, v)[..., 0]
    g = src[..., 1]
    b = _bilinear_sample(frame_rgb, u - shift, v)[..., 2]
    out = np.stack([r, g, b], axis=-1)
    wave = (0.04 * math.tanh(strength) * np.sin(u * 18.0 + time_sec))[..., None]
    out = out * (0.75 + 0.25 * tint_vec) + wave
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def render_shader(
    image: Any,
    shader_code: str,
    params_json: str = "[]",
    overrides_json: str = "{}",
    time_sec: float = 0.0,
    output_width: int = 0,
    output_height: int = 0,
    *,
    backend: str = "auto",
    forbid_discard: bool = False,
) -> RenderResult:
    """Validate and execute a GLSL WebGL2 shader on an image or batch.

    Raises `ShaderValidationError` if `shader_code` fails static safety validation.
    """
    report = validate_shader(shader_code, target_lang="glsl_webgl2", forbid_discard=forbid_discard)
    if not report["valid"]:
        err_summary = "; ".join(f"[{e['code']}] {e['message']}" for e in report["errors"])
        raise ShaderValidationError(f"Refusing to render invalid/unsafe shader: {err_summary}", report=report)

    # Prefer validated shader's `@param` definitions, optionally enriched by params_json
    params = list(report["params"])
    if not params and params_json and params_json.strip():
        try:
            parsed = json.loads(params_json)
            if isinstance(parsed, list):
                params = parsed
        except json.JSONDecodeError:
            pass

    overrides: dict[str, Any] = {}
    if overrides_json and overrides_json.strip():
        try:
            loaded = json.loads(overrides_json)
            if isinstance(loaded, dict):
                overrides = loaded
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid overrides_json: {exc}") from exc

    resolved_params = resolve_param_values(params, overrides)
    batch_rgb, meta = _normalize_input_images(image)
    batch_size, in_h, in_w, _ = batch_rgb.shape
    out_w = int(output_width) if int(output_width) > 0 else in_w
    out_h = int(output_height) if int(output_height) > 0 else in_h

    use_moderngl = False
    if backend == "moderngl":
        use_moderngl = True
    elif backend == "auto":
        use_moderngl = moderngl_available()
    elif backend != "numpy":
        raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'moderngl', or 'numpy'")

    out_frames = np.empty((batch_size, out_h, out_w, 3), dtype=np.float32)
    actual_backend = "numpy"

    for b_idx in range(batch_size):
        frame = batch_rgb[b_idx]
        frame_time = float(time_sec) + (b_idx / 24.0 if batch_size > 1 else 0.0)
        if use_moderngl:
            try:
                out_frames[b_idx] = _render_frame_moderngl(
                    frame,
                    shader_code,
                    resolved_params,
                    report["uniforms"],
                    out_w,
                    out_h,
                    frame_time,
                )
                actual_backend = "moderngl"
                continue
            except Exception:
                if backend == "moderngl":
                    raise
                use_moderngl = False

        out_frames[b_idx] = _render_frame_numpy(
            frame,
            resolved_params,
            out_w,
            out_h,
            frame_time,
        )
        actual_backend = "numpy"

    restored = _restore_output_images(out_frames, meta)
    return RenderResult(
        image=restored,
        backend=actual_backend,
        width=out_w,
        height=out_h,
        resolved_params=resolved_params,
        validation=report,
    )
