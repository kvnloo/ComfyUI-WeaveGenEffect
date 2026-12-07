"""Curated offline library of Figma-Weave-grade procedural GLSL WebGL2 & Three.js TSL effects.

Every shader strictly adheres to the Weave Gen Effect contract:
- `// @param <name> <type> default=<val> min=<min> max=<max> step=<step> label="<Label>"`
- `uniform sampler2D u_tex;`, `uniform vec2 u_resolution;`, `uniform float u_time;`
- `void mainImage(out vec4 fragColor, in vec2 fragCoord)` (GLSL WebGL2)
- `export function buildEffect(u_tex, uniforms)` using Three.js TSL `Fn` (Three TSL)
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

PRESET_ORDER: tuple[str, ...] = (
    "chromatic_glass_refract",
    "anomorphic_bloom_grade",
    "crt_phosphor_scanline",
    "halftone_risograph_print",
    "liquid_metal_iridescence",
    "cinematic_film_halation",
)

PRESET_ALIASES: dict[str, str] = {
    "anamorphic_bloom_grade": "anomorphic_bloom_grade",
    "anamorphic_bloom": "anomorphic_bloom_grade",
    "anomorphic_bloom": "anomorphic_bloom_grade",
    "chromatic_glass": "chromatic_glass_refract",
    "fluted_glass": "chromatic_glass_refract",
    "crt": "crt_phosphor_scanline",
    "crt_scanline": "crt_phosphor_scanline",
    "halftone": "halftone_risograph_print",
    "risograph": "halftone_risograph_print",
    "riso": "halftone_risograph_print",
    "liquid_metal": "liquid_metal_iridescence",
    "chrome": "liquid_metal_iridescence",
    "iridescent": "liquid_metal_iridescence",
    "film_halation": "cinematic_film_halation",
    "halation": "cinematic_film_halation",
    "cinestill": "cinematic_film_halation",
}


@dataclass(frozen=True)
class ShaderPreset:
    id: str
    title: str
    description: str
    keywords: tuple[str, ...]
    glsl_webgl2: str
    three_tsl: str


# ---------------------------------------------------------------------------
# 1. Chromatic Glass Refract (Fluted Architectural Prism Glass)
# ---------------------------------------------------------------------------
_CHROMATIC_GLASS_GLSL = """\
// Weave Gen Effect: Chromatic Fluted Glass Refraction
// @param u_refraction float default=0.55 min=0.0 max=1.5 step=0.01 label="Refraction"
// @param u_dispersion float default=0.52 min=0.0 max=1.5 step=0.01 label="Spectral Dispersion"
// @param u_flutes float default=18.0 min=2.0 max=64.0 step=1.0 label="Flute Rib Count"
// @param u_frosted float default=0.22 min=0.0 max=1.0 step=0.01 label="Frost Diffusion"
// @param u_tint color default=#cce8ff label="Glass Tint"
// @param u_animate bool default=true label="Animate Shimmer"

uniform sampler2D u_tex;
uniform vec2 u_resolution;
uniform float u_time;

uniform float u_refraction;
uniform float u_dispersion;
uniform float u_flutes;
uniform float u_frosted;
uniform vec3 u_tint;
uniform bool u_animate;

vec3 sampleFrosted(vec2 uv, float spread) {
    vec2 px = spread / max(u_resolution, vec2(1.0));
    vec3 acc = texture(u_tex, clamp(uv, 0.001, 0.999)).rgb * 0.36;
    acc += texture(u_tex, clamp(uv + vec2( px.x,  px.y), 0.001, 0.999)).rgb * 0.16;
    acc += texture(u_tex, clamp(uv + vec2(-px.x,  px.y), 0.001, 0.999)).rgb * 0.16;
    acc += texture(u_tex, clamp(uv + vec2( px.x, -px.y), 0.001, 0.999)).rgb * 0.16;
    acc += texture(u_tex, clamp(uv + vec2(-px.x, -px.y), 0.001, 0.999)).rgb * 0.16;
    return acc;
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 uv = fragCoord / max(u_resolution, vec2(1.0));
    float t = u_animate ? u_time * 0.75 : 0.0;

    // Architectural vertical ribbed glass + subtle organic lens curve
    float phase = uv.x * u_flutes * 6.2831853 + sin(uv.y * 5.0 + t) * 0.35;
    float fluteSlope = cos(phase);
    float fluteHeight = sin(phase);
    vec2 centered = uv - 0.5;
    float radial = length(centered);

    // Optical surface normal displacement
    vec2 refractVec = vec2(fluteSlope * 0.022, sin(uv.y * 9.0 - t * 0.6) * 0.004) * u_refraction;
    refractVec += centered * (0.04 * u_refraction * radial);

    // Spectral Cauchy dispersion across R / G / B channels
    vec2 dispShift = vec2(fluteSlope * 0.014 + centered.x * 0.012, fluteHeight * 0.003) * u_dispersion;
    float blurPx = u_frosted * 5.5;

    float r = sampleFrosted(uv + refractVec + dispShift * 1.15, blurPx).r;
    float g = sampleFrosted(uv + refractVec, blurPx * 0.85).g;
    float b = sampleFrosted(uv + refractVec - dispShift * 1.15, blurPx).b;
    vec3 col = vec3(r, g, b);

    // Physical Fresnel rib highlight + cool architectural tint
    float edgeSheen = pow(abs(fluteSlope), 3.0) * (0.24 * u_refraction);
    float specRidge = pow(max(0.0, fluteHeight * 0.5 + 0.5), 6.0) * (0.16 * u_refraction);
    vec3 glassColor = mix(col, col * mix(vec3(1.0), u_tint, 0.35), 0.55);
    glassColor += u_tint * (edgeSheen + specRidge);

    // Subtle prism caustic accent on rib peaks
    vec3 prism = vec3(
        0.5 + 0.5 * sin(phase + 0.0),
        0.5 + 0.5 * sin(phase + 2.094),
        0.5 + 0.5 * sin(phase + 4.188)
    );
    glassColor += prism * (0.075 * u_dispersion * pow(abs(fluteSlope), 2.0));

    fragColor = vec4(clamp(glassColor, 0.0, 1.0), 1.0);
}
"""

_CHROMATIC_GLASS_TSL = """\
// Weave Gen Effect (Three.js TSL): Chromatic Fluted Glass Refraction
// @param u_refraction float default=0.55 min=0.0 max=1.5 step=0.01 label="Refraction"
// @param u_dispersion float default=0.52 min=0.0 max=1.5 step=0.01 label="Spectral Dispersion"
// @param u_flutes float default=18.0 min=2.0 max=64.0 step=1.0 label="Flute Rib Count"
// @param u_frosted float default=0.22 min=0.0 max=1.0 step=0.01 label="Frost Diffusion"
// @param u_tint color default=#cce8ff label="Glass Tint"
// @param u_animate bool default=true label="Animate Shimmer"

import { Fn, uv, vec2, vec3, vec4, sin, cos, abs, pow, mix, clamp, texture, uniform, time } from "three/tsl";

export function buildEffect(u_tex, overrides = {}) {
    const u_refraction = uniform(overrides.u_refraction ?? 0.55);
    const u_dispersion = uniform(overrides.u_dispersion ?? 0.52);
    const u_flutes = uniform(overrides.u_flutes ?? 18.0);
    const u_frosted = uniform(overrides.u_frosted ?? 0.22);
    const u_tint = uniform(overrides.u_tint ?? vec3(0.8, 0.91, 1.0));
    const u_animate = uniform(overrides.u_animate ?? 1.0);

    return Fn(() => {
        const p = uv();
        const t = time.mul(0.75).mul(u_animate);
        const phase = p.x.mul(u_flutes).mul(6.2831853).add(sin(p.y.mul(5.0).add(t)).mul(0.35));
        const slope = cos(phase);
        const refractOff = vec2(slope.mul(0.022), sin(p.y.mul(9.0).sub(t)).mul(0.004)).mul(u_refraction);
        const dispOff = vec2(slope.mul(0.014).add(u_frosted.mul(0.002)), 0.0).mul(u_dispersion);

        const r = texture(u_tex, clamp(p.add(refractOff).add(dispOff), 0.001, 0.999)).r;
        const g = texture(u_tex, clamp(p.add(refractOff), 0.001, 0.999)).g;
        const b = texture(u_tex, clamp(p.add(refractOff).sub(dispOff), 0.001, 0.999)).b;
        const sheen = pow(abs(slope), 3.0).mul(0.24).mul(u_refraction);
        const col = mix(vec3(r, g, b), vec3(r, g, b).mul(u_tint), 0.22).add(u_tint.mul(sheen));
        return vec4(clamp(col, 0.0, 1.0), 1.0);
    });
}
"""

# ---------------------------------------------------------------------------
# 2. Anomorphic Bloom Grade (Cinema Streak Flare & Split-Tone)
# ---------------------------------------------------------------------------
_ANOMORPHIC_BLOOM_GLSL = """\
// Weave Gen Effect: Anamorphic Cinema Bloom & Split-Tone Grade
// @param u_threshold float default=0.54 min=0.05 max=0.98 step=0.01 label="Bloom Threshold"
// @param u_intensity float default=0.95 min=0.0 max=2.5 step=0.01 label="Flare Intensity"
// @param u_streak_len float default=0.38 min=0.02 max=0.9 step=0.01 label="Anamorphic Stretch"
// @param u_flare_tint color default=#4db8ff label="Streak Tint"
// @param u_grade_warmth float default=0.22 min=-0.5 max=0.5 step=0.01 label="Highlight Warmth"
// @param u_vignette float default=0.28 min=0.0 max=1.0 step=0.01 label="Cinema Vignette"

uniform sampler2D u_tex;
uniform vec2 u_resolution;
uniform float u_time;

uniform float u_threshold;
uniform float u_intensity;
uniform float u_streak_len;
uniform vec3 u_flare_tint;
uniform float u_grade_warmth;
uniform float u_vignette;

vec3 extractBright(vec3 c, float thresh) {
    float lum = dot(c, vec3(0.2126, 0.7152, 0.0722));
    float mask = smoothstep(thresh, min(1.0, thresh + 0.28), lum);
    return c * mask;
}

vec3 filmicTone(vec3 x) {
    return (x * (2.51 * x + 0.03)) / max(x * (2.43 * x + 0.59) + 0.14, vec3(0.0001));
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 uv = fragCoord / max(u_resolution, vec2(1.0));
    vec3 base = texture(u_tex, clamp(uv, 0.001, 0.999)).rgb;

    // 33-tap silky-smooth horizontal anamorphic optical streak (zero tap stepping)
    vec3 streak = vec3(0.0);
    float weightSum = 0.0;
    float breath = 1.0 + 0.03 * sin(u_time * 1.4);
    for (int i = -16; i <= 16; i++) {
        float fi = float(i) / 16.0;
        float w = exp(-abs(fi) * 2.6);
        vec2 sampleUv = clamp(uv + vec2(fi * u_streak_len * 0.28 * breath, 0.0), 0.001, 0.999);
        streak += extractBright(texture(u_tex, sampleUv).rgb, u_threshold) * w;
        weightSum += w;
    }
    streak /= max(weightSum, 0.001);

    // Soft radial halo bloom around highlights
    vec3 halo = vec3(0.0);
    float rad = 0.014 + 0.020 * u_streak_len;
    for (int a = 0; a < 12; a++) {
        float ang = float(a) * 0.52359878;
        vec2 off = vec2(cos(ang), sin(ang)) * rad;
        halo += extractBright(texture(u_tex, clamp(uv + off, 0.001, 0.999)).rgb, u_threshold);
    }
    halo /= 12.0;

    // Combine base + tinted anamorphic streak + warm isotropic halo
    vec3 bloomed = base + streak * u_flare_tint * (u_intensity * 1.85) + halo * (u_intensity * 0.65);

    // Cinema teal-shadow / warm-highlight split tone
    float lum = dot(bloomed, vec3(0.2126, 0.7152, 0.0722));
    vec3 shadowLift = vec3(-0.08, 0.03, 0.10) * (1.0 - smoothstep(0.0, 0.55, lum)) * u_grade_warmth;
    vec3 highLift = vec3(0.14, 0.05, -0.09) * smoothstep(0.35, 1.0, lum) * u_grade_warmth;
    vec3 graded = mix(bloomed, filmicTone(max(bloomed + shadowLift + highLift, vec3(0.0)) * 1.15), 0.45);

    // Smooth optical cinema vignette
    vec2 vigPos = (uv - 0.5) * vec2(1.25, 1.0);
    float vig = 1.0 - smoothstep(0.32, 0.92, length(vigPos)) * u_vignette;
    graded *= vig;

    fragColor = vec4(clamp(graded, 0.0, 1.0), 1.0);
}
"""

_ANOMORPHIC_BLOOM_TSL = """\
// Weave Gen Effect (Three.js TSL): Anamorphic Cinema Bloom & Split-Tone Grade
// @param u_threshold float default=0.54 min=0.05 max=0.98 step=0.01 label="Bloom Threshold"
// @param u_intensity float default=0.95 min=0.0 max=2.5 step=0.01 label="Flare Intensity"
// @param u_streak_len float default=0.38 min=0.02 max=0.9 step=0.01 label="Anamorphic Stretch"
// @param u_flare_tint color default=#4db8ff label="Streak Tint"
// @param u_grade_warmth float default=0.22 min=-0.5 max=0.5 step=0.01 label="Highlight Warmth"
// @param u_vignette float default=0.28 min=0.0 max=1.0 step=0.01 label="Cinema Vignette"

import { Fn, Loop, uv, vec2, vec3, vec4, dot, smoothstep, exp, abs, length, clamp, texture, uniform, float } from "three/tsl";

export function buildEffect(u_tex, overrides = {}) {
    const u_threshold = uniform(overrides.u_threshold ?? 0.54);
    const u_intensity = uniform(overrides.u_intensity ?? 0.95);
    const u_streak_len = uniform(overrides.u_streak_len ?? 0.38);
    const u_flare_tint = uniform(overrides.u_flare_tint ?? vec3(0.3, 0.72, 1.0));
    const u_grade_warmth = uniform(overrides.u_grade_warmth ?? 0.22);
    const u_vignette = uniform(overrides.u_vignette ?? 0.28);

    return Fn(() => {
        const p = uv();
        const base = texture(u_tex, p).rgb;
        const streak = vec3(0.0).toVar();
        Loop(17, ({ i }) => {
            const fi = float(i).sub(8.0).div(8.0);
            const w = exp(abs(fi).mul(-2.4)).div(6.5);
            const s = texture(u_tex, clamp(p.add(vec2(fi.mul(u_streak_len).mul(0.24), 0.0)), 0.001, 0.999)).rgb;
            const lum = dot(s, vec3(0.2126, 0.7152, 0.0722));
            streak.addAssign(s.mul(smoothstep(u_threshold, u_threshold.add(0.28), lum)).mul(w));
        });
        const graded = base.add(streak.mul(u_flare_tint).mul(u_intensity)).add(vec3(0.08, 0.02, -0.06).mul(u_grade_warmth));
        const vig = float(1.0).sub(smoothstep(0.32, 0.92, length(p.sub(0.5))).mul(u_vignette));
        return vec4(clamp(graded.mul(vig), 0.0, 1.0), 1.0);
    });
}
"""

# ---------------------------------------------------------------------------
# 3. CRT Phosphor Scanline (Broadcast PVM Trinitron Monitor)
# ---------------------------------------------------------------------------
_CRT_PHOSPHOR_GLSL = """\
// Weave Gen Effect: Broadcast PVM CRT Phosphor & Scanline
// @param u_curvature float default=0.24 min=0.0 max=0.6 step=0.01 label="Tube Curvature"
// @param u_scanlines float default=0.58 min=0.0 max=1.0 step=0.01 label="Scanline Depth"
// @param u_phosphor float default=0.50 min=0.0 max=1.0 step=0.01 label="Phosphor Grille"
// @param u_convergence float default=0.42 min=0.0 max=1.5 step=0.01 label="RGB Misconvergence"
// @param u_glow float default=0.38 min=0.0 max=1.2 step=0.01 label="Phosphor Glow"
// @param u_flicker bool default=true label="60Hz Beam Shimmer"

uniform sampler2D u_tex;
uniform vec2 u_resolution;
uniform float u_time;

uniform float u_curvature;
uniform float u_scanlines;
uniform float u_phosphor;
uniform float u_convergence;
uniform float u_glow;
uniform bool u_flicker;

vec2 warpCRT(vec2 uv, float curv) {
    vec2 p = uv * 2.0 - 1.0;
    vec2 offset = abs(p.yx) * curv;
    p = p + p * offset * offset;
    p *= 1.0 + curv * 0.08 * dot(p, p);
    return p * 0.5 + 0.5;
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 rawUv = fragCoord / max(u_resolution, vec2(1.0));
    vec2 uv = warpCRT(rawUv, u_curvature);

    // Rounded glass CRT bezel mask
    vec2 edge = abs(uv - 0.5) * 2.0;
    float inBounds = (1.0 - smoothstep(0.96, 1.01, edge.x)) * (1.0 - smoothstep(0.96, 1.01, edge.y));

    // RGB electron-gun misconvergence shift
    float shift = (0.0028 * u_convergence) * (0.4 + 0.6 * length(uv - 0.5));
    float r = texture(u_tex, clamp(uv + vec2(shift, 0.0), 0.001, 0.999)).r;
    float g = texture(u_tex, clamp(uv, 0.001, 0.999)).g;
    float b = texture(u_tex, clamp(uv - vec2(shift, 0.0008 * u_convergence), 0.001, 0.999)).b;
    vec3 col = vec3(r, g, b);

    // Horizontal phosphor bloom bleed
    vec2 px = vec2(2.0 / max(u_resolution.x, 1.0), 0.0);
    vec3 bleed = (
        texture(u_tex, clamp(uv - px * 2.0, 0.001, 0.999)).rgb +
        texture(u_tex, clamp(uv - px, 0.001, 0.999)).rgb * 2.0 +
        texture(u_tex, clamp(uv + px, 0.001, 0.999)).rgb * 2.0 +
        texture(u_tex, clamp(uv + px * 2.0, 0.001, 0.999)).rgb
    ) / 6.0;
    col = mix(col, max(col, bleed * 1.15), u_glow * 0.55) + bleed * (u_glow * 0.25);

    // Luminance-adaptive horizontal scanlines (bright beams swell slightly)
    float lum = dot(col, vec3(0.299, 0.587, 0.114));
    float lineFreq = max(120.0, min(260.0, u_resolution.y * 0.45));
    float scanWave = 0.5 + 0.5 * sin(uv.y * lineFreq * 3.14159265 * 2.0);
    float beamWidth = mix(1.0 - u_scanlines * 0.78, 1.0, pow(scanWave, mix(1.4, 0.55, lum)));
    col *= beamWidth;

    // Aperture grille RGB phosphor subpixel triads
    float triad = mod(fragCoord.x, 3.0);
    vec3 mask = vec3(
        triad < 1.0 ? 1.18 : 0.72,
        (triad >= 1.0 && triad < 2.0) ? 1.18 : 0.72,
        triad >= 2.0 ? 1.18 : 0.72
    );
    col *= mix(vec3(1.0), mask, u_phosphor * 0.75);

    // Subtle rolling vertical sync shimmer & warm phosphor tone
    float shimmer = u_flicker ? (0.985 + 0.015 * sin(u_time * 38.0 + uv.y * 12.0)) : 1.0;
    float vig = 1.0 - 0.25 * dot(uv - 0.5, uv - 0.5);
    col = col * shimmer * vig * 1.14;

    // Outer CRT dark glass bezel with tiny inner reflection
    vec3 bezel = vec3(0.025, 0.028, 0.035);
    col = mix(bezel, col, inBounds);

    fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""

_CRT_PHOSPHOR_TSL = """\
// Weave Gen Effect (Three.js TSL): Broadcast PVM CRT Phosphor & Scanline
// @param u_curvature float default=0.24 min=0.0 max=0.6 step=0.01 label="Tube Curvature"
// @param u_scanlines float default=0.58 min=0.0 max=1.0 step=0.01 label="Scanline Depth"
// @param u_phosphor float default=0.50 min=0.0 max=1.0 step=0.01 label="Phosphor Grille"
// @param u_convergence float default=0.42 min=0.0 max=1.5 step=0.01 label="RGB Misconvergence"
// @param u_glow float default=0.38 min=0.0 max=1.2 step=0.01 label="Phosphor Glow"
// @param u_flicker bool default=true label="60Hz Beam Shimmer"

import { Fn, uv, vec2, vec3, vec4, sin, abs, dot, mix, clamp, texture, uniform, time, float } from "three/tsl";

export function buildEffect(u_tex, overrides = {}) {
    const u_curvature = uniform(overrides.u_curvature ?? 0.24);
    const u_scanlines = uniform(overrides.u_scanlines ?? 0.58);
    const u_phosphor = uniform(overrides.u_phosphor ?? 0.50);
    const u_convergence = uniform(overrides.u_convergence ?? 0.42);
    const u_glow = uniform(overrides.u_glow ?? 0.38);
    const u_flicker = uniform(overrides.u_flicker ?? 1.0);

    return Fn(() => {
        const p = uv().mul(2.0).sub(1.0);
        const warped = p.mul(float(1.0).add(dot(p, p).mul(u_curvature).mul(0.25))).mul(0.5).add(0.5);
        const shift = u_convergence.mul(0.0028);
        const r = texture(u_tex, clamp(warped.add(vec2(shift, 0.0)), 0.001, 0.999)).r;
        const g = texture(u_tex, clamp(warped, 0.001, 0.999)).g;
        const b = texture(u_tex, clamp(warped.sub(vec2(shift, 0.0)), 0.001, 0.999)).b;
        const scan = float(1.0).sub(u_scanlines.mul(0.45).mul(sin(warped.y.mul(900.0)).mul(0.5).add(0.5)));
        const grille = vec3(
            sin(warped.x.mul(1600.0)).mul(0.5).add(0.5),
            sin(warped.x.mul(1600.0).add(2.094)).mul(0.5).add(0.5),
            sin(warped.x.mul(1600.0).add(4.188)).mul(0.5).add(0.5)
        );
        const shimmer = float(1.0).sub(u_flicker.mul(0.015).mul(sin(time.mul(38.0))));
        const col = vec3(r, g, b).mul(float(1.0).add(u_glow.mul(0.25))).mul(scan).mul(mix(vec3(1.0), grille.mul(0.6).add(0.65), u_phosphor)).mul(shimmer);
        return vec4(clamp(col, 0.0, 1.0), 1.0);
    });
}
"""

# ---------------------------------------------------------------------------
# 4. Halftone Risograph Print (Tactile 3-Ink Stencil Overprint)
# ---------------------------------------------------------------------------
_HALFTONE_RISO_GLSL = """\
// Weave Gen Effect: Tactile 3-Ink Halftone Risograph Print
// @param u_dot_scale float default=82.0 min=24.0 max=180.0 step=1.0 label="Screen Frequency"
// @param u_misregister float default=0.45 min=0.0 max=1.5 step=0.01 label="Plate Misregistration"
// @param u_paper_grain float default=0.32 min=0.0 max=1.0 step=0.01 label="Paper Tooth"
// @param u_ink_primary color default=#ff3b5c label="Fluoro Pink Ink"
// @param u_ink_secondary color default=#0078bf label="Medium Blue Ink"
// @param u_ink_accent color default=#ffe01a label="Sunflower Ink"
// @param u_paper_tint color default=#f6efe2 label="Archival Paper"

uniform sampler2D u_tex;
uniform vec2 u_resolution;
uniform float u_time;

uniform float u_dot_scale;
uniform float u_misregister;
uniform float u_paper_grain;
uniform vec3 u_ink_primary;
uniform vec3 u_ink_secondary;
uniform vec3 u_ink_accent;
uniform vec3 u_paper_tint;

float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

mat2 rot2(float a) {
    float c = cos(a);
    float s = sin(a);
    return mat2(c, -s, s, c);
}

float halftonePlate(vec2 uv, float density, float angleRad, float scale) {
    vec2 aspect = vec2(u_resolution.x / max(u_resolution.y, 1.0), 1.0);
    vec2 grid = rot2(angleRad) * (uv * aspect) * scale;
    vec2 cell = fract(grid) - 0.5;
    float dist = length(cell);
    float radius = sqrt(clamp(density, 0.0, 1.0)) * 0.68;
    return 1.0 - smoothstep(radius - 0.09, radius + 0.09, dist);
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 uv = fragCoord / max(u_resolution, vec2(1.0));
    float mis = u_misregister * 0.0055;

    // Sample three slightly misregistered stencil plates
    vec3 sM = texture(u_tex, clamp(uv + vec2( mis,  mis * 0.45), 0.001, 0.999)).rgb;
    vec3 sC = texture(u_tex, clamp(uv + vec2(-mis * 0.8, -mis * 0.5), 0.001, 0.999)).rgb;
    vec3 sY = texture(u_tex, clamp(uv + vec2( mis * 0.3, -mis * 0.9), 0.001, 0.999)).rgb;

    // CMY-inspired ink density separation with shadow soy-black key
    float dPink = clamp((1.0 - sM.g) * 0.85 + (sM.r - sM.g) * 0.25, 0.0, 1.0);
    float dBlue = clamp((1.0 - sC.r) * 0.88 + (sC.b - sC.r) * 0.22, 0.0, 1.0);
    float dYellow = clamp((1.0 - sY.b) * 0.78, 0.0, 1.0);
    float lum = dot(sC, vec3(0.299, 0.587, 0.114));
    float dKey = smoothstep(0.45, 0.05, lum) * 0.72;

    // Classic print screen angles (15 deg, 75 deg, 45 deg, 0 deg)
    float mPink = halftonePlate(uv + vec2(mis, 0.0), dPink, 0.2618, u_dot_scale);
    float mBlue = halftonePlate(uv - vec2(mis, 0.0), dBlue, 1.3090, u_dot_scale);
    float mYellow = halftonePlate(uv, dYellow, 0.7854, u_dot_scale * 0.96);
    float mKey = halftonePlate(uv, dKey, 0.0, u_dot_scale * 1.15);

    // Paper tooth grain
    float grain = (hash21(floor(fragCoord * 0.75)) - 0.5) * 0.14 * u_paper_grain;
    float fiber = (hash21(vec2(floor(fragCoord.x * 0.25), floor(fragCoord.y * 1.5))) - 0.5) * 0.06 * u_paper_grain;
    vec3 paper = clamp(u_paper_tint + vec3(grain + fiber), 0.0, 1.0);

    // Multiplicative soy-ink overprint on archival paper
    vec3 col = paper;
    col *= mix(vec3(1.0), mix(vec3(1.0), u_ink_accent, 0.92), mYellow * 0.82);
    col *= mix(vec3(1.0), mix(vec3(1.0), u_ink_primary, 0.92), mPink * 0.88);
    col *= mix(vec3(1.0), mix(vec3(1.0), u_ink_secondary, 0.92), mBlue * 0.88);
    col *= mix(vec3(1.0), vec3(0.16, 0.14, 0.18), mKey * 0.75);

    fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""

_HALFTONE_RISO_TSL = """\
// Weave Gen Effect (Three.js TSL): Tactile 3-Ink Halftone Risograph Print
// @param u_dot_scale float default=82.0 min=24.0 max=180.0 step=1.0 label="Screen Frequency"
// @param u_misregister float default=0.45 min=0.0 max=1.5 step=0.01 label="Plate Misregistration"
// @param u_paper_grain float default=0.32 min=0.0 max=1.0 step=0.01 label="Paper Tooth"
// @param u_ink_primary color default=#ff3b5c label="Fluoro Pink Ink"
// @param u_ink_secondary color default=#0078bf label="Medium Blue Ink"
// @param u_ink_accent color default=#ffe01a label="Sunflower Ink"
// @param u_paper_tint color default=#f6efe2 label="Archival Paper"

import { Fn, uv, vec2, vec3, vec4, fract, length, sqrt, smoothstep, mix, clamp, sin, dot, texture, uniform, float } from "three/tsl";

export function buildEffect(u_tex, overrides = {}) {
    const u_dot_scale = uniform(overrides.u_dot_scale ?? 82.0);
    const u_misregister = uniform(overrides.u_misregister ?? 0.45);
    const u_paper_grain = uniform(overrides.u_paper_grain ?? 0.32);
    const u_ink_primary = uniform(overrides.u_ink_primary ?? vec3(1.0, 0.23, 0.36));
    const u_ink_secondary = uniform(overrides.u_ink_secondary ?? vec3(0.0, 0.47, 0.75));
    const u_ink_accent = uniform(overrides.u_ink_accent ?? vec3(1.0, 0.88, 0.1));
    const u_paper_tint = uniform(overrides.u_paper_tint ?? vec3(0.96, 0.94, 0.89));

    return Fn(() => {
        const p = uv();
        const mis = u_misregister.mul(0.0055);
        const sM = texture(u_tex, clamp(p.add(vec2(mis, mis.mul(0.45))), 0.001, 0.999)).rgb;
        const sC = texture(u_tex, clamp(p.sub(vec2(mis, mis.mul(0.5))), 0.001, 0.999)).rgb;
        const cell = fract(p.mul(u_dot_scale)).sub(0.5);
        const d = length(cell);
        const mPink = float(1.0).sub(smoothstep(sqrt(clamp(float(1.0).sub(sM.g), 0.0, 1.0)).mul(0.62), 0.7, d));
        const mBlue = float(1.0).sub(smoothstep(sqrt(clamp(float(1.0).sub(sC.r), 0.0, 1.0)).mul(0.62), 0.7, d));
        const mYellow = float(1.0).sub(smoothstep(sqrt(clamp(float(1.0).sub(sC.b), 0.0, 1.0)).mul(0.55), 0.7, d));
        const grain = sin(dot(p, vec2(129.8, 78.2))).mul(0.06).mul(u_paper_grain);
        const col = u_paper_tint.add(grain)
            .mul(mix(vec3(1.0), u_ink_accent, mYellow.mul(0.8)))
            .mul(mix(vec3(1.0), u_ink_primary, mPink.mul(0.85)))
            .mul(mix(vec3(1.0), u_ink_secondary, mBlue.mul(0.85)));
        return vec4(clamp(col, 0.0, 1.0), 1.0);
    });
}
"""

# ---------------------------------------------------------------------------
# 5. Liquid Metal Iridescence (Thin-Film Bismuth Chrome)
# ---------------------------------------------------------------------------
_LIQUID_METAL_GLSL = """\
// Weave Gen Effect: Liquid Metal Thin-Film Iridescence
// @param u_metallic float default=0.72 min=0.0 max=1.0 step=0.01 label="Metallic Blend"
// @param u_iridescence float default=0.85 min=0.0 max=2.0 step=0.01 label="Thin-Film Shift"
// @param u_ripple_scale float default=6.5 min=1.0 max=20.0 step=0.25 label="Liquid Frequency"
// @param u_warp float default=0.32 min=0.0 max=1.2 step=0.01 label="Surface Warp"
// @param u_specular float default=0.75 min=0.0 max=2.0 step=0.01 label="Chrome Specular"
// @param u_light_dir vec2 default=0.65,0.75 min=-1.0 max=1.0 step=0.05 label="Studio Key Light"
// @param u_base_tint color default=#b8c9e0 label="Alloy Base"

uniform sampler2D u_tex;
uniform vec2 u_resolution;
uniform float u_time;

uniform float u_metallic;
uniform float u_iridescence;
uniform float u_ripple_scale;
uniform float u_warp;
uniform float u_specular;
uniform vec2 u_light_dir;
uniform vec3 u_base_tint;

float lumaAt(vec2 uv) {
    return dot(texture(u_tex, clamp(uv, 0.001, 0.999)).rgb, vec3(0.299, 0.587, 0.114));
}

vec3 thinFilmPalette(float phase) {
    return 0.52 + 0.48 * cos(6.2831853 * (phase + vec3(0.0, 0.33, 0.67)));
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 uv = fragCoord / max(u_resolution, vec2(1.0));
    vec2 px = 2.0 / max(u_resolution, vec2(1.0));
    float t = u_time * 0.9;

    // Multi-wave liquid mercury flow field
    vec2 flow = vec2(
        sin(uv.y * u_ripple_scale + t) + 0.5 * cos(uv.x * u_ripple_scale * 1.4 - t * 0.8),
        cos(uv.x * u_ripple_scale - t * 0.7) + 0.5 * sin(uv.y * u_ripple_scale * 1.3 + t)
    );
    vec2 warpedUv = clamp(uv + flow * (0.015 * u_warp), 0.001, 0.999);
    vec3 src = texture(u_tex, warpedUv).rgb;

    // Sobel-like surface normal derived from image relief + liquid wave
    float gx = lumaAt(warpedUv + vec2(px.x, 0.0)) - lumaAt(warpedUv - vec2(px.x, 0.0));
    float gy = lumaAt(warpedUv + vec2(0.0, px.y)) - lumaAt(warpedUv - vec2(0.0, px.y));
    vec3 normal = normalize(vec3(gx * 3.8 + flow.x * 0.35 * u_warp, gy * 3.8 + flow.y * 0.35 * u_warp, 1.0));

    // Studio light reflection + Fresnel thin-film optical interference
    vec3 viewDir = vec3(0.0, 0.0, 1.0);
    vec3 keyLight = normalize(vec3(u_light_dir, 0.95));
    vec3 rimLight = normalize(vec3(-u_light_dir.x, -u_light_dir.y * 0.5, 0.7));
    float ndotv = clamp(dot(normal, viewDir), 0.0, 1.0);
    float fresnel = pow(1.0 - ndotv, 2.2);

    vec3 halfKey = normalize(keyLight + viewDir);
    vec3 halfRim = normalize(rimLight + viewDir);
    float spec1 = pow(max(dot(normal, halfKey), 0.0), 28.0) * u_specular;
    float spec2 = pow(max(dot(normal, halfRim), 0.0), 14.0) * u_specular * 0.45;

    float lum = dot(src, vec3(0.299, 0.587, 0.114));
    float filmPhase = lum * 1.35 + fresnel * 1.85 + 0.12 * sin(t + uv.x * 4.0);
    vec3 irid = thinFilmPalette(filmPhase * max(0.25, u_iridescence));

    // Liquid chrome curve + iridescent specular coat
    float chromeLuma = smoothstep(0.05, 0.95, 0.5 + 0.5 * sin(lum * 5.2 + normal.x * 1.8));
    vec3 chrome = mix(u_base_tint * (0.22 + 0.85 * chromeLuma), irid, clamp(0.32 + fresnel * 0.65 * u_iridescence, 0.0, 1.0));
    chrome += vec3(1.0) * spec1 + irid * spec2;

    vec3 outCol = mix(src, chrome, u_metallic);
    fragColor = vec4(clamp(outCol, 0.0, 1.0), 1.0);
}
"""

_LIQUID_METAL_TSL = """\
// Weave Gen Effect (Three.js TSL): Liquid Metal Thin-Film Iridescence
// @param u_metallic float default=0.72 min=0.0 max=1.0 step=0.01 label="Metallic Blend"
// @param u_iridescence float default=0.85 min=0.0 max=2.0 step=0.01 label="Thin-Film Shift"
// @param u_ripple_scale float default=6.5 min=1.0 max=20.0 step=0.25 label="Liquid Frequency"
// @param u_warp float default=0.32 min=0.0 max=1.2 step=0.01 label="Surface Warp"
// @param u_specular float default=0.75 min=0.0 max=2.0 step=0.01 label="Chrome Specular"
// @param u_light_dir vec2 default=0.65,0.75 min=-1.0 max=1.0 step=0.05 label="Studio Key Light"
// @param u_base_tint color default=#b8c9e0 label="Alloy Base"

import { Fn, uv, vec2, vec3, vec4, sin, cos, dot, pow, mix, clamp, texture, uniform, time, float } from "three/tsl";

export function buildEffect(u_tex, overrides = {}) {
    const u_metallic = uniform(overrides.u_metallic ?? 0.72);
    const u_iridescence = uniform(overrides.u_iridescence ?? 0.85);
    const u_ripple_scale = uniform(overrides.u_ripple_scale ?? 6.5);
    const u_warp = uniform(overrides.u_warp ?? 0.32);
    const u_specular = uniform(overrides.u_specular ?? 0.75);
    const u_light_dir = uniform(overrides.u_light_dir ?? vec2(0.65, 0.75));
    const u_base_tint = uniform(overrides.u_base_tint ?? vec3(0.72, 0.79, 0.88));

    return Fn(() => {
        const p = uv();
        const t = time.mul(0.9);
        const flow = vec2(sin(p.y.mul(u_ripple_scale).add(t)), cos(p.x.mul(u_ripple_scale).sub(t)));
        const src = texture(u_tex, clamp(p.add(flow.mul(u_warp).mul(0.015)), 0.001, 0.999)).rgb;
        const lum = dot(src, vec3(0.299, 0.587, 0.114));
        const phase = lum.mul(1.35).add(dot(flow, u_light_dir).mul(0.2)).mul(u_iridescence);
        const irid = vec3(
            cos(phase.mul(6.283)).mul(0.48).add(0.52),
            cos(phase.add(0.33).mul(6.283)).mul(0.48).add(0.52),
            cos(phase.add(0.67).mul(6.283)).mul(0.48).add(0.52)
        );
        const spec = pow(clamp(lum, 0.0, 1.0), 8.0).mul(u_specular);
        const chrome = mix(u_base_tint.mul(lum.add(0.2)), irid, 0.65).add(spec);
        return vec4(clamp(mix(src, chrome, u_metallic), 0.0, 1.0), 1.0);
    });
}
"""

# ---------------------------------------------------------------------------
# 6. Cinematic Film Halation (Kodak Vision3 / CineStill 800T Red-Orange Glow)
# ---------------------------------------------------------------------------
_FILM_HALATION_GLSL = """\
// Weave Gen Effect: 35mm Cinematic Film Halation & Grain
// @param u_halation float default=0.82 min=0.0 max=2.0 step=0.01 label="Halation Strength"
// @param u_radius float default=0.40 min=0.05 max=1.0 step=0.01 label="Spread Radius"
// @param u_threshold float default=0.52 min=0.1 max=0.95 step=0.01 label="Highlight Gate"
// @param u_grain float default=0.26 min=0.0 max=1.0 step=0.01 label="35mm Film Grain"
// @param u_rings int default=3 min=1 max=4 step=1 label="Scatter Rings"
// @param u_contrast float default=1.12 min=0.6 max=1.8 step=0.01 label="Print Contrast"
// @param u_halation_color color default=#ff3814 label="Backing Glow"

uniform sampler2D u_tex;
uniform vec2 u_resolution;
uniform float u_time;

uniform float u_halation;
uniform float u_radius;
uniform float u_threshold;
uniform float u_grain;
uniform int u_rings;
uniform float u_contrast;
uniform vec3 u_halation_color;

float filmNoise(vec2 p, float t) {
    vec2 q = p + fract(vec2(t * 17.13, t * 31.71));
    return fract(sin(dot(q, vec2(12.9898, 78.233))) * 43758.5453);
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 uv = fragCoord / max(u_resolution, vec2(1.0));
    vec3 src = texture(u_tex, clamp(uv, 0.001, 0.999)).rgb;

    // Multi-ring isotropic red-orange anti-halation backing scatter
    vec3 glow = vec3(0.0);
    float totalW = 0.0;
    vec2 aspect = vec2(u_resolution.y / max(u_resolution.x, 1.0), 1.0);

    for (int r = 1; r <= 4; r++) {
        if (r > u_rings) {
            break;
        }
        float rad = (float(r) / 4.0) * (0.052 * u_radius);
        float ringW = exp(-float(r) * 0.48);
        for (int k = 0; k < 16; k++) {
            float ang = float(k) * 0.39269908 + float(r) * 0.196;
            vec2 off = vec2(cos(ang), sin(ang)) * rad * aspect;
            vec3 s = texture(u_tex, clamp(uv + off, 0.001, 0.999)).rgb;
            float lum = dot(s, vec3(0.2126, 0.7152, 0.0722));
            float gate = smoothstep(u_threshold, min(1.0, u_threshold + 0.24), lum);
            glow += s * gate * ringW;
            totalW += ringW;
        }
    }
    glow /= max(totalW, 0.001);

    // Composite authentic CineStill 800T red-orange emulsion halation bleed
    vec3 halationTint = mix(vec3(1.0, 0.16, 0.04), u_halation_color, 0.88);
    float baseLum = dot(src, vec3(0.2126, 0.7152, 0.0722));
    float edgeBoost = 1.0 + 0.65 * (1.0 - smoothstep(0.45, 0.92, baseLum));
    vec3 col = src + glow * halationTint * (u_halation * 2.45 * edgeBoost);

    // Kodak 2383 print contrast S-curve + gentle lifted shadow floor
    col = clamp((col - 0.5) * u_contrast + 0.5, 0.0, 1.0);
    col = mix(col, col * col * (3.0 - 2.0 * col), 0.28);
    col = col * 0.96 + vec3(0.015, 0.018, 0.024);

    // Organic luminance-weighted 35mm photochemical grain (strongest in midtones)
    float midMask = 1.0 - abs(dot(col, vec3(0.3, 0.6, 0.1)) * 2.0 - 1.0);
    float g1 = filmNoise(floor(fragCoord * 0.9), floor(u_time * 24.0)) - 0.5;
    float g2 = filmNoise(floor(fragCoord * 0.9) + 19.3, floor(u_time * 24.0) + 7.1) - 0.5;
    vec3 grainVec = vec3(g1, (g1 + g2) * 0.5, g2) * (0.16 * u_grain * (0.45 + 0.55 * midMask));
    col += grainVec;

    fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""

_FILM_HALATION_TSL = """\
// Weave Gen Effect (Three.js TSL): 35mm Cinematic Film Halation & Grain
// @param u_halation float default=0.82 min=0.0 max=2.0 step=0.01 label="Halation Strength"
// @param u_radius float default=0.40 min=0.05 max=1.0 step=0.01 label="Spread Radius"
// @param u_threshold float default=0.52 min=0.1 max=0.95 step=0.01 label="Highlight Gate"
// @param u_grain float default=0.26 min=0.0 max=1.0 step=0.01 label="35mm Film Grain"
// @param u_rings int default=3 min=1 max=4 step=1 label="Scatter Rings"
// @param u_contrast float default=1.12 min=0.6 max=1.8 step=0.01 label="Print Contrast"
// @param u_halation_color color default=#ff3814 label="Backing Glow"

import { Fn, Loop, uv, vec2, vec3, vec4, sin, cos, dot, smoothstep, fract, clamp, texture, uniform, time, float } from "three/tsl";

export function buildEffect(u_tex, overrides = {}) {
    const u_halation = uniform(overrides.u_halation ?? 0.82);
    const u_radius = uniform(overrides.u_radius ?? 0.40);
    const u_threshold = uniform(overrides.u_threshold ?? 0.52);
    const u_grain = uniform(overrides.u_grain ?? 0.26);
    const u_rings = uniform(overrides.u_rings ?? 3);
    const u_contrast = uniform(overrides.u_contrast ?? 1.12);
    const u_halation_color = uniform(overrides.u_halation_color ?? vec3(1.0, 0.22, 0.08));

    return Fn(() => {
        const p = uv();
        const src = texture(u_tex, p).rgb;
        const glow = vec3(0.0).toVar();
        Loop(12, ({ i }) => {
            const ang = float(i).mul(0.52359878);
            const off = vec2(cos(ang), sin(ang)).mul(u_radius).mul(0.022).mul(float(u_rings).div(3.0));
            const s = texture(u_tex, clamp(p.add(off), 0.001, 0.999)).rgb;
            const lum = dot(s, vec3(0.2126, 0.7152, 0.0722));
            glow.addAssign(s.mul(smoothstep(u_threshold, u_threshold.add(0.3), lum)).div(12.0));
        });
        const grain = fract(sin(dot(p.add(time), vec2(12.9898, 78.233))).mul(43758.5453)).sub(0.5).mul(u_grain).mul(0.14);
        const col = clamp(src.add(glow.mul(u_halation_color).mul(u_halation)).sub(0.5).mul(u_contrast).add(0.5).add(grain), 0.0, 1.0);
        return vec4(col, 1.0);
    });
}
"""


SHADER_LIBRARY: dict[str, ShaderPreset] = {
    "chromatic_glass_refract": ShaderPreset(
        id="chromatic_glass_refract",
        title="Chromatic Fluted Glass",
        description="Architectural fluted prism glass with spectral Cauchy dispersion, frosted diffusion, and Fresnel rib highlights.",
        keywords=("glass", "chromatic", "refract", "refraction", "prism", "fluted", "ribbed", "dispersion", "frosted", "lens", "crystal"),
        glsl_webgl2=_CHROMATIC_GLASS_GLSL,
        three_tsl=_CHROMATIC_GLASS_TSL,
    ),
    "anomorphic_bloom_grade": ShaderPreset(
        id="anomorphic_bloom_grade",
        title="Anamorphic Bloom Grade",
        description="Cinema anamorphic horizontal lens streak flare with soft highlight halo, teal/orange split-tone, and vignette.",
        keywords=("anomorphic", "anamorphic", "bloom", "flare", "streak", "glow", "cinema", "grade", "teal", "orange", "neon", "sci-fi", "scifi"),
        glsl_webgl2=_ANOMORPHIC_BLOOM_GLSL,
        three_tsl=_ANOMORPHIC_BLOOM_TSL,
    ),
    "crt_phosphor_scanline": ShaderPreset(
        id="crt_phosphor_scanline",
        title="CRT Phosphor Scanline",
        description="Broadcast Sony PVM Trinitron CRT tube with barrel curvature, aperture grille phosphors, RGB convergence, and scanlines.",
        keywords=("crt", "phosphor", "scanline", "scanlines", "retro", "tv", "television", "vhs", "monitor", "arcade", "trinitron", "pvm", "pixel"),
        glsl_webgl2=_CRT_PHOSPHOR_GLSL,
        three_tsl=_CRT_PHOSPHOR_TSL,
    ),
    "halftone_risograph_print": ShaderPreset(
        id="halftone_risograph_print",
        title="Halftone Risograph Print",
        description="Tactile 3-ink Risograph stencil print with rotated halftone dot screens, plate misregistration, and archival paper tooth.",
        keywords=("halftone", "risograph", "riso", "print", "dots", "comic", "zine", "stencil", "poster", "paper", "ink", "pop", "screenprint"),
        glsl_webgl2=_HALFTONE_RISO_GLSL,
        three_tsl=_HALFTONE_RISO_TSL,
    ),
    "liquid_metal_iridescence": ShaderPreset(
        id="liquid_metal_iridescence",
        title="Liquid Metal Iridescence",
        description="Flowing chrome mercury relief with thin-film optical rainbow interference and dual studio specular highlights.",
        keywords=("liquid", "metal", "metallic", "iridescence", "iridescent", "chrome", "mercury", "holographic", "holo", "oil", "bismuth", "silver", "foil"),
        glsl_webgl2=_LIQUID_METAL_GLSL,
        three_tsl=_LIQUID_METAL_TSL,
    ),
    "cinematic_film_halation": ShaderPreset(
        id="cinematic_film_halation",
        title="Cinematic Film Halation",
        description="35mm CineStill/Kodak red-orange anti-halation highlight scatter with print S-curve contrast and photochemical grain.",
        keywords=("film", "halation", "35mm", "kodak", "cinestill", "grain", "analog", "analogue", "movie", "vintage", "cinematic", "celluloid"),
        glsl_webgl2=_FILM_HALATION_GLSL,
        three_tsl=_FILM_HALATION_TSL,
    ),
}


def list_presets() -> list[dict[str, Any]]:
    """Return metadata summaries for all curated presets."""
    return [
        {
            "id": p.id,
            "title": p.title,
            "description": p.description,
            "keywords": list(p.keywords),
        }
        for p in (SHADER_LIBRARY[k] for k in PRESET_ORDER)
    ]


def get_preset(preset_id: str) -> ShaderPreset | None:
    key = preset_id.strip().lower().replace("-", "_").replace(" ", "_")
    key = PRESET_ALIASES.get(key, key)
    return SHADER_LIBRARY.get(key)


def select_offline_preset(prompt: str, seed: int = 0) -> ShaderPreset:
    """Deterministically select the best curated shader preset for a natural-language prompt."""
    clean = (prompt or "").strip().lower()
    if not clean:
        return SHADER_LIBRARY[PRESET_ORDER[abs(int(seed)) % len(PRESET_ORDER)]]

    # Direct ID or alias match
    direct = get_preset(clean)
    if direct is not None:
        return direct

    # Substring preset ID match
    norm = re.sub(r"[^a-z0-9]+", "_", clean).strip("_")
    for pid in PRESET_ORDER:
        if pid in norm:
            return SHADER_LIBRARY[pid]
    for alias, target in PRESET_ALIASES.items():
        if alias in norm:
            return SHADER_LIBRARY[target]

    # Tokenized keyword scoring
    tokens = set(re.findall(r"[a-z0-9]+", clean))
    best_score = 0
    tied: list[str] = []
    for pid in PRESET_ORDER:
        preset = SHADER_LIBRARY[pid]
        score = 0
        for kw in preset.keywords:
            if kw in tokens:
                score += 3
            elif kw in clean:
                score += 2
        if score > best_score:
            best_score = score
            tied = [pid]
        elif score == best_score and score > 0:
            tied.append(pid)

    if tied:
        chosen = tied[abs(int(seed)) % len(tied)]
        return SHADER_LIBRARY[chosen]

    return SHADER_LIBRARY[PRESET_ORDER[abs(int(seed)) % len(PRESET_ORDER)]]


def get_preset_source(preset_id: str, target_lang: str = "glsl_webgl2") -> str:
    preset = get_preset(preset_id)
    if preset is None:
        raise KeyError(f"Unknown shader preset: {preset_id!r}")
    if target_lang == "three_tsl":
        return preset.three_tsl
    return preset.glsl_webgl2
