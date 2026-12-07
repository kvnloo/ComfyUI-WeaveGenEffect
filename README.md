# ComfyUI-WeaveGenEffect

**Inline LLM → GLSL / Three.js TSL Shader Effects ("Gen Effect") for ComfyUI V3 Schema + Nodes 2.0.**

![Live Shader Visual Proof](artifacts/weave_effects_proof.png)

## What It Brings to ComfyUI

1. **ComfyUI V3 Schema Backend + V1 Compatibility (`comfyui_weave_gen_effect/`)**
   - Genuine `comfy_api.latest` (`io.ComfyNode`, `io.Schema`, `io.NodeOutput`, `ComfyExtension`, async `comfy_entrypoint`) with a faithful standalone fallback shim + auto-derived V1 `NODE_CLASS_MAPPINGS` / `NODE_DISPLAY_NAME_MAPPINGS`.
   - **`WeaveGenEffectCompile`**: Compiles natural-language prompts into validated `glsl_webgl2` or `three_tsl` shaders with extracted `params_json` UI manifest and structured AST/safety `validation_json`.
     - Ships with **6 curated Figma-Weave-grade offline presets**:
       - `chromatic_glass_refract` — Fluted architectural prism glass with Cauchy spectral dispersion
       - `anomorphic_bloom_grade` — 33-tap cinema anamorphic lens streak flare & teal/orange split-tone
       - `crt_phosphor_scanline` — Sony PVM Trinitron CRT curvature, aperture grille phosphors & scanlines
       - `halftone_risograph_print` — Tactile 3-ink rotated halftone Risograph stencil print on archival paper
       - `liquid_metal_iridescence` — Flowing bismuth-chrome relief with thin-film optical interference
       - `cinematic_film_halation` — 35mm CineStill/Kodak crimson anti-halation backing glow & grain
     - Pluggable LLM providers (`offline_library`, `openai_compat`, `anthropic_compat`, `gemini_compat`) with an automatic **compile-and-repair loop** that feeds exact validator diagnostics back to the model on retry.
   - **`WeaveGenEffectRender`**: Validates and deterministically renders GLSL shaders onto ComfyUI `[B, H, W, C]` image batches using real hardware GPU OpenGL (**ModernGL**, auto-adapting WebGL2 GLSL 300 es → OpenGL 330 core) with a pure vectorized **NumPy** fallback for headless CI.

2. **Strict Static Safety Validator (`shader_validator.py` & `web/js/param_parser.js`)**
   - Shared `@param` metadata specification (verified 100% parity across Python & JS):
     ```glsl
     // @param u_refraction float default=0.55 min=0.0 max=1.5 step=0.01 label="Refraction"
     // @param u_rings int default=3 min=1 max=4 step=1 label="Scatter Rings"
     // @param u_light_dir vec2 default=0.65,0.75 min=-1.0 max=1.0 step=0.05 label="Studio Key Light"
     // @param u_tint color default=#cce8ff label="Glass Tint"
     // @param u_animate bool default=true label="Animate Shimmer"
     ```
   - Rejects unbounded loops (`while`, `do-while`, `for(;;)`, non-converging / dynamic loop bounds), excessive loop budgets (`> 256` single / `> 4096` nested), missing `mainImage`/`u_tex`, uniform mismatches, direct recursion, `discard` abuse, and JS/DOM/network escapes (`eval`, `Function`, `fetch`, `window`, `document`, `process`, dynamic `import()`) in TSL mode.

3. **ComfyUI Nodes 2.0 Frontend (`web/js/`) & Standalone Workbench (`web/demo.html`)**
   - Registers `app.registerExtension({ name: "Weave.GenEffect", ... })` hooking `WeaveGenEffectCompile` and `WeaveGenEffectRender`.
   - Dynamically creates, updates, and removes Nodes 2.0 sliders, color pickers, toggles, and multi-axis vector controls straight from `// @param` annotations.
   - Real-time **60 fps WebGL2 canvas preview** inside the node with drag-to-scrub `u_time`, live uniform binding, and structured error/warning badge display.
   - Open `web/demo.html` over any local static HTTP server (`python3 -m http.server 8123 -d web`) for an interactive standalone WebGL2 shader workbench with before/after split-wipe comparison and live GLSL editing.

## Quickstart & Testing

```bash
# Install into ComfyUI/custom_nodes/ComfyUI-WeaveGenEffect
pip install numpy pillow moderngl

# Run Python tests (GPU ModernGL + NumPy fallback)
pytest -v

# Run JS parser & cross-language parity tests
node --test tests/test_param_parser.mjs

# Regenerate visual proof contact sheet
python scripts/generate_proof.py
```

## Environment Variables for Remote LLM Providers

- `openai_compat`: `OPENAI_API_KEY` (optional for local `OPENAI_BASE_URL`), `OPENAI_BASE_URL`, `WEAVE_OPENAI_MODEL`
- `anthropic_compat`: `ANTHROPIC_API_KEY`, `WEAVE_ANTHROPIC_MODEL`
- `gemini_compat`: `GEMINI_API_KEY`, `WEAVE_GEMINI_MODEL`
