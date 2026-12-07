"""ComfyUI V3 Schema nodes for Weave Gen Effect (`WeaveGenEffectCompile` & `WeaveGenEffectRender`)."""

from __future__ import annotations

import json
from typing import Any

from .comfy_v3_compat import ComfyExtension, build_v1_compat_mappings, io
from .llm_compiler import PROVIDERS, compile_shader
from .renderer import render_shader
from .shader_validator import VALID_TARGET_LANGS


class WeaveGenEffectCompile(io.ComfyNode):
    """Compile or select a validated GLSL/TSL shader + `@param` manifest + AST safety report."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WeaveGenEffectCompile",
            display_name="Weave Gen Effect Compile",
            category="Weave/GenEffect",
            description=(
                "Compiles a natural-language visual effect prompt into a validated "
                "GLSL WebGL2 or Three.js TSL shader with typed @param UI metadata "
                "and structured AST/safety diagnostics."
            ),
            inputs=[
                io.String.Input(
                    "prompt",
                    default="chromatic fluted glass refraction",
                    multiline=True,
                    tooltip="Natural-language effect description or preset name.",
                ),
                io.Combo.Input(
                    "target_lang",
                    options=list(VALID_TARGET_LANGS),
                    default="glsl_webgl2",
                    tooltip="Target shading language: WebGL2 GLSL ES 3.00 or Three.js TSL.",
                ),
                io.Combo.Input(
                    "provider",
                    options=list(PROVIDERS),
                    default="offline_library",
                    tooltip="Offline curated shader craft library or LLM provider backend.",
                ),
                io.Int.Input(
                    "seed",
                    default=0,
                    min=0,
                    max=2_147_483_647,
                    step=1,
                    tooltip="Deterministic preset tie-breaker / LLM sampling seed.",
                ),
                io.String.Input(
                    "existing_shader_code",
                    default="",
                    multiline=True,
                    optional=True,
                    tooltip="Optional existing shader to validate or iteratively refine.",
                ),
            ],
            outputs=[
                io.String.Output("shader_code", display_name="shader_code"),
                io.String.Output("params_json", display_name="params_json"),
                io.String.Output("validation_json", display_name="validation_json"),
            ],
            search_aliases=["gen effect", "shader", "glsl", "tsl", "weave", "llm shader"],
        )

    @classmethod
    def execute(
        cls,
        prompt: str,
        target_lang: str = "glsl_webgl2",
        provider: str = "offline_library",
        seed: int = 0,
        existing_shader_code: str = "",
    ) -> io.NodeOutput:
        result = compile_shader(
            prompt=prompt,
            target_lang=target_lang,
            provider=provider,
            existing_shader_code=existing_shader_code or "",
            seed=int(seed),
        )
        return io.NodeOutput(
            result.shader_code,
            result.params_json,
            result.validation_json,
            ui={
                "shader_code": [result.shader_code],
                "params_json": [result.params_json],
                "validation_json": [result.validation_json],
                "target_lang": [result.target_lang],
                "preset_id": [result.preset_id or ""],
            },
        )


class WeaveGenEffectRender(io.ComfyNode):
    """Execute a validated GLSL WebGL2 shader deterministically on GPU (ModernGL) or CPU (NumPy)."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WeaveGenEffectRender",
            display_name="Weave Gen Effect Render",
            category="Weave/GenEffect",
            description=(
                "Validates and renders a GLSL WebGL2 shader against an input image batch "
                "using hardware OpenGL (ModernGL) with deterministic NumPy fallback."
            ),
            inputs=[
                io.Image.Input("image", tooltip="Input image batch [B, H, W, C] in float32 [0..1]."),
                io.String.Input(
                    "shader_code",
                    default="",
                    multiline=True,
                    tooltip="Validated GLSL WebGL2 shader source (`mainImage` entrypoint).",
                ),
                io.String.Input(
                    "params_json",
                    default="[]",
                    multiline=True,
                    tooltip="Extracted JSON parameter manifest from WeaveGenEffectCompile.",
                ),
                io.String.Input(
                    "overrides_json",
                    default="{}",
                    multiline=True,
                    tooltip="JSON object mapping `@param` uniform names to live slider/color/toggle values.",
                ),
                io.Float.Input(
                    "time_sec",
                    default=0.0,
                    min=0.0,
                    max=3600.0,
                    step=0.01,
                    tooltip="Animation timeline position bound to `u_time` (seconds).",
                ),
                io.Int.Input(
                    "output_width",
                    default=0,
                    min=0,
                    max=8192,
                    step=1,
                    tooltip="Output width in pixels (0 inherits input image width).",
                ),
                io.Int.Input(
                    "output_height",
                    default=0,
                    min=0,
                    max=8192,
                    step=1,
                    tooltip="Output height in pixels (0 inherits input image height).",
                ),
            ],
            outputs=[
                io.Image.Output("IMAGE", display_name="image"),
            ],
            search_aliases=["render shader", "glsl render", "weave render", "gen effect render"],
        )

    @classmethod
    def execute(
        cls,
        image: Any,
        shader_code: str,
        params_json: str = "[]",
        overrides_json: str = "{}",
        time_sec: float = 0.0,
        output_width: int = 0,
        output_height: int = 0,
    ) -> io.NodeOutput:
        rendered = render_shader(
            image=image,
            shader_code=shader_code,
            params_json=params_json,
            overrides_json=overrides_json,
            time_sec=float(time_sec),
            output_width=int(output_width),
            output_height=int(output_height),
            backend="auto",
        )
        return io.NodeOutput(
            rendered.image,
            ui={
                "render_backend": [rendered.backend],
                "shader_code": [shader_code],
                "params_json": [params_json],
                "resolved_params": [json.dumps(rendered.resolved_params)],
                "dimensions": [{"width": rendered.width, "height": rendered.height}],
            },
        )


V3_NODES: list[type[io.ComfyNode]] = [WeaveGenEffectCompile, WeaveGenEffectRender]


class WeaveGenEffectExtension(ComfyExtension):
    """ComfyUI V3 extension entrypoint exposing all Weave Gen Effect nodes."""

    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return list(V3_NODES)


async def comfy_entrypoint() -> ComfyExtension:
    """Async V3 entrypoint discovered by ComfyUI."""
    return WeaveGenEffectExtension()


NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS = build_v1_compat_mappings(V3_NODES)
