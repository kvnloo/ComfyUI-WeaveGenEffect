"""ComfyUI-WeaveGenEffect: ComfyUI V3 Schema + Nodes 2.0 inline LLM-to-GLSL/TSL shader node."""

from .comfy_v3_compat import USING_COMFY_V3_NATIVE, ComfyExtension, io, unwrap_node_output
from .llm_compiler import PROVIDERS, CompileResult, compile_shader
from .nodes import (
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
    V3_NODES,
    WeaveGenEffectCompile,
    WeaveGenEffectExtension,
    WeaveGenEffectRender,
    comfy_entrypoint,
)
from .renderer import RenderResult, moderngl_available, render_shader
from .shader_library import PRESET_ORDER, SHADER_LIBRARY, get_preset, get_preset_source, list_presets, select_offline_preset
from .shader_validator import ShaderValidationError, parse_param_annotations, resolve_param_values, validate_shader

WEB_DIRECTORY = "./web/js"

__all__ = [
    "USING_COMFY_V3_NATIVE",
    "ComfyExtension",
    "io",
    "unwrap_node_output",
    "PROVIDERS",
    "CompileResult",
    "compile_shader",
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "V3_NODES",
    "WeaveGenEffectCompile",
    "WeaveGenEffectExtension",
    "WeaveGenEffectRender",
    "comfy_entrypoint",
    "RenderResult",
    "moderngl_available",
    "render_shader",
    "PRESET_ORDER",
    "SHADER_LIBRARY",
    "get_preset",
    "get_preset_source",
    "list_presets",
    "select_offline_preset",
    "ShaderValidationError",
    "parse_param_annotations",
    "resolve_param_values",
    "validate_shader",
    "WEB_DIRECTORY",
]
