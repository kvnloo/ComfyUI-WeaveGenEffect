"""Root ComfyUI custom-node entrypoint for ComfyUI-WeaveGenEffect.

Exposes:
- ComfyUI V3 entrypoint: `comfy_entrypoint` -> `WeaveGenEffectExtension`
- ComfyUI V1 compatibility: `NODE_CLASS_MAPPINGS`, `NODE_DISPLAY_NAME_MAPPINGS`
- ComfyUI Nodes 2.0 frontend directory: `WEB_DIRECTORY = "./web/js"`
"""

if __package__:
    from .comfyui_weave_gen_effect import (
        NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS,
        WeaveGenEffectCompile,
        WeaveGenEffectExtension,
        WeaveGenEffectRender,
        comfy_entrypoint,
    )
else:
    from comfyui_weave_gen_effect import (
        NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS,
        WeaveGenEffectCompile,
        WeaveGenEffectExtension,
        WeaveGenEffectRender,
        comfy_entrypoint,
    )

WEB_DIRECTORY = "./web/js"

__all__ = [
    "comfy_entrypoint",
    "WeaveGenEffectExtension",
    "WeaveGenEffectCompile",
    "WeaveGenEffectRender",
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "WEB_DIRECTORY",
]
