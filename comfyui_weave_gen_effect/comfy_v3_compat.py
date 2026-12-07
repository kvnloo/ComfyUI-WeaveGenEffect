"""ComfyUI V3 API compatibility layer with standalone fallback shim & V1 adapter.

When running inside ComfyUI (>= V3 schema support), this module re-exports the
genuine `comfy_api.latest` (`ComfyExtension`, `io`). When running standalone
(tests, CLI, headless tooling, or older ComfyUI), it provides a faithful V3
schema shim and automatically generates V1 `NODE_CLASS_MAPPINGS` and
`NODE_DISPLAY_NAME_MAPPINGS` from the same V3 `define_schema()` definitions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterator, Sequence

try:
    from comfy_api.latest import ComfyExtension, io  # type: ignore[import-not-found]

    USING_COMFY_V3_NATIVE = True
except ImportError:
    USING_COMFY_V3_NATIVE = False

    @dataclass
    class _InputSpec:
        id: str
        io_type: str
        default: Any = None
        optional: bool = False
        tooltip: str | None = None
        display_name: str | None = None
        min: int | float | None = None
        max: int | float | None = None
        step: int | float | None = None
        multiline: bool | None = None
        options: list[str] | None = None
        extra: dict[str, Any] = field(default_factory=dict)

        def to_v1_tuple(self) -> tuple[Any, dict[str, Any]]:
            opts: dict[str, Any] = {}
            if self.default is not None:
                opts["default"] = self.default
            if self.min is not None:
                opts["min"] = self.min
            if self.max is not None:
                opts["max"] = self.max
            if self.step is not None:
                opts["step"] = self.step
            if self.multiline is not None:
                opts["multiline"] = self.multiline
            if self.tooltip:
                opts["tooltip"] = self.tooltip
            opts.update(self.extra)
            if self.io_type == "COMBO":
                return (list(self.options or []), opts)
            return (self.io_type, opts)

    @dataclass
    class _OutputSpec:
        io_type: str
        id: str | None = None
        display_name: str | None = None
        tooltip: str | None = None
        is_output_list: bool = False

        @property
        def name(self) -> str:
            return self.display_name or self.id or self.io_type

    class _BaseType:
        IO_TYPE: str = "ANY"

        @classmethod
        def Input(
            cls,
            id: str,
            *,
            display_name: str | None = None,
            optional: bool = False,
            tooltip: str | None = None,
            default: Any = None,
            min: int | float | None = None,
            max: int | float | None = None,
            step: int | float | None = None,
            multiline: bool | None = None,
            options: Sequence[str] | None = None,
            **extra: Any,
        ) -> _InputSpec:
            return _InputSpec(
                id=id,
                io_type=cls.IO_TYPE,
                default=default,
                optional=optional,
                tooltip=tooltip,
                display_name=display_name,
                min=min,
                max=max,
                step=step,
                multiline=multiline,
                options=list(options) if options is not None else None,
                extra=extra,
            )

        @classmethod
        def Output(
            cls,
            id: str | None = None,
            *,
            display_name: str | None = None,
            tooltip: str | None = None,
            is_output_list: bool = False,
        ) -> _OutputSpec:
            return _OutputSpec(
                io_type=cls.IO_TYPE,
                id=id,
                display_name=display_name,
                tooltip=tooltip,
                is_output_list=is_output_list,
            )

    class _ImageType(_BaseType):
        IO_TYPE = "IMAGE"

    class _StringType(_BaseType):
        IO_TYPE = "STRING"

    class _ComboType(_BaseType):
        IO_TYPE = "COMBO"

        @classmethod
        def Input(
            cls,
            id: str,
            options: Sequence[str] = (),
            *,
            default: str | None = None,
            display_name: str | None = None,
            optional: bool = False,
            tooltip: str | None = None,
            **extra: Any,
        ) -> _InputSpec:
            opt_list = list(options)
            resolved_default = default if default is not None else (opt_list[0] if opt_list else "")
            return _InputSpec(
                id=id,
                io_type=cls.IO_TYPE,
                default=resolved_default,
                optional=optional,
                tooltip=tooltip,
                display_name=display_name,
                options=opt_list,
                extra=extra,
            )

    class _FloatType(_BaseType):
        IO_TYPE = "FLOAT"

    class _IntType(_BaseType):
        IO_TYPE = "INT"

    class _BooleanType(_BaseType):
        IO_TYPE = "BOOLEAN"

    @dataclass
    class _Schema:
        node_id: str
        display_name: str = ""
        category: str = "Weave"
        description: str = ""
        inputs: list[_InputSpec] = field(default_factory=list)
        outputs: list[_OutputSpec] = field(default_factory=list)
        is_output_node: bool = False
        search_aliases: list[str] = field(default_factory=list)

    class _NodeOutput:
        """Return wrapper mirroring ComfyUI V3 `io.NodeOutput`."""

        def __init__(self, *args: Any, ui: dict[str, Any] | None = None) -> None:
            self.args: tuple[Any, ...] = tuple(args)
            self.ui: dict[str, Any] | None = ui

        @property
        def result(self) -> tuple[Any, ...]:
            return self.args

        def __len__(self) -> int:
            return len(self.args)

        def __getitem__(self, idx: int) -> Any:
            return self.args[idx]

        def __iter__(self) -> Iterator[Any]:
            return iter(self.args)

        def __repr__(self) -> str:
            return f"NodeOutput(args={self.args!r}, ui={self.ui!r})"

    class _ComfyNode:
        """Standalone V3 ComfyNode base class."""

        @classmethod
        def define_schema(cls) -> _Schema:
            raise NotImplementedError("Subclasses must implement define_schema()")

        @classmethod
        def execute(cls, **kwargs: Any) -> _NodeOutput:
            raise NotImplementedError("Subclasses must implement execute()")

    class io:  # noqa: N801 - matches `comfy_api.latest.io` namespace
        ComfyNode = _ComfyNode
        Schema = _Schema
        NodeOutput = _NodeOutput
        Image = _ImageType
        String = _StringType
        Combo = _ComboType
        Float = _FloatType
        Int = _IntType
        Boolean = _BooleanType
        InputSpec = _InputSpec
        OutputSpec = _OutputSpec

    class ComfyExtension:
        """Standalone V3 ComfyExtension base class."""

        async def get_node_list(self) -> list[type[io.ComfyNode]]:
            return []


def unwrap_node_output(output: Any) -> tuple[tuple[Any, ...], dict[str, Any] | None]:
    """Extract `(result_tuple, ui_dict)` from either native or shimmed `io.NodeOutput`."""
    if hasattr(output, "args"):
        return tuple(output.args), getattr(output, "ui", None)
    if hasattr(output, "result") and isinstance(getattr(output, "result"), tuple):
        return output.result, getattr(output, "ui", None)
    if isinstance(output, tuple):
        return output, None
    return (output,), None


def _input_spec_to_v1(spec: Any) -> tuple[str, bool, tuple[Any, dict[str, Any]]]:
    """Convert either a shimmed or native V3 input spec into V1 INPUT_TYPES entry."""
    if hasattr(spec, "to_v1_tuple"):
        return spec.id, bool(spec.optional), spec.to_v1_tuple()

    # Best-effort bridge if native comfy_api.latest Input object is inspected
    spec_id = getattr(spec, "id", getattr(spec, "name", "input"))
    optional = bool(getattr(spec, "optional", False))
    io_type = getattr(spec, "io_type", "STRING")
    opts: dict[str, Any] = {}
    for attr in ("default", "min", "max", "step", "multiline", "tooltip"):
        val = getattr(spec, attr, None)
        if val is not None:
            opts[attr] = val
    options = getattr(spec, "options", None)
    if options is not None:
        return spec_id, optional, (list(options), opts)
    return spec_id, optional, (str(io_type), opts)


def _output_spec_to_v1(spec: Any) -> tuple[str, str]:
    io_type = str(getattr(spec, "io_type", "STRING"))
    name = (
        getattr(spec, "display_name", None)
        or getattr(spec, "id", None)
        or getattr(spec, "name", None)
        or io_type
    )
    return io_type, str(name)


def build_v1_compat_mappings(
    node_classes: Sequence[type[Any]],
) -> tuple[dict[str, type[Any]], dict[str, str]]:
    """Derive V1 `NODE_CLASS_MAPPINGS` and `NODE_DISPLAY_NAME_MAPPINGS` from V3 nodes."""
    class_mappings: dict[str, type[Any]] = {}
    display_mappings: dict[str, str] = {}

    for v3_cls in node_classes:
        schema = v3_cls.define_schema()
        node_id = schema.node_id
        display_name = schema.display_name or node_id

        required: dict[str, Any] = {}
        optional: dict[str, Any] = {}
        for inp in getattr(schema, "inputs", []):
            inp_id, is_opt, entry = _input_spec_to_v1(inp)
            if is_opt:
                optional[inp_id] = entry
            else:
                required[inp_id] = entry

        return_types: list[str] = []
        return_names: list[str] = []
        for out in getattr(schema, "outputs", []):
            out_type, out_name = _output_spec_to_v1(out)
            return_types.append(out_type)
            return_names.append(out_name)

        def _make_wrapper(
            target_cls: type[Any],
            req_dict: dict[str, Any],
            opt_dict: dict[str, Any],
            ret_types: tuple[str, ...],
            ret_names: tuple[str, ...],
            category: str,
            description: str,
            is_output: bool,
        ) -> type[Any]:
            class V1CompatNode:
                RETURN_TYPES = ret_types
                RETURN_NAMES = ret_names
                FUNCTION = "run"
                CATEGORY = category
                DESCRIPTION = description
                OUTPUT_NODE = is_output
                V3_NODE_CLASS = target_cls

                @classmethod
                def INPUT_TYPES(cls) -> dict[str, dict[str, Any]]:
                    mapping: dict[str, dict[str, Any]] = {"required": dict(req_dict)}
                    if opt_dict:
                        mapping["optional"] = dict(opt_dict)
                    return mapping

                def run(self, **kwargs: Any) -> Any:
                    node_out = target_cls.execute(**kwargs)
                    result_tuple, ui_payload = unwrap_node_output(node_out)
                    if ui_payload is not None:
                        return {"ui": ui_payload, "result": result_tuple}
                    return result_tuple

            V1CompatNode.__name__ = f"{target_cls.__name__}V1Compat"
            V1CompatNode.__qualname__ = V1CompatNode.__name__
            return V1CompatNode

        wrapper_cls = _make_wrapper(
            v3_cls,
            required,
            optional,
            tuple(return_types),
            tuple(return_names),
            getattr(schema, "category", "Weave"),
            getattr(schema, "description", ""),
            bool(getattr(schema, "is_output_node", False)),
        )
        class_mappings[node_id] = wrapper_cls
        display_mappings[node_id] = display_name

    return class_mappings, display_mappings
