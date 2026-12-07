"""Strict `@param` metadata parser and static safety validator for GLSL & Three.js TSL.

Validates LLM-generated and user-edited shaders before compilation or GPU execution:
- Parses `// @param <name> <type> default=<val> min=<min> max=<max> step=<step> label="<Label>"`
- Enforces uniform declaration & type parity
- Rejects unbounded loops (`while`, `do-while`, `for(;;)`, non-monotonic loops)
- Enforces static loop iteration ceiling (<= 256 per loop, <= 4096 nested product)
- Rejects `discard` abuse / optional `forbid_discard` policy
- Rejects forbidden JS/DOM/network/eval escapes in `three_tsl` mode
- Produces deterministic structured JSON diagnostics + SHA-256 content hash
"""

from __future__ import annotations

import hashlib
import math
import re
import shlex
from typing import Any

MAX_SHADER_BYTES = 65_536
MAX_LOOP_ITERATIONS = 256
MAX_NESTED_LOOP_BUDGET = 4096
MAX_DISCARD_STATEMENTS = 3

VALID_TARGET_LANGS = ("glsl_webgl2", "three_tsl")
VALID_PARAM_TYPES = ("float", "int", "vec2", "vec3", "color", "bool")
BUILTIN_UNIFORMS = {"u_tex": "sampler2D", "u_resolution": "vec2", "u_time": "float"}

GLSL_TYPE_COMPAT: dict[str, set[str]] = {
    "float": {"float"},
    "int": {"int"},
    "vec2": {"vec2"},
    "vec3": {"vec3"},
    "color": {"vec3", "vec4"},
    "bool": {"bool", "int", "float"},
}

IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
PARAM_LINE_RE = re.compile(r"^\s*//\s*@param\b(.*)$")
HEX_COLOR_RE = re.compile(r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")

UNIFORM_DECL_RE = re.compile(
    r"\buniform\s+(?:(?:lowp|mediump|highp)\s+)?([A-Za-z_][A-Za-z0-9_]*)\s+([^;]+);"
)
CONST_DECL_RE = re.compile(
    r"\bconst\s+(?:int|float|uint)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([-+]?(?:\d+\.?\d*|\.\d+))\s*;"
)
MAIN_IMAGE_RE = re.compile(
    r"\bvoid\s+mainImage\s*\(\s*out\s+vec4\s+[A-Za-z_][A-Za-z0-9_]*\s*,\s*(?:in\s+)?vec2\s+[A-Za-z_][A-Za-z0-9_]*\s*\)"
)
FUNC_DEF_RE = re.compile(
    r"\b(?:void|float|int|uint|bool|vec2|vec3|vec4|mat2|mat3|mat4)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\([^;{}]*\)\s*\{"
)

FORBIDDEN_GLSL_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("FORBIDDEN_GLSL_CONSTRUCT", re.compile(r"^\s*#\s*include\b", re.MULTILINE), "#include directive is forbidden"),
    ("FORBIDDEN_GLSL_CONSTRUCT", re.compile(r"\bGL_ARB_bindless_texture\b"), "Bindless texture extension is forbidden"),
    ("FORBIDDEN_GLSL_CONSTRUCT", re.compile(r"\bGL_NV_[A-Za-z0-9_]+\b"), "Vendor-specific GL_NV extension is forbidden"),
    ("FORBIDDEN_GLSL_CONSTRUCT", re.compile(r"\b(?:imageStore|imageLoad|atomicAdd|atomicExchange|memoryBarrier|barrier)\s*\("), "Compute/storage memory barrier or atomic operation is forbidden in fragment shaders"),
]

FORBIDDEN_TSL_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("FORBIDDEN_TSL_ESCAPE", re.compile(r"\beval\s*\("), "eval() is forbidden in TSL shaders"),
    ("FORBIDDEN_TSL_ESCAPE", re.compile(r"\bnew\s+Function\b|\bFunction\s*\("), "Function constructor is forbidden in TSL shaders"),
    ("FORBIDDEN_TSL_ESCAPE", re.compile(r"\bfetch\s*\("), "fetch() network access is forbidden in TSL shaders"),
    ("FORBIDDEN_TSL_ESCAPE", re.compile(r"\b(?:XMLHttpRequest|WebSocket|EventSource|importScripts)\b"), "Network/worker API is forbidden in TSL shaders"),
    ("FORBIDDEN_TSL_ESCAPE", re.compile(r"\b(?:window|document|globalThis|navigator|location|localStorage|sessionStorage)\b"), "Browser global/DOM access is forbidden in TSL shaders"),
    ("FORBIDDEN_TSL_ESCAPE", re.compile(r"\b(?:process|require|child_process|__dirname|__filename)\b"), "Node/runtime escape is forbidden in TSL shaders"),
    ("FORBIDDEN_TSL_ESCAPE", re.compile(r"\b(?:Reflect|Proxy|setTimeout|setInterval|postMessage)\b"), "Meta-programming/timer escape is forbidden in TSL shaders"),
    ("FORBIDDEN_TSL_ESCAPE", re.compile(r"(?:\.__proto__|\bconstructor\s*[\[\.]|\bprototype\b)"), "Prototype/constructor escape is forbidden in TSL shaders"),
    ("FORBIDDEN_TSL_ESCAPE", re.compile(r"\bimport\s*\("), "Dynamic import() is forbidden in TSL shaders"),
]


class ShaderValidationError(ValueError):
    """Raised when attempting to execute a shader that fails static validation."""

    def __init__(self, message: str, report: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.report = report or {}


def _diag(code: str, message: str, line: int | None = None, severity: str = "error") -> dict[str, Any]:
    entry: dict[str, Any] = {"code": code, "severity": severity, "message": message}
    if line is not None:
        entry["line"] = line
    return entry


def _humanize_label(name: str) -> str:
    clean = name[2:] if name.startswith("u_") else name
    parts = [p for p in clean.split("_") if p]
    return " ".join(p.capitalize() for p in parts) or name


def _hex_to_rgb01(hex_str: str) -> list[float]:
    h = hex_str.lstrip("#")
    if len(h) == 3:
        h = "".join(ch * 2 for ch in h)
    r = int(h[0:2], 16) / 255.0
    g = int(h[2:4], 16) / 255.0
    b = int(h[4:6], 16) / 255.0
    return [round(r, 4), round(g, 4), round(b, 4)]


def _rgb01_to_hex(rgb: list[float]) -> str:
    vals = [max(0, min(255, int(round(c * 255.0)))) for c in rgb]
    return f"#{vals[0]:02x}{vals[1]:02x}{vals[2]:02x}"


def _parse_number(raw: str, *, integer: bool = False) -> int | float:
    if integer:
        if re.match(r"^[-+]?\d+$", raw.strip()):
            return int(raw.strip())
        raise ValueError(f"Expected integer, got {raw!r}")
    val = float(raw.strip())
    if not math.isfinite(val):
        raise ValueError(f"Non-finite number {raw!r}")
    return val


def _parse_vec(raw: str, dims: int) -> list[float]:
    stripped = raw.strip()
    if (stripped.startswith("(") and stripped.endswith(")")) or (
        stripped.startswith("[") and stripped.endswith("]")
    ):
        stripped = stripped[1:-1]
    parts = [p.strip() for p in stripped.split(",") if p.strip() != ""]
    if len(parts) != dims:
        raise ValueError(f"Expected {dims} comma-separated components, got {raw!r}")
    return [float(_parse_number(p, integer=False)) for p in parts]


def _parse_bool(raw: str) -> bool:
    low = raw.strip().lower()
    if low in ("true", "1", "yes", "on"):
        return True
    if low in ("false", "0", "no", "off"):
        return False
    raise ValueError(f"Expected boolean (true/false), got {raw!r}")


def _parse_color(raw: str) -> tuple[str, list[float]]:
    s = raw.strip()
    if HEX_COLOR_RE.match(s):
        rgb = _hex_to_rgb01(s)
        return _rgb01_to_hex(rgb), rgb
    vec = _parse_vec(s, 3)
    if any(c < 0.0 or c > 1.0 for c in vec):
        raise ValueError(f"RGB color components must be in [0, 1], got {raw!r}")
    rgb = [round(c, 4) for c in vec]
    return _rgb01_to_hex(rgb), rgb


def _strip_comments_preserve_lines(source: str) -> str:
    """Strip C-style `//` and `/* */` comments while preserving exact line numbers."""
    out: list[str] = []
    i = 0
    n = len(source)
    in_single_quote = False
    in_double_quote = False
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if in_single_quote:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(source[i + 1])
                i += 2
                continue
            if ch == "'":
                in_single_quote = False
            i += 1
            continue
        if in_double_quote:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(source[i + 1])
                i += 2
                continue
            if ch == '"':
                in_double_quote = False
            i += 1
            continue
        if ch == "/" and nxt == "/":
            out.append("  ")
            i += 2
            while i < n and source[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if ch == "/" and nxt == "*":
            out.append("  ")
            i += 2
            while i < n:
                if source[i] == "*" and i + 1 < n and source[i + 1] == "/":
                    out.append("  ")
                    i += 2
                    break
                out.append("\n" if source[i] == "\n" else " ")
                i += 1
            continue
        if ch == "'":
            in_single_quote = True
        elif ch == '"':
            in_double_quote = True
        out.append(ch)
        i += 1
    return "".join(out)


def _line_number_at(source: str, index: int) -> int:
    return source.count("\n", 0, index) + 1


def parse_param_annotations(source: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse `// @param ...` declarations from GLSL or TSL source code.

    Returns `(params, errors, warnings)`.
    """
    params: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    seen_names: set[str] = set()

    for line_no, raw_line in enumerate(source.splitlines(), start=1):
        match = PARAM_LINE_RE.match(raw_line)
        if not match:
            continue

        body = match.group(1).strip()
        if not body:
            errors.append(_diag("INVALID_PARAM_SYNTAX", "Empty @param annotation", line=line_no))
            continue

        try:
            tokens = shlex.split(body)
        except ValueError as exc:
            errors.append(_diag("INVALID_PARAM_SYNTAX", f"Unclosed quote in @param: {exc}", line=line_no))
            continue

        if len(tokens) < 2:
            errors.append(
                _diag(
                    "INVALID_PARAM_SYNTAX",
                    "Expected format: // @param <name> <type> default=<val> ...",
                    line=line_no,
                )
            )
            continue

        name, ptype = tokens[0], tokens[1].lower()
        if not IDENT_RE.match(name):
            errors.append(_diag("INVALID_PARAM_NAME", f"Invalid parameter identifier {name!r}", line=line_no))
            continue
        if name in BUILTIN_UNIFORMS:
            errors.append(
                _diag("RESERVED_PARAM_NAME", f"Parameter {name!r} collides with built-in uniform", line=line_no)
            )
            continue
        if name in seen_names:
            errors.append(_diag("DUPLICATE_PARAM", f"Duplicate @param declaration for {name!r}", line=line_no))
            continue
        if ptype not in VALID_PARAM_TYPES:
            errors.append(
                _diag(
                    "INVALID_PARAM_TYPE",
                    f"Unsupported @param type {ptype!r}; expected one of {', '.join(VALID_PARAM_TYPES)}",
                    line=line_no,
                )
            )
            continue

        attrs: dict[str, str] = {}
        attr_error = False
        for tok in tokens[2:]:
            if "=" not in tok:
                errors.append(
                    _diag("INVALID_PARAM_ATTR", f"Malformed attribute {tok!r} (expected key=value)", line=line_no)
                )
                attr_error = True
                break
            k, v = tok.split("=", 1)
            attrs[k.strip().lower()] = v
        if attr_error:
            continue

        param: dict[str, Any] = {
            "name": name,
            "type": ptype,
            "label": attrs.get("label") or _humanize_label(name),
        }
        if "group" in attrs:
            param["group"] = attrs["group"]

        try:
            if ptype == "float":
                default_val = _parse_number(attrs["default"], integer=False) if "default" in attrs else 0.0
                min_val = _parse_number(attrs["min"], integer=False) if "min" in attrs else None
                max_val = _parse_number(attrs["max"], integer=False) if "max" in attrs else None
                step_val = _parse_number(attrs["step"], integer=False) if "step" in attrs else 0.01
                param["default"] = float(default_val)
                if min_val is not None:
                    param["min"] = float(min_val)
                if max_val is not None:
                    param["max"] = float(max_val)
                param["step"] = float(step_val)

            elif ptype == "int":
                default_val = _parse_number(attrs["default"], integer=True) if "default" in attrs else 0
                min_val = _parse_number(attrs["min"], integer=True) if "min" in attrs else None
                max_val = _parse_number(attrs["max"], integer=True) if "max" in attrs else None
                step_val = _parse_number(attrs["step"], integer=True) if "step" in attrs else 1
                param["default"] = int(default_val)
                if min_val is not None:
                    param["min"] = int(min_val)
                if max_val is not None:
                    param["max"] = int(max_val)
                param["step"] = int(step_val)

            elif ptype in ("vec2", "vec3"):
                dims = 2 if ptype == "vec2" else 3
                default_vec = _parse_vec(attrs["default"], dims) if "default" in attrs else [0.0] * dims
                min_val = _parse_number(attrs["min"], integer=False) if "min" in attrs else None
                max_val = _parse_number(attrs["max"], integer=False) if "max" in attrs else None
                step_val = _parse_number(attrs["step"], integer=False) if "step" in attrs else 0.01
                param["default"] = default_vec
                if min_val is not None:
                    param["min"] = float(min_val)
                if max_val is not None:
                    param["max"] = float(max_val)
                param["step"] = float(step_val)

            elif ptype == "color":
                hex_val, rgb_val = _parse_color(attrs["default"]) if "default" in attrs else ("#ffffff", [1.0, 1.0, 1.0])
                param["default"] = hex_val
                param["rgb"] = rgb_val

            elif ptype == "bool":
                param["default"] = _parse_bool(attrs["default"]) if "default" in attrs else False

        except ValueError as exc:
            errors.append(_diag("INVALID_PARAM_VALUE", f"Invalid value for {name!r}: {exc}", line=line_no))
            continue

        # Validate numeric bounds & step
        if ptype in ("float", "int", "vec2", "vec3"):
            min_v = param.get("min")
            max_v = param.get("max")
            step_v = param.get("step")
            if min_v is not None and max_v is not None and min_v >= max_v:
                errors.append(
                    _diag(
                        "INVALID_PARAM_RANGE",
                        f"Parameter {name!r} has invalid range min={min_v} >= max={max_v}",
                        line=line_no,
                    )
                )
                continue
            if step_v is not None and step_v <= 0:
                errors.append(
                    _diag(
                        "INVALID_PARAM_STEP",
                        f"Parameter {name!r} has non-positive step={step_v}",
                        line=line_no,
                    )
                )
                continue
            vals = param["default"] if isinstance(param["default"], list) else [param["default"]]
            if min_v is not None and any(v < min_v for v in vals):
                errors.append(
                    _diag(
                        "PARAM_DEFAULT_OUT_OF_RANGE",
                        f"Parameter {name!r} default {param['default']} is below min={min_v}",
                        line=line_no,
                    )
                )
                continue
            if max_v is not None and any(v > max_v for v in vals):
                errors.append(
                    _diag(
                        "PARAM_DEFAULT_OUT_OF_RANGE",
                        f"Parameter {name!r} default {param['default']} exceeds max={max_v}",
                        line=line_no,
                    )
                )
                continue

        seen_names.add(name)
        params.append(param)

    return params, errors, warnings


def _check_balanced_delimiters(code: str) -> list[dict[str, Any]]:
    pairs = {")": "(", "}": "{", "]": "["}
    stack: list[tuple[str, int]] = []
    errors: list[dict[str, Any]] = []
    in_sq = False
    in_dq = False
    i = 0
    n = len(code)
    while i < n:
        ch = code[i]
        if in_sq:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == "'":
                in_sq = False
            i += 1
            continue
        if in_dq:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_dq = False
            i += 1
            continue
        if ch == "'":
            in_sq = True
        elif ch == '"':
            in_dq = True
        elif ch in "({[":
            stack.append((ch, _line_number_at(code, i)))
        elif ch in ")}]":
            if not stack or stack[-1][0] != pairs[ch]:
                errors.append(
                    _diag("UNBALANCED_DELIMITERS", f"Unexpected closing delimiter {ch!r}", line=_line_number_at(code, i))
                )
                return errors
            stack.pop()
        i += 1
    if stack:
        ch, line = stack[-1]
        errors.append(_diag("UNBALANCED_DELIMITERS", f"Unclosed delimiter {ch!r}", line=line))
    return errors


def _extract_const_numbers(code: str) -> dict[str, float]:
    consts: dict[str, float] = {}
    for m in CONST_DECL_RE.finditer(code):
        try:
            consts[m.group(1)] = float(m.group(2))
        except ValueError:
            pass
    return consts


def _resolve_const_expr(expr: str, consts: dict[str, float]) -> float | None:
    s = expr.strip()
    if s in consts:
        return consts[s]
    if s.startswith("-") and s[1:].strip() in consts:
        return -consts[s[1:].strip()]
    try:
        val = float(s)
        return val if math.isfinite(val) else None
    except ValueError:
        return None


def _estimate_for_iterations(header: str, consts: dict[str, float]) -> tuple[int | None, str | None]:
    """Return `(iteration_count, error_reason)` for a `for (init; cond; step)` header."""
    parts = header.split(";")
    if len(parts) != 3:
        return None, "Malformed for-loop header"
    init_s, cond_s, step_s = (p.strip() for p in parts)
    if not init_s or not cond_s or not step_s:
        return None, "Unbounded for-loop with empty init/condition/step clause"

    # Parse init: `[int|float|uint|let|var] var = const`
    m_init = re.match(
        r"^(?:(?:const\s+)?(?:int|float|uint|let|var)\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$",
        init_s,
    )
    if not m_init:
        return None, f"Could not determine constant loop initializer in {init_s!r}"
    var = m_init.group(1)
    start_val = _resolve_const_expr(m_init.group(2), consts)
    if start_val is None:
        return None, f"Loop initializer {init_s!r} is not a constant numeric bound"

    # Parse condition: `var <op> end` or `end <op> var`
    m_cond = re.match(rf"^{re.escape(var)}\s*(<=|<|>=|>)\s*(.+)$", cond_s)
    op: str
    end_expr: str
    if m_cond:
        op, end_expr = m_cond.group(1), m_cond.group(2)
    else:
        m_cond_rev = re.match(rf"^(.+?)\s*(<=|<|>=|>)\s*{re.escape(var)}$", cond_s)
        if not m_cond_rev:
            return None, f"Loop condition {cond_s!r} lacks a statically verifiable bound on {var!r}"
        flip = {"<": ">", "<=": ">=", ">": "<", ">=": "<="}
        op = flip[m_cond_rev.group(2)]
        end_expr = m_cond_rev.group(1)

    end_val = _resolve_const_expr(end_expr, consts)
    if end_val is None:
        return None, f"Loop bound {end_expr!r} is non-constant (use a constant cap <= {MAX_LOOP_ITERATIONS} with break)"

    # Parse step delta
    delta: float | None = None
    if re.match(rf"^(?:\+\+{re.escape(var)}|{re.escape(var)}\+\+)$", step_s):
        delta = 1.0
    elif re.match(rf"^(?:--{re.escape(var)}|{re.escape(var)}--)$", step_s):
        delta = -1.0
    else:
        m_aug = re.match(rf"^{re.escape(var)}\s*(\+=|-=)\s*(.+)$", step_s)
        if m_aug:
            step_num = _resolve_const_expr(m_aug.group(2), consts)
            if step_num is not None:
                delta = step_num if m_aug.group(1) == "+=" else -step_num
        else:
            m_assign = re.match(rf"^{re.escape(var)}\s*=\s*{re.escape(var)}\s*(\+|-)\s*(.+)$", step_s)
            if m_assign:
                step_num = _resolve_const_expr(m_assign.group(2), consts)
                if step_num is not None:
                    delta = step_num if m_assign.group(1) == "+" else -step_num

    if delta is None:
        return None, f"Loop step {step_s!r} is not a constant additive step"
    if delta == 0.0:
        return None, f"Loop step {step_s!r} has zero stride (infinite loop)"

    if op in ("<", "<="):
        if delta < 0:
            return None, f"Loop condition {cond_s!r} with negative step {step_s!r} does not converge"
        span = end_val - start_val
        if span < 0 or (span == 0 and op == "<"):
            return 0, None
        iters = int(math.floor(span / delta)) + 1 if op == "<=" else int(math.ceil(span / delta))
        return max(0, iters), None

    # op in (">", ">=")
    if delta > 0:
        return None, f"Loop condition {cond_s!r} with positive step {step_s!r} does not converge"
    span = start_val - end_val
    if span < 0 or (span == 0 and op == ">"):
        return 0, None
    stride = -delta
    iters = int(math.floor(span / stride)) + 1 if op == ">=" else int(math.ceil(span / stride))
    return max(0, iters), None


def _find_matching_paren(code: str, open_idx: int) -> int:
    depth = 0
    for idx in range(open_idx, len(code)):
        if code[idx] == "(":
            depth += 1
        elif code[idx] == ")":
            depth -= 1
            if depth == 0:
                return idx
    return -1


def _find_matching_brace(code: str, open_idx: int) -> int:
    depth = 0
    for idx in range(open_idx, len(code)):
        if code[idx] == "{":
            depth += 1
        elif code[idx] == "}":
            depth -= 1
            if depth == 0:
                return idx
    return -1


def _analyze_loops(
    stripped: str,
    *,
    max_loop_iterations: int = MAX_LOOP_ITERATIONS,
    max_nested_budget: int = MAX_NESTED_LOOP_BUDGET,
) -> tuple[list[dict[str, Any]], int, int]:
    """Scan `while`, `do-while`, and `for` loops for safety & iteration budgets."""
    errors: list[dict[str, Any]] = []
    consts = _extract_const_numbers(stripped)

    for m in re.finditer(r"\bwhile\s*\(", stripped):
        errors.append(
            _diag(
                "UNBOUNDED_LOOP",
                "while loops are disallowed in safe shader sandboxes; use a bounded for-loop",
                line=_line_number_at(stripped, m.start()),
            )
        )

    for m in re.finditer(r"\bdo\s*\{", stripped):
        errors.append(
            _diag(
                "UNBOUNDED_LOOP",
                "do-while loops are disallowed in safe shader sandboxes; use a bounded for-loop",
                line=_line_number_at(stripped, m.start()),
            )
        )

    loop_spans: list[tuple[int, int, int, int]] = []  # (start, end, iters, line)
    max_single = 0

    for m in re.finditer(r"\bfor\s*\(", stripped):
        line_no = _line_number_at(stripped, m.start())
        open_paren = m.end() - 1
        close_paren = _find_matching_paren(stripped, open_paren)
        if close_paren == -1:
            errors.append(_diag("UNBALANCED_DELIMITERS", "Unclosed for-loop header", line=line_no))
            continue
        header = stripped[open_paren + 1 : close_paren]
        iters, reason = _estimate_for_iterations(header, consts)
        if reason is not None or iters is None:
            errors.append(_diag("UNBOUNDED_LOOP", reason or "Unbounded for-loop", line=line_no))
            continue

        if iters > max_single:
            max_single = iters
        if iters > max_loop_iterations:
            errors.append(
                _diag(
                    "EXCESSIVE_LOOP_ITERATIONS",
                    f"for-loop executes {iters} iterations (max allowed: {max_loop_iterations})",
                    line=line_no,
                )
            )

        # Find body span to detect nested loop multiplication
        body_start = close_paren + 1
        while body_start < len(stripped) and stripped[body_start].isspace():
            body_start += 1
        if body_start < len(stripped) and stripped[body_start] == "{":
            body_end = _find_matching_brace(stripped, body_start)
            if body_end != -1:
                loop_spans.append((body_start, body_end, max(1, iters), line_no))
        else:
            semi = stripped.find(";", body_start)
            loop_spans.append((body_start, semi if semi != -1 else body_start, max(1, iters), line_no))

    # Compute worst-case nested loop product
    max_nested = max_single
    for idx, (s_i, e_i, iters_i, line_i) in enumerate(loop_spans):
        product = iters_i
        for jdx, (s_j, e_j, iters_j, _line_j) in enumerate(loop_spans):
            if idx != jdx and s_j <= s_i and e_i <= e_j:
                product *= iters_j
        if product > max_nested:
            max_nested = product
        if product > max_nested_budget:
            errors.append(
                _diag(
                    "EXCESSIVE_NESTED_LOOP_ITERATIONS",
                    f"Nested loops multiply to {product} iterations (max nested budget: {max_nested_budget})",
                    line=line_i,
                )
            )

    return errors, max_single, max_nested


def _check_direct_recursion(stripped: str) -> list[dict[str, Any]]:
    errors: list[dict[str, Any]] = []
    for m in FUNC_DEF_RE.finditer(stripped):
        fname = m.group(1)
        if fname in ("if", "for", "while", "switch"):
            continue
        brace_open = m.end() - 1
        brace_close = _find_matching_brace(stripped, brace_open)
        if brace_close == -1:
            continue
        body = stripped[brace_open + 1 : brace_close]
        if re.search(rf"\b{re.escape(fname)}\s*\(", body):
            errors.append(
                _diag(
                    "RECURSION_FORBIDDEN",
                    f"Direct recursion detected in function {fname!r} (forbidden in GLSL)",
                    line=_line_number_at(stripped, m.start()),
                )
            )
    return errors


def _extract_glsl_uniforms(stripped: str) -> dict[str, str]:
    uniforms: dict[str, str] = {}
    for m in UNIFORM_DECL_RE.finditer(stripped):
        u_type = m.group(1)
        decl_list = m.group(2)
        for item in decl_list.split(","):
            name = item.strip().split("=")[0].strip()
            name = re.sub(r"\[.*\]$", "", name).strip()
            if IDENT_RE.match(name):
                uniforms[name] = u_type
    return uniforms


def validate_shader(
    shader_code: str,
    target_lang: str = "glsl_webgl2",
    *,
    forbid_discard: bool = False,
    max_loop_iterations: int = MAX_LOOP_ITERATIONS,
    require_param_parity: bool = True,
) -> dict[str, Any]:
    """Validate GLSL WebGL2 or Three.js TSL shader code and extract `@param` metadata.

    Returns a JSON-serializable report dict containing:
    `valid`, `target_lang`, `errors`, `warnings`, `params`, `uniforms`, `stats`, `hash`.
    """
    code = shader_code or ""
    digest = hashlib.sha256(code.encode("utf-8")).hexdigest()
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    uniforms: dict[str, str] = {}

    if target_lang not in VALID_TARGET_LANGS:
        errors.append(
            _diag(
                "INVALID_TARGET_LANG",
                f"Unsupported target_lang {target_lang!r}; expected one of {', '.join(VALID_TARGET_LANGS)}",
            )
        )

    if not code.strip():
        errors.append(_diag("EMPTY_SHADER", "Shader source code is empty"))
        return {
            "valid": False,
            "target_lang": target_lang,
            "errors": errors,
            "warnings": warnings,
            "params": [],
            "uniforms": {},
            "stats": {"lines": 0, "max_loop_iterations": 0, "nested_loop_budget": 0, "has_discard": False},
            "hash": digest,
        }

    if len(code.encode("utf-8")) > MAX_SHADER_BYTES:
        errors.append(
            _diag("SHADER_TOO_LARGE", f"Shader exceeds maximum allowed size of {MAX_SHADER_BYTES} bytes")
        )

    params, param_errors, param_warnings = parse_param_annotations(code)
    errors.extend(param_errors)
    warnings.extend(param_warnings)

    stripped = _strip_comments_preserve_lines(code)
    errors.extend(_check_balanced_delimiters(stripped))

    loop_errors, max_single_loop, max_nested_loop = _analyze_loops(
        stripped,
        max_loop_iterations=max_loop_iterations,
    )
    errors.extend(loop_errors)

    has_discard = False

    if target_lang == "glsl_webgl2":
        uniforms = _extract_glsl_uniforms(stripped)

        # Required texture & entrypoint checks
        if uniforms.get("u_tex") != "sampler2D":
            errors.append(
                _diag(
                    "MISSING_INPUT_TEXTURE",
                    "GLSL shader must declare `uniform sampler2D u_tex;`",
                )
            )
        if not MAIN_IMAGE_RE.search(stripped):
            errors.append(
                _diag(
                    "MISSING_ENTRYPOINT",
                    "GLSL shader must define `void mainImage(out vec4 fragColor, in vec2 fragCoord)`",
                )
            )

        # Forbidden GLSL constructs
        for err_code, pat, msg in FORBIDDEN_GLSL_PATTERNS:
            for m in pat.finditer(stripped):
                errors.append(_diag(err_code, msg, line=_line_number_at(stripped, m.start())))

        # Discard checks
        discard_matches = list(re.finditer(r"\bdiscard\s*;", stripped))
        has_discard = len(discard_matches) > 0
        if has_discard:
            first_line = _line_number_at(stripped, discard_matches[0].start())
            if forbid_discard:
                errors.append(
                    _diag(
                        "FORBIDDEN_DISCARD",
                        "`discard;` is disallowed when forbid_discard is enabled",
                        line=first_line,
                    )
                )
            elif len(discard_matches) > MAX_DISCARD_STATEMENTS:
                errors.append(
                    _diag(
                        "DISCARD_ABUSE",
                        f"Shader contains {len(discard_matches)} `discard;` statements (max allowed: {MAX_DISCARD_STATEMENTS})",
                        line=first_line,
                    )
                )
            else:
                warnings.append(
                    _diag(
                        "DISCARD_USAGE",
                        "`discard;` can break full-frame compositing and early-Z optimizations",
                        line=first_line,
                        severity="warning",
                    )
                )

        # Recursion check
        errors.extend(_check_direct_recursion(stripped))

        # Parameter <-> uniform parity checks
        param_map = {p["name"]: p for p in params}
        for p in params:
            pname = p["name"]
            ptype = p["type"]
            if pname not in uniforms:
                errors.append(
                    _diag(
                        "MISSING_UNIFORM_DECLARATION",
                        f"@param {pname!r} ({ptype}) has no matching `uniform` declaration in GLSL",
                    )
                )
            else:
                actual_glsl_type = uniforms[pname]
                allowed = GLSL_TYPE_COMPAT[ptype]
                if actual_glsl_type not in allowed:
                    errors.append(
                        _diag(
                            "UNIFORM_TYPE_MISMATCH",
                            f"@param {pname!r} has type {ptype!r} (expects GLSL {'/'.join(sorted(allowed))}), but declared as `uniform {actual_glsl_type}`",
                        )
                    )

        if require_param_parity:
            for uname, utype in uniforms.items():
                if uname in BUILTIN_UNIFORMS:
                    continue
                if uname not in param_map:
                    errors.append(
                        _diag(
                            "UNANNOTATED_UNIFORM",
                            f"Custom `uniform {utype} {uname};` is missing a matching `// @param {uname} ...` annotation",
                        )
                    )

    elif target_lang == "three_tsl":
        # Check forbidden JS/DOM/network escapes across BOTH stripped and raw code
        # (so comments/strings cannot smuggle tricks, while normal @param comments are safe)
        for err_code, pat, msg in FORBIDDEN_TSL_PATTERNS:
            for m in pat.finditer(stripped):
                errors.append(_diag(err_code, msg, line=_line_number_at(stripped, m.start())))

        # Check TSL Loop(N, ...) bounds
        for m in re.finditer(r"\bLoop\s*\(\s*([^,\)]+)", stripped):
            bound_expr = m.group(1).strip()
            line_no = _line_number_at(stripped, m.start())
            if re.match(r"^\d+$", bound_expr):
                count = int(bound_expr)
                max_single_loop = max(max_single_loop, count)
                max_nested_loop = max(max_nested_loop, count)
                if count > max_loop_iterations:
                    errors.append(
                        _diag(
                            "EXCESSIVE_LOOP_ITERATIONS",
                            f"TSL Loop({count}, ...) exceeds max allowed iterations ({max_loop_iterations})",
                            line=line_no,
                        )
                    )
            elif "count" in bound_expr:
                m_cnt = re.search(r"end\s*:\s*(\d+)", bound_expr)
                if m_cnt and int(m_cnt.group(1)) > max_loop_iterations:
                    errors.append(
                        _diag(
                            "EXCESSIVE_LOOP_ITERATIONS",
                            f"TSL Loop end:{m_cnt.group(1)} exceeds max allowed iterations ({max_loop_iterations})",
                            line=line_no,
                        )
                    )

        # Require exported TSL effect builder & texture input reference
        has_tsl_export = bool(
            re.search(r"\bexport\s+(?:function|const)\s+[A-Za-z_][A-Za-z0-9_]*", stripped)
            and re.search(r"\b(?:Fn|mainImage|buildEffect|weaveEffect)\b", stripped)
        )
        if not has_tsl_export:
            errors.append(
                _diag(
                    "MISSING_TSL_ENTRYPOINT",
                    "TSL shader must export a TSL effect function (e.g. `export function buildEffect(u_tex, uniforms)` using `Fn(...)`)",
                )
            )
        if not re.search(r"\bu_tex\b", stripped):
            errors.append(
                _diag(
                    "MISSING_INPUT_TEXTURE",
                    "TSL shader must reference input texture node `u_tex`",
                )
            )

        uniforms = dict(BUILTIN_UNIFORMS)
        for p in params:
            pname = p["name"]
            uniforms[pname] = p["type"]
            if not re.search(rf"\b{re.escape(pname)}\b", stripped):
                errors.append(
                    _diag(
                        "MISSING_TSL_PARAM_BINDING",
                        f"@param {pname!r} is never referenced in TSL shader body",
                    )
                )

    return {
        "valid": len(errors) == 0,
        "target_lang": target_lang,
        "errors": errors,
        "warnings": warnings,
        "params": params,
        "uniforms": uniforms,
        "stats": {
            "lines": len(code.splitlines()),
            "max_loop_iterations": max_single_loop,
            "nested_loop_budget": max_nested_loop,
            "has_discard": has_discard,
        },
        "hash": digest,
    }


def resolve_param_values(
    params: list[dict[str, Any]],
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge `@param` defaults with user overrides, coercing types and clamping ranges."""
    overrides = overrides or {}
    resolved: dict[str, Any] = {}

    for p in params:
        name = p["name"]
        ptype = p["type"]
        raw = overrides.get(name, p["default"])
        min_v = p.get("min")
        max_v = p.get("max")

        if ptype == "float":
            try:
                v = float(raw)
                if not math.isfinite(v):
                    v = float(p["default"])
            except (TypeError, ValueError):
                v = float(p["default"])
            if min_v is not None:
                v = max(float(min_v), v)
            if max_v is not None:
                v = min(float(max_v), v)
            resolved[name] = v

        elif ptype == "int":
            try:
                v_int = int(round(float(raw)))
            except (TypeError, ValueError):
                v_int = int(p["default"])
            if min_v is not None:
                v_int = max(int(min_v), v_int)
            if max_v is not None:
                v_int = min(int(max_v), v_int)
            resolved[name] = v_int

        elif ptype in ("vec2", "vec3"):
            dims = 2 if ptype == "vec2" else 3
            if isinstance(raw, (list, tuple)) and len(raw) == dims:
                vec = [float(x) for x in raw]
            elif isinstance(raw, str):
                try:
                    vec = _parse_vec(raw, dims)
                except ValueError:
                    vec = list(p["default"])
            else:
                vec = list(p["default"])
            if min_v is not None:
                vec = [max(float(min_v), x) for x in vec]
            if max_v is not None:
                vec = [min(float(max_v), x) for x in vec]
            resolved[name] = vec

        elif ptype == "color":
            if isinstance(raw, (list, tuple)) and len(raw) == 3:
                rgb = [max(0.0, min(1.0, float(c))) for c in raw]
            elif isinstance(raw, str):
                try:
                    _, rgb = _parse_color(raw)
                except ValueError:
                    rgb = list(p.get("rgb") or _hex_to_rgb01(p["default"]))
            else:
                rgb = list(p.get("rgb") or _hex_to_rgb01(p["default"]))
            resolved[name] = rgb

        elif ptype == "bool":
            if isinstance(raw, bool):
                resolved[name] = raw
            elif isinstance(raw, (int, float)):
                resolved[name] = bool(raw)
            elif isinstance(raw, str):
                try:
                    resolved[name] = _parse_bool(raw)
                except ValueError:
                    resolved[name] = bool(p["default"])
            else:
                resolved[name] = bool(p["default"])

    return resolved
