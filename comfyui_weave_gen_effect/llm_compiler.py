"""Pluggable LLM-to-GLSL/TSL shader compiler with strict validation & repair loop.

Supports:
- `offline_library`: zero-latency curated Figma-Weave shader library + direct validation
- `openai_compat`: OpenAI / OpenRouter / local vLLM / Ollama Chat Completions API
- `anthropic_compat`: Anthropic Messages API
- `gemini_compat`: Google Gemini Generative Language API

All remote providers read credentials exclusively from environment variables
(`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`) and never touch OS
keychains. A `provider_fn` hook enables deterministic unit testing of the
compile-and-repair loop without network I/O.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable

from .shader_library import get_preset_source, select_offline_preset
from .shader_validator import MAX_LOOP_ITERATIONS, VALID_TARGET_LANGS, validate_shader

PROVIDERS: tuple[str, ...] = (
    "offline_library",
    "openai_compat",
    "anthropic_compat",
    "gemini_compat",
)

ProviderFn = Callable[[list[dict[str, str]], int], str]

_CODE_FENCE_RE = re.compile(
    r"```(?:glsl|frag|webgl2|wgsl|tsl|javascript|js|typescript|ts)?\s*\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)


@dataclass
class CompileResult:
    shader_code: str
    params_json: str
    validation_json: str
    valid: bool
    attempts: int
    repaired: bool
    provider: str
    target_lang: str
    preset_id: str | None = None


def build_system_prompt(target_lang: str) -> str:
    """Build strict shader generation system instructions for an LLM provider."""
    if target_lang == "three_tsl":
        return (
            "You are an expert Three.js Shading Language (TSL) creative shader engineer.\n"
            "Output ONLY a single fenced JavaScript code block implementing a safe, real-time image effect.\n"
            "Rules:\n"
            "1. Declare every tweakable control at the top with exact annotation comments:\n"
            '   // @param <name> <float|int|vec2|vec3|color|bool> default=<val> min=<min> max=<max> step=<step> label="<Label>"\n'
            "2. Export `export function buildEffect(u_tex, overrides = {})` returning a `Fn(() => { ... })` node.\n"
            "3. Reference `u_tex` and every declared `@param` uniform inside the body.\n"
            f"4. Never use `while`, `for(;;)`, loops exceeding {MAX_LOOP_ITERATIONS} iterations, or any JS/DOM/network escape "
            "(no eval, Function, fetch, window, document, globalThis, process, require, dynamic import).\n"
            "5. Keep output RGB finite and clamped to [0, 1].\n"
        )

    return (
        "You are an expert WebGL2 / GLSL ES 3.00 visual effects shader engineer.\n"
        "Output ONLY a single fenced ```glsl code block implementing a real-time 2D image effect.\n"
        "Strict contract:\n"
        "1. Do NOT include `#version` or `void main()` (the host wraps `mainImage` for WebGL2 & OpenGL).\n"
        "2. Declare every customizable control at the top using exact comment metadata:\n"
        '   // @param <name> <float|int|vec2|vec3|color|bool> default=<val> min=<min> max=<max> step=<step> label="<Label>"\n'
        "3. Always declare built-ins:\n"
        "   uniform sampler2D u_tex;\n"
        "   uniform vec2 u_resolution;\n"
        "   uniform float u_time;\n"
        "4. Every `@param` MUST have a matching `uniform` declaration of compatible GLSL type "
        "(color -> vec3, bool -> bool/int/float), and every custom uniform MUST have a `@param` line.\n"
        "5. Entrypoint MUST be: `void mainImage(out vec4 fragColor, in vec2 fragCoord)`.\n"
        f"6. Safety: NO `while`/`do-while` loops, NO recursion, NO `for(;;)`, NO dynamic loop bounds; "
        f"every `for` loop must use constant bounds <= {MAX_LOOP_ITERATIONS} iterations.\n"
        "7. Clamp sampled UVs to [0.001, 0.999] and final RGB to [0.0, 1.0].\n"
    )


def build_user_prompt(
    prompt: str,
    existing_shader_code: str = "",
    seed: int = 0,
) -> str:
    parts = [f"Effect brief: {prompt.strip() or 'Create a tactile chromatic glass visual effect.'}"]
    parts.append(f"Variation seed: {int(seed)}")
    if existing_shader_code and existing_shader_code.strip():
        parts.append(
            "Refine/edit the following existing shader to fulfill the brief while preserving valid `@param` metadata:\n"
            f"```\n{existing_shader_code.strip()}\n```"
        )
    parts.append("Return ONLY the complete shader code in a single fenced code block.")
    return "\n\n".join(parts)


def build_repair_prompt(errors: list[dict[str, Any]], target_lang: str) -> str:
    lines = [
        f"Your previous `{target_lang}` shader failed static safety & schema validation with the following errors:"
    ]
    for err in errors:
        line_hint = f" (line {err['line']})" if "line" in err else ""
        lines.append(f"- [{err.get('code', 'ERROR')}]{line_hint}: {err.get('message', '')}")
    lines.append(
        "Fix ALL reported errors and return ONLY the complete, corrected shader inside a single fenced code block."
    )
    return "\n".join(lines)


def extract_shader_code(raw_response: str) -> str:
    """Extract shader code from fenced markdown blocks or raw text."""
    text = (raw_response or "").strip()
    if not text:
        return ""
    matches = _CODE_FENCE_RE.findall(text)
    if matches:
        # Pick the longest fenced block if an LLM included brief inline examples
        return max(matches, key=len).strip() + "\n"
    return text + "\n"


def _http_post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout_sec: float = 45.0,
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Network error contacting {url}: {exc.reason}") from exc


def _make_remote_provider(provider: str) -> ProviderFn:
    if provider == "openai_compat":
        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        model = os.environ.get("WEAVE_OPENAI_MODEL", "gpt-4o-mini")
        if not api_key and "localhost" not in base_url and "127.0.0.1" not in base_url:
            raise RuntimeError(
                "OPENAI_API_KEY environment variable is required for provider='openai_compat' "
                "(or set OPENAI_BASE_URL to a local OpenAI-compatible server)."
            )

        def _call_openai(messages: list[dict[str, str]], seed: int) -> str:
            headers = {"Content-Type": "application/json"}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            body: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": 0.2,
                "seed": int(seed),
            }
            resp = _http_post_json(f"{base_url}/chat/completions", body, headers)
            return str(resp["choices"][0]["message"]["content"])

        return _call_openai

    if provider == "anthropic_compat":
        api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        base_url = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com").rstrip("/")
        model = os.environ.get("WEAVE_ANTHROPIC_MODEL", "claude-3-5-sonnet-latest")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY environment variable is required for provider='anthropic_compat'.")

        def _call_anthropic(messages: list[dict[str, str]], _seed: int) -> str:
            system_text = "\n".join(m["content"] for m in messages if m["role"] == "system")
            chat_msgs = [m for m in messages if m["role"] != "system"]
            headers = {
                "Content-Type": "application/json",
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
            }
            body = {
                "model": model,
                "max_tokens": 4096,
                "temperature": 0.2,
                "system": system_text,
                "messages": chat_msgs,
            }
            resp = _http_post_json(f"{base_url}/v1/messages", body, headers)
            blocks = resp.get("content", [])
            return "\n".join(b.get("text", "") for b in blocks if b.get("type") == "text")

        return _call_anthropic

    if provider == "gemini_compat":
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        base_url = os.environ.get(
            "GEMINI_BASE_URL",
            "https://generativelanguage.googleapis.com/v1beta",
        ).rstrip("/")
        model = os.environ.get("WEAVE_GEMINI_MODEL", "gemini-2.5-flash")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY environment variable is required for provider='gemini_compat'.")

        def _call_gemini(messages: list[dict[str, str]], _seed: int) -> str:
            system_text = "\n".join(m["content"] for m in messages if m["role"] == "system")
            contents = []
            for m in messages:
                if m["role"] == "system":
                    continue
                role = "model" if m["role"] == "assistant" else "user"
                contents.append({"role": role, "parts": [{"text": m["content"]}]})
            headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
            body: dict[str, Any] = {
                "contents": contents,
                "generationConfig": {"temperature": 0.2},
            }
            if system_text:
                body["systemInstruction"] = {"parts": [{"text": system_text}]}
            resp = _http_post_json(f"{base_url}/models/{model}:generateContent", body, headers)
            parts = resp["candidates"][0]["content"]["parts"]
            return "\n".join(p.get("text", "") for p in parts)

        return _call_gemini

    raise ValueError(f"Unsupported provider {provider!r}; expected one of {', '.join(PROVIDERS)}")


def compile_shader(
    prompt: str,
    target_lang: str = "glsl_webgl2",
    provider: str = "offline_library",
    existing_shader_code: str = "",
    seed: int = 0,
    *,
    max_retries: int = 3,
    forbid_discard: bool = False,
    provider_fn: ProviderFn | None = None,
) -> CompileResult:
    """Compile or select a validated shader with structured params & AST diagnostics.

    When using a remote provider (or injected `provider_fn`), invalid outputs trigger
    automatic repair turns feeding exact validator errors back to the model up to
    `max_retries` total attempts.
    """
    if target_lang not in VALID_TARGET_LANGS:
        raise ValueError(f"Unsupported target_lang {target_lang!r}; expected one of {', '.join(VALID_TARGET_LANGS)}")
    if provider not in PROVIDERS and provider_fn is None:
        raise ValueError(f"Unsupported provider {provider!r}; expected one of {', '.join(PROVIDERS)}")

    max_attempts = max(1, int(max_retries))

    # Offline curated library path (deterministic, zero network)
    if provider == "offline_library" and provider_fn is None:
        existing_clean = (existing_shader_code or "").strip()
        prompt_clean = (prompt or "").strip().lower()
        use_existing = bool(existing_clean) and (
            not prompt_clean or prompt_clean.startswith(("validate", "keep", "use existing", "passthrough"))
        )

        if use_existing:
            shader_code = existing_clean + "\n"
            preset_id = None
            preset_title = "Custom Shader"
        else:
            preset = select_offline_preset(prompt, seed=seed)
            shader_code = get_preset_source(preset.id, target_lang=target_lang)
            preset_id = preset.id
            preset_title = preset.title

        report = validate_shader(shader_code, target_lang=target_lang, forbid_discard=forbid_discard)
        report["compiler"] = {
            "provider": "offline_library",
            "preset_id": preset_id,
            "preset_title": preset_title,
            "attempts": 1,
            "repaired": False,
            "seed": int(seed),
            "repair_history": [
                {
                    "attempt": 1,
                    "valid": report["valid"],
                    "error_codes": [e["code"] for e in report["errors"]],
                    "hash": report["hash"],
                }
            ],
        }
        return CompileResult(
            shader_code=shader_code,
            params_json=json.dumps(report["params"], indent=2),
            validation_json=json.dumps(report, indent=2),
            valid=report["valid"],
            attempts=1,
            repaired=False,
            provider="offline_library",
            target_lang=target_lang,
            preset_id=preset_id,
        )

    # Remote / pluggable LLM compile-and-repair loop
    call_llm = provider_fn if provider_fn is not None else _make_remote_provider(provider)
    messages: list[dict[str, str]] = [
        {"role": "system", "content": build_system_prompt(target_lang)},
        {"role": "user", "content": build_user_prompt(prompt, existing_shader_code, seed)},
    ]

    repair_history: list[dict[str, Any]] = []
    last_code = ""
    last_report: dict[str, Any] = {}

    for attempt in range(1, max_attempts + 1):
        raw = call_llm(list(messages), int(seed) + attempt - 1)
        candidate = extract_shader_code(raw)
        report = validate_shader(candidate, target_lang=target_lang, forbid_discard=forbid_discard)

        repair_history.append(
            {
                "attempt": attempt,
                "valid": report["valid"],
                "error_codes": [e["code"] for e in report["errors"]],
                "hash": report["hash"],
            }
        )
        last_code = candidate
        last_report = report

        if report["valid"]:
            report["compiler"] = {
                "provider": provider,
                "preset_id": None,
                "attempts": attempt,
                "repaired": attempt > 1,
                "seed": int(seed),
                "repair_history": repair_history,
            }
            return CompileResult(
                shader_code=candidate,
                params_json=json.dumps(report["params"], indent=2),
                validation_json=json.dumps(report, indent=2),
                valid=True,
                attempts=attempt,
                repaired=attempt > 1,
                provider=provider,
                target_lang=target_lang,
                preset_id=None,
            )

        messages.append({"role": "assistant", "content": raw})
        messages.append({"role": "user", "content": build_repair_prompt(report["errors"], target_lang)})

    last_report["compiler"] = {
        "provider": provider,
        "preset_id": None,
        "attempts": max_attempts,
        "repaired": False,
        "exhausted_retries": True,
        "seed": int(seed),
        "repair_history": repair_history,
    }
    return CompileResult(
        shader_code=last_code,
        params_json=json.dumps(last_report.get("params", []), indent=2),
        validation_json=json.dumps(last_report, indent=2),
        valid=False,
        attempts=max_attempts,
        repaired=False,
        provider=provider,
        target_lang=target_lang,
        preset_id=None,
    )
