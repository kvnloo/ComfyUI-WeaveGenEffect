/**
 * Shared ESM `@param` annotation parser and static safety validator for
 * ComfyUI-WeaveGenEffect (Nodes 2.0 extension + standalone demo.html).
 *
 * Maintains strict parity with `comfyui_weave_gen_effect/shader_validator.py`.
 */

export const MAX_SHADER_BYTES = 65536;
export const MAX_LOOP_ITERATIONS = 256;
export const MAX_NESTED_LOOP_BUDGET = 4096;
export const MAX_DISCARD_STATEMENTS = 3;

export const VALID_TARGET_LANGS = Object.freeze(["glsl_webgl2", "three_tsl"]);
export const VALID_PARAM_TYPES = Object.freeze(["float", "int", "vec2", "vec3", "color", "bool"]);
export const BUILTIN_UNIFORMS = Object.freeze({
    u_tex: "sampler2D",
    u_resolution: "vec2",
    u_time: "float",
});

export const GLSL_TYPE_COMPAT = Object.freeze({
    float: new Set(["float"]),
    int: new Set(["int"]),
    vec2: new Set(["vec2"]),
    vec3: new Set(["vec3"]),
    color: new Set(["vec3", "vec4"]),
    bool: new Set(["bool", "int", "float"]),
});

const IDENT_RE = /^[A-Za-z_][A-Za-z0-9_]*$/;
const PARAM_LINE_RE = /^\s*\/\/\s*@param\b(.*)$/;
const HEX_COLOR_RE = /^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$/;
const UNIFORM_DECL_RE = /\buniform\s+(?:(?:lowp|mediump|highp)\s+)?([A-Za-z_][A-Za-z0-9_]*)\s+([^;]+);/g;
const CONST_DECL_RE = /\bconst\s+(?:int|float|uint)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([-+]?(?:\d+\.?\d*|\.\d+))\s*;/g;
const MAIN_IMAGE_RE = /\bvoid\s+mainImage\s*\(\s*out\s+vec4\s+[A-Za-z_][A-Za-z0-9_]*\s*,\s*(?:in\s+)?vec2\s+[A-Za-z_][A-Za-z0-9_]*\s*\)/;
const FUNC_DEF_RE = /\b(?:void|float|int|uint|bool|vec2|vec3|vec4|mat2|mat3|mat4)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\([^;{}]*\)\s*\{/g;

const FORBIDDEN_GLSL_PATTERNS = [
    ["FORBIDDEN_GLSL_CONSTRUCT", /^\s*#\s*include\b/gm, "#include directive is forbidden"],
    ["FORBIDDEN_GLSL_CONSTRUCT", /\bGL_ARB_bindless_texture\b/g, "Bindless texture extension is forbidden"],
    ["FORBIDDEN_GLSL_CONSTRUCT", /\bGL_NV_[A-Za-z0-9_]+\b/g, "Vendor-specific GL_NV extension is forbidden"],
    [
        "FORBIDDEN_GLSL_CONSTRUCT",
        /\b(?:imageStore|imageLoad|atomicAdd|atomicExchange|memoryBarrier|barrier)\s*\(/g,
        "Compute/storage memory barrier or atomic operation is forbidden in fragment shaders",
    ],
];

const FORBIDDEN_TSL_PATTERNS = [
    ["FORBIDDEN_TSL_ESCAPE", /\beval\s*\(/g, "eval() is forbidden in TSL shaders"],
    ["FORBIDDEN_TSL_ESCAPE", /\bnew\s+Function\b|\bFunction\s*\(/g, "Function constructor is forbidden in TSL shaders"],
    ["FORBIDDEN_TSL_ESCAPE", /\bfetch\s*\(/g, "fetch() network access is forbidden in TSL shaders"],
    ["FORBIDDEN_TSL_ESCAPE", /\b(?:XMLHttpRequest|WebSocket|EventSource|importScripts)\b/g, "Network/worker API is forbidden in TSL shaders"],
    ["FORBIDDEN_TSL_ESCAPE", /\b(?:window|document|globalThis|navigator|location|localStorage|sessionStorage)\b/g, "Browser global/DOM access is forbidden in TSL shaders"],
    ["FORBIDDEN_TSL_ESCAPE", /\b(?:process|require|child_process|__dirname|__filename)\b/g, "Node/runtime escape is forbidden in TSL shaders"],
    ["FORBIDDEN_TSL_ESCAPE", /\b(?:Reflect|Proxy|setTimeout|setInterval|postMessage)\b/g, "Meta-programming/timer escape is forbidden in TSL shaders"],
    ["FORBIDDEN_TSL_ESCAPE", /(?:\.__proto__|\bconstructor\s*[[\.]|\bprototype\b)/g, "Prototype/constructor escape is forbidden in TSL shaders"],
    ["FORBIDDEN_TSL_ESCAPE", /\bimport\s*\(/g, "Dynamic import() is forbidden in TSL shaders"],
];

function diag(code, message, line = null, severity = "error") {
    const entry = { code, severity, message };
    if (line !== null && line !== undefined) {
        entry.line = line;
    }
    return entry;
}

function humanizeLabel(name) {
    const clean = name.startsWith("u_") ? name.slice(2) : name;
    const parts = clean.split("_").filter(Boolean);
    return parts.map((p) => p.charAt(0).toUpperCase() + p.slice(1)).join(" ") || name;
}

export function hexToRgb01(hexStr) {
    let h = String(hexStr).replace(/^#/, "");
    if (h.length === 3) {
        h = h.split("").map((ch) => ch + ch).join("");
    }
    const r = Number.parseInt(h.slice(0, 2), 16) / 255.0;
    const g = Number.parseInt(h.slice(2, 4), 16) / 255.0;
    const b = Number.parseInt(h.slice(4, 6), 16) / 255.0;
    return [
        Math.round(r * 10000) / 10000,
        Math.round(g * 10000) / 10000,
        Math.round(b * 10000) / 10000,
    ];
}

export function rgb01ToHex(rgb) {
    const vals = rgb.map((c) => Math.max(0, Math.min(255, Math.round(Number(c) * 255.0))));
    return "#" + vals.map((v) => v.toString(16).padStart(2, "0")).join("");
}

/**
 * Shell-like tokenizer supporting quoted values (`label="Fluoro Pink Ink"`).
 */
export function tokenizeParamLine(body) {
    const tokens = [];
    let current = "";
    let inQuote = null;
    let hasToken = false;

    for (let i = 0; i < body.length; i++) {
        const ch = body[i];
        if (inQuote) {
            if (ch === "\\" && inQuote === '"' && i + 1 < body.length) {
                current += body[i + 1];
                i++;
                continue;
            }
            if (ch === inQuote) {
                inQuote = null;
            } else {
                current += ch;
            }
            continue;
        }
        if (ch === '"' || ch === "'") {
            inQuote = ch;
            hasToken = true;
            continue;
        }
        if (/\s/.test(ch)) {
            if (hasToken) {
                tokens.push(current);
                current = "";
                hasToken = false;
            }
            continue;
        }
        current += ch;
        hasToken = true;
    }

    if (inQuote) {
        throw new Error(`No closing quotation (${inQuote})`);
    }
    if (hasToken) {
        tokens.push(current);
    }
    return tokens;
}

function parseNumber(raw, integer = false) {
    const trimmed = String(raw).trim();
    if (integer) {
        if (/^[-+]?\d+$/.test(trimmed)) {
            return Number.parseInt(trimmed, 10);
        }
        throw new Error(`Expected integer, got '${raw}'`);
    }
    if (!/^[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?$/.test(trimmed)) {
        throw new Error(`Expected number, got '${raw}'`);
    }
    const val = Number.parseFloat(trimmed);
    if (!Number.isFinite(val)) {
        throw new Error(`Non-finite number '${raw}'`);
    }
    return val;
}

function parseVec(raw, dims) {
    let s = String(raw).trim();
    if ((s.startsWith("(") && s.endsWith(")")) || (s.startsWith("[") && s.endsWith("]"))) {
        s = s.slice(1, -1);
    }
    const parts = s.split(",").map((p) => p.trim()).filter((p) => p !== "");
    if (parts.length !== dims) {
        throw new Error(`Expected ${dims} comma-separated components, got '${raw}'`);
    }
    return parts.map((p) => parseNumber(p, false));
}

function parseBool(raw) {
    const low = String(raw).trim().toLowerCase();
    if (["true", "1", "yes", "on"].includes(low)) return true;
    if (["false", "0", "no", "off"].includes(low)) return false;
    throw new Error(`Expected boolean (true/false), got '${raw}'`);
}

function parseColor(raw) {
    const s = String(raw).trim();
    if (HEX_COLOR_RE.test(s)) {
        const rgb = hexToRgb01(s);
        return { hex: rgb01ToHex(rgb), rgb };
    }
    const vec = parseVec(s, 3);
    if (vec.some((c) => c < 0.0 || c > 1.0)) {
        throw new Error(`RGB color components must be in [0, 1], got '${raw}'`);
    }
    const rgb = vec.map((c) => Math.round(c * 10000) / 10000);
    return { hex: rgb01ToHex(rgb), rgb };
}

/**
 * Parse `// @param ...` declarations from GLSL or TSL shader source.
 * Returns `{ params, errors, warnings }`.
 */
export function parseParamAnnotations(source) {
    const params = [];
    const errors = [];
    const warnings = [];
    const seenNames = new Set();
    const lines = String(source || "").split(/\r?\n/);

    for (let idx = 0; idx < lines.length; idx++) {
        const lineNo = idx + 1;
        const match = PARAM_LINE_RE.exec(lines[idx]);
        if (!match) continue;

        const body = match[1].trim();
        if (!body) {
            errors.push(diag("INVALID_PARAM_SYNTAX", "Empty @param annotation", lineNo));
            continue;
        }

        let tokens;
        try {
            tokens = tokenizeParamLine(body);
        } catch (err) {
            errors.push(diag("INVALID_PARAM_SYNTAX", `Unclosed quote in @param: ${err.message}`, lineNo));
            continue;
        }

        if (tokens.length < 2) {
            errors.push(
                diag("INVALID_PARAM_SYNTAX", "Expected format: // @param <name> <type> default=<val> ...", lineNo)
            );
            continue;
        }

        const name = tokens[0];
        const ptype = tokens[1].toLowerCase();

        if (!IDENT_RE.test(name)) {
            errors.push(diag("INVALID_PARAM_NAME", `Invalid parameter identifier '${name}'`, lineNo));
            continue;
        }
        if (Object.prototype.hasOwnProperty.call(BUILTIN_UNIFORMS, name)) {
            errors.push(diag("RESERVED_PARAM_NAME", `Parameter '${name}' collides with built-in uniform`, lineNo));
            continue;
        }
        if (seenNames.has(name)) {
            errors.push(diag("DUPLICATE_PARAM", `Duplicate @param declaration for '${name}'`, lineNo));
            continue;
        }
        if (!VALID_PARAM_TYPES.includes(ptype)) {
            errors.push(
                diag(
                    "INVALID_PARAM_TYPE",
                    `Unsupported @param type '${ptype}'; expected one of ${VALID_PARAM_TYPES.join(", ")}`,
                    lineNo
                )
            );
            continue;
        }

        const attrs = {};
        let attrError = false;
        for (let t = 2; t < tokens.length; t++) {
            const tok = tokens[t];
            const eq = tok.indexOf("=");
            if (eq === -1) {
                errors.push(diag("INVALID_PARAM_ATTR", `Malformed attribute '${tok}' (expected key=value)`, lineNo));
                attrError = true;
                break;
            }
            const k = tok.slice(0, eq).trim().toLowerCase();
            const v = tok.slice(eq + 1);
            attrs[k] = v;
        }
        if (attrError) continue;

        const param = {
            name,
            type: ptype,
            label: attrs.label || humanizeLabel(name),
        };
        if (attrs.group !== undefined) {
            param.group = attrs.group;
        }

        try {
            if (ptype === "float") {
                param.default = attrs.default !== undefined ? parseNumber(attrs.default, false) : 0.0;
                if (attrs.min !== undefined) param.min = parseNumber(attrs.min, false);
                if (attrs.max !== undefined) param.max = parseNumber(attrs.max, false);
                param.step = attrs.step !== undefined ? parseNumber(attrs.step, false) : 0.01;
            } else if (ptype === "int") {
                param.default = attrs.default !== undefined ? parseNumber(attrs.default, true) : 0;
                if (attrs.min !== undefined) param.min = parseNumber(attrs.min, true);
                if (attrs.max !== undefined) param.max = parseNumber(attrs.max, true);
                param.step = attrs.step !== undefined ? parseNumber(attrs.step, true) : 1;
            } else if (ptype === "vec2" || ptype === "vec3") {
                const dims = ptype === "vec2" ? 2 : 3;
                param.default = attrs.default !== undefined ? parseVec(attrs.default, dims) : new Array(dims).fill(0.0);
                if (attrs.min !== undefined) param.min = parseNumber(attrs.min, false);
                if (attrs.max !== undefined) param.max = parseNumber(attrs.max, false);
                param.step = attrs.step !== undefined ? parseNumber(attrs.step, false) : 0.01;
            } else if (ptype === "color") {
                if (attrs.default !== undefined) {
                    const c = parseColor(attrs.default);
                    param.default = c.hex;
                    param.rgb = c.rgb;
                } else {
                    param.default = "#ffffff";
                    param.rgb = [1.0, 1.0, 1.0];
                }
            } else if (ptype === "bool") {
                param.default = attrs.default !== undefined ? parseBool(attrs.default) : false;
            }
        } catch (err) {
            errors.push(diag("INVALID_PARAM_VALUE", `Invalid value for '${name}': ${err.message}`, lineNo));
            continue;
        }

        if (["float", "int", "vec2", "vec3"].includes(ptype)) {
            if (param.min !== undefined && param.max !== undefined && param.min >= param.max) {
                errors.push(
                    diag("INVALID_PARAM_RANGE", `Parameter '${name}' has invalid range min=${param.min} >= max=${param.max}`, lineNo)
                );
                continue;
            }
            if (param.step !== undefined && param.step <= 0) {
                errors.push(diag("INVALID_PARAM_STEP", `Parameter '${name}' has non-positive step=${param.step}`, lineNo));
                continue;
            }
            const vals = Array.isArray(param.default) ? param.default : [param.default];
            if (param.min !== undefined && vals.some((v) => v < param.min)) {
                errors.push(
                    diag("PARAM_DEFAULT_OUT_OF_RANGE", `Parameter '${name}' default is below min=${param.min}`, lineNo)
                );
                continue;
            }
            if (param.max !== undefined && vals.some((v) => v > param.max)) {
                errors.push(
                    diag("PARAM_DEFAULT_OUT_OF_RANGE", `Parameter '${name}' default exceeds max=${param.max}`, lineNo)
                );
                continue;
            }
        }

        seenNames.add(name);
        params.push(param);
    }

    return { params, errors, warnings };
}

function stripCommentsPreserveLines(source) {
    let out = "";
    let i = 0;
    const n = source.length;
    let inSingle = false;
    let inDouble = false;

    while (i < n) {
        const ch = source[i];
        const nxt = i + 1 < n ? source[i + 1] : "";
        if (inSingle) {
            out += ch;
            if (ch === "\\" && i + 1 < n) {
                out += source[i + 1];
                i += 2;
                continue;
            }
            if (ch === "'") inSingle = false;
            i++;
            continue;
        }
        if (inDouble) {
            out += ch;
            if (ch === "\\" && i + 1 < n) {
                out += source[i + 1];
                i += 2;
                continue;
            }
            if (ch === '"') inDouble = false;
            i++;
            continue;
        }
        if (ch === "/" && nxt === "/") {
            out += "  ";
            i += 2;
            while (i < n && source[i] !== "\n") {
                out += " ";
                i++;
            }
            continue;
        }
        if (ch === "/" && nxt === "*") {
            out += "  ";
            i += 2;
            while (i < n) {
                if (source[i] === "*" && i + 1 < n && source[i + 1] === "/") {
                    out += "  ";
                    i += 2;
                    break;
                }
                out += source[i] === "\n" ? "\n" : " ";
                i++;
            }
            continue;
        }
        if (ch === "'") inSingle = true;
        else if (ch === '"') inDouble = true;
        out += ch;
        i++;
    }
    return out;
}

function lineNumberAt(source, index) {
    let line = 1;
    for (let i = 0; i < index && i < source.length; i++) {
        if (source[i] === "\n") line++;
    }
    return line;
}

function checkBalancedDelimiters(code) {
    const pairs = { ")": "(", "}": "{", "]": "[" };
    const stack = [];
    const errors = [];
    let inSq = false;
    let inDq = false;
    for (let i = 0; i < code.length; i++) {
        const ch = code[i];
        if (inSq) {
            if (ch === "\\" && i + 1 < code.length) {
                i++;
                continue;
            }
            if (ch === "'") inSq = false;
            continue;
        }
        if (inDq) {
            if (ch === "\\" && i + 1 < code.length) {
                i++;
                continue;
            }
            if (ch === '"') inDq = false;
            continue;
        }
        if (ch === "'") inSq = true;
        else if (ch === '"') inDq = true;
        else if (ch === "(" || ch === "{" || ch === "[") {
            stack.push([ch, lineNumberAt(code, i)]);
        } else if (ch === ")" || ch === "}" || ch === "]") {
            if (stack.length === 0 || stack[stack.length - 1][0] !== pairs[ch]) {
                errors.push(diag("UNBALANCED_DELIMITERS", `Unexpected closing delimiter '${ch}'`, lineNumberAt(code, i)));
                return errors;
            }
            stack.pop();
        }
    }
    if (stack.length > 0) {
        const [ch, line] = stack[stack.length - 1];
        errors.push(diag("UNBALANCED_DELIMITERS", `Unclosed delimiter '${ch}'`, line));
    }
    return errors;
}

function resolveConstExpr(expr, consts) {
    const s = expr.trim();
    if (Object.prototype.hasOwnProperty.call(consts, s)) return consts[s];
    if (s.startsWith("-") && Object.prototype.hasOwnProperty.call(consts, s.slice(1).trim())) {
        return -consts[s.slice(1).trim()];
    }
    if (!/^[-+]?(?:\d+\.?\d*|\.\d+)$/.test(s)) return null;
    const val = Number.parseFloat(s);
    return Number.isFinite(val) ? val : null;
}

function escapeRegExp(str) {
    return str.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function estimateForIterations(header, consts) {
    const parts = header.split(";");
    if (parts.length !== 3) return { iters: null, reason: "Malformed for-loop header" };
    const [initS, condS, stepS] = parts.map((p) => p.trim());
    if (!initS || !condS || !stepS) {
        return { iters: null, reason: "Unbounded for-loop with empty init/condition/step clause" };
    }

    const mInit = /^(?:(?:const\s+)?(?:int|float|uint|let|var)\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$/.exec(initS);
    if (!mInit) return { iters: null, reason: `Could not determine constant loop initializer in '${initS}'` };
    const vname = mInit[1];
    const startVal = resolveConstExpr(mInit[2], consts);
    if (startVal === null) return { iters: null, reason: `Loop initializer '${initS}' is not a constant numeric bound` };

    const esc = escapeRegExp(vname);
    let op;
    let endExpr;
    const mCond = new RegExp(`^${esc}\\s*(<=|<|>=|>)\\s*(.+)$`).exec(condS);
    if (mCond) {
        op = mCond[1];
        endExpr = mCond[2];
    } else {
        const mRev = new RegExp(`^(.+?)\\s*(<=|<|>=|>)\\s*${esc}$`).exec(condS);
        if (!mRev) return { iters: null, reason: `Loop condition '${condS}' lacks a statically verifiable bound on '${vname}'` };
        const flip = { "<": ">", "<=": ">=", ">": "<", ">=": "<=" };
        op = flip[mRev[2]];
        endExpr = mRev[1];
    }
    const endVal = resolveConstExpr(endExpr, consts);
    if (endVal === null) {
        return { iters: null, reason: `Loop bound '${endExpr}' is non-constant` };
    }

    let delta = null;
    if (new RegExp(`^(?:\\+\\+${esc}|${esc}\\+\\+)$`).test(stepS)) delta = 1.0;
    else if (new RegExp(`^(?:--${esc}|${esc}--)$`).test(stepS)) delta = -1.0;
    else {
        const mAug = new RegExp(`^${esc}\\s*(\\+=|-=)\\s*(.+)$`).exec(stepS);
        if (mAug) {
            const n = resolveConstExpr(mAug[2], consts);
            if (n !== null) delta = mAug[1] === "+=" ? n : -n;
        } else {
            const mAssign = new RegExp(`^${esc}\\s*=\\s*${esc}\\s*(\\+|-)\\s*(.+)$`).exec(stepS);
            if (mAssign) {
                const n = resolveConstExpr(mAssign[2], consts);
                if (n !== null) delta = mAssign[1] === "+" ? n : -n;
            }
        }
    }

    if (delta === null) return { iters: null, reason: `Loop step '${stepS}' is not a constant additive step` };
    if (delta === 0) return { iters: null, reason: `Loop step '${stepS}' has zero stride` };

    if (op === "<" || op === "<=") {
        if (delta < 0) return { iters: null, reason: `Loop '${condS}' with negative step '${stepS}' does not converge` };
        const span = endVal - startVal;
        if (span < 0 || (span === 0 && op === "<")) return { iters: 0, reason: null };
        const iters = op === "<=" ? Math.floor(span / delta) + 1 : Math.ceil(span / delta);
        return { iters: Math.max(0, iters), reason: null };
    }
    if (delta > 0) return { iters: null, reason: `Loop '${condS}' with positive step '${stepS}' does not converge` };
    const span = startVal - endVal;
    if (span < 0 || (span === 0 && op === ">")) return { iters: 0, reason: null };
    const stride = -delta;
    const iters = op === ">=" ? Math.floor(span / stride) + 1 : Math.ceil(span / stride);
    return { iters: Math.max(0, iters), reason: null };
}

function findMatchingChar(code, openIdx, openCh, closeCh) {
    let depth = 0;
    for (let i = openIdx; i < code.length; i++) {
        if (code[i] === openCh) depth++;
        else if (code[i] === closeCh) {
            depth--;
            if (depth === 0) return i;
        }
    }
    return -1;
}

function analyzeLoops(stripped, maxLoopIterations = MAX_LOOP_ITERATIONS, maxNestedBudget = MAX_NESTED_LOOP_BUDGET) {
    const errors = [];
    const consts = {};
    CONST_DECL_RE.lastIndex = 0;
    let cm;
    while ((cm = CONST_DECL_RE.exec(stripped)) !== null) {
        consts[cm[1]] = Number.parseFloat(cm[2]);
    }

    const whileRe = /\bwhile\s*\(/g;
    let wm;
    while ((wm = whileRe.exec(stripped)) !== null) {
        errors.push(diag("UNBOUNDED_LOOP", "while loops are disallowed in safe shader sandboxes", lineNumberAt(stripped, wm.index)));
    }
    const doRe = /\bdo\s*\{/g;
    let dm;
    while ((dm = doRe.exec(stripped)) !== null) {
        errors.push(diag("UNBOUNDED_LOOP", "do-while loops are disallowed in safe shader sandboxes", lineNumberAt(stripped, dm.index)));
    }

    const loopSpans = [];
    let maxSingle = 0;
    const forRe = /\bfor\s*\(/g;
    let fm;
    while ((fm = forRe.exec(stripped)) !== null) {
        const lineNo = lineNumberAt(stripped, fm.index);
        const openParen = fm.index + fm[0].length - 1;
        const closeParen = findMatchingChar(stripped, openParen, "(", ")");
        if (closeParen === -1) {
            errors.push(diag("UNBALANCED_DELIMITERS", "Unclosed for-loop header", lineNo));
            continue;
        }
        const header = stripped.slice(openParen + 1, closeParen);
        const { iters, reason } = estimateForIterations(header, consts);
        if (reason !== null || iters === null) {
            errors.push(diag("UNBOUNDED_LOOP", reason || "Unbounded for-loop", lineNo));
            continue;
        }
        if (iters > maxSingle) maxSingle = iters;
        if (iters > maxLoopIterations) {
            errors.push(
                diag("EXCESSIVE_LOOP_ITERATIONS", `for-loop executes ${iters} iterations (max allowed: ${maxLoopIterations})`, lineNo)
            );
        }

        let bodyStart = closeParen + 1;
        while (bodyStart < stripped.length && /\s/.test(stripped[bodyStart])) bodyStart++;
        if (stripped[bodyStart] === "{") {
            const bodyEnd = findMatchingChar(stripped, bodyStart, "{", "}");
            if (bodyEnd !== -1) loopSpans.push([bodyStart, bodyEnd, Math.max(1, iters), lineNo]);
        } else {
            const semi = stripped.indexOf(";", bodyStart);
            loopSpans.push([bodyStart, semi !== -1 ? semi : bodyStart, Math.max(1, iters), lineNo]);
        }
    }

    let maxNested = maxSingle;
    for (let i = 0; i < loopSpans.length; i++) {
        const [si, ei, itersI, lineI] = loopSpans[i];
        let product = itersI;
        for (let j = 0; j < loopSpans.length; j++) {
            if (i === j) continue;
            const [sj, ej, itersJ] = loopSpans[j];
            if (sj <= si && ei <= ej) product *= itersJ;
        }
        if (product > maxNested) maxNested = product;
        if (product > maxNestedBudget) {
            errors.push(
                diag("EXCESSIVE_NESTED_LOOP_ITERATIONS", `Nested loops multiply to ${product} iterations (max: ${maxNestedBudget})`, lineI)
            );
        }
    }

    return { errors, maxSingle, maxNested };
}

function extractGlslUniforms(stripped) {
    const uniforms = {};
    UNIFORM_DECL_RE.lastIndex = 0;
    let m;
    while ((m = UNIFORM_DECL_RE.exec(stripped)) !== null) {
        const uType = m[1];
        const declList = m[2];
        for (const item of declList.split(",")) {
            const name = item.trim().split("=")[0].trim().replace(/\[.*\]$/, "").trim();
            if (IDENT_RE.test(name)) {
                uniforms[name] = uType;
            }
        }
    }
    return uniforms;
}

function checkDirectRecursion(stripped) {
    const errors = [];
    FUNC_DEF_RE.lastIndex = 0;
    let m;
    while ((m = FUNC_DEF_RE.exec(stripped)) !== null) {
        const fname = m[1];
        if (["if", "for", "while", "switch"].includes(fname)) continue;
        const braceOpen = m.index + m[0].length - 1;
        const braceClose = findMatchingChar(stripped, braceOpen, "{", "}");
        if (braceClose === -1) continue;
        const body = stripped.slice(braceOpen + 1, braceClose);
        if (new RegExp(`\\b${escapeRegExp(fname)}\\s*\\(`).test(body)) {
            errors.push(diag("RECURSION_FORBIDDEN", `Direct recursion detected in function '${fname}'`, lineNumberAt(stripped, m.index)));
        }
    }
    return errors;
}

/**
 * Validate GLSL WebGL2 or Three.js TSL shader code and extract `@param` metadata.
 */
export function validateShader(
    shaderCode,
    targetLang = "glsl_webgl2",
    { forbidDiscard = false, maxLoopIterations = MAX_LOOP_ITERATIONS, requireParamParity = true } = {}
) {
    const code = String(shaderCode || "");
    const errors = [];
    const warnings = [];
    let uniforms = {};

    if (!VALID_TARGET_LANGS.includes(targetLang)) {
        errors.push(diag("INVALID_TARGET_LANG", `Unsupported target_lang '${targetLang}'`));
    }

    if (!code.trim()) {
        errors.push(diag("EMPTY_SHADER", "Shader source code is empty"));
        return {
            valid: false,
            target_lang: targetLang,
            errors,
            warnings,
            params: [],
            uniforms: {},
            stats: { lines: 0, max_loop_iterations: 0, nested_loop_budget: 0, has_discard: false },
        };
    }

    if (new TextEncoder().encode(code).length > MAX_SHADER_BYTES) {
        errors.push(diag("SHADER_TOO_LARGE", `Shader exceeds maximum allowed size of ${MAX_SHADER_BYTES} bytes`));
    }

    const parsed = parseParamAnnotations(code);
    errors.push(...parsed.errors);
    warnings.push(...parsed.warnings);

    const stripped = stripCommentsPreserveLines(code);
    errors.push(...checkBalancedDelimiters(stripped));

    const loopResult = analyzeLoops(stripped, maxLoopIterations);
    errors.push(...loopResult.errors);
    let maxSingle = loopResult.maxSingle;
    let maxNested = loopResult.maxNested;
    let hasDiscard = false;

    if (targetLang === "glsl_webgl2") {
        uniforms = extractGlslUniforms(stripped);

        if (uniforms.u_tex !== "sampler2D") {
            errors.push(diag("MISSING_INPUT_TEXTURE", "GLSL shader must declare `uniform sampler2D u_tex;`"));
        }
        if (!MAIN_IMAGE_RE.test(stripped)) {
            errors.push(diag("MISSING_ENTRYPOINT", "GLSL shader must define `void mainImage(out vec4 fragColor, in vec2 fragCoord)`"));
        }

        for (const [errCode, pat, msg] of FORBIDDEN_GLSL_PATTERNS) {
            pat.lastIndex = 0;
            let fm;
            while ((fm = pat.exec(stripped)) !== null) {
                errors.push(diag(errCode, msg, lineNumberAt(stripped, fm.index)));
            }
        }

        const discardRe = /\bdiscard\s*;/g;
        const discardMatches = [];
        let dm;
        while ((dm = discardRe.exec(stripped)) !== null) {
            discardMatches.push(dm.index);
        }
        hasDiscard = discardMatches.length > 0;
        if (hasDiscard) {
            const firstLine = lineNumberAt(stripped, discardMatches[0]);
            if (forbidDiscard) {
                errors.push(diag("FORBIDDEN_DISCARD", "`discard;` is disallowed when forbidDiscard is enabled", firstLine));
            } else if (discardMatches.length > MAX_DISCARD_STATEMENTS) {
                errors.push(diag("DISCARD_ABUSE", `Shader contains ${discardMatches.length} \`discard;\` statements`, firstLine));
            } else {
                warnings.push(
                    diag("DISCARD_USAGE", "`discard;` can break full-frame compositing", firstLine, "warning")
                );
            }
        }

        errors.push(...checkDirectRecursion(stripped));

        const paramMap = new Map(parsed.params.map((p) => [p.name, p]));
        for (const p of parsed.params) {
            if (!Object.prototype.hasOwnProperty.call(uniforms, p.name)) {
                errors.push(diag("MISSING_UNIFORM_DECLARATION", `@param '${p.name}' (${p.type}) has no matching \`uniform\` declaration`));
            } else {
                const actual = uniforms[p.name];
                const allowed = GLSL_TYPE_COMPAT[p.type];
                if (!allowed || !allowed.has(actual)) {
                    errors.push(
                        diag("UNIFORM_TYPE_MISMATCH", `@param '${p.name}' (${p.type}) does not match \`uniform ${actual}\``)
                    );
                }
            }
        }

        if (requireParamParity) {
            for (const [uname, utype] of Object.entries(uniforms)) {
                if (Object.prototype.hasOwnProperty.call(BUILTIN_UNIFORMS, uname)) continue;
                if (!paramMap.has(uname)) {
                    errors.push(
                        diag("UNANNOTATED_UNIFORM", `Custom \`uniform ${utype} ${uname};\` is missing a \`// @param ${uname} ...\` annotation`)
                    );
                }
            }
        }
    } else if (targetLang === "three_tsl") {
        for (const [errCode, pat, msg] of FORBIDDEN_TSL_PATTERNS) {
            pat.lastIndex = 0;
            let tm;
            while ((tm = pat.exec(stripped)) !== null) {
                errors.push(diag(errCode, msg, lineNumberAt(stripped, tm.index)));
            }
        }

        const tslLoopRe = /\bLoop\s*\(\s*([^,)]+)/g;
        let lm;
        while ((lm = tslLoopRe.exec(stripped)) !== null) {
            const expr = lm[1].trim();
            const lineNo = lineNumberAt(stripped, lm.index);
            if (/^\d+$/.test(expr)) {
                const count = Number.parseInt(expr, 10);
                maxSingle = Math.max(maxSingle, count);
                maxNested = Math.max(maxNested, count);
                if (count > maxLoopIterations) {
                    errors.push(diag("EXCESSIVE_LOOP_ITERATIONS", `TSL Loop(${count}, ...) exceeds max (${maxLoopIterations})`, lineNo));
                }
            }
        }

        const hasExport =
            /\bexport\s+(?:function|const)\s+[A-Za-z_][A-Za-z0-9_]*/.test(stripped) &&
            /\b(?:Fn|mainImage|buildEffect|weaveEffect)\b/.test(stripped);
        if (!hasExport) {
            errors.push(diag("MISSING_TSL_ENTRYPOINT", "TSL shader must export a TSL effect function using `Fn(...)`"));
        }
        if (!/\bu_tex\b/.test(stripped)) {
            errors.push(diag("MISSING_INPUT_TEXTURE", "TSL shader must reference input texture node `u_tex`"));
        }

        uniforms = { ...BUILTIN_UNIFORMS };
        for (const p of parsed.params) {
            uniforms[p.name] = p.type;
            if (!new RegExp(`\\b${escapeRegExp(p.name)}\\b`).test(stripped)) {
                errors.push(diag("MISSING_TSL_PARAM_BINDING", `@param '${p.name}' is never referenced in TSL shader body`));
            }
        }
    }

    return {
        valid: errors.length === 0,
        target_lang: targetLang,
        errors,
        warnings,
        params: parsed.params,
        uniforms,
        stats: {
            lines: code.split(/\r?\n/).length,
            max_loop_iterations: maxSingle,
            nested_loop_budget: maxNested,
            has_discard: hasDiscard,
        },
    };
}

/**
 * Merge `@param` defaults with live slider/color/toggle overrides, coercing & clamping values.
 */
export function resolveParamValues(params, overrides = {}) {
    const resolved = {};
    for (const p of params || []) {
        const raw = Object.prototype.hasOwnProperty.call(overrides || {}, p.name) ? overrides[p.name] : p.default;
        if (p.type === "float") {
            let v = Number(raw);
            if (!Number.isFinite(v)) v = Number(p.default);
            if (p.min !== undefined) v = Math.max(p.min, v);
            if (p.max !== undefined) v = Math.min(p.max, v);
            resolved[p.name] = v;
        } else if (p.type === "int") {
            let v = Math.round(Number(raw));
            if (!Number.isFinite(v)) v = Math.round(Number(p.default));
            if (p.min !== undefined) v = Math.max(p.min, v);
            if (p.max !== undefined) v = Math.min(p.max, v);
            resolved[p.name] = v;
        } else if (p.type === "vec2" || p.type === "vec3") {
            const dims = p.type === "vec2" ? 2 : 3;
            let vec;
            if (Array.isArray(raw) && raw.length === dims) {
                vec = raw.map((x) => Number(x));
            } else if (typeof raw === "string") {
                try {
                    vec = parseVec(raw, dims);
                } catch {
                    vec = [...p.default];
                }
            } else {
                vec = [...p.default];
            }
            resolved[p.name] = vec.map((x) => {
                let v = Number.isFinite(x) ? x : 0.0;
                if (p.min !== undefined) v = Math.max(p.min, v);
                if (p.max !== undefined) v = Math.min(p.max, v);
                return v;
            });
        } else if (p.type === "color") {
            if (Array.isArray(raw) && raw.length === 3) {
                resolved[p.name] = raw.map((c) => Math.max(0, Math.min(1, Number(c))));
            } else if (typeof raw === "string") {
                try {
                    resolved[p.name] = parseColor(raw).rgb;
                } catch {
                    resolved[p.name] = p.rgb ? [...p.rgb] : hexToRgb01(p.default);
                }
            } else {
                resolved[p.name] = p.rgb ? [...p.rgb] : hexToRgb01(p.default);
            }
        } else if (p.type === "bool") {
            if (typeof raw === "boolean") resolved[p.name] = raw;
            else if (typeof raw === "number") resolved[p.name] = Boolean(raw);
            else if (typeof raw === "string") {
                try {
                    resolved[p.name] = parseBool(raw);
                } catch {
                    resolved[p.name] = Boolean(p.default);
                }
            } else {
                resolved[p.name] = Boolean(p.default);
            }
        }
    }
    return resolved;
}
