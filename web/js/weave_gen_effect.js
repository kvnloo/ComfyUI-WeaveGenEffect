/**
 * ComfyUI Nodes 2.0 frontend extension for ComfyUI-WeaveGenEffect.
 *
 * Hooks `WeaveGenEffectCompile` and `WeaveGenEffectRender`:
 * - Parses `// @param` declarations via shared `param_parser.js`
 * - Dynamically creates, updates, and removes typed Nodes 2.0 controls
 *   (sliders for float/int, color pickers for color, toggles for bool,
 *    multi-axis controls for vec2/vec3)
 * - Embeds a real-time 60fps WebGL2 shader preview canvas inside the node
 *   with live uniform binding, drag-to-scrub `u_time`, and error badge display
 * - Syncs all parameter changes into `overrides_json` & `time_sec` for workflow save/run
 */

import { app } from "../../scripts/app.js";
import { validateShader, resolveParamValues } from "./param_parser.js";
import { WeaveWebGL2Preview } from "./webgl_preview.js";

const TARGET_NODE_CLASSES = new Set(["WeaveGenEffectCompile", "WeaveGenEffectRender"]);

const DEFAULT_PREVIEW_SHADER = `// @param u_refraction float default=0.55 min=0.0 max=1.5 step=0.01 label="Refraction"
// @param u_dispersion float default=0.52 min=0.0 max=1.5 step=0.01 label="Spectral Dispersion"
// @param u_flutes float default=18.0 min=2.0 max=64.0 step=1.0 label="Flute Rib Count"
// @param u_tint color default=#cce8ff label="Glass Tint"
// @param u_animate bool default=true label="Animate Shimmer"
uniform sampler2D u_tex;
uniform vec2 u_resolution;
uniform float u_time;
uniform float u_refraction;
uniform float u_dispersion;
uniform float u_flutes;
uniform vec3 u_tint;
uniform bool u_animate;
void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 uv = fragCoord / max(u_resolution, vec2(1.0));
    float t = u_animate ? u_time * 0.75 : 0.0;
    float phase = uv.x * u_flutes * 6.2831853 + sin(uv.y * 5.0 + t) * 0.35;
    float slope = cos(phase);
    vec2 ref = vec2(slope * 0.022 * u_refraction, 0.0);
    vec2 disp = vec2(slope * 0.014 * u_dispersion, 0.0);
    float r = texture(u_tex, clamp(uv + ref + disp, 0.001, 0.999)).r;
    float g = texture(u_tex, clamp(uv + ref, 0.001, 0.999)).g;
    float b = texture(u_tex, clamp(uv + ref - disp, 0.001, 0.999)).b;
    vec3 col = mix(vec3(r, g, b), vec3(r, g, b) * u_tint, 0.25) + u_tint * pow(abs(slope), 3.0) * 0.22 * u_refraction;
    fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
`;

function injectStylesOnce() {
    if (document.getElementById("weave-gen-effect-styles")) return;
    const style = document.createElement("style");
    style.id = "weave-gen-effect-styles";
    style.textContent = `
        .weave-panel {
            display: flex;
            flex-direction: column;
            gap: 8px;
            padding: 8px;
            width: 100%;
            box-sizing: border-box;
            background: var(--comfy-menu-bg, #14161f);
            border: 1px solid var(--border-color, rgba(255, 255, 255, 0.12));
            border-radius: 8px;
            color: var(--input-text, #e6eaf5);
            font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            font-size: 11px;
        }
        .weave-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 6px;
        }
        .weave-badge {
            display: inline-flex;
            align-items: center;
            gap: 5px;
            padding: 2px 8px;
            border-radius: 999px;
            font-size: 10px;
            font-weight: 600;
            letter-spacing: 0.03em;
            white-space: nowrap;
        }
        .weave-badge.ok {
            background: rgba(34, 197, 94, 0.16);
            color: #4ade80;
            border: 1px solid rgba(74, 222, 128, 0.35);
        }
        .weave-badge.warn {
            background: rgba(250, 204, 21, 0.16);
            color: #facc15;
            border: 1px solid rgba(250, 204, 21, 0.35);
        }
        .weave-badge.err {
            background: rgba(239, 68, 68, 0.18);
            color: #f87171;
            border: 1px solid rgba(248, 113, 113, 0.45);
        }
        .weave-canvas-wrap {
            position: relative;
            width: 100%;
            aspect-ratio: 4 / 3;
            background: #0a0c14;
            border-radius: 6px;
            overflow: hidden;
            border: 1px solid rgba(255, 255, 255, 0.1);
        }
        .weave-canvas {
            width: 100%;
            height: 100%;
            display: block;
            touch-action: none;
        }
        .weave-scrub-hud {
            position: absolute;
            left: 6px;
            right: 6px;
            bottom: 6px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 3px 6px;
            background: rgba(10, 12, 20, 0.72);
            backdrop-filter: blur(4px);
            border-radius: 4px;
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            font-size: 10px;
            color: #c9d5ee;
            pointer-events: auto;
        }
        .weave-btn {
            background: rgba(255, 255, 255, 0.08);
            color: inherit;
            border: 1px solid rgba(255, 255, 255, 0.14);
            border-radius: 4px;
            padding: 2px 6px;
            font-size: 10px;
            cursor: pointer;
        }
        .weave-btn:hover {
            background: rgba(255, 255, 255, 0.16);
        }
        .weave-errors {
            display: none;
            padding: 6px 8px;
            border-radius: 5px;
            background: rgba(239, 68, 68, 0.12);
            border: 1px solid rgba(248, 113, 113, 0.35);
            color: #fecaca;
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            font-size: 10px;
            line-height: 1.4;
            max-height: 92px;
            overflow-y: auto;
            white-space: pre-wrap;
        }
        .weave-controls {
            display: flex;
            flex-direction: column;
            gap: 6px;
        }
        .weave-row {
            display: grid;
            grid-template-columns: 1fr auto;
            align-items: center;
            gap: 4px 8px;
            padding: 4px 6px;
            border-radius: 5px;
            background: rgba(255, 255, 255, 0.035);
        }
        .weave-row-label {
            font-size: 11px;
            font-weight: 500;
            color: #d6def0;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
        }
        .weave-row-val {
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            font-size: 10px;
            color: #93c5fd;
        }
        .weave-slider {
            grid-column: 1 / -1;
            width: 100%;
            accent-color: #60a5fa;
            cursor: pointer;
            margin: 0;
        }
        .weave-vec-grid {
            grid-column: 1 / -1;
            display: grid;
            gap: 4px;
        }
        .weave-vec-axis {
            display: flex;
            align-items: center;
            gap: 6px;
        }
        .weave-color-input {
            width: 28px;
            height: 20px;
            border: none;
            background: transparent;
            cursor: pointer;
            padding: 0;
        }
        .weave-toggle {
            accent-color: #34d399;
            width: 15px;
            height: 15px;
            cursor: pointer;
        }
    `;
    document.head.appendChild(style);
}

function findWidget(node, name) {
    return (node.widgets || []).find((w) => w.name === name) || null;
}

function parseJsonSafe(str, fallback) {
    try {
        const parsed = JSON.parse(str);
        return parsed ?? fallback;
    } catch {
        return fallback;
    }
}

/**
 * Dynamically reconcile DOM controls in `container` against parsed `@param` list.
 * Creates new controls, updates labels/ranges/values, and removes stale controls.
 */
export function reconcileDynamicControls({ container, params, overrides, onChange }) {
    const existingRows = new Map();
    for (const el of Array.from(container.querySelectorAll("[data-param-name]"))) {
        existingRows.set(el.dataset.paramName, el);
    }

    const nextNames = new Set((params || []).map((p) => p.name));
    for (const [name, el] of existingRows.entries()) {
        if (!nextNames.has(name)) {
            el.remove();
        }
    }

    for (const p of params || []) {
        const currentVal = Object.prototype.hasOwnProperty.call(overrides, p.name) ? overrides[p.name] : p.default;
        const oldRow = existingRows.get(p.name);
        if (oldRow && oldRow.dataset.paramType !== p.type) {
            oldRow.remove();
        }

        let row = container.querySelector(`[data-param-name="${CSS.escape(p.name)}"]`);
        if (!row) {
            row = document.createElement("div");
            row.className = "weave-row";
            row.dataset.paramName = p.name;
            row.dataset.paramType = p.type;
            container.appendChild(row);
        }

        // Rebuild inner control cleanly when structure changes or first mount
        const sig = `${p.type}|${p.min ?? ""}|${p.max ?? ""}|${p.step ?? ""}|${p.label}`;
        if (row.dataset.paramSig !== sig) {
            row.dataset.paramSig = sig;
            row.innerHTML = "";

            const label = document.createElement("span");
            label.className = "weave-row-label";
            label.textContent = p.label || p.name;
            label.title = `${p.name} (${p.type})`;
            row.appendChild(label);

            if (p.type === "float" || p.type === "int") {
                const valEl = document.createElement("span");
                valEl.className = "weave-row-val";
                valEl.dataset.role = "value";
                row.appendChild(valEl);

                const slider = document.createElement("input");
                slider.type = "range";
                slider.className = "weave-slider";
                slider.min = String(p.min ?? 0);
                slider.max = String(p.max ?? (p.type === "int" ? 10 : 1));
                slider.step = String(p.step ?? (p.type === "int" ? 1 : 0.01));
                slider.dataset.role = "input";
                slider.addEventListener("input", () => {
                    const num = p.type === "int" ? Math.round(Number(slider.value)) : Number(slider.value);
                    valEl.textContent = p.type === "int" ? String(num) : num.toFixed(2);
                    onChange(p.name, num);
                });
                row.appendChild(slider);
            } else if (p.type === "color") {
                const right = document.createElement("div");
                right.style.cssText = "display:flex;align-items:center;gap:6px;";
                const hexEl = document.createElement("span");
                hexEl.className = "weave-row-val";
                hexEl.dataset.role = "value";
                const picker = document.createElement("input");
                picker.type = "color";
                picker.className = "weave-color-input";
                picker.dataset.role = "input";
                picker.addEventListener("input", () => {
                    hexEl.textContent = picker.value.toLowerCase();
                    onChange(p.name, picker.value.toLowerCase());
                });
                right.appendChild(hexEl);
                right.appendChild(picker);
                row.appendChild(right);
            } else if (p.type === "bool") {
                const right = document.createElement("div");
                right.style.cssText = "display:flex;align-items:center;gap:6px;";
                const valEl = document.createElement("span");
                valEl.className = "weave-row-val";
                valEl.dataset.role = "value";
                const toggle = document.createElement("input");
                toggle.type = "checkbox";
                toggle.className = "weave-toggle";
                toggle.dataset.role = "input";
                toggle.addEventListener("change", () => {
                    valEl.textContent = toggle.checked ? "ON" : "OFF";
                    onChange(p.name, toggle.checked);
                });
                right.appendChild(valEl);
                right.appendChild(toggle);
                row.appendChild(right);
            } else if (p.type === "vec2" || p.type === "vec3") {
                const dims = p.type === "vec2" ? 2 : 3;
                const axisNames = ["X", "Y", "Z"];
                const valEl = document.createElement("span");
                valEl.className = "weave-row-val";
                valEl.dataset.role = "value";
                row.appendChild(valEl);

                const grid = document.createElement("div");
                grid.className = "weave-vec-grid";
                for (let axis = 0; axis < dims; axis++) {
                    const line = document.createElement("div");
                    line.className = "weave-vec-axis";
                    const tag = document.createElement("span");
                    tag.style.cssText = "font-size:10px;opacity:0.7;width:10px;";
                    tag.textContent = axisNames[axis];
                    const sl = document.createElement("input");
                    sl.type = "range";
                    sl.className = "weave-slider";
                    sl.style.flex = "1";
                    sl.min = String(p.min ?? -1);
                    sl.max = String(p.max ?? 1);
                    sl.step = String(p.step ?? 0.01);
                    sl.dataset.axis = String(axis);
                    sl.addEventListener("input", () => {
                        const vec = Array.from(grid.querySelectorAll("input[data-axis]")).map((el) =>
                            Number(el.value)
                        );
                        valEl.textContent = vec.map((v) => v.toFixed(2)).join(", ");
                        onChange(p.name, vec);
                    });
                    line.appendChild(tag);
                    line.appendChild(sl);
                    grid.appendChild(line);
                }
                row.appendChild(grid);
            }
        }

        // Sync displayed control state with currentVal
        if (p.type === "float" || p.type === "int") {
            const slider = row.querySelector('[data-role="input"]');
            const valEl = row.querySelector('[data-role="value"]');
            const num = Number(currentVal);
            if (slider) slider.value = String(num);
            if (valEl) valEl.textContent = p.type === "int" ? String(Math.round(num)) : num.toFixed(2);
        } else if (p.type === "color") {
            const picker = row.querySelector('[data-role="input"]');
            const valEl = row.querySelector('[data-role="value"]');
            const hex = typeof currentVal === "string" && currentVal.startsWith("#") ? currentVal : p.default;
            if (picker) picker.value = hex;
            if (valEl) valEl.textContent = hex.toLowerCase();
        } else if (p.type === "bool") {
            const toggle = row.querySelector('[data-role="input"]');
            const valEl = row.querySelector('[data-role="value"]');
            const flag = Boolean(currentVal);
            if (toggle) toggle.checked = flag;
            if (valEl) valEl.textContent = flag ? "ON" : "OFF";
        } else if (p.type === "vec2" || p.type === "vec3") {
            const vec = Array.isArray(currentVal) ? currentVal : p.default;
            const valEl = row.querySelector('[data-role="value"]');
            row.querySelectorAll("input[data-axis]").forEach((sl, idx) => {
                sl.value = String(vec[idx] ?? 0);
            });
            if (valEl) valEl.textContent = vec.map((v) => Number(v).toFixed(2)).join(", ");
        }
    }
}

function mountWeaveNodeUI(node) {
    injectStylesOnce();

    const isCompileNode = node.comfyClass === "WeaveGenEffectCompile";
    const root = document.createElement("div");
    root.className = "weave-panel";

    // Top status & reset bar
    const header = document.createElement("div");
    header.className = "weave-header";
    const badge = document.createElement("span");
    badge.className = "weave-badge ok";
    badge.textContent = "WEAVE READY";

    const resetBtn = document.createElement("button");
    resetBtn.type = "button";
    resetBtn.className = "weave-btn";
    resetBtn.textContent = "Reset";
    header.appendChild(badge);
    header.appendChild(resetBtn);
    root.appendChild(header);

    // Live 60fps WebGL2 canvas preview + drag-to-scrub u_time HUD
    const canvasWrap = document.createElement("div");
    canvasWrap.className = "weave-canvas-wrap";
    const canvas = document.createElement("canvas");
    canvas.className = "weave-canvas";
    canvas.width = 320;
    canvas.height = 240;

    const hud = document.createElement("div");
    hud.className = "weave-scrub-hud";
    const playBtn = document.createElement("button");
    playBtn.type = "button";
    playBtn.className = "weave-btn";
    playBtn.textContent = "Pause";
    const timeReadout = document.createElement("span");
    timeReadout.textContent = "u_time: 0.00s (drag to scrub)";
    hud.appendChild(playBtn);
    hud.appendChild(timeReadout);

    canvasWrap.appendChild(canvas);
    canvasWrap.appendChild(hud);
    root.appendChild(canvasWrap);

    // Structured error box
    const errorBox = document.createElement("div");
    errorBox.className = "weave-errors";
    root.appendChild(errorBox);

    // Dynamic `@param` controls container
    const controlsWrap = document.createElement("div");
    controlsWrap.className = "weave-controls";
    root.appendChild(controlsWrap);

    const state = {
        shaderCode: "",
        targetLang: "glsl_webgl2",
        params: [],
        overrides: {},
    };

    const overridesWidget = findWidget(node, "overrides_json");
    const timeWidget = findWidget(node, "time_sec");
    if (overridesWidget && typeof overridesWidget.value === "string") {
        state.overrides = parseJsonSafe(overridesWidget.value, {});
    }

    const preview = new WeaveWebGL2Preview(canvas, {
        onTimeChange: (t) => {
            timeReadout.textContent = `u_time: ${t.toFixed(2)}s (drag to scrub)`;
            if (timeWidget && !preview.playing) {
                timeWidget.value = Number(t.toFixed(3));
            }
        },
    });
    preview.start();

    playBtn.addEventListener("click", () => {
        preview.setPlaying(!preview.playing);
        playBtn.textContent = preview.playing ? "Pause" : "Play";
        if (!preview.playing && timeWidget) {
            timeWidget.value = Number(preview.timeSec.toFixed(3));
        }
    });

    function syncOverridesToWidget() {
        preview.setOverrides(state.overrides);
        if (overridesWidget) {
            overridesWidget.value = JSON.stringify(state.overrides, null, 2);
            node.setDirtyCanvas?.(true, true);
        }
    }

    resetBtn.addEventListener("click", () => {
        state.overrides = {};
        for (const p of state.params) {
            state.overrides[p.name] = Array.isArray(p.default) ? [...p.default] : p.default;
        }
        reconcileDynamicControls({
            container: controlsWrap,
            params: state.params,
            overrides: state.overrides,
            onChange: handleParamChange,
        });
        syncOverridesToWidget();
    });

    function handleParamChange(name, val) {
        state.overrides[name] = val;
        syncOverridesToWidget();
    }

    function applyShaderSource(shaderCode, targetLang = "glsl_webgl2") {
        const code = (shaderCode || "").trim() ? shaderCode : DEFAULT_PREVIEW_SHADER;
        state.shaderCode = code;
        state.targetLang = targetLang;

        const report = validateShader(code, targetLang);
        state.params = report.params;

        // Drop stale override keys not in the new shader's @param manifest
        const validNames = new Set(state.params.map((p) => p.name));
        for (const key of Object.keys(state.overrides)) {
            if (!validNames.has(key)) delete state.overrides[key];
        }
        for (const p of state.params) {
            if (!Object.prototype.hasOwnProperty.call(state.overrides, p.name)) {
                state.overrides[p.name] = Array.isArray(p.default) ? [...p.default] : p.default;
            }
        }

        reconcileDynamicControls({
            container: controlsWrap,
            params: state.params,
            overrides: state.overrides,
            onChange: handleParamChange,
        });

        let glError = null;
        if (report.valid && targetLang === "glsl_webgl2") {
            const compiled = preview.compile(code, report.params, report.uniforms);
            if (!compiled.ok) glError = compiled.error;
        }

        const allErrors = [...report.errors];
        if (glError) {
            allErrors.push({ code: "WEBGL2_COMPILE_ERROR", message: glError });
        }

        if (allErrors.length > 0) {
            badge.className = "weave-badge err";
            badge.textContent = `ERROR · ${allErrors.length} issue${allErrors.length === 1 ? "" : "s"}`;
            errorBox.style.display = "block";
            errorBox.textContent = allErrors
                .map((e) => `[${e.code}]${e.line ? ` L${e.line}` : ""}: ${e.message}`)
                .join("\n");
        } else if (report.warnings.length > 0) {
            badge.className = "weave-badge warn";
            badge.textContent = `WARN · ${state.params.length} params`;
            errorBox.style.display = "block";
            errorBox.textContent = report.warnings
                .map((w) => `[${w.code}]${w.line ? ` L${w.line}` : ""}: ${w.message}`)
                .join("\n");
        } else {
            badge.className = "weave-badge ok";
            const modeTag = targetLang === "three_tsl" ? "TSL" : "GLSL 60fps";
            badge.textContent = `${modeTag} · ${state.params.length} params`;
            errorBox.style.display = "none";
            errorBox.textContent = "";
        }

        preview.setOverrides(resolveParamValues(state.params, state.overrides));
        syncOverridesToWidget();
    }

    // Mount as a Nodes 2.0 DOM widget
    node.addDOMWidget("weave_gen_effect_panel", "div", root, {
        serialize: false,
        getMinHeight: () => 340,
    });

    // Attach controller reference so Compile node can push compiled shaders downstream
    node.__weaveGenEffect = {
        applyShaderSource,
        preview,
        state,
    };

    // Hook widget edits for live reactive re-parse
    const codeWidget = findWidget(node, isCompileNode ? "existing_shader_code" : "shader_code");
    const langWidget = findWidget(node, "target_lang");
    if (codeWidget) {
        const origCallback = codeWidget.callback;
        codeWidget.callback = function (...args) {
            const ret = origCallback?.apply(this, args);
            applyShaderSource(codeWidget.value, langWidget?.value || "glsl_webgl2");
            return ret;
        };
    }

    // Hook ComfyUI execution UI payload to sync compiled shaders & propagate to downstream Render nodes
    const origOnExecuted = node.onExecuted;
    node.onExecuted = function (message) {
        origOnExecuted?.call(this, message);
        const compiledCode = message?.shader_code?.[0];
        const compiledLang = message?.target_lang?.[0] || langWidget?.value || "glsl_webgl2";
        if (compiledCode) {
            applyShaderSource(compiledCode, compiledLang);

            // Propagate compiled shader to downstream connected WeaveGenEffectRender nodes
            if (isCompileNode && node.outputs?.[0]?.links && app.graph) {
                for (const linkId of node.outputs[0].links) {
                    const link = app.graph.links?.[linkId];
                    const targetNode = link ? app.graph.getNodeById?.(link.target_id) : null;
                    if (targetNode?.comfyClass === "WeaveGenEffectRender" && targetNode.__weaveGenEffect) {
                        targetNode.__weaveGenEffect.applyShaderSource(compiledCode, compiledLang);
                    }
                }
            }
        }
    };

    // Cleanly dispose WebGL2 context & RAF loop on node delete
    const origOnRemoved = node.onRemoved;
    node.onRemoved = function () {
        preview.dispose();
        return origOnRemoved?.call(this);
    };

    // Initial render with existing shader or default preview preset
    applyShaderSource(codeWidget?.value || DEFAULT_PREVIEW_SHADER, langWidget?.value || "glsl_webgl2");
    if (Array.isArray(node.size)) {
        node.size = [Math.max(node.size[0] || 360, 360), Math.max(node.size[1] || 520, 520)];
    }
}

app.registerExtension({
    name: "Weave.GenEffect",
    async nodeCreated(node) {
        if (!TARGET_NODE_CLASSES.has(node.comfyClass)) return;
        mountWeaveNodeUI(node);
    },
});
