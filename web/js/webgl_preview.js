/**
 * Reusable 60fps WebGL2 live shader preview engine for ComfyUI Nodes 2.0
 * (`weave_gen_effect.js`) and the standalone interactive workbench (`demo.html`).
 */

import { resolveParamValues } from "./param_parser.js";

const VERTEX_SHADER_300ES = `#version 300 es
precision highp float;
const vec2 POS[3] = vec2[3](
    vec2(-1.0, -1.0),
    vec2( 3.0, -1.0),
    vec2(-1.0,  3.0)
);
void main() {
    gl_Position = vec4(POS[gl_VertexID], 0.0, 1.0);
}
`;

/**
 * Wrap canonical `mainImage(out vec4 fragColor, in vec2 fragCoord)` GLSL into a
 * complete WebGL2 `#version 300 es` fragment shader with optional split comparison.
 */
export function wrapWebGL2FragmentShader(shaderCode, { enableSplitCompare = false } = {}) {
    let body = String(shaderCode || "")
        .replace(/^\s*#\s*version\b.*$/gm, "")
        .replace(/^\s*precision\s+(?:lowp|mediump|highp)\s+(?:float|int|sampler2D)\s*;\s*$/gm, "");

    if (/\bvoid\s+main\s*\(\s*(?:void)?\s*\)/.test(body)) {
        return `#version 300 es\nprecision highp float;\n${body}\n`;
    }

    const splitDecl = enableSplitCompare ? "uniform float u_weave_split;\n" : "";
    const splitLogic = enableSplitCompare
        ? `
    vec2 uv = gl_FragCoord.xy / max(u_resolution, vec2(1.0));
    if (u_weave_split > 0.001 && uv.x < u_weave_split) {
        vec3 orig = texture(u_tex, clamp(uv, 0.001, 0.999)).rgb;
        float seam = 1.0 - smoothstep(0.0, 2.0 / max(u_resolution.x, 1.0), abs(uv.x - u_weave_split));
        weave_outColor = vec4(mix(orig, vec3(1.0), seam * 0.85), 1.0);
        return;
    }`
        : "";

    return `#version 300 es
precision highp float;
out vec4 weave_outColor;
${splitDecl}
${body}

void main() {${splitLogic}
    vec4 c = vec4(0.0, 0.0, 0.0, 1.0);
    mainImage(c, gl_FragCoord.xy);
    weave_outColor = vec4(clamp(c.rgb, 0.0, 1.0), 1.0);
}
`;
}

/**
 * Generate a rich high-contrast studio test card canvas so every effect
 * (refraction, bloom, CRT, risograph, liquid chrome, halation) renders vividly.
 */
export function createStudioTestCardCanvas(width = 512, height = 384) {
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d");

    // Deep midnight-indigo studio backdrop gradient
    const bg = ctx.createLinearGradient(0, 0, width, height);
    bg.addColorStop(0.0, "#0b1024");
    bg.addColorStop(0.45, "#191536");
    bg.addColorStop(1.0, "#102437");
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, width, height);

    // Subtle precision architectural grid
    ctx.strokeStyle = "rgba(180, 210, 255, 0.09)";
    ctx.lineWidth = 1;
    const step = Math.max(16, Math.round(width / 16));
    for (let x = 0; x <= width; x += step) {
        ctx.beginPath();
        ctx.moveTo(x + 0.5, 0);
        ctx.lineTo(x + 0.5, height);
        ctx.stroke();
    }
    for (let y = 0; y <= height; y += step) {
        ctx.beginPath();
        ctx.moveTo(0, y + 0.5);
        ctx.lineTo(width, y + 0.5);
        ctx.stroke();
    }

    // Warm sun-gold glow orb (top-right, triggers bloom + halation!)
    const sunX = width * 0.74;
    const sunY = height * 0.30;
    const sunR = Math.min(width, height) * 0.24;
    const sunGrad = ctx.createRadialGradient(sunX, sunY, 4, sunX, sunY, sunR);
    sunGrad.addColorStop(0.0, "#fffef0");
    sunGrad.addColorStop(0.28, "#ffba49");
    sunGrad.addColorStop(0.62, "#ff4d6d");
    sunGrad.addColorStop(1.0, "rgba(255, 77, 109, 0)");
    ctx.fillStyle = sunGrad;
    ctx.beginPath();
    ctx.arc(sunX, sunY, sunR, 0, Math.PI * 2);
    ctx.fill();

    // Sculpted chrome-editorial sphere (center-left)
    const sx = width * 0.33;
    const sy = height * 0.48;
    const sr = Math.min(width, height) * 0.23;
    const sphereGrad = ctx.createRadialGradient(sx - sr * 0.32, sy - sr * 0.32, sr * 0.06, sx, sy, sr);
    sphereGrad.addColorStop(0.0, "#ffffff");
    sphereGrad.addColorStop(0.22, "#7ee8fa");
    sphereGrad.addColorStop(0.58, "#3a56d4");
    sphereGrad.addColorStop(0.88, "#18143c");
    sphereGrad.addColorStop(1.0, "#ff5c8a");
    ctx.fillStyle = sphereGrad;
    ctx.beginPath();
    ctx.arc(sx, sy, sr, 0, Math.PI * 2);
    ctx.fill();

    // Crisp luminous cyan ring accent
    ctx.strokeStyle = "#6ef3ff";
    ctx.lineWidth = Math.max(2, width * 0.006);
    ctx.beginPath();
    ctx.arc(sx, sy, sr * 1.15, -0.8, 2.3);
    ctx.stroke();

    // High-contrast diagonal geometric stripes (great for fluted glass + CRT!)
    ctx.save();
    ctx.beginPath();
    ctx.rect(width * 0.57, height * 0.54, width * 0.35, height * 0.22);
    ctx.clip();
    const stripeColors = ["#fff6eb", "#ff3b5c", "#0e1326", "#ffd166", "#00bbf9", "#0e1326"];
    const sw = (width * 0.35) / stripeColors.length;
    stripeColors.forEach((col, i) => {
        ctx.fillStyle = col;
        ctx.fillRect(width * 0.57 + i * sw, height * 0.54, sw + 1, height * 0.22);
    });
    ctx.restore();

    // Color calibration strip along bottom
    const swatches = ["#ff3b5c", "#ff9f1c", "#ffe66d", "#2ec4b6", "#3a86ff", "#9b5de5", "#f8f9fa", "#141625"];
    const barY = height * 0.84;
    const barH = height * 0.09;
    const barW = (width * 0.84) / swatches.length;
    swatches.forEach((hex, idx) => {
        ctx.fillStyle = hex;
        ctx.fillRect(width * 0.08 + idx * barW, barY, barW + 0.5, barH);
    });

    // Crisp editorial typography header
    ctx.fillStyle = "rgba(255, 255, 255, 0.94)";
    ctx.font = `700 ${Math.max(13, Math.round(height * 0.055))}px ui-monospace, SFMono-Regular, Menlo, monospace`;
    ctx.fillText("WEAVE // GEN EFFECT", width * 0.08, height * 0.14);

    ctx.fillStyle = "rgba(180, 232, 255, 0.82)";
    ctx.font = `500 ${Math.max(10, Math.round(height * 0.032))}px ui-monospace, SFMono-Regular, Menlo, monospace`;
    ctx.fillText("LIVE GLSL 300 ES · 60 FPS", width * 0.08, height * 0.20);

    return canvas;
}

export class WeaveWebGL2Preview {
    constructor(canvas, options = {}) {
        this.canvas = canvas;
        this.enableSplitCompare = Boolean(options.enableSplitCompare);
        this.onTimeChange = typeof options.onTimeChange === "function" ? options.onTimeChange : null;

        this.gl = canvas.getContext("webgl2", {
            alpha: false,
            antialias: false,
            preserveDrawingBuffer: true,
            powerPreference: "high-performance",
        });

        this.program = null;
        this.vao = null;
        this.texture = null;
        this.uniformLocs = new Map();
        this.params = [];
        this.uniformTypes = {};
        this.overrides = {};
        this.timeSec = 0.0;
        this.splitRatio = 0.0;
        this.playing = true;
        this._rafId = null;
        this._lastTickMs = 0;
        this._scrubbing = false;
        this._scrubStartX = 0;
        this._scrubStartTime = 0;
        this._disposed = false;

        if (this.gl) {
            this.vao = this.gl.createVertexArray();
            this.setImage(createStudioTestCardCanvas(canvas.width || 512, canvas.height || 384));
        }

        this._bindScrubEvents();
    }

    get isSupported() {
        return Boolean(this.gl);
    }

    _bindScrubEvents() {
        this._onPointerDown = (e) => {
            if (e.button !== 0) return;
            this._scrubbing = true;
            this._scrubStartX = e.clientX;
            this._scrubStartTime = this.timeSec;
            this.canvas.setPointerCapture?.(e.pointerId);
            this.canvas.style.cursor = "ew-resize";
        };
        this._onPointerMove = (e) => {
            if (!this._scrubbing) return;
            const dx = e.clientX - this._scrubStartX;
            const nextTime = Math.max(0, this._scrubStartTime + dx * 0.015);
            this.setTime(nextTime);
            this.onTimeChange?.(nextTime);
        };
        this._onPointerUp = (e) => {
            if (!this._scrubbing) return;
            this._scrubbing = false;
            this.canvas.releasePointerCapture?.(e.pointerId);
            this.canvas.style.cursor = "grab";
        };

        this.canvas.style.cursor = "grab";
        this.canvas.addEventListener("pointerdown", this._onPointerDown);
        this.canvas.addEventListener("pointermove", this._onPointerMove);
        this.canvas.addEventListener("pointerup", this._onPointerUp);
        this.canvas.addEventListener("pointercancel", this._onPointerUp);
    }

    setImage(source) {
        const gl = this.gl;
        if (!gl || !source) return;
        if (this.texture) {
            gl.deleteTexture(this.texture);
        }
        const tex = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
        gl.bindTexture(gl.TEXTURE_2D, null);
        this.texture = tex;
        this.renderOnce();
    }

    compile(shaderCode, params = [], uniformTypes = {}) {
        const gl = this.gl;
        if (!gl) {
            return { ok: false, error: "WebGL2 context is unavailable in this browser." };
        }

        const vert = gl.createShader(gl.VERTEX_SHADER);
        gl.shaderSource(vert, VERTEX_SHADER_300ES);
        gl.compileShader(vert);
        if (!gl.getShaderParameter(vert, gl.COMPILE_STATUS)) {
            const log = gl.getShaderInfoLog(vert) || "Vertex shader compile failed";
            gl.deleteShader(vert);
            return { ok: false, error: log };
        }

        const fragSrc = wrapWebGL2FragmentShader(shaderCode, {
            enableSplitCompare: this.enableSplitCompare,
        });
        const frag = gl.createShader(gl.FRAGMENT_SHADER);
        gl.shaderSource(frag, fragSrc);
        gl.compileShader(frag);
        if (!gl.getShaderParameter(frag, gl.COMPILE_STATUS)) {
            const log = gl.getShaderInfoLog(frag) || "Fragment shader compile failed";
            gl.deleteShader(vert);
            gl.deleteShader(frag);
            return { ok: false, error: log };
        }

        const prog = gl.createProgram();
        gl.attachShader(prog, vert);
        gl.attachShader(prog, frag);
        gl.linkProgram(prog);
        gl.deleteShader(vert);
        gl.deleteShader(frag);

        if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
            const log = gl.getProgramInfoLog(prog) || "Program link failed";
            gl.deleteProgram(prog);
            return { ok: false, error: log };
        }

        if (this.program) {
            gl.deleteProgram(this.program);
        }
        this.program = prog;
        this.params = Array.isArray(params) ? params : [];
        this.uniformTypes = uniformTypes || {};
        this.uniformLocs.clear();

        for (const name of ["u_tex", "u_resolution", "u_time", "u_weave_split"]) {
            const loc = gl.getUniformLocation(prog, name);
            if (loc !== null) this.uniformLocs.set(name, loc);
        }
        for (const p of this.params) {
            const loc = gl.getUniformLocation(prog, p.name);
            if (loc !== null) this.uniformLocs.set(p.name, loc);
        }

        this.renderOnce();
        return { ok: true, error: null };
    }

    setOverrides(overrides) {
        this.overrides = { ...(overrides || {}) };
        if (!this.playing) this.renderOnce();
    }

    setTime(timeSec) {
        this.timeSec = Math.max(0, Number(timeSec) || 0);
        this.renderOnce();
    }

    setSplitRatio(ratio) {
        this.splitRatio = Math.max(0, Math.min(1, Number(ratio) || 0));
        this.renderOnce();
    }

    setPlaying(playing) {
        this.playing = Boolean(playing);
        if (this.playing) {
            this.start();
        } else if (this._rafId !== null) {
            cancelAnimationFrame(this._rafId);
            this._rafId = null;
        }
    }

    start() {
        if (this._disposed || this._rafId !== null || !this.gl) return;
        this._lastTickMs = performance.now();
        const tick = (now) => {
            if (this._disposed) return;
            const dt = Math.min(0.1, Math.max(0, (now - this._lastTickMs) / 1000));
            this._lastTickMs = now;
            if (this.playing && !this._scrubbing) {
                this.timeSec += dt;
                this.onTimeChange?.(this.timeSec);
            }
            this.renderOnce();
            if (this.playing) {
                this._rafId = requestAnimationFrame(tick);
            } else {
                this._rafId = null;
            }
        };
        this._rafId = requestAnimationFrame(tick);
    }

    renderOnce() {
        const gl = this.gl;
        if (!gl || !this.program || !this.texture) return;

        gl.viewport(0, 0, this.canvas.width, this.canvas.height);
        gl.useProgram(this.program);
        gl.bindVertexArray(this.vao);

        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, this.texture);

        const locTex = this.uniformLocs.get("u_tex");
        if (locTex) gl.uniform1i(locTex, 0);
        const locRes = this.uniformLocs.get("u_resolution");
        if (locRes) gl.uniform2f(locRes, this.canvas.width, this.canvas.height);
        const locTime = this.uniformLocs.get("u_time");
        if (locTime) gl.uniform1f(locTime, this.timeSec);
        const locSplit = this.uniformLocs.get("u_weave_split");
        if (locSplit) gl.uniform1f(locSplit, this.splitRatio);

        const resolved = resolveParamValues(this.params, this.overrides);
        for (const p of this.params) {
            const loc = this.uniformLocs.get(p.name);
            if (!loc) continue;
            const val = resolved[p.name];
            const utype = this.uniformTypes[p.name] || p.type;

            if (p.type === "float") {
                gl.uniform1f(loc, Number(val));
            } else if (p.type === "int") {
                gl.uniform1i(loc, Math.round(Number(val)));
            } else if (p.type === "bool") {
                if (utype === "float") gl.uniform1f(loc, val ? 1.0 : 0.0);
                else gl.uniform1i(loc, val ? 1 : 0);
            } else if (p.type === "vec2") {
                gl.uniform2f(loc, Number(val[0]), Number(val[1]));
            } else if (p.type === "vec3") {
                gl.uniform3f(loc, Number(val[0]), Number(val[1]), Number(val[2]));
            } else if (p.type === "color") {
                if (utype === "vec4") {
                    gl.uniform4f(loc, Number(val[0]), Number(val[1]), Number(val[2]), 1.0);
                } else {
                    gl.uniform3f(loc, Number(val[0]), Number(val[1]), Number(val[2]));
                }
            }
        }

        gl.drawArrays(gl.TRIANGLES, 0, 3);
        gl.bindVertexArray(null);
    }

    dispose() {
        this._disposed = true;
        if (this._rafId !== null) {
            cancelAnimationFrame(this._rafId);
            this._rafId = null;
        }
        this.canvas.removeEventListener("pointerdown", this._onPointerDown);
        this.canvas.removeEventListener("pointermove", this._onPointerMove);
        this.canvas.removeEventListener("pointerup", this._onPointerUp);
        this.canvas.removeEventListener("pointercancel", this._onPointerUp);
        if (this.gl) {
            if (this.program) this.gl.deleteProgram(this.program);
            if (this.texture) this.gl.deleteTexture(this.texture);
            if (this.vao) this.gl.deleteVertexArray(this.vao);
        }
        this.program = null;
        this.texture = null;
        this.vao = null;
    }
}
