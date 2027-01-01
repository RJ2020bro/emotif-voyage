// Graphics quality and the frame's look: quality tiers with an adaptive governor, a planar reflection of the
// islands and ship in the sea, a half-resolution emissive bloom, ACES tone mapping with a colour grade, a sky
// environment map for the ship's physically based materials, procedural PBR textures and instancing helpers.
//
// Tiers: "high" (desktop): reflection at half resolution, bloom, grade, up to 2x render scale.
//        "medium" (phones, phone VR, VR headsets): 0.4-scale reflection of the near scene (none in stereo), bloom,
//               grade, up to 1.5x.
//        "low" (software GL, weak devices, no half-float targets, performance mode): no extra passes and the
//               cheaper Lambert ship materials: the old cost.
// The governor (Governor below) measures the display's own frame interval first (a 30 fps Low Power Mode cap or a
// 90/120 Hz screen is normal, not slow), then walks a ladder of single steps: render scale above 1x, the
// reflection, bloom, (on phones one scale step,) the post pass, then the render scale and the horizon. A step that
// had to be dropped twice stays off for the session. ?quality=low|medium|high pins the tier and its effects.
import * as THREE from "three";

export type Tier = "low" | "medium" | "high";
const RANK: Record<Tier, number> = { low: 0, medium: 1, high: 2 };

/** What a tier may use. `refl` is the reflection target's scale of the drawing buffer (0 = off). */
export const TIER_SPEC: Record<Tier, { prCap: number; refl: number; bloomLevels: number; samples: number; env: boolean; envSize: number }> = {
  high: { prCap: 2, refl: 0.5, bloomLevels: 5, samples: 4, env: true, envSize: 128 },
  medium: { prCap: 1.5, refl: 0.4, bloomLevels: 4, samples: 4, env: true, envSize: 64 },
  low: { prCap: 1, refl: 0, bloomLevels: 0, samples: 0, env: false, envSize: 0 },
};

export type TierSignals = {
  param: string | null;     // ?quality=
  software: boolean;        // software rasteriser (SwiftShader, llvmpipe, ...): the extra passes would crawl
  mobile: boolean;
  ios: boolean;             // iOS reports no device memory and a capped core count: those signals are skipped there
  headset?: boolean;        // a standalone VR headset's browser (Quest, Pico): at most the medium tier
  cores: number;
  memoryGB: number | null;  // navigator.deviceMemory where the browser tells it
  floatTargets: boolean;    // half-float colour targets render (needed for the HDR scene, bloom and the PMREM)
  perfMode: boolean;        // the app's own performance mode setting
};

/** The starting tier from device signals (pure, so it can be tested). */
export function pickTier(s: TierSignals): { tier: Tier; pinned: boolean } {
  const p = (s.param ?? "").toLowerCase();
  if (p === "low" || p === "medium" || p === "high") return { tier: p === "low" || s.floatTargets ? p : "low", pinned: true };
  if (s.perfMode || s.software || !s.floatTargets) return { tier: "low", pinned: false };
  if (s.mobile || s.headset) return { tier: (s.memoryGB !== null && s.memoryGB < 3) || (!s.ios && s.cores > 0 && s.cores < 4) ? "low" : "medium", pinned: false };
  return { tier: (s.cores > 0 && s.cores <= 2) || (s.memoryGB !== null && s.memoryGB < 4) ? "medium" : "high", pinned: false };
}

export type Signals = TierSignals & { samples: number; gpu: string };

/** Reads the device signals for pickTier from a WebGL 2 context (or none) and the browser. */
export function readSignals(gl: WebGL2RenderingContext | null, search: string, perfMode: boolean): Signals {
  let gpu = "";
  const nav = typeof navigator !== "undefined" ? navigator as Navigator & { deviceMemory?: number } : null;
  const ua = nav?.userAgent ?? "";
  const ios = /iPhone|iPad|iPod/i.test(ua) || (/Macintosh/.test(ua) && (nav?.maxTouchPoints ?? 0) > 1);
  const headset = /OculusBrowser|Quest|Pico|Wolvic|VR Safari/i.test(ua);
  const mobile = ios || /Android|Mobile/i.test(ua);
  let floatTargets = false, samples = 0;
  if (gl) {
    try {
      const ext = gl.getExtension("WEBGL_debug_renderer_info");
      gpu = String(gl.getParameter(ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER) ?? "");
    } catch { /* hidden by the browser */ }
    try {
      // a real test: a half-float texture as a framebuffer's colour attachment must be complete
      if (gl.getExtension("EXT_color_buffer_float") || gl.getExtension("EXT_color_buffer_half_float")) {
        const tex = gl.createTexture(), fb = gl.createFramebuffer();
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, 4, 4, 0, gl.RGBA, gl.HALF_FLOAT, null);
        gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
        floatTargets = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        gl.bindTexture(gl.TEXTURE_2D, null);
        gl.deleteFramebuffer(fb); gl.deleteTexture(tex);
        if (floatTargets) {   // multisampling the HDR target keeps the edges as smooth as the plain render's
          const s = gl.getInternalformatParameter(gl.RENDERBUFFER, gl.RGBA16F, gl.SAMPLES) as Int32Array | null;
          samples = s && s.length ? Math.max(...Array.from(s)) : 0;
        }
      }
    } catch { floatTargets = false; }
  }
  return {
    param: new URLSearchParams(search).get("quality"),
    software: /swiftshader|llvmpipe|softpipe|software|basic render|mesa offscreen/i.test(gpu),
    mobile, ios, headset, cores: nav?.hardwareConcurrency ?? 0, memoryGB: typeof nav?.deviceMemory === "number" ? nav.deviceMemory : null,
    floatTargets, perfMode, samples, gpu,
  };
}

/** Device signals from a throwaway 1x1 WebGL 2 context, read before the real canvas is made: the tier decides
 * whether that canvas multisamples (the plain render) or not (the HDR post pass resolves its own multisampled
 * target, so a multisampled canvas would only waste memory and bandwidth). */
export function probeSignals(search: string, perfMode: boolean): Signals {
  let gl: WebGL2RenderingContext | null = null;
  try {
    const c = document.createElement("canvas");
    c.width = c.height = 1;
    gl = c.getContext("webgl2", { antialias: false, depth: false, stencil: false, powerPreference: "high-performance" });
  } catch { gl = null; }
  const s = readSignals(gl, search, perfMode);
  try { gl?.getExtension("WEBGL_lose_context")?.loseContext(); } catch { /* freed with the canvas */ }
  return s;
}

// ---------------------------------------------------------------- the quality governor (pure, tested in Node)
type Features = { post: boolean; bloom: boolean; refl: number };
/** One rung of the quality ladder: the effects on, the render scale and whether the horizon is drawn nearer. */
export type Rung = Features & { pr: number; near: boolean };

/** The effects a tier allows, best first, each entry one effect less (the last is the plain render). */
export function effectLadder(tier: Tier, pinned: boolean, perf: boolean): Features[] {
  const T = TIER_SPEC[tier], plain = { post: false, bloom: false, refl: 0 };
  const full: Features = { post: T.bloomLevels > 0, bloom: T.bloomLevels > 0, refl: T.refl };
  if (pinned) return [full];
  if (perf || T.bloomLevels === 0) return [plain];
  const out: Features[] = [];
  if (T.refl > 0) out.push(full);
  out.push({ post: true, bloom: true, refl: 0 }, { post: true, bloom: false, refl: 0 }, plain);
  return out;
}

/** The ladder for a device: render-scale steps above 1x (shed first: supersampling costs the most for the least),
 * the start (every effect at 1x), the effects one at a time (on phones one scale step comes before the post pass
 * itself), the scale down to 0.6x, a nearer horizon, and 0.45x as the last resort. `start` is the rung to begin
 * on; the governor may climb above it only through the scale steps. */
export function buildLadder(effects: Features[], maxPR: number, phone: boolean): { rungs: Rung[]; start: number } {
  const r2 = (x: number) => Math.round(x * 100) / 100;
  const base = r2(Math.min(maxPR, 1));
  const above: number[] = [];
  for (let p = maxPR; p > base + 0.06; p *= 0.85) above.push(r2(p));
  const below: number[] = [];
  for (let p = base; p > 0.6 + 1e-3;) { p = Math.max(0.6, p * 0.8); below.push(r2(p)); }
  const E = effects, full = E[0], plain = E[E.length - 1];
  const rungs: Rung[] = above.map(pr => ({ ...full, pr, near: false }));
  const start = rungs.length;
  rungs.push({ ...full, pr: base, near: false });
  if (phone && E.length > 2) {
    for (let i = 1; i <= E.length - 2; i++) rungs.push({ ...E[i], pr: base, near: false });
    const p1 = below[0] ?? base;
    if (below.length) rungs.push({ ...E[E.length - 2], pr: p1, near: false });
    rungs.push({ ...plain, pr: p1, near: false });
    for (const pr of below.slice(1)) rungs.push({ ...plain, pr, near: false });
  } else {
    for (let i = 1; i < E.length; i++) rungs.push({ ...E[i], pr: base, near: false });
    for (const pr of below) rungs.push({ ...plain, pr, near: false });
  }
  const last = rungs[rungs.length - 1];
  rungs.push({ ...last, near: true });
  if (last.pr > 0.45) rungs.push({ ...last, pr: 0.45, near: true });
  return { rungs, start };
}

const RATES = [240, 165, 144, 120, 90, 75, 60, 30];
/** A measured frame interval as the display's (or a cap's) interval: within 10 % of a common refresh rate it is
 * that rate; otherwise the device is falling behind, and the interval it should manage is the fastest rate
 * slower than what was measured but no slower than 60 Hz (a 30 fps cap is only believed when it is steady). */
export function snapInterval(m: number): number {
  for (const hz of RATES) if (Math.abs(m - 1 / hz) <= 0.1 / hz) return 1 / hz;
  let best = 1 / 240;
  for (const hz of RATES) if (hz >= 60 && 1 / hz < m) best = Math.max(best, 1 / hz);
  return best;
}
function median(a: number[]): number { if (!a.length) return 0; const s = [...a].sort((x, y) => x - y); return s[s.length >> 1]; }
/** Frames that keep to one interval (a cap or vsync), as opposed to a GPU that misses frames unevenly. */
function steady(a: number[], m: number): boolean {
  if (a.length < 20 || m <= 0) return false;
  let n = 0; for (const x of a) if (Math.abs(x - m) <= 0.12 * m) n++;
  return n >= 0.8 * a.length;
}

export type GovernorOptions = { grace?: number; warm?: number; capInterval?: number };
/** Decides when to step down or up the ladder from the frame times (a pure state machine: no clock, no DOM).
 * - Warm-up: after a grace period (shader compiles, the first chunks) it takes the median frame interval for
 *   `warm` seconds as the baseline; frames only count as slow above 1.25 x max(baseline, the game's own cap).
 * - Steady frames at a common rate slower than expected (30 fps) could be a cap (iPhone Low Power Mode) or a GPU
 *   that misses every other vsync. A one-second probe on a cheap rung (no post pass) tells them apart: faster
 *   there means the GPU, and shedding goes on; the same means a cap, which becomes the baseline (kept as normal).
 *   This runs at the end of the warm-up and, at most every 30 s, when a steady slower rate appears mid-session.
 * - Single long frames (a compile, a GC) are ignored; a gap over 5 s (a stall) restarts the grace. Frames the
 *   caller didn't draw (a hidden tab) are not passed in at all.
 * - Each decision is one step; noop steps (say the reflection in phone VR, which draws none) are skipped.
 * - A step dropped twice is never raised again this session; nothing is raised above the start except the
 *   render-scale steps above 1x. */
export class Governor {
  rungs: Rung[];
  level: number;
  start: number;
  /** Measured display (or cap) frame interval in seconds; 0 until the warm-up is done. */
  baseline = 0;
  ema = 0;
  /** No raise above this level (a step dropped twice stays off). */
  floor = 0;
  private capInterval: number;
  private warmFor: number;
  private graceLeft: number;
  private warmSamples: number[] = [];
  private warmT = 0;
  private win: number[] = [];
  private winT = 0;
  private slowT = 0;
  private fastT = 0;
  private sinceShed = 1e9;
  private sinceProbe = 1e9;
  private spikes = 0;
  private drops: number[];
  private probe: { from: number; interval: number; samples: number[]; t: number; warm: boolean } | null = null;

  constructor(rungs: Rung[], start: number, o: GovernorOptions = {}) {
    this.rungs = rungs; this.start = start; this.level = start;
    this.capInterval = o.capInterval ?? 0;
    this.warmFor = o.warm ?? 1.5;
    this.graceLeft = o.grace ?? 2;
    this.drops = rungs.map(() => 0);
  }
  get rung(): Rung { return this.rungs[this.level]; }
  /** True while a probe draws a cheaper rung for a second (the caller then skips its fades). */
  get probing(): boolean { return !!this.probe; }
  /** A new ladder (performance mode, a new render-scale cap): back to its start; the baseline is kept. */
  reset(rungs: Rung[], start: number) {
    if (this.probe?.warm) this.warmSamples = [];
    this.rungs = rungs; this.start = start; this.level = start; this.floor = 0;
    this.drops = rungs.map(() => 0); this.probe = null;
    this.slowT = 0; this.fastT = 0; this.sinceShed = 1e9;
    this.grace(2);
  }
  /** No decisions for `s` seconds (after loading, a scene change, a return to the tab). */
  grace(s: number) {
    this.graceLeft = Math.max(this.graceLeft, s); this.slowT = 0; this.fastT = 0; this.spikes = 0; this.win = []; this.winT = 0;
    if (this.probe) { this.level = this.probe.from; this.probe = null; }   // an interrupted probe proves nothing
  }
  private startProbe(interval: number, warm: boolean): boolean {
    let p = this.rungs.findIndex((r, i) => i > this.level && !r.post);
    if (p < 0 && this.level < this.rungs.length - 1) p = this.level + 1;
    if (p <= this.level) return false;
    this.probe = { from: this.level, interval, samples: [], t: 0, warm };
    this.level = p; this.sinceProbe = 0;
    return true;
  }
  private shedOne(same?: (a: Rung, b: Rung) => boolean) {
    const top = this.rungs.length - 1, from = this.level;
    let to = from + 1;
    while (same && to < top && same(this.rungs[from], this.rungs[to])) to++;
    for (let k = from + 1; k <= to; k++) { this.drops[k]++; if (this.drops[k] >= 2) this.floor = Math.max(this.floor, k); }
    this.level = to;
    this.slowT = 0; this.fastT = 0; this.sinceShed = 0;
  }

  /** One frame: `dt` is the raw time since the last frame (s). `same(a, b)` says two rungs look and cost the same
   * now (a noop step). Returns "shed", "raise" or "probe" (a probe started or ended) when the level changed. */
  tick(dt: number, same?: (a: Rung, b: Rung) => boolean): "shed" | "raise" | "probe" | null {
    if (!(dt > 0)) return null;
    if (dt > 5) { const was = this.probe; this.grace(2); return was ? "probe" : null; }   // a stall, not a frame
    if (this.graceLeft > 0) { this.graceLeft -= dt; return null; }
    this.sinceProbe += dt;
    const P = this.probe;
    if (P) {   // the cheaper rung's frames: faster means the GPU was the limit, the same means a cap
      P.samples.push(dt); P.t += dt;
      if (P.t < 1 || P.samples.length < 10) return null;
      const iv = snapInterval(median(P.samples));
      this.probe = null; this.level = P.from; this.ema = P.interval;
      this.win = []; this.winT = 0;
      if (iv < P.interval * 0.95) {
        if (P.warm) this.baseline = iv;
        else { this.sinceProbe = -30; this.shedOne(same); }   // the GPU: shed as usual (no new probe for a minute)
      } else this.baseline = P.interval;                      // a cap: that is the display's rate now
      return "probe";
    }
    if (!this.baseline) {
      this.warmSamples.push(dt); this.warmT += dt;
      // (a crawling page, ~10 fps or worse, is clearly no cap: it needn't wait for ten frames)
      const n = this.warmSamples.length;
      if ((this.warmT >= this.warmFor && n >= 10) || (n >= 3 && median(this.warmSamples) > 0.1)) {
        const iv = snapInterval(median(this.warmSamples));
        this.warmSamples = [];
        if (iv > 1.05 / 60 && this.startProbe(iv, true)) return "probe";
        this.baseline = iv; this.ema = iv;
      }
      return null;
    }
    const limit = Math.max(this.baseline, this.capInterval);
    if (dt > 3 * limit) { if (++this.spikes < 3) return null; } else this.spikes = 0;   // lone long frames don't count
    const d = Math.min(dt, 4 * limit);
    this.ema += (d - this.ema) * 0.1;
    this.win.push(dt); this.winT += dt;
    while (this.winT > 2 && this.win.length > 1) this.winT -= this.win.shift()!;
    this.sinceShed += dt;
    const top = this.rungs.length - 1;
    const slow = this.ema > 1.25 * limit, fast = this.ema < 1.06 * limit;
    if (slow) { this.slowT += dt; this.fastT = 0; }
    else if (fast) { this.fastT += dt; this.slowT = 0; }
    else { this.slowT = Math.max(0, this.slowT - dt); this.fastT = 0; }
    const crawl = this.ema > 3.5 * limit;   // a crawling page (software GL, a starved tab): step faster
    const next = this.level < top ? this.rungs[this.level + 1] : null;
    const scaleStep = !!next && next.post === this.rung.post && next.bloom === this.rung.bloom && next.refl === this.rung.refl;
    const hold = crawl ? 0.5 : scaleStep ? 1 : 2;
    if (this.slowT > hold && this.level < top) {
      // frames steady at a common rate slower than the baseline: a cap that just appeared, or the GPU?
      const m = median(this.win), iv = snapInterval(m);
      if (this.sinceProbe > 30 && steady(this.win, m) && iv > limit * 1.05 && Math.abs(m - iv) <= 0.1 * iv && this.startProbe(iv, false)) {
        this.slowT = 0; this.fastT = 0;
        return "probe";
      }
      this.shedOne(same);
      this.win = []; this.winT = 0;
      return "shed";
    }
    const lowest = this.floor;
    const prev = this.level > 0 ? this.rungs[this.level - 1] : null;
    const scaleUp = !!prev && prev.post === this.rung.post && prev.bloom === this.rung.bloom && prev.refl === this.rung.refl;
    if (this.fastT > (scaleUp ? 4 : 8) && this.level > lowest && this.sinceShed > 6) {
      const from = this.level;
      let to = from - 1;
      while (same && to > lowest && same(this.rungs[from], this.rungs[to])) to--;
      if (to < lowest) return null;
      if (to < this.start && this.baseline > 1 / 50) return null;   // capped at 30 fps (Low Power Mode): no supersampling
      this.level = to;
      this.fastT = 0;
      return "raise";
    }
    return null;
  }
}

// ---------------------------------------------------------------- shaders of the post passes
const QUAD_VS = /* glsl */`
varying vec2 vUv;
void main() { vUv = position.xy * 0.5 + 0.5; gl_Position = vec4(position.xy, 0.0, 1.0); }`;
const LUMA = "float luma(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }";
// the bright pass: a 4-tap average weighted against fireflies (a sun glint on one pixel must not pulse), then a
// soft-knee threshold, so only light above ordinary lit surfaces (emissive parts, glints, the sun) blooms
const PREFILTER_FS = /* glsl */`
uniform sampler2D tSrc; uniform vec2 uTexel; uniform float uThreshold, uKnee;
varying vec2 vUv;
${LUMA}
vec3 tap(vec2 o, inout float ws) { vec3 c = min(texture2D(tSrc, vUv + o * uTexel).rgb, vec3(64.0)); float w = 1.0 / (1.0 + luma(c)); ws += w; return c * w; }
void main() {
  float ws = 0.0;
  vec3 c = tap(vec2(-1.0, -1.0), ws) + tap(vec2(1.0, -1.0), ws) + tap(vec2(-1.0, 1.0), ws) + tap(vec2(1.0, 1.0), ws);
  c /= ws;
  float br = max(c.r, max(c.g, c.b));
  float soft = clamp(br - uThreshold + uKnee, 0.0, 2.0 * uKnee);
  soft = soft * soft / (4.0 * uKnee + 1e-4);
  gl_FragColor = vec4(c * max(soft, br - uThreshold) / max(br, 1e-4), 1.0);
}`;
// dual-filter (Kawase) blur: 5 taps down, 8 taps up; each level is half the size of the one above
const DOWN_FS = /* glsl */`
uniform sampler2D tSrc; uniform vec2 uTexel;
varying vec2 vUv;
void main() {
  vec2 h = uTexel;
  vec3 s = texture2D(tSrc, vUv).rgb * 4.0 + texture2D(tSrc, vUv - h).rgb + texture2D(tSrc, vUv + h).rgb
    + texture2D(tSrc, vUv + vec2(h.x, -h.y)).rgb + texture2D(tSrc, vUv - vec2(h.x, -h.y)).rgb;
  gl_FragColor = vec4(s / 8.0, 1.0);
}`;
const UP_FS = /* glsl */`
uniform sampler2D tSrc; uniform vec2 uTexel; uniform float uScatter;
varying vec2 vUv;
void main() {
  vec2 h = uTexel;
  vec3 s = texture2D(tSrc, vUv + vec2(-h.x * 2.0, 0.0)).rgb + texture2D(tSrc, vUv + vec2(h.x * 2.0, 0.0)).rgb
    + texture2D(tSrc, vUv + vec2(0.0, h.y * 2.0)).rgb + texture2D(tSrc, vUv + vec2(0.0, -h.y * 2.0)).rgb
    + (texture2D(tSrc, vUv + vec2(-h.x, h.y)).rgb + texture2D(tSrc, vUv + vec2(h.x, h.y)).rgb
    + texture2D(tSrc, vUv + vec2(h.x, -h.y)).rgb + texture2D(tSrc, vUv + vec2(-h.x, -h.y)).rgb) * 2.0;
  gl_FragColor = vec4(s / 12.0 * uScatter, 1.0);
}`;
/** Narkowicz's ACES fit, the same curve the world shaders use when they tone-map themselves. */
export const ACES_GLSL = "vec3 acesFit(vec3 x) { return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0); }";
// the final pass: bloom added in linear HDR, ACES (or a soft shoulder for the stylised worlds), then a grade in a
// perceptual space: lift / gamma / gain, contrast, saturation, split toning, a vignette (one per eye in stereo),
// and a little dither against banding in the sky
const COMPOSITE_FS = /* glsl */`
uniform sampler2D tScene, tBloom;
uniform float uBloomOn, uBloomK, uAces, uContrast, uSat, uSplit, uVig, uStereo, uAspect, uTime, uLensK, uGuide;
uniform vec4 uEyes;   // phone viewer: left eye x0, width; right eye x0, width (screen fractions)
uniform vec3 uLift, uGamma, uGain, uShadowTint, uHighTint;
varying vec2 vUv;
${LUMA}
${ACES_GLSL}
vec3 shoulder(vec3 c) { vec3 x = max(c - 0.9, 0.0); return min(c, vec3(0.9)) + 0.1 * x / (x + 0.1); }
float hash(vec2 p) { vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
void main() {
  // phone viewer: each eye's picture sits under its lens; outside both pictures is black. The picture is barrel
  // distorted (sampled further out toward its edges) so the lens's pincushion stretch straightens it again.
  vec2 uv = vUv, local = vUv; float inEye = 1.0;
  if (uStereo > 0.5) {
    bool left = vUv.x < uEyes.x + uEyes.y + 0.5 * (uEyes.z - uEyes.x - uEyes.y);
    vec2 e = left ? uEyes.xy : uEyes.zw;
    local = vec2((vUv.x - e.x) / e.y, vUv.y);
    float ea = e.y * uAspect;                       // the eye picture's width / height
    vec2 p = (local - 0.5) * vec2(ea, 1.0) * 2.0;   // -1..1 vertically
    float r2 = dot(p, p) * 0.5;
    p *= 1.0 + uLensK * (0.35 * r2 + 0.2 * r2 * r2);
    local = p / (vec2(ea, 1.0) * 2.0) + 0.5;
    inEye = step(0.0, local.x) * step(local.x, 1.0) * step(0.0, local.y) * step(local.y, 1.0);
    uv = vec2(e.x + clamp(local.x, 0.0, 1.0) * e.y, clamp(local.y, 0.0, 1.0));
  }
  vec3 c = texture2D(tScene, uv).rgb;
  if (uBloomOn > 0.5) c += texture2D(tBloom, uv).rgb * uBloomK;
  c = uAces > 0.5 ? acesFit(c) : shoulder(c);
  vec3 g = pow(max(c, 0.0), vec3(1.0 / 2.2));
  g = pow(max(uGain * (g + uLift * (1.0 - g)), 0.0), 1.0 / uGamma);
  g = (g - 0.5) * uContrast + 0.5;
  float l = luma(g);
  g = mix(vec3(l), g, uSat);
  float w = smoothstep(0.05, 0.95, l);
  g += ((uShadowTint - 0.5) * (1.0 - w) + (uHighTint - 0.5) * w) * uSplit;
  vec2 vu = uStereo > 0.5 ? local : vUv;
  vec2 dv = (vu - 0.5) * vec2(uStereo > 0.5 ? uAspect * 0.5 : uAspect, 1.0);
  g *= 1.0 - uVig * smoothstep(0.45, 1.25, length(dv) * 1.6);
  g *= inEye;
  if (uGuide > 0.5 && uStereo > 0.5) {   // fitting: a line under each lens centre and one at the screen's middle
    float px = 1.5 / (uAspect * 400.0);
    float lc = min(abs(vUv.x - (uEyes.x + 0.5 * uEyes.y)), abs(vUv.x - (uEyes.z + 0.5 * uEyes.w)));
    g = mix(g, vec3(1.0, 0.85, 0.3), step(lc, px)); g = mix(g, vec3(0.6), step(abs(vUv.x - 0.5), px) * 0.6);
  }
  g += (hash(gl_FragCoord.xy + fract(uTime) * 61.0) - 0.5) / 255.0;
  gl_FragColor = vec4(pow(clamp(g, 0.0, 1.0), vec3(2.2)), 1.0);
  #include <colorspace_fragment>
}`;

/** Shared switches the patched built-in materials read (see glow / displayReferred). */
export const POST_UNIFORMS = { uPostFX: { value: 0 }, uPostAces: { value: 0 } };

/** Emissive parts (lanterns, the course chevrons, beacons, the gate's light): while the HDR post pass runs they
 * shine `k` times brighter, so after tone mapping they look as bright as before and their excess blooms. */
export function glow<M extends THREE.Material>(mat: M, k = 2.6): M {
  const K = { value: k };
  mat.onBeforeCompile = shader => {
    shader.uniforms.uGlowK = K;
    shader.uniforms.uPostFX = POST_UNIFORMS.uPostFX;
    shader.fragmentShader = "uniform float uGlowK; uniform float uPostFX;\n" + shader.fragmentShader
      .replace("#include <opaque_fragment>", "outgoingLight *= mix(1.0, uGlowK, uPostFX);\n#include <opaque_fragment>");
  };
  mat.customProgramCacheKey = () => "emotif-glow";
  return mat;
}

/** Text and dashboards drawn in the 3-D scene (landmark names, the phone VR dashboard) keep their colours through
 * the tone curve: their colour is put through the inverse of ACES (capped below white, so they never bloom). */
export function displayReferred<M extends THREE.Material>(mat: M): M {
  mat.onBeforeCompile = shader => {
    shader.uniforms.uPostAces = POST_UNIFORMS.uPostAces;
    shader.fragmentShader = `uniform float uPostAces;
vec3 invAces(vec3 y) {
  y = clamp(y, 0.0, 0.9);
  vec3 a = 2.51 - 2.43 * y, b = 0.03 - 0.59 * y, c = -0.14 * y;
  return (-b + sqrt(max(b * b - 4.0 * a * c, 0.0))) / (2.0 * a);
}
` + shader.fragmentShader.replace("#include <opaque_fragment>", "outgoingLight = mix(outgoingLight, invAces(outgoingLight), uPostAces);\n#include <opaque_fragment>");
  };
  mat.customProgramCacheKey = () => "emotif-display";
  return mat;
}

/** The grade the final pass applies (perceptual space; neutral is lift 0, gamma 1, gain 1, contrast 1, sat 1). */
export type Grade = { lift: THREE.Vector3; gamma: THREE.Vector3; gain: THREE.Vector3; contrast: number; saturation: number;
  shadowTint: THREE.Color; highTint: THREE.Color; split: number; vignette: number };

/** What one frame draws, with the fade (0..1) of each effect: effects fade in and out over ~0.6 s instead of
 * popping when the governor or the world switches them. */
export type FrameFX = { post: boolean; bloom: boolean; refl: number; kPost: number; kBloom: number; kRefl: number };

const FADE = 1 / 0.6;

/** Everything above the plain render: owns the render targets, the post passes and the quality governor. */
export class Graphics {
  /** The device's tier (or the pinned one); performance mode lowers the effective `tier` to low. */
  readonly deviceTier: Tier;
  readonly pinned: boolean;
  readonly gpu: string;
  readonly phone: boolean;
  private perf: boolean;
  private floatTargets: boolean;
  private samples: number;
  readonly gov: Governor;
  private sceneRT: THREE.WebGLRenderTarget | null = null;
  private reflRT: THREE.WebGLRenderTarget | null = null;
  private bloomRTs: THREE.WebGLRenderTarget[] = [];
  private size = new THREE.Vector2(1, 1);
  private quad: THREE.Mesh;
  private quadScene = new THREE.Scene();
  private quadCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  private prefilter: THREE.ShaderMaterial;
  private down: THREE.ShaderMaterial;
  private up: THREE.ShaderMaterial;
  private composite: THREE.ShaderMaterial;
  private mirror = new THREE.PerspectiveCamera();
  private pmrem: THREE.PMREMGenerator | null = null;
  private envRT: THREE.WebGLRenderTarget | null = null;
  private cubeRT: THREE.WebGLCubeRenderTarget | null = null;
  private cubeCam: THREE.CubeCamera | null = null;
  private envScene: THREE.Scene | null = null;
  private envKey = "";
  private envAt = -1e9;
  private envFailed = false;
  private clock = 0;
  private fx = { post: 0, bloom: 0, refl: 0 };
  private reflScale = 0;
  private hidden: THREE.Object3D[] = [];
  /** Uniforms the water shader reads for the planar reflection (uReflOn is the reflection's fade, 0..1). */
  readonly reflU = { tRefl: { value: null as THREE.Texture | null }, uReflMat: { value: new THREE.Matrix4() }, uReflOn: { value: 0 } };
  readonly grade: Grade = {
    lift: new THREE.Vector3(0.012, 0.012, 0.02), gamma: new THREE.Vector3(1, 1, 1), gain: new THREE.Vector3(1.02, 1.01, 1.0),
    contrast: 1.06, saturation: 1.07, shadowTint: new THREE.Color(0.44, 0.49, 0.6), highTint: new THREE.Color(0.58, 0.53, 0.44),
    split: 0.06, vignette: 0.22,
  };
  /** Bloom: threshold and knee in linear HDR (ordinary lit surfaces stay below), strength of the glow. */
  bloom = { threshold: 2.0, knee: 0.7, strength: 0.45 };

  constructor(private renderer: THREE.WebGLRenderer, s: Signals) {
    const dev = pickTier({ ...s, perfMode: false });
    this.deviceTier = dev.tier; this.pinned = dev.pinned; this.gpu = s.gpu;
    this.perf = s.perfMode; this.floatTargets = s.floatTargets; this.phone = s.mobile || !!s.headset;
    this.samples = Math.min(TIER_SPEC[this.deviceTier].samples, s.samples);
    const L = buildLadder(this.effects(), TIER_SPEC[this.tier].prCap, this.phone);
    this.gov = new Governor(L.rungs, L.start);
    const f = this.gov.rung;
    this.fx = { post: f.post ? 1 : 0, bloom: f.bloom ? 1 : 0, refl: 0 };
    const tri = new THREE.BufferGeometry();
    tri.setAttribute("position", new THREE.Float32BufferAttribute([-1, -1, 0, 3, -1, 0, -1, 3, 0], 3));
    const mk = (fs: string, u: Record<string, THREE.IUniform>) => new THREE.ShaderMaterial({ vertexShader: QUAD_VS, fragmentShader: fs, uniforms: u, depthTest: false, depthWrite: false });
    this.prefilter = mk(PREFILTER_FS, { tSrc: { value: null }, uTexel: { value: new THREE.Vector2() }, uThreshold: { value: 1 }, uKnee: { value: 0.5 } });
    this.down = mk(DOWN_FS, { tSrc: { value: null }, uTexel: { value: new THREE.Vector2() } });
    this.up = mk(UP_FS, { tSrc: { value: null }, uTexel: { value: new THREE.Vector2() }, uScatter: { value: 1 } });
    this.up.blending = THREE.AdditiveBlending;
    this.composite = mk(COMPOSITE_FS, {
      tScene: { value: null }, tBloom: { value: null }, uBloomOn: { value: 0 }, uBloomK: { value: 1 }, uAces: { value: 1 },
      uContrast: { value: 1 }, uSat: { value: 1 }, uSplit: { value: 0 }, uVig: { value: 0 }, uStereo: { value: 0 }, uAspect: { value: 1 }, uTime: { value: 0 }, uLensK: { value: 1 }, uGuide: { value: 0 }, uEyes: { value: new THREE.Vector4(0, 0.5, 0.5, 0.5) },
      uLift: { value: new THREE.Vector3() }, uGamma: { value: new THREE.Vector3(1, 1, 1) }, uGain: { value: new THREE.Vector3(1, 1, 1) },
      uShadowTint: { value: new THREE.Color(0.5, 0.5, 0.5) }, uHighTint: { value: new THREE.Color(0.5, 0.5, 0.5) },
    });
    this.quad = new THREE.Mesh(tri, this.composite);
    this.quad.frustumCulled = false;
    this.quadScene.add(this.quad);
  }

  /** The tier in effect: performance mode is the low tier (plain render, Lambert ship) unless ?quality= pins one. */
  get tier(): Tier { return this.perf && !this.pinned ? "low" : this.deviceTier; }
  /** Physically based ship and rock materials (with the sky's environment map) on the medium and high tiers. */
  get pbr(): boolean { return this.tier !== "low"; }
  private effects(): Features[] { return effectLadder(this.tier, this.pinned, this.perf && !this.pinned); }
  /** The tier's render-scale cap (stereo phone VR uses at most medium's). */
  prCap(stereo = false): number { return TIER_SPEC[stereo && this.tier === "high" ? "medium" : this.tier].prCap; }
  /** A new render-scale cap or performance mode: the ladder is built again and the governor starts over on it. */
  configure(maxPR: number, perf: boolean) {
    this.perf = perf;
    const L = buildLadder(this.effects(), maxPR, this.phone);
    this.gov.reset(L.rungs, L.start);
  }
  /** Whether the sky environment map is needed (PBR materials on a device with half-float targets). */
  get envOn(): boolean { return TIER_SPEC[this.tier].env && this.floatTargets && !this.envFailed; }
  /** The effects of the current rung. Stereo (phone VR) never draws the reflection. */
  features(stereo = false): Features {
    const f = this.gov.rung;
    return { post: f.post, bloom: f.bloom, refl: stereo ? 0 : f.refl };
  }
  /** Two rungs that draw the same thing now (for skipping noop steps). */
  same(a: Rung, b: Rung, stereo: boolean, cap: number): boolean {
    return a.post === b.post && a.bloom === b.bloom && (stereo ? 0 : a.refl) === (stereo ? 0 : b.refl)
      && Math.min(a.pr, cap) === Math.min(b.pr, cap) && a.near === b.near;
  }
  /** Short description for diagnostics (window.emotif.world.graphics). */
  get state(): { tier: Tier; deviceTier: Tier; pinned: boolean; level: number; rungs: number; post: boolean; bloom: boolean; reflection: number;
    pbr: boolean; fps: number; gpu: string } {
    const f = this.features();
    return { tier: this.tier, deviceTier: this.deviceTier, pinned: this.pinned, level: this.gov.level, rungs: this.gov.rungs.length,
      post: f.post, bloom: f.bloom, reflection: f.refl, pbr: this.pbr, fps: this.gov.baseline ? Math.round(1 / this.gov.baseline) : 0, gpu: this.gpu };
  }

  /** Advance the fades toward the rung's effects and say what this frame draws. `reflGate` is false when the
   * reflection would not be seen (a stylised world's water doesn't sample it, or no sea is on screen). Targets of
   * effects that are fully off are freed. */
  /** Effects jump to the rung's at once (no fade): the governor's one-second probe and its end. */
  snapFx() { const f = this.gov.rung; this.fx.post = f.post ? 1 : 0; this.fx.bloom = f.bloom && f.post ? 1 : 0; this.fx.refl = 0; }
  frame(dt: number, want: Features, reflGate: boolean): FrameFX {
    this.clock += dt;
    const k = Math.min(1, dt * FADE), F = this.fx;
    const toward = (x: number, on: boolean) => on ? Math.min(1, x + k) : Math.max(0, x - k);
    const reflOn = want.refl > 0 && reflGate && want.post;
    if (want.refl > 0) this.reflScale = want.refl;
    F.post = toward(F.post, want.post);
    F.bloom = toward(F.bloom, want.bloom && want.post);
    F.refl = toward(F.refl, reflOn);
    if (F.post === 0 && !want.post) this.freeScene();
    if (F.bloom === 0 && !want.bloom) this.freeBloom();
    if (F.refl === 0 && want.refl === 0) this.freeRefl();
    const post = F.post > 0;
    return { post, bloom: post && F.bloom > 0, refl: post && F.refl > 0 ? this.reflScale : 0, kPost: F.post, kBloom: F.bloom, kRefl: F.refl };
  }

  /** The drawing buffer changed size: the targets are freed now and made again at the new size when next used. */
  setSize(w: number, h: number) {
    if (w === this.size.x && h === this.size.y) return;
    this.size.set(w, h);
    this.freeScene(); this.freeBloom(); this.freeRefl();
  }
  private freeScene() { if (this.sceneRT) { this.sceneRT.dispose(); this.sceneRT = null; } }
  private freeBloom() { for (const rt of this.bloomRTs) rt.dispose(); this.bloomRTs = []; }
  private freeRefl() { if (this.reflRT) { this.reflRT.dispose(); this.reflRT = null; } this.reflU.tRefl.value = null; this.reflU.uReflOn.value = 0; }
  dispose() {
    this.freeScene(); this.freeBloom(); this.freeRefl();
    this.envRT?.dispose(); this.envRT = null;
    this.cubeRT?.dispose(); this.cubeRT = null;
    this.pmrem?.dispose(); this.pmrem = null;
    for (const m of [this.prefilter, this.down, this.up, this.composite]) m.dispose();
    this.quad.geometry.dispose();
  }

  private target(w: number, h: number, samples = 0, depth = false): THREE.WebGLRenderTarget {
    const rt = new THREE.WebGLRenderTarget(Math.max(1, w), Math.max(1, h), {
      type: THREE.HalfFloatType, depthBuffer: depth, stencilBuffer: false, samples,
      minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, generateMipmaps: false,
    });
    rt.resolveDepthBuffer = false;   // nothing reads the scene's depth: resolving only the colour saves bandwidth
    return rt;
  }

  /** Run `fn` with a small linear half-float target bound, so renderer.compile builds the programs the HDR scene,
   * reflection and bloom passes will use (three keys programs on the output colour space: the screen is sRGB,
   * these targets are linear). Does nothing without half-float targets. */
  withLinearTarget(fn: () => void) {
    if (!this.floatTargets) return;
    const r = this.renderer, prev = r.getRenderTarget(), rt = this.target(1, 1, 0, true);
    try { r.setRenderTarget(rt); fn(); }
    finally { r.setRenderTarget(prev); rt.dispose(); }
  }
  /** Compile the post shaders up front (a first-use compile would stall a frame): the bloom passes draw into
   * linear targets, the composite to the screen. */
  warm() {
    const compile = (m: THREE.ShaderMaterial) => { this.quad.material = m; try { this.renderer.compile(this.quadScene, this.quadCam); } catch { /* compiled on first use */ } };
    this.withLinearTarget(() => { for (const m of [this.prefilter, this.down, this.up]) compile(m); });
    compile(this.composite);
    this.quad.material = this.composite;
  }

  private pass(mat: THREE.ShaderMaterial, to: THREE.WebGLRenderTarget | null, clear = true) {
    const r = this.renderer;
    this.quad.material = mat;
    r.setRenderTarget(to);
    const ac = r.autoClear;
    r.autoClear = clear;
    r.render(this.quadScene, this.quadCam);
    r.autoClear = ac;
  }

  /** Render the sea's planar reflection: a camera mirrored in the water plane (its near plane clipped to the
   * water, so nothing below the surface shows) draws the islands and the ship into a small target; the water
   * shader blends it in by Fresnel over the sky it already reflects, faded by `k`. `hide` lists what never
   * reflects (checked on every visible object, not only the top level); `far` limits how far the mirror sees. */
  renderReflection(scene: THREE.Scene, camera: THREE.PerspectiveCamera, waterY: number, scale: number, k: number,
    hide: (o: THREE.Object3D) => boolean, far = Infinity) {
    const U = this.reflU, r = this.renderer;
    camera.updateMatrixWorld();
    const cp = new THREE.Vector3().setFromMatrixPosition(camera.matrixWorld);
    if (cp.y < waterY + 0.05 || scale <= 0) { U.uReflOn.value = 0; return; }
    const w = Math.max(1, Math.round(this.size.x * scale)), h = Math.max(1, Math.round(this.size.y * scale));
    if (!this.reflRT || this.reflRT.width !== w || this.reflRT.height !== h) { this.reflRT?.dispose(); this.reflRT = this.target(w, h, 0, true); }
    const m = this.mirror, rot = new THREE.Matrix4().extractRotation(camera.matrixWorld);
    const fwd = new THREE.Vector3(0, 0, -1).applyMatrix4(rot).add(cp);
    m.position.set(cp.x, 2 * waterY - cp.y, cp.z);
    m.up.set(0, 1, 0).applyMatrix4(rot); m.up.y = -m.up.y;
    m.lookAt(fwd.x, 2 * waterY - fwd.y, fwd.z);
    m.near = camera.near; m.far = Math.min(camera.far, far);
    m.updateMatrixWorld();
    m.projectionMatrix.copy(camera.projectionMatrix);
    if (m.far < camera.far) {   // a nearer far plane: fewer far chunks drawn into the small target
      const P = m.projectionMatrix.elements, n = m.near, f = m.far;
      P[10] = -(f + n) / (f - n); P[14] = -2 * f * n / (f - n);
    }
    U.uReflMat.value.set(0.5, 0, 0, 0.5, 0, 0.5, 0, 0.5, 0, 0, 0.5, 0.5, 0, 0, 0, 1).multiply(m.projectionMatrix).multiply(m.matrixWorldInverse);
    // oblique near plane (Lengyel): the clip plane becomes the water surface
    const plane = new THREE.Plane(new THREE.Vector3(0, 1, 0), -waterY).applyMatrix4(m.matrixWorldInverse);
    const c = new THREE.Vector4(plane.normal.x, plane.normal.y, plane.normal.z, plane.constant), P = m.projectionMatrix.elements;
    const q = new THREE.Vector4((Math.sign(c.x) + P[8]) / P[0], (Math.sign(c.y) + P[9]) / P[5], -1, (1 + P[10]) / P[14]);
    c.multiplyScalar(2 / c.dot(q));
    P[2] = c.x; P[6] = c.y; P[10] = c.z + 1; P[14] = c.w;
    m.projectionMatrixInverse.copy(m.projectionMatrix).invert();
    const hidden = this.hidden;
    hidden.length = 0;
    const walk = (o: THREE.Object3D) => {
      for (const ch of o.children) {
        if (!ch.visible) continue;
        if (hide(ch)) { ch.visible = false; hidden.push(ch); continue; }
        if (ch.children.length) walk(ch);
      }
    };
    const cc = r.getClearColor(new THREE.Color()), ca = r.getClearAlpha();
    try {
      walk(scene);
      r.setClearColor(0x000000, 0);
      r.setRenderTarget(this.reflRT);
      r.render(scene, m);
    } finally {
      r.setClearColor(cc, ca);
      for (const o of hidden) o.visible = true;
      hidden.length = 0;
    }
    U.tRefl.value = this.reflRT.texture;
    U.uReflOn.value = k;
  }

  /** Draw the frame through the HDR target: scene (one camera, or two eyes side by side), bloom, then the tone
   * curve and grade straight to the screen. `aces` is false for the stylised worlds (they skip the ACES curve).
   * `fx` carries the fades: the grade and vignette go to neutral and the bloom to nothing as the post pass fades. */
  /** Phone viewer eye rectangles (screen fractions, x0 and width per eye), lens correction strength and fit guides. */
  lens = { eyes: new THREE.Vector4(0, 0.5, 0.5, 0.5), k: 1, guide: false };
  renderPost(scene: THREE.Scene, cams: THREE.Camera[], fx: FrameFX, aces: boolean, cssSize: THREE.Vector2) {
    const r = this.renderer, W = this.size.x, H = this.size.y, stereo = cams.length === 2;
    // 4x multisampling at native scale; above 1.25x the extra pixels already smooth edges, so 2x is enough there
    if (!this.sceneRT) this.sceneRT = this.target(W, H, r.getPixelRatio() > 1.25 ? Math.min(2, this.samples) : this.samples, true);
    const rt = this.sceneRT;
    if (stereo) {
      const E = this.lens.eyes;
      cams.forEach((cam, i) => {
        const x0 = Math.round((i ? E.z : E.x) * W), w = Math.max(1, Math.round((i ? E.w : E.y) * W));
        rt.viewport.set(x0, 0, w, H); rt.scissor.copy(rt.viewport); rt.scissorTest = true;
        r.setRenderTarget(rt);
        r.render(scene, cam);
      });
      rt.viewport.set(0, 0, W, H); rt.scissor.set(0, 0, W, H); rt.scissorTest = false;
    } else {
      r.setRenderTarget(rt);
      r.render(scene, cams[0]);
    }
    const C = this.composite.uniforms;
    const levels = fx.bloom ? TIER_SPEC[this.deviceTier === "high" && stereo ? "medium" : this.deviceTier].bloomLevels : 0;
    if (levels > 0) {
      if (this.bloomRTs.length !== levels) {
        this.freeBloom();
        let w = W, h = H;
        for (let i = 0; i < levels; i++) { w = Math.max(1, w >> 1); h = Math.max(1, h >> 1); this.bloomRTs.push(this.target(w, h)); }
      }
      const B = this.bloomRTs;
      const pf = this.prefilter.uniforms;
      pf.tSrc.value = rt.texture; pf.uTexel.value.set(1 / W, 1 / H);
      pf.uThreshold.value = this.bloom.threshold; pf.uKnee.value = this.bloom.knee;
      this.pass(this.prefilter, B[0]);
      for (let i = 1; i < B.length; i++) {
        this.down.uniforms.tSrc.value = B[i - 1].texture; this.down.uniforms.uTexel.value.set(1 / B[i - 1].width, 1 / B[i - 1].height);
        this.pass(this.down, B[i]);
      }
      for (let i = B.length - 1; i > 0; i--) {
        this.up.uniforms.tSrc.value = B[i].texture; this.up.uniforms.uTexel.value.set(0.5 / B[i].width, 0.5 / B[i].height);
        this.up.uniforms.uScatter.value = 0.85;
        this.pass(this.up, B[i - 1], false);
      }
      C.tBloom.value = B[0].texture;
    }
    const G = this.grade, kp = fx.kPost;
    const mixN = (x: number, neutral: number) => neutral + (x - neutral) * kp;
    C.tScene.value = rt.texture; C.uBloomOn.value = levels > 0 ? 1 : 0; C.uBloomK.value = this.bloom.strength * fx.kBloom; C.uAces.value = aces ? 1 : 0;
    C.uLift.value.copy(G.lift).multiplyScalar(kp);
    C.uGamma.value.set(mixN(G.gamma.x, 1), mixN(G.gamma.y, 1), mixN(G.gamma.z, 1));
    C.uGain.value.set(mixN(G.gain.x, 1), mixN(G.gain.y, 1), mixN(G.gain.z, 1));
    C.uContrast.value = mixN(G.contrast, 1); C.uSat.value = mixN(G.saturation, 1); C.uSplit.value = G.split * kp; C.uVig.value = G.vignette * kp;
    C.uShadowTint.value.copy(G.shadowTint); C.uHighTint.value.copy(G.highTint);
    C.uStereo.value = stereo ? 1 : 0; C.uAspect.value = W / Math.max(1, H); C.uTime.value = this.clock;
    C.uEyes.value.copy(this.lens.eyes); C.uLensK.value = this.lens.k; C.uGuide.value = this.lens.guide ? 1 : 0;
    r.setRenderTarget(null);
    r.setScissorTest(false);
    r.setViewport(0, 0, cssSize.x, cssSize.y);
    this.pass(this.composite, null);
  }

  /** Prefiltered sky environment (PMREM) for the PBR materials: the sky dome (`sky`, a copy of it) is drawn into a
   * small reused cube target and prefiltered into a reused PMREM target, when the sky's colours have moved since
   * the last one, at most every `every` seconds. Kept up to date while the post pass is shed too (the PBR
   * materials still use it). Returns the texture, or null where it can't be made. */
  updateEnv(sky: THREE.Mesh, key: string, every: number, before?: () => void, after?: () => void): THREE.Texture | null {
    if (!this.envOn) return this.envRT?.texture ?? null;
    if (key === this.envKey || this.clock - this.envAt < every) return this.envRT?.texture ?? null;
    before?.();
    try {
      if (!this.pmrem) this.pmrem = new THREE.PMREMGenerator(this.renderer);
      if (!this.envScene) { this.envScene = new THREE.Scene(); this.envScene.add(sky); }
      if (!this.cubeRT || !this.cubeCam) {
        this.cubeRT = new THREE.WebGLCubeRenderTarget(TIER_SPEC[this.deviceTier].envSize || 64, {
          type: THREE.HalfFloatType, generateMipmaps: false, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, depthBuffer: false });
        this.cubeCam = new THREE.CubeCamera(0.02, 1000, this.cubeRT);
      }
      this.cubeCam.update(this.renderer, this.envScene);
      this.envRT = this.pmrem.fromCubemap(this.cubeRT.texture, this.envRT);
    } catch {
      this.envFailed = true;   // no environment: the PBR materials fall back to their ambient light
    } finally { after?.(); }
    this.envKey = key; this.envAt = this.clock;
    return this.envRT?.texture ?? null;
  }
}

/** Whether a tier string is a tier. */
export function isTier(s: string): s is Tier { return s in RANK; }

// ---------------------------------------------------------------- procedural PBR textures (drawn at runtime)
function rng(seed: number) { let s = seed; return () => { s = (s * 16807) % 2147483647; return s / 2147483647; }; }

/** A tangent-space normal map from a height field (Sobel), green up as three.js expects. */
function normalFromHeight(hgt: Float32Array, N: number, strength: number): THREE.DataTexture {
  const out = new Uint8Array(N * N * 4), at = (x: number, y: number) => hgt[((y + N) % N) * N + ((x + N) % N)];
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    const dx = (at(x + 1, y - 1) + 2 * at(x + 1, y) + at(x + 1, y + 1)) - (at(x - 1, y - 1) + 2 * at(x - 1, y) + at(x - 1, y + 1));
    const dy = (at(x - 1, y + 1) + 2 * at(x, y + 1) + at(x + 1, y + 1)) - (at(x - 1, y - 1) + 2 * at(x, y - 1) + at(x + 1, y - 1));
    let nx = -dx * strength, ny = dy * strength, nz = 1;
    const l = Math.hypot(nx, ny, nz); nx /= l; ny /= l; nz /= l;
    const i = (y * N + x) * 4;
    out[i] = Math.round((nx * 0.5 + 0.5) * 255); out[i + 1] = Math.round((ny * 0.5 + 0.5) * 255); out[i + 2] = Math.round((nz * 0.5 + 0.5) * 255); out[i + 3] = 255;
  }
  const t = new THREE.DataTexture(out, N, N);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.magFilter = THREE.LinearFilter; t.minFilter = THREE.LinearMipmapLinearFilter; t.generateMipmaps = true;
  t.flipY = true;   // canvas row 0 is the top: match the colour map's orientation
  t.needsUpdate = true;
  return t;
}
function greyTexture(v: Float32Array, N: number): THREE.DataTexture {
  const out = new Uint8Array(N * N * 4);
  for (let i = 0; i < N * N; i++) { const g = Math.round(Math.min(1, Math.max(0, v[i])) * 255); out[i * 4] = out[i * 4 + 1] = out[i * 4 + 2] = g; out[i * 4 + 3] = 255; }
  const t = new THREE.DataTexture(out, N, N);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.magFilter = THREE.LinearFilter; t.minFilter = THREE.LinearMipmapLinearFilter; t.generateMipmaps = true;
  t.flipY = true;
  t.needsUpdate = true;
  return t;
}

export type PBRMaps = { map: THREE.Texture; normalMap: THREE.Texture; roughnessMap: THREE.Texture };

/** Ship planking: colour (6 planks per unit, staggered butt joints, caulked seams, grain), and from the same
 * layout a height field for the normal map (sunken seams, raised grain) and a roughness map (seams and end grain
 * rougher, worn plank faces smoother). Null outside a browser. */
export function plankMaps(): PBRMaps | null {
  if (typeof document === "undefined") return null;
  const N = 256, P = 6, c = document.createElement("canvas");
  c.width = c.height = N;
  const g = c.getContext("2d");
  if (!g) return null;
  const rnd = rng(7), hgt = new Float32Array(N * N).fill(0.6), rough = new Float32Array(N * N).fill(0.72);
  const ph = N / P;
  for (let k = 0; k < P; k++) {
    const y0 = k * ph, tone = 0.86 + 0.22 * rnd();
    g.fillStyle = `rgb(${Math.round(176 * tone)},${Math.round(132 * tone)},${Math.round(88 * tone)})`;
    g.fillRect(0, y0, N, ph);
    const face = 0.6 + 0.08 * (tone - 0.97);   // planks sit at slightly different heights
    for (let y = Math.floor(y0); y < Math.floor(y0 + ph); y++) for (let x = 0; x < N; x++) { hgt[y * N + x] = face; rough[y * N + x] = 0.66 + 0.12 * (1.08 - tone); }
    for (let q = 0; q < 14; q++) {   // grain: long faint streaks along the plank
      const dark = rnd() < 0.5;
      g.strokeStyle = `rgba(${dark ? "70,45,25" : "235,200,150"},${0.05 + 0.07 * rnd()})`;
      g.lineWidth = 0.6 + rnd();
      const yy = y0 + 2 + rnd() * (ph - 4), a = (rnd() - 0.5) * 3, b = (rnd() - 0.5) * 3;
      g.beginPath(); g.moveTo(0, yy); g.bezierCurveTo(N * 0.3, yy + a, N * 0.7, yy + b, N, yy); g.stroke();
      for (let x = 0; x < N; x++) {   // the same streak in the height and roughness fields
        const t = x / N, u = 1 - t, y = Math.round(u * u * u * yy + 3 * u * u * t * (yy + a) + 3 * u * t * t * (yy + b) + t * t * t * yy);
        if (y >= 0 && y < N) { const i = y * N + x; hgt[i] += dark ? -0.05 : 0.03; rough[i] += dark ? 0.08 : -0.05; }
      }
    }
    g.fillStyle = "rgba(48,30,18,0.85)";   // caulked seam and a butt joint, staggered plank to plank
    g.fillRect(0, y0, N, 1.6);
    const jx = ((k * 0.37 + 0.13) % 1) * N;
    g.fillRect(jx, y0, 1.6, ph);
    for (let x = 0; x < N; x++) for (const dy of [0, 1]) { const i = (Math.floor(y0) + dy) * N + x; hgt[i] = 0.25; rough[i] = 0.95; }
    for (let y = Math.floor(y0); y < Math.floor(y0 + ph); y++) for (const dx of [0, 1]) { const i = y * N + ((Math.floor(jx) + dx) % N); hgt[i] = 0.3; rough[i] = 0.95; }
  }
  const map = new THREE.CanvasTexture(c);
  map.wrapS = map.wrapT = THREE.RepeatWrapping;
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 4;
  return { map, normalMap: normalFromHeight(hgt, N, 2.2), roughnessMap: greyTexture(rough, N) };
}

/** Sail cloth: a cream canvas colour with faint mottling and stitched panel seams, a fine weave in the normal
 * map and a matte roughness with smoother seams. UVs span the sail once. Null outside a browser. */
export function clothMaps(): PBRMaps | null {
  if (typeof document === "undefined") return null;
  const N = 256, c = document.createElement("canvas");
  c.width = c.height = N;
  const g = c.getContext("2d");
  if (!g) return null;
  const rnd = rng(11), img = g.createImageData(N, N), hgt = new Float32Array(N * N), rough = new Float32Array(N * N);
  const panels = 5, threads = 32;   // 8 px a thread: finer weaves alias into moire at a distance
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    const i = y * N + x, u = x / N, v = y / N;
    const mott = 0.5 + 0.5 * Math.sin(u * 13.1 + Math.sin(v * 7.3) * 1.7) * Math.cos(v * 9.7 + u * 3.1);
    const pv = (v * panels) % 1, seam = Math.min(pv, 1 - pv) * N / panels < 1.6;
    const wx = Math.sin(u * Math.PI * 2 * threads), wy = Math.sin(v * Math.PI * 2 * threads);
    hgt[i] = 0.5 + 0.18 * (wx * (wy > 0 ? 1 : -1) * 0.5 + wy * (wx > 0 ? -1 : 1) * 0.5) + (seam ? 0.35 : 0) + 0.04 * (rnd() - 0.5);
    rough[i] = seam ? 0.7 : 0.88 + 0.06 * mott;
    const k = (seam ? 0.86 : 1) * (0.95 + 0.05 * mott);
    img.data[i * 4] = Math.round(250 * k); img.data[i * 4 + 1] = Math.round(246 * k); img.data[i * 4 + 2] = Math.round(236 * k); img.data[i * 4 + 3] = 255;
  }
  g.putImageData(img, 0, 0);
  const map = new THREE.CanvasTexture(c);
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 4;
  return { map, normalMap: normalFromHeight(hgt, N, 1.4), roughnessMap: greyTexture(rough, N) };
}

// ---------------------------------------------------------------- instancing helpers
/** One draw for many copies of a procedural mesh: an InstancedMesh with the given matrices. */
export function instanced(geo: THREE.BufferGeometry, mat: THREE.Material, matrices: THREE.Matrix4[], dynamic = false): THREE.InstancedMesh {
  const m = new THREE.InstancedMesh(geo, mat, Math.max(1, matrices.length));
  matrices.forEach((x, i) => m.setMatrixAt(i, x));
  m.count = matrices.length;
  if (dynamic) m.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  m.instanceMatrix.needsUpdate = true;
  m.computeBoundingSphere();
  return m;
}
/** A matrix from position, Euler rotation and scale (for building instance lists). */
export function trs(p: THREE.Vector3Like, r: THREE.Euler | null = null, s: THREE.Vector3Like | number = 1): THREE.Matrix4 {
  const q = r ? new THREE.Quaternion().setFromEuler(r) : new THREE.Quaternion();
  const sc = typeof s === "number" ? new THREE.Vector3(s, s, s) : new THREE.Vector3(s.x, s.y, s.z);
  return new THREE.Matrix4().compose(new THREE.Vector3(p.x, p.y, p.z), q, sc);
}

const GLOW_VS = /* glsl */`
uniform float uSize;
varying vec2 vUv;
#include <common>
#include <fog_pars_vertex>
void main() {
  vUv = uv;
  vec4 mvPosition = modelViewMatrix * instanceMatrix * vec4(0.0, 0.0, 0.0, 1.0);
  mvPosition.xy += position.xy * uSize;
  gl_Position = projectionMatrix * mvPosition;
  #include <fog_vertex>
}`;
const GLOW_FS = /* glsl */`
uniform sampler2D map; uniform vec3 diffuse; uniform float opacity; uniform float uGlowK; uniform float uPostFX;
varying vec2 vUv;
#include <common>
#include <fog_pars_fragment>
void main() {
  vec4 t = texture2D(map, vUv);
  gl_FragColor = vec4(diffuse * t.rgb * mix(1.0, uGlowK, uPostFX), t.a * opacity);
  #include <colorspace_fragment>
  #include <fog_fragment>
}`;
/** Camera-facing glow cards for many points in one draw (what a crowd of Sprites drew one by one): additive,
 * fogged like sprites, brighter under the HDR post pass so they bloom. Positions are the instance matrices. */
export function instancedGlow(tex: THREE.Texture, color: THREE.ColorRepresentation, count: number, size: number, opacity: number, k = 2.6): THREE.InstancedMesh {
  const mat = new THREE.ShaderMaterial({
    uniforms: THREE.UniformsUtils.merge([THREE.UniformsLib.fog, { map: { value: null }, diffuse: { value: new THREE.Color() }, opacity: { value: 1 }, uSize: { value: 1 }, uGlowK: { value: k } }]),
    vertexShader: GLOW_VS, fragmentShader: GLOW_FS, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, fog: true,
  });
  mat.uniforms.map.value = tex; mat.uniforms.diffuse.value.set(color); mat.uniforms.opacity.value = opacity; mat.uniforms.uSize.value = size;
  mat.uniforms.uPostFX = POST_UNIFORMS.uPostFX;
  const m = new THREE.InstancedMesh(new THREE.PlaneGeometry(1, 1), mat, count);
  m.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  m.frustumCulled = false;
  return m;
}

/** Sea rock roughness: the icosphere's v runs from the bottom (0) to the top (1), and the rocks sit with their
 * waterline near v = 0.39, so the wet band below it is glossy, the splash zone satin and the dry top matte, with
 * a speckle of lichen and pits. */
export function rockRoughnessMap(): THREE.DataTexture {
  const W = 64, H = 128, v = new Float32Array(W * H), rnd = rng(5);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const t = 1 - y / (H - 1);   // canvas-style rows (flipY below): row 0 is the top of the rock
    const wet = 1 - Math.min(1, Math.max(0, (t - 0.36) / 0.1)), splash = Math.exp(-Math.pow((t - 0.47) / 0.06, 2));
    v[y * W + x] = 0.3 * wet + (0.86 - 0.2 * splash) * (1 - wet) + 0.08 * (rnd() - 0.5);
  }
  return rectGrey(v, W, H);
}
function rectGrey(v: Float32Array, W: number, H: number): THREE.DataTexture {
  const out = new Uint8Array(W * H * 4);
  for (let i = 0; i < W * H; i++) { const g = Math.round(Math.min(1, Math.max(0, v[i])) * 255); out[i * 4] = out[i * 4 + 1] = out[i * 4 + 2] = g; out[i * 4 + 3] = 255; }
  const t = new THREE.DataTexture(out, W, H);
  t.wrapS = THREE.RepeatWrapping; t.wrapT = THREE.ClampToEdgeWrapping;
  t.magFilter = THREE.LinearFilter; t.minFilter = THREE.LinearMipmapLinearFilter; t.generateMipmaps = true;
  t.flipY = true;
  t.needsUpdate = true;
  return t;
}
