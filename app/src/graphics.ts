// Graphics quality and the frame's look: quality tiers with an adaptive governor, a planar reflection of the
// islands and ship in the sea, a half-resolution emissive bloom, ACES tone mapping with a colour grade, a sky
// environment map for the ship's physically based materials, procedural PBR textures and instancing helpers.
//
// Tiers: "high" (desktop): reflection at half resolution, bloom, grade, up to 2x render scale.
//        "medium" (phones, phone VR): quarter-resolution reflection (none in stereo), bloom, grade, up to 1.5x.
//        "low" (software GL, weak devices, performance mode): no extra passes at all, up to 1x: the old cost.
// The governor drops reflections, then bloom, then the whole post pass when frames stay slow (~20 ms for ~2 s),
// and only then lets the render scale fall; it raises them again slowly. ?quality=low|medium|high pins the tier.
import * as THREE from "three";

export type Tier = "low" | "medium" | "high";
const RANK: Record<Tier, number> = { low: 0, medium: 1, high: 2 };

/** What a tier may use. `refl` is the reflection target's scale of the drawing buffer (0 = off). */
export const TIER_SPEC: Record<Tier, { prCap: number; refl: number; bloomLevels: number; samples: number; env: boolean }> = {
  high: { prCap: 2, refl: 0.5, bloomLevels: 5, samples: 4, env: true },
  medium: { prCap: 1.5, refl: 0.25, bloomLevels: 4, samples: 4, env: true },
  low: { prCap: 1, refl: 0, bloomLevels: 0, samples: 0, env: false },
};

export type TierSignals = {
  param: string | null;     // ?quality=
  software: boolean;        // software rasteriser (SwiftShader, llvmpipe, ...): the extra passes would crawl
  mobile: boolean;
  ios: boolean;             // iOS reports no device memory and a capped core count: those signals are skipped there
  cores: number;
  memoryGB: number | null;  // navigator.deviceMemory where the browser tells it
  floatTargets: boolean;    // half-float colour targets render (needed for the HDR scene and bloom)
  perfMode: boolean;        // the app's own performance mode setting
};

/** The starting tier from device signals (pure, so it can be tested). */
export function pickTier(s: TierSignals): { tier: Tier; pinned: boolean } {
  const p = (s.param ?? "").toLowerCase();
  if (p === "low" || p === "medium" || p === "high") return { tier: p === "low" || s.floatTargets ? p : "low", pinned: true };
  if (s.perfMode || s.software || !s.floatTargets) return { tier: "low", pinned: false };
  if (s.mobile) return { tier: (s.memoryGB !== null && s.memoryGB < 3) || (!s.ios && s.cores > 0 && s.cores < 4) ? "low" : "medium", pinned: false };
  return { tier: (s.cores > 0 && s.cores <= 2) || (s.memoryGB !== null && s.memoryGB < 4) ? "medium" : "high", pinned: false };
}

/** Reads the device signals for pickTier from the renderer and the browser. */
export function readSignals(renderer: THREE.WebGLRenderer, search: string, perfMode: boolean): TierSignals & { samples: number; gpu: string } {
  const gl = renderer.getContext() as WebGL2RenderingContext;
  let gpu = "";
  try {
    const ext = gl.getExtension("WEBGL_debug_renderer_info");
    gpu = String(gl.getParameter(ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER) ?? "");
  } catch { /* hidden by the browser */ }
  const nav = typeof navigator !== "undefined" ? navigator as Navigator & { deviceMemory?: number } : null;
  const ua = nav?.userAgent ?? "";
  const ios = /iPhone|iPad|iPod/i.test(ua) || (/Macintosh/.test(ua) && (nav?.maxTouchPoints ?? 0) > 1);
  const mobile = ios || /Android|Mobile/i.test(ua);
  let floatTargets = false, samples = 0;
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
  renderer.state.reset();   // the raw GL calls above left bindings three doesn't know about
  return {
    param: new URLSearchParams(search).get("quality"),
    software: /swiftshader|llvmpipe|softpipe|software|basic render|mesa offscreen/i.test(gpu),
    mobile, ios, cores: nav?.hardwareConcurrency ?? 0, memoryGB: typeof nav?.deviceMemory === "number" ? nav.deviceMemory : null,
    floatTargets, perfMode, samples, gpu,
  };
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
uniform float uBloomOn, uBloomK, uAces, uContrast, uSat, uSplit, uVig, uStereo, uAspect, uTime;
uniform vec3 uLift, uGamma, uGain, uShadowTint, uHighTint;
varying vec2 vUv;
${LUMA}
${ACES_GLSL}
vec3 shoulder(vec3 c) { vec3 x = max(c - 0.9, 0.0); return min(c, vec3(0.9)) + 0.1 * x / (x + 0.1); }
float hash(vec2 p) { vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
void main() {
  vec3 c = texture2D(tScene, vUv).rgb;
  if (uBloomOn > 0.5) c += texture2D(tBloom, vUv).rgb * uBloomK;
  c = uAces > 0.5 ? acesFit(c) : shoulder(c);
  vec3 g = pow(max(c, 0.0), vec3(1.0 / 2.2));
  g = pow(max(uGain * (g + uLift * (1.0 - g)), 0.0), 1.0 / uGamma);
  g = (g - 0.5) * uContrast + 0.5;
  float l = luma(g);
  g = mix(vec3(l), g, uSat);
  float w = smoothstep(0.05, 0.95, l);
  g += ((uShadowTint - 0.5) * (1.0 - w) + (uHighTint - 0.5) * w) * uSplit;
  vec2 vu = uStereo > 0.5 ? vec2(fract(vUv.x * 2.0), vUv.y) : vUv;
  vec2 dv = (vu - 0.5) * vec2(uStereo > 0.5 ? uAspect * 0.5 : uAspect, 1.0);
  g *= 1.0 - uVig * smoothstep(0.45, 1.25, length(dv) * 1.6);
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

type Features = { post: boolean; bloom: boolean; refl: number };

/** Everything above the plain render: owns the render targets, the post passes and the quality governor. */
export class Graphics {
  readonly tier: Tier;
  readonly pinned: boolean;
  readonly gpu: string;
  /** 0 = everything the tier allows; each step down sheds one effect (reflections, bloom, the post pass). */
  level = 0;
  private ladder: Features[];
  private samples: number;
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
  private envScene: THREE.Scene | null = null;
  private envKey = "";
  private envAt = -1e9;
  // governor
  private slowT = 0;
  private fastT = 0;
  private crawlT = 0;
  private upWait = 8;
  private lastShedAt = -1e9;
  private lastRaiseAt = -1e9;
  private clock = 0;
  /** Uniforms the water shader reads for the planar reflection. */
  readonly reflU = { tRefl: { value: null as THREE.Texture | null }, uReflMat: { value: new THREE.Matrix4() }, uReflOn: { value: 0 } };
  readonly grade: Grade = {
    lift: new THREE.Vector3(0.012, 0.012, 0.02), gamma: new THREE.Vector3(1, 1, 1), gain: new THREE.Vector3(1.02, 1.01, 1.0),
    contrast: 1.06, saturation: 1.07, shadowTint: new THREE.Color(0.44, 0.49, 0.6), highTint: new THREE.Color(0.58, 0.53, 0.44),
    split: 0.06, vignette: 0.22,
  };
  /** Bloom: threshold and knee in linear HDR (ordinary lit surfaces stay below), strength of the glow. */
  bloom = { threshold: 2.0, knee: 0.7, strength: 0.45 };

  constructor(private renderer: THREE.WebGLRenderer, search: string, perfMode: boolean) {
    const s = readSignals(renderer, search, perfMode);
    const pick = pickTier(s);
    this.tier = pick.tier; this.pinned = pick.pinned; this.gpu = s.gpu;
    const T = TIER_SPEC[this.tier];
    this.samples = Math.min(T.samples, s.samples);
    this.ladder = [];
    if (T.refl > 0) this.ladder.push({ post: true, bloom: true, refl: T.refl });
    if (T.bloomLevels > 0) this.ladder.push({ post: true, bloom: true, refl: 0 }, { post: true, bloom: false, refl: 0 });
    this.ladder.push({ post: false, bloom: false, refl: 0 });
    const tri = new THREE.BufferGeometry();
    tri.setAttribute("position", new THREE.Float32BufferAttribute([-1, -1, 0, 3, -1, 0, -1, 3, 0], 3));
    const mk = (fs: string, u: Record<string, THREE.IUniform>) => new THREE.ShaderMaterial({ vertexShader: QUAD_VS, fragmentShader: fs, uniforms: u, depthTest: false, depthWrite: false });
    this.prefilter = mk(PREFILTER_FS, { tSrc: { value: null }, uTexel: { value: new THREE.Vector2() }, uThreshold: { value: 1 }, uKnee: { value: 0.5 } });
    this.down = mk(DOWN_FS, { tSrc: { value: null }, uTexel: { value: new THREE.Vector2() } });
    this.up = mk(UP_FS, { tSrc: { value: null }, uTexel: { value: new THREE.Vector2() }, uScatter: { value: 1 } });
    this.up.blending = THREE.AdditiveBlending;
    this.composite = mk(COMPOSITE_FS, {
      tScene: { value: null }, tBloom: { value: null }, uBloomOn: { value: 0 }, uBloomK: { value: 1 }, uAces: { value: 1 },
      uContrast: { value: 1 }, uSat: { value: 1 }, uSplit: { value: 0 }, uVig: { value: 0 }, uStereo: { value: 0 }, uAspect: { value: 1 }, uTime: { value: 0 },
      uLift: { value: new THREE.Vector3() }, uGamma: { value: new THREE.Vector3(1, 1, 1) }, uGain: { value: new THREE.Vector3(1, 1, 1) },
      uShadowTint: { value: new THREE.Color(0.5, 0.5, 0.5) }, uHighTint: { value: new THREE.Color(0.5, 0.5, 0.5) },
    });
    this.quad = new THREE.Mesh(tri, this.composite);
    this.quad.frustumCulled = false;
    this.quadScene.add(this.quad);
  }

  /** The tier's render-scale cap (stereo phone VR uses at most medium's). */
  prCap(stereo = false): number { return TIER_SPEC[stereo && this.tier === "high" ? "medium" : this.tier].prCap; }
  /** Whether a sky environment map lights the PBR materials on this device. */
  get envOn(): boolean { return TIER_SPEC[this.tier].env && this.ladder.length > 1; }
  /** What the frame uses now. Stereo (phone VR) never draws the reflection and blooms at medium's size. */
  features(stereo = false): Features {
    const f = this.ladder[Math.min(this.level, this.ladder.length - 1)];
    return stereo ? { post: f.post, bloom: f.bloom, refl: 0 } : f;
  }
  /** True while there is still an effect the governor could shed before touching the resolution. */
  get sheddable(): boolean { return !this.pinned && this.level < this.ladder.length - 1; }
  /** Short description for diagnostics (window.emotif.world.graphics). */
  get state(): { tier: Tier; pinned: boolean; level: number; post: boolean; bloom: boolean; reflection: number; gpu: string } {
    const f = this.features();
    return { tier: this.tier, pinned: this.pinned, level: this.level, post: f.post, bloom: f.bloom, reflection: f.refl, gpu: this.gpu };
  }

  /** The governor, run once a frame with the smoothed frame time. Returns "shed" when it just dropped an effect
   * (the caller then leaves the resolution alone this time), "raise" when it brought one back, else null. */
  govern(dt: number, ema: number, atMaxScale: boolean): "shed" | "raise" | null {
    this.clock += dt;
    if (this.pinned || this.ladder.length < 2) return null;
    const last = this.ladder.length - 1;
    // a crawling page (software GL, a starved tab: ~15 fps or worse for a second) goes straight to the plain render
    this.crawlT = ema > 1 / 15 ? this.crawlT + dt : 0;
    if (this.crawlT > 1 && this.level < last) { this.level = last; this.crawlT = 0; this.slowT = 0; this.lastShedAt = this.clock; return "shed"; }
    if (ema > 0.02) { this.slowT += dt; this.fastT = 0; }
    else if (ema < 1 / 58) { this.fastT += dt; this.slowT = 0; }
    else { this.slowT = Math.max(0, this.slowT - dt); this.fastT = 0; }
    if (this.slowT > 2 && this.level < last) {
      this.level++;
      this.slowT = 0; this.fastT = 0;
      // an effect that was brought back and soon had to go again waits twice as long before the next try
      if (this.clock - this.lastRaiseAt < 15) this.upWait = Math.min(120, this.upWait * 2);
      this.lastShedAt = this.clock;
      return "shed";
    }
    if (this.fastT > this.upWait && atMaxScale && this.level > 0 && this.clock - this.lastShedAt > 6) {
      this.level--;
      this.fastT = 0;
      this.lastRaiseAt = this.clock;
      return "raise";
    }
    return null;
  }
  /** Performance mode on: plain rendering; off: the tier's effects again (unless pinned by ?quality=). */
  setPerformanceMode(on: boolean) { if (!this.pinned) this.level = on ? this.ladder.length - 1 : 0; }

  /** The drawing buffer changed size: the targets are freed now and made again at the new size when next used. */
  setSize(w: number, h: number) {
    if (w === this.size.x && h === this.size.y) return;
    this.size.set(w, h);
    this.disposeTargets();
  }
  private disposeTargets() {
    this.sceneRT?.dispose(); this.sceneRT = null;
    this.reflRT?.dispose(); this.reflRT = null; this.reflU.tRefl.value = null;
    for (const rt of this.bloomRTs) rt.dispose();
    this.bloomRTs = [];
  }
  dispose() {
    this.disposeTargets();
    this.envRT?.dispose(); this.envRT = null;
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

  /** Compile the post shaders up front (a first-use compile would stall a frame). */
  warm() {
    for (const m of [this.prefilter, this.down, this.up, this.composite]) { this.quad.material = m; try { this.renderer.compile(this.quadScene, this.quadCam); } catch { /* compiled on first use */ } }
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
   * shader blends it in by Fresnel over the sky it already reflects. `hide` lists what never reflects. */
  renderReflection(scene: THREE.Scene, camera: THREE.PerspectiveCamera, waterY: number, scale: number, hide: (o: THREE.Object3D) => boolean) {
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
    m.far = camera.far; m.near = camera.near;
    m.updateMatrixWorld();
    m.projectionMatrix.copy(camera.projectionMatrix);
    U.uReflMat.value.set(0.5, 0, 0, 0.5, 0, 0.5, 0, 0.5, 0, 0, 0.5, 0.5, 0, 0, 0, 1).multiply(m.projectionMatrix).multiply(m.matrixWorldInverse);
    // oblique near plane (Lengyel): the clip plane becomes the water surface
    const plane = new THREE.Plane(new THREE.Vector3(0, 1, 0), -waterY).applyMatrix4(m.matrixWorldInverse);
    const c = new THREE.Vector4(plane.normal.x, plane.normal.y, plane.normal.z, plane.constant), P = m.projectionMatrix.elements;
    const q = new THREE.Vector4((Math.sign(c.x) + P[8]) / P[0], (Math.sign(c.y) + P[9]) / P[5], -1, (1 + P[10]) / P[14]);
    c.multiplyScalar(2 / c.dot(q));
    P[2] = c.x; P[6] = c.y; P[10] = c.z + 1; P[14] = c.w;
    m.projectionMatrixInverse.copy(m.projectionMatrix).invert();
    const hidden: THREE.Object3D[] = [];
    for (const o of scene.children) if (o.visible && hide(o)) { o.visible = false; hidden.push(o); }
    const cc = r.getClearColor(new THREE.Color()), ca = r.getClearAlpha();
    r.setClearColor(0x000000, 0);
    r.setRenderTarget(this.reflRT);
    r.render(scene, m);
    r.setClearColor(cc, ca);
    for (const o of hidden) o.visible = true;
    U.tRefl.value = this.reflRT.texture;
    U.uReflOn.value = 1;
  }

  /** Draw the frame through the HDR target: scene (one camera, or two eyes side by side), bloom, then the tone
   * curve and grade straight to the screen. `aces` is false for the stylised worlds (they skip the ACES curve). */
  renderPost(scene: THREE.Scene, cams: THREE.Camera[], bloomOn: boolean, aces: boolean, cssSize: THREE.Vector2) {
    const r = this.renderer, W = this.size.x, H = this.size.y, stereo = cams.length === 2;
    // 4x multisampling at native scale; above 1.25x the extra pixels already smooth edges, so 2x is enough there
    if (!this.sceneRT) this.sceneRT = this.target(W, H, r.getPixelRatio() > 1.25 ? Math.min(2, this.samples) : this.samples, true);
    const rt = this.sceneRT;
    if (stereo) {
      const hw = Math.floor(W / 2);
      cams.forEach((cam, i) => {
        rt.viewport.set(i * hw, 0, i ? W - hw : hw, H); rt.scissor.copy(rt.viewport); rt.scissorTest = true;
        r.setRenderTarget(rt);
        r.render(scene, cam);
      });
      rt.viewport.set(0, 0, W, H); rt.scissor.set(0, 0, W, H); rt.scissorTest = false;
    } else {
      r.setRenderTarget(rt);
      r.render(scene, cams[0]);
    }
    const C = this.composite.uniforms;
    const levels = bloomOn ? TIER_SPEC[this.tier === "high" && stereo ? "medium" : this.tier].bloomLevels : 0;
    if (levels > 0) {
      if (this.bloomRTs.length !== levels) {
        for (const b of this.bloomRTs) b.dispose();
        this.bloomRTs = [];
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
    const G = this.grade;
    C.tScene.value = rt.texture; C.uBloomOn.value = levels > 0 ? 1 : 0; C.uBloomK.value = this.bloom.strength; C.uAces.value = aces ? 1 : 0;
    C.uLift.value.copy(G.lift); C.uGamma.value.copy(G.gamma); C.uGain.value.copy(G.gain);
    C.uContrast.value = G.contrast; C.uSat.value = G.saturation; C.uSplit.value = G.split; C.uVig.value = G.vignette;
    C.uShadowTint.value.copy(G.shadowTint); C.uHighTint.value.copy(G.highTint);
    C.uStereo.value = stereo ? 1 : 0; C.uAspect.value = W / Math.max(1, H); C.uTime.value = this.clock;
    r.setRenderTarget(null);
    r.setScissorTest(false);
    r.setViewport(0, 0, cssSize.x, cssSize.y);
    this.pass(this.composite, null);
  }

  /** Prefiltered sky environment (PMREM) for the PBR materials: rendered from `sky` (a copy of the sky dome)
   * when the sky's colours have moved since the last one, at most every `every` seconds. Returns the texture. */
  updateEnv(sky: THREE.Mesh, key: string, every: number, before?: () => void, after?: () => void): THREE.Texture | null {
    if (!this.envOn || this.level >= this.ladder.length - 1 && this.envRT) return this.envRT?.texture ?? null;
    if (key === this.envKey || this.clock - this.envAt < every) return this.envRT?.texture ?? null;
    if (!this.pmrem) this.pmrem = new THREE.PMREMGenerator(this.renderer);
    if (!this.envScene) { this.envScene = new THREE.Scene(); this.envScene.add(sky); }
    before?.();
    try {
      const rt = this.pmrem.fromScene(this.envScene, 0.02, 0.1, 1000);
      this.envRT?.dispose();
      this.envRT = rt;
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
  const panels = 5, threads = 96;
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
