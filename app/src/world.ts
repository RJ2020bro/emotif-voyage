// Two scenes on one renderer.
// Inner world (Live view): an endless open world generated from a WorldSpec (a prompt, through Claude or the
//   on-device interpreter) in one of four art styles. A glowing explorer drifts across it; the decoded emotion
//   sets its speed, the light, colour grading, wind, mist and weather. Each second leaves a beacon on its path,
//   so the journey is a record of the session (time as the fourth dimension).
// Arm scene (Arm view): the digital twin of the RoArm-M2 on its pedestal, with the paper and pen trail.
// Every brightness change passes the photosensitive slew limit (safety.ts, WCAG 2.3.1).
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { slewToward } from "./safety";
import { forward, inverse, INIT, L2, T2, type Pose } from "./arm";
import type { AudioState } from "./ambience";
import { dolphinGeometry, whaleGeometry } from "./creatures";
import { Ribbon, foamTexture } from "./wake";
import { CLEAR_RADIUS, CLEAR_SEC, Dwell, Isles, isCalm, parseImprints, type Imprint, type ImprintKind } from "./imprints";
import { imprintGeometry } from "./isles3d";
import { CHUNK, REGION, LANDMARK_INFO, Terrain, buildChunk, type ChunkGeometry, type ChunkMood, type Culture, type Landmark } from "./terrain";
import { DEFAULT_SPEC, validateSpec, type Weather, type WorldSpec } from "./worldspec";
import { Graphics, POST_UNIFORMS, clothMaps, displayReferred, glow, instanced, instancedGlow, pickTier, plankMaps, probeSignals, rockRoughnessMap, trs, type PBRMaps } from "./graphics";

const PAL = { // [sky top, horizon, ground low, ground high, accent]
  happy: ["#4c86c9", "#f6d3a1", "#7c9a52", "#c9c27a", "#f2a541"],
  calm: ["#5d87a8", "#d4e6e1", "#3f7a6c", "#9cc4b2", "#5fc2b0"],
  stressed: ["#1d1416", "#7d3326", "#3a2422", "#7a4a3c", "#ef5a3c"],
  sad: ["#1c2430", "#4e5b6b", "#2a323c", "#56606c", "#7f9cc0"],
} as const;
const PALC = Object.fromEntries(Object.entries(PAL).map(([k, v]) => [k, v.map(h => new THREE.Color(h))])) as Record<keyof typeof PAL, THREE.Color[]>;
const clamp = (x: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, x));

export function paletteAt(v: number, a: number): THREE.Color[] {
  const u = (clamp(v, -1, 1) + 1) / 2, w = (clamp(a, -1, 1) + 1) / 2;
  return [0, 1, 2, 3, 4].map(i => PALC.sad[i].clone().lerp(PALC.calm[i], u).lerp(PALC.stressed[i].clone().lerp(PALC.happy[i], u), w));
}
export function affectCss(v: number, a: number): string { return "#" + paletteAt(v, a)[4].getHexString(); }

// ---------------------------------------------------------------- shaders
const GRADE = /* glsl */`
uniform vec3 uFogColor; uniform float uFogDensity; uniform vec3 uTint; uniform float uSat; uniform float uBright;
vec3 grade(vec3 c) { float l = dot(c, vec3(0.2126, 0.7152, 0.0722)); return max(mix(vec3(l), c, uSat) * uTint * uBright, 0.0); }
float fogF(vec3 wp) { float d = length(wp - cameraPosition) * uFogDensity; return clamp(1.0 - exp(-d * d), 0.0, 1.0); }
uniform float uFar;   // land fades into the haze before the edge of the loaded world, so no chunk edge ever shows
uniform float uSink;
float farF(vec3 wp) { return (1.0 - uSink) * smoothstep(uFar * 0.6, uFar, length(wp.xz - cameraPosition.xz)); }
float h13(vec3 p) { return fract(sin(dot(p, vec3(12.9898, 78.233, 37.719))) * 43758.5453); }
float h12(vec2 p) { vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
float vn(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(h12(i), h12(i + vec2(1.0, 0.0)), f.x), mix(h12(i + vec2(0.0, 1.0)), h12(i + vec2(1.0, 1.0)), f.x), f.y); }
float fbm3(vec2 p) { float s = 0.0, a = 0.5; for (int i = 0; i < 3; i++) { s += a * vn(p); p = p * 2.03 + vec2(17.1, 9.2); a *= 0.5; } return s / 0.875; }
float fbm4(vec2 p) { float s = 0.0, a = 0.5; for (int i = 0; i < 4; i++) { s += a * vn(p); p = p * 2.03 + vec2(17.1, 9.2); a *= 0.5; } return s / 0.9375; }
vec3 aces(vec3 x) { return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0); }
// with the HDR post pass on (graphics.ts) the frame is tone-mapped once at the end, after bloom; otherwise here
uniform float uPost;
vec3 tone(vec3 c) { return uPost > 0.5 ? c : aces(c); }
uniform float uNatural;
// natural style: aerial perspective (fog brightens toward the sun) and less fog high up
uniform float uMist, uMistT;   // low drifting sea mist on some calm stretches (0 = none)
vec3 airColor(vec3 wp, vec3 fogCol, vec3 sunDir, vec3 sunCol) {
  vec3 vd = normalize(wp - cameraPosition);
  float sd = max(dot(vd, sunDir), 0.0);
  return fogCol + sunCol * (0.35 * pow(sd, 6.0) + uMist * 0.45 * pow(sd, 3.0));
}
float mistF(vec3 wp) {
  if (uMist < 0.01) return 0.0;
  float d = length(wp - cameraPosition);
  float h = exp(-max(wp.y - 0.5, 0.0) * 0.22);                     // hugs the water and the low land
  float drift = fbm3(wp.xz * 0.018 + vec2(uMistT, uMistT * 0.6));  // thicker and thinner banks
  return uMist * h * (1.0 - exp(-d * 0.018)) * (0.45 + 0.75 * drift);
}
float airF(vec3 wp) { float f = fogF(wp); return clamp(f * mix(1.0, exp(-max(wp.y, 0.0) * 0.015), 0.6) + mistF(wp), 0.0, 1.0); }
// light focused by the waves: a cheap three-step warped pattern (bright thin lines)
float caustic(vec2 p, float t) {
  vec2 q = p; float c = 1.0;
  for (int i = 0; i < 3; i++) {
    float ti = t * (1.0 - 3.5 / float(i + 1));
    q = p + vec2(cos(ti - q.x) + sin(ti + q.y), sin(ti - q.y) + cos(ti + q.x));
    c += 1.0 / length(vec2(p.x / (sin(q.x + ti) / 0.005), p.y / (cos(q.y + ti) / 0.005)));
  }
  c = 1.17 - pow(c / 3.0, 1.4);
  return clamp(pow(abs(c), 8.0), 0.0, 1.0);
}
`;
const CHUNK_VS = /* glsl */`
attribute vec3 aColor; attribute vec2 aExtra; attribute vec2 aUv;
uniform float uTime, uSway, uFar, uSink, uEmerge;
varying vec3 vColor; varying vec3 vNormal; varying vec3 vWorld; varying float vKind; varying float vLift; varying vec2 vUv;
varying float vM1;
float h12v(vec2 p) { vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
float vnv(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(h12v(i), h12v(i + vec2(1.0, 0.0)), f.x), mix(h12v(i + vec2(0.0, 1.0)), h12v(i + vec2(1.0, 1.0)), f.x), f.y); }
void main() {
  vec3 p = position;
  vUv = aUv;
  vM1 = 0.0;
  if (aExtra.x < 0.5) {   // ground: the slow (22-unit) patchiness is smooth enough to work out per vertex, not per pixel
    vec2 q = (modelMatrix * vec4(p, 1.0)).xz * 0.045;
    vM1 = (vnv(q) * 0.5 + vnv(q * 2.03 + vec2(17.1, 9.2)) * 0.25 + vnv(q * 4.1209 + vec2(51.8, 28.0)) * 0.125) / 0.875;
  }
  if (abs(aExtra.x - 1.0) < 0.5 || abs(aExtra.x - 6.0) < 0.5) {
    float lift = aExtra.y;
    p.x += sin(uTime * 1.6 + p.x * 0.37 + p.z * 0.29) * uSway * lift * 0.05;
    p.z += cos(uTime * 1.3 + p.x * 0.23) * uSway * lift * 0.035;
  }
  vLift = aExtra.y;
  if (abs(aExtra.x - 5.0) < 0.5) {          // grass blade: shrinks to nothing far away, bends with the wind
    float lift = aExtra.y;
    float fade = 1.0 - smoothstep(38.0, 62.0, length(p.xz - cameraPosition.xz));
    p.y -= lift * (1.0 - fade);
    float wv = sin(uTime * 2.1 + p.x * 0.42 + p.z * 0.31) * 0.65 + sin(uTime * 3.3 + p.x * 1.7 - p.z * 0.9) * 0.25;
    p.x += wv * uSway * lift * lift * 0.32;
    p.z += wv * uSway * lift * lift * 0.18;
    vLift = lift * fade;
  }
  vec4 w = modelMatrix * vec4(p, 1.0);
  // at sea, distant islands sink below the horizon (like the curve of the Earth) before the loaded world ends
  w.y -= uSink * 40.0 * smoothstep(uFar * 0.62, uFar, length(w.xz - cameraPosition.xz));
  w.y -= (1.0 - uEmerge) * 48.0;   // during the resting baseline the land waits under the sea, then rises
  vWorld = w.xyz; vNormal = normal; vColor = aColor; vKind = aExtra.x;
  gl_Position = projectionMatrix * viewMatrix * w;
}`;
const CHUNK_FS = /* glsl */`
uniform vec3 uSunDir, uSunColor, uAmbSky, uAmbGround, uAccent;
uniform float uGlow, uBloom, uBlock, uToon, uNeon, uSnow, uWaterY, uTime, uCloud, uCloudT, uDetail;
uniform sampler2D tGrass, tGrassN, tRock, tRockN, tDirt, tSand, tBark, tLeaves;
varying vec3 vColor; varying vec3 vNormal; varying vec3 vWorld; varying float vKind; varying float vLift; varying vec2 vUv;
varying float vM1;
${GRADE}
// photo texture sampled at two scales with a rotated second layer, blended by noise, so tiling doesn't show
vec3 tex2(sampler2D t, vec2 q, float s) {
  vec2 a = q * s, b = mat2(0.8, -0.6, 0.6, 0.8) * q * s * 0.37 + 17.3;
  float m = smoothstep(0.3, 0.7, vn(q * 0.07));
  return mix(texture2D(t, a).rgb, texture2D(t, b).rgb, 0.35 + 0.3 * m);
}
vec3 nrm2(sampler2D t, vec2 q, float s) { return texture2D(t, q * s).rgb * 2.0 - 1.0; }
float lum(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }
vec3 naturalShade(vec3 n, float kind, out float alpha) {
  alpha = 1.0;
  vec3 base = vColor;
  vec2 q = vWorld.xz;
  float rough = 0.85, cav = 1.0;   // roughness and cavity occlusion, set per surface below
  if (kind == 0.0) {
    // ground from photographs: grass, dry dirt patches, sand by the water, rock on slopes, snow on peaks;
    // the theme's palette (vColor) tints the grass so every world keeps its own colours
    // only the layers that show at this point are sampled (most of the ground is grass alone)
    float m1 = vM1, m2 = vn(q * 0.6);
    float slope = 1.0 - n.y;
    float wr = smoothstep(0.2, 0.36, slope + (m2 - 0.5) * 0.12);
    float wd = smoothstep(0.58, 0.78, m1 + 0.25 * (m2 - 0.5)) * (1.0 - wr);
    float ws = (1.0 - smoothstep(uWaterY + 0.4, uWaterY + 1.4, vWorld.y + (m2 - 0.5) * 0.6)) * (1.0 - wr);
    vec3 grass = tex2(tGrass, q, 0.16);
    vec3 tint = vColor / max(lum(vColor), 0.02);
    base = grass * mix(vec3(1.0), clamp(tint * lum(grass) / max(lum(grass), 1e-3), 0.0, 2.0), 0.45);
    vec3 tn = nrm2(tGrassN, q, 0.16);
    if (wd > 0.003) base = mix(base, texture2D(tDirt, q * 0.12).rgb, wd);
    if (ws > 0.003) {
      base = mix(base, texture2D(tSand, q * 0.14).rgb, ws);
      if (uDetail > 0.5) {   // wind ripples in the dry sand (a procedural normal), not on the wet strip at the water
        vec2 rq = q * 1.6 + vec2(vn(q * 0.3) * 4.0, vn(q * 0.3 + 7.1) * 2.0);
        float dry = smoothstep(uWaterY + 0.5, uWaterY + 1.1, vWorld.y);
        tn.xy += vec2(0.93, 0.36) * sin(rq.x * 2.3 + rq.y * 0.9) * 0.5 * ws * dry;
      }
    }
    if (wr > 0.003) {
      vec2 rq = vec2(q.x + q.y, vWorld.y);
      base = mix(base, tex2(tRock, rq, 0.11) * vec3(0.95, 0.93, 0.9), wr);
      tn = mix(tn, nrm2(tRockN, rq, 0.11), wr);
    }
    n = normalize(n + vec3(tn.x, 0.0, tn.y) * mix(0.35, 0.8, wr));
    // roughness map: grass and dirt matte, rock satin, sand by the water wet and glossy
    float wet = 1.0 - smoothstep(uWaterY + 0.05, uWaterY + 0.9, vWorld.y);
    rough = mix(mix(0.95, 0.62, wr), 0.22, wet * (1.0 - wr)) * (0.9 + 0.2 * m2);
    base *= 1.0 - 0.35 * wet;       // wet ground is darker
    // ambient occlusion: crevices of the normal map, folds of steep ground, shade of the noise field
    cav = mix(0.62, 1.0, clamp(1.0 - length(tn.xy) * 0.9, 0.0, 1.0)) * mix(0.82, 1.0, m1) * (1.0 - 0.18 * smoothstep(0.25, 0.6, slope));
    float snow = smoothstep(uSnow - 1.5, uSnow + 1.5, vWorld.y + (m1 - 0.5) * 4.0) * smoothstep(0.55, 0.25, slope);
    base = mix(base, vec3(0.82, 0.85, 0.9), snow);
    base *= 0.85 + 0.3 * m1;
  } else if (kind == 5.0) {
    base *= mix(0.35, 1.15, clamp(vLift / 0.9, 0.0, 1.0));
    n = normalize(mix(vec3(0.0, 1.0, 0.0), n, 0.3));
  } else if (kind == 6.0) {                    // leaf card: drawn leaves, coloured by the foliage (and its mood)
    vec4 lf = texture2D(tLeaves, vUv);
    #ifdef CUTOUT
    if (lf.a < 0.12) discard;
    #endif
    alpha = smoothstep(0.2, 0.6, lf.a); rough = 0.6;
    base = vColor / max(lum(vColor), 0.02) * lum(lf.rgb) * 0.5;
  } else if (kind == 1.0) {                    // inner crown volume and conifer needles
    vec3 w = vWorld * 3.3;
    float leaf = vn(w.xz + w.y * 0.7) * 0.6 + vn(w.zy * 1.9 + 3.1) * 0.4;
    base *= 0.55 + 0.75 * leaf;
    n = normalize(n + (vec3(vn(w.xy), vn(w.yz + 1.7), vn(w.zx + 5.3)) - 0.5) * 0.9);
  } else if (kind == 7.0) {                    // bark: vertical texture around the trunk
    vec2 uv = vec2((vWorld.x * n.z - vWorld.z * n.x) * 1.4, vWorld.y * 0.45);
    base = texture2D(tBark, uv).rgb * (vColor / max(lum(vColor), 0.02)) * 0.35;
  } else if (kind == 8.0) {                    // stones: rock photograph, triplanar
    vec3 an = abs(n);
    vec3 r = texture2D(tRock, vWorld.zy * 0.35).rgb * an.x + texture2D(tRock, vWorld.xz * 0.35).rgb * an.y + texture2D(tRock, vWorld.xy * 0.35).rgb * an.z;
    base = r / (an.x + an.y + an.z) * (vColor / max(lum(vColor), 0.02)) * 1.05;
    rough = 0.55; cav = mix(0.7, 1.0, smoothstep(0.15, 0.6, lum(r)));
  } else {
    base *= 0.9 + 0.2 * vn(vWorld.xz * 2.7 + vWorld.y * 1.3);
  }
  float ndl = dot(n, uSunDir);
  bool foliage = kind == 5.0 || kind == 1.0 || kind == 6.0;
  // soft terminator; foliage wraps light round its edge (scattering inside the leaf)
  float diff = foliage ? clamp((ndl + 0.5) / 1.5, 0.0, 1.0) : smoothstep(-0.08, 0.35, ndl) * max(ndl + 0.08, 0.0);
  // soft directional shadows of the drifting clouds, cast along the sun
  vec2 cp = vWorld.xz - uSunDir.xz / max(uSunDir.y, 0.25) * 25.0;
  float cloudShade = 1.0 - 0.65 * clamp(uCloud * 1.4, 0.0, 1.0) * smoothstep(0.42, 0.72, fbm3(cp * 0.011 + vec2(uCloudT * 9.0, uCloudT * 4.0)));
  vec3 amb = mix(uAmbGround, uAmbSky, n.y * 0.5 + 0.5);
  float ao = (kind == 0.0 ? 1.0 : mix(0.55, 1.0, clamp(vLift / 3.0, 0.0, 1.0))) * cav;
  vec3 col = base * (amb * ao + uSunColor * diff * 1.15 * cloudShade);
  vec3 vd = normalize(vWorld - cameraPosition), V = -vd;
  // specular from the roughness map (normalised Blinn-Phong with Schlick fresnel)
  vec3 hv = normalize(uSunDir + V);
  float shin = mix(180.0, 6.0, rough);
  float fr = 0.04 + 0.96 * pow(1.0 - max(dot(hv, V), 0.0), 5.0);
  col += uSunColor * cloudShade * fr * (shin + 2.0) / 8.0 * pow(max(dot(n, hv), 0.0), shin) * max(ndl, 0.0) * (1.0 - rough) * 0.6;
  if (foliage) col += base * vec3(1.0, 0.95, 0.7) * uSunColor * 0.75 * pow(max(dot(vd, uSunDir), 0.0), 4.0);   // subsurface: sun through leaves
  // fresnel rim light: edges catch the sky, and the sun when it is behind them
  float rim = pow(1.0 - max(dot(n, V), 0.0), 4.0);
  col += rim * ao * (uAmbSky * 0.25 + uSunColor * 0.45 * pow(max(dot(vd, uSunDir), 0.0), 2.0)) * base / max(lum(base), 0.15) * 0.5;
  // caustics: light thrown off the waves dances on the wet shore just above the water
  float above = vWorld.y - uWaterY;
  if (kind == 0.0 && above > -0.2 && above < 1.6) {
    float cz = caustic(q * 0.55, uTime * 0.6) * (1.0 - smoothstep(0.0, 1.6, above)) * smoothstep(-0.2, 0.05, above);
    col += uSunColor * cloudShade * cz * 0.55;
  }
  return col;
}
void main() {
  vec3 n = normalize(vNormal);
  float kind = floor(vKind + 0.5);
  if (uNatural > 0.5 && kind != 2.0 && kind != 3.0) {
    float alpha;
    vec3 c = naturalShade(n, kind, alpha);
    c = mix(c, airColor(vWorld, uFogColor, uSunDir, uSunColor), max(airF(vWorld), farF(vWorld)));
    gl_FragColor = vec4(tone(grade(c) * 1.05), alpha);
    #include <colorspace_fragment>
    return;
  }
  vec3 base = vColor;
  if (kind == 3.0) { float l = dot(base, vec3(0.2126, 0.7152, 0.0722)); base = max(mix(vec3(l), base, uBloom), 0.0); }
  float ndl = dot(n, uSunDir);
  float diff = max(ndl, 0.0);
  if (uToon > 0.5) { float w = clamp((ndl + 0.35) / 1.35, 0.0, 1.0); diff = mix(w, floor(w * 3.0 + 0.5) / 3.0, 0.5); }
  vec3 amb = mix(uAmbGround, uAmbSky, n.y * 0.5 + 0.5);
  vec3 col = base * (amb + uSunColor * diff);
  if (uBlock > 0.5) {
    vec3 q = vWorld - n * 0.02;
    col *= (0.93 + 0.14 * h13(floor(q))) * (0.94 + 0.12 * h13(floor(q * 8.0) + 0.37));
    if (kind == 0.0) {
      vec3 d = 0.5 - abs(fract(vWorld) - 0.5) + abs(n);
      float e = min(min(d.x, d.y), d.z);
      col *= 1.0 - 0.22 * (1.0 - smoothstep(0.0, 0.02 + fwidth(e) * 1.5, e));
    }
  }
  if (kind == 2.0) col = mix(col, base * 1.4 * (1.0 + 0.9 * uPost), clamp(0.45 + 0.55 * uGlow, 0.0, 1.0));   // brighter under the HDR pass: it blooms
  if (uNeon > 0.5) {
    vec2 gp = vWorld.xz * 0.25;
    vec2 g = abs(fract(gp - 0.5) - 0.5) / max(fwidth(gp), vec2(1e-4));
    float near = 1.0 - smoothstep(30.0, 90.0, length(vWorld - cameraPosition));
    float line = (1.0 - min(min(g.x, g.y), 1.0)) * (0.35 + 0.65 * near);
    float cy = vWorld.y * 0.25;
    float cl = (1.0 - min(abs(fract(cy - 0.5) - 0.5) / max(fwidth(cy), 1e-4), 1.0)) * 0.4 * near;
    float rim = pow(1.0 - abs(dot(n, normalize(cameraPosition - vWorld))), 3.0);
    col = col * 0.6 + uAccent * (max(line, cl) * 0.95 * (1.0 + 1.6 * uPost) + rim * 0.3);   // the grid lines bloom under the HDR pass
  }
  gl_FragColor = vec4(grade(mix(col, uFogColor, max(fogF(vWorld), farF(vWorld)))), 1.0);
  #include <colorspace_fragment>
}`;
const WATER_VS = /* glsl */`
varying vec3 vWorld;
void main() { vec4 w = modelMatrix * vec4(position, 1.0); vWorld = w.xyz; gl_Position = projectionMatrix * viewMatrix * w; }`;
const WATER_FS = /* glsl */`
uniform vec3 uWater, uSky, uSunDir, uSunColor, uAccent;
uniform float uFoam;
uniform float uWaterTime, uWave, uNeon, uSkyOn, uSkyRot, uSkyMix;
uniform sampler2D tSky;
uniform sampler2D tRefl; uniform mat4 uReflMat; uniform float uReflOn;
varying vec3 vWorld;
${GRADE}
uniform vec3 uTop, uHorizon;
void main() {
  vec2 p = vWorld.xz; float t = uWaterTime;
  if (uNatural > 0.5) {
    vec2 d = vec2(0.0); float hgt = 0.0;
    float dist = length(vWorld - cameraPosition);
    // ten travelling waves at golden-angle headings, longest first: smooth slopes with no grid pattern.
    // Each wave fades out once it is smaller than a few pixels at this distance, so the far sea does not shimmer.
    for (int i = 0; i < 10; i++) {
      float fi = float(i), a = fi * 2.39996 + 0.4, k = 0.16 * pow(1.45, fi), amp = 1.5 / pow(1.5, fi);
      amp *= 1.0 - smoothstep(0.25, 1.0, k * dist * 0.026);
      if (amp < 0.002) break;
      vec2 dir = vec2(cos(a), sin(a));
      float ph = dot(dir, p) * k + t * sqrt(9.8 * k) * 0.55 + fi * 1.7;
      d += dir * cos(ph) * k * amp; hgt += sin(ph) * amp;
    }
    vec2 q = mat2(0.8, -0.6, 0.6, 0.8) * p;       // a rotated, slow breakup so long rows of waves never line up
    d += (vec2(vn(q * 0.9 + t * 0.25), vn(q * 0.9 - t * 0.21 + 9.0)) - 0.5) * 0.2 * (1.0 - smoothstep(50.0, 220.0, dist));
    float near = 1.0 - smoothstep(6.0, 55.0, dist);   // wind ripples close to the ship, on rotated grids so no squares show
    if (near > 0.0) {
      vec2 q2 = mat2(0.6, 0.8, -0.8, 0.6) * p;
      d += (vec2(vn(q * 3.3 + t * 0.9), vn(q * 3.3 - t * 0.8 + 3.0)) - 0.5) * 0.22 * near;
      d += (vec2(vn(q2 * 7.9 - t * 1.4), vn(q2 * 7.9 + t * 1.2 + 5.0)) - 0.5) * 0.12 * near;
    }
    vec3 n = normalize(vec3(-d.x * uWave, 1.0, -d.y * uWave));
    vec3 v = normalize(cameraPosition - vWorld);
    vec3 r = reflect(-v, n); r.y = abs(r.y);
    // Fresnel from a calmer normal: real water at a steep angle shows its own colour, not white sky in every
    // ripple, so the reflection builds toward the horizon instead of in blotches under the bow
    vec3 nf = normalize(vec3(-d.x * uWave * 0.45, 1.0, -d.y * uWave * 0.45));
    vec3 refl = mix(mix(uHorizon, uTop, 0.45), uTop, pow(clamp(r.y, 0.0, 1.0), 0.5));
    if (uSkyOn > 0.5) {                            // the sea mirrors the real sky photo (clouds included), softly blurred
      float u = fract(atan(r.z, r.x) / 6.2831853 + 0.5 + uSkyRot);
      float vv = clamp(asin(clamp(r.y, 0.0, 1.0)) / 1.5707963, 0.004, 0.996);
      vec3 photo = textureLod(tSky, vec2(u, vv), 2.2 + 3.3 * smoothstep(25.0, 260.0, dist)).rgb;   // rippled water blurs the clouds
      if (uSkyMix > 0.001) photo = mix(photo, refl * (0.45 + 1.1 * dot(photo, vec3(0.2126, 0.7152, 0.0722))), uSkyMix);
      refl = mix(refl, photo, smoothstep(0.01, 0.08, r.y));
    }
    if (uReflOn > 0.001) {                         // planar reflection: the islands and the ship mirrored in the sea (faded by uReflOn)
      vec4 rc = uReflMat * vec4(vWorld, 1.0);
      vec2 ruv = rc.xy / rc.w + d * uWave * 0.05 * (1.0 - smoothstep(40.0, 320.0, dist));   // the waves bend it
      vec4 pr = texture2D(tRefl, ruv);
      float edge = smoothstep(0.0, 0.03, ruv.x) * smoothstep(1.0, 0.97, ruv.x) * smoothstep(0.0, 0.03, ruv.y) * smoothstep(1.0, 0.97, ruv.y);
      refl = mix(refl, refl * (1.0 - pr.a * edge) + pr.rgb * edge, uReflOn);
    }
    float fres = 0.02 + 0.98 * pow(1.0 - max(dot(nf, v), 0.0), 5.0);
    refl *= 0.9;                                   // a rough sea reflects a little less than a mirror
    float sr = max(dot(r, uSunDir), 0.0);
    float spec = pow(sr, 400.0) * 5.0 + pow(sr, 60.0) * 0.35 + pow(sr, 8.0) * 0.05;   // sharp glints on a soft glitter path
    vec3 deep = uWater * 0.3, shallow = uWater * vec3(0.55, 1.05, 1.0) * 0.9;
    // light through the wave tops: crests facing away from the sun glow teal (subsurface scattering)
    float sss = pow(max(dot(-v, uSunDir) * 0.5 + 0.5, 0.0), 3.0) * clamp(hgt * 0.35 + 0.35, 0.0, 1.0);
    vec3 body = mix(deep, shallow, sss * (0.35 + 0.65 * (1.0 - n.y) * 6.0) * 0.6) * (0.6 + 0.4 * max(uSunDir.y, 0.0));
    vec3 col = mix(body, refl, fres) + uSunColor * spec;
    if (uFoam > 0.01) {
      float crest = smoothstep(0.55, 0.95, hgt * 0.28 + vn(q * 0.7 + vec2(t * 0.5, -t * 0.3)) * 0.55);
      col += vec3(0.88) * crest * uFoam * 0.42 * (1.0 - fres);
    }      // whitecaps: stormy (aroused, unpleasant) seas
    col = mix(col, airColor(vWorld, uFogColor, uSunDir, uSunColor), airF(vWorld));
    gl_FragColor = vec4(tone(grade(col) * 1.05), 1.0);
    #include <colorspace_fragment>
    return;
  }
  vec2 g = vec2(cos(p.x * 0.35 + t * 1.1) * 0.6 + cos((p.x + p.y) * 0.21 - t * 0.8) * 0.4,
                sin(p.y * 0.31 + t * 0.9) * 0.6 + cos((p.x - p.y) * 0.17 + t * 0.7) * 0.4) * uWave;
  vec3 n = normalize(vec3(-g.x * 0.12, 1.0, -g.y * 0.12));
  vec3 v = normalize(cameraPosition - vWorld);
  float fres = pow(1.0 - max(dot(n, v), 0.0), 3.0);
  float spec = pow(max(dot(reflect(-v, n), uSunDir), 0.0), 80.0);
  vec3 col = mix(uWater, uSky, 0.15 + 0.6 * fres) + uSunColor * spec * 0.5;
  if (uNeon > 0.5) {
    vec2 gp = p * 0.25;
    vec2 gg = abs(fract(gp - 0.5) - 0.5) / max(fwidth(gp), vec2(1e-4));
    col = col * 0.3 + uAccent * (1.0 - min(min(gg.x, gg.y), 1.0)) * 0.8;
  }
  gl_FragColor = vec4(grade(mix(col, uFogColor, fogF(vWorld))), 0.86);
  #include <colorspace_fragment>
}`;
const SKY_VS = /* glsl */`
varying vec3 vDir;
// pinned to the far plane (z = w): drawn after the opaque world, it is shaded only where nothing covers it
void main() { vDir = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); gl_Position.z = gl_Position.w; }`;
const SKY_FS = /* glsl */`
uniform vec3 uTop, uHorizon, uSunDir, uSunColor, uAccent;
uniform float uNight, uNeon, uCloud, uCloudT, uStorm, uSkyRot, uSkyOn, uSkyMix, uMoonOn, uMetT;
uniform vec3 uMoonDir, uMetA, uMetB;
uniform sampler2D tSky;
varying vec3 vDir;
${GRADE}
vec3 naturalSky(vec3 d) {
  float h = d.y, mu = max(dot(d, uSunDir), 0.0);
  vec3 col = mix(uHorizon, uTop, pow(clamp(h, 0.0, 1.0), 0.45));
  if (uSkyOn > 0.5) {                             // a photographed sky (image library), turned to match the sun
    float u = fract(atan(d.z, d.x) / 6.2831853 + 0.5 + uSkyRot);
    float v = clamp(asin(clamp(h, 0.0, 1.0)) / 1.5707963, 0.004, 0.996);
    // the wrap of u (0 -> 1) would make the GPU pick the smallest mip there and draw a seam line: take the
    // gradient from a copy of u that is continuous across the wrap
    vec2 uv = vec2(u, v), uw = vec2(fract(u + 0.5) - 0.5, v);
    vec2 gx = dFdx(uv), gy = dFdy(uv), gxw = dFdx(uw), gyw = dFdy(uw);
    if (abs(gxw.x) + abs(gyw.x) < abs(gx.x) + abs(gy.x)) { gx = gxw; gy = gyw; }
    vec3 photo = textureGrad(tSky, uv, gx, gy).rgb;
    if (uSkyMix > 0.001) {                        // the realm regrades the photo: its own sky colours, the photo's cloud shapes
      float pl = dot(photo, vec3(0.2126, 0.7152, 0.0722));
      vec3 grad = mix(uHorizon, uTop, pow(clamp(h, 0.0, 1.0), 0.45));
      photo = mix(photo, grad * (0.45 + 1.1 * pl), uSkyMix);
    }
    col = mix(uHorizon, photo, smoothstep(0.015, 0.09, h));
  } else col += uSunColor * (0.22 * pow(mu, 6.0) + 0.5 * pow(mu, 48.0));
  col = mix(col, uHorizon * 0.8, smoothstep(0.0, -0.25, h));
  col += uSunColor * 6.0 * smoothstep(0.9993, 0.9997, mu) * (1.0 - uSkyOn);
  float extra = uSkyOn > 0.5 ? clamp((uCloud - 0.22) / 0.73, 0.0, 1.0) : uCloud;   // the photo has its own clouds
  if (h > 0.0 && extra > 0.001) {                 // clouds the brain adds: a layer of noise projected onto the sky
    vec2 uv = d.xz / (h + 0.18) * 0.55 + vec2(uCloudT, uCloudT * 0.37);
    float c = fbm4(uv) * 0.85 + vn(uv * 5.4 + 4.2) * 0.15;
    float cov = clamp(extra, 0.0, 1.0);
    float m = smoothstep(1.0 - cov - 0.08, 1.0 - cov + 0.32, c) * smoothstep(0.0, 0.18, h);
    float thick = smoothstep(0.45, 0.95, c);
    vec3 lit = mix(vec3(1.0), uHorizon, 0.25) * (0.75 + 0.25 * uSunDir.y) + uSunColor * 0.35 * pow(mu, 3.0);
    lit = mix(lit, uHorizon * 0.7 + uTop * 0.5, uSkyMix * 0.7) * mix(1.0, 0.6, uStorm);   // a realm's clouds take its light
    vec3 cloud = mix(lit, lit * mix(0.55, 0.28, uStorm), thick);
    col = mix(col, cloud, m * 0.92);
  }
  return col;
}
void main() {
  vec3 d = normalize(vDir);
  float h = d.y;
  if (uNatural > 0.5) {
    vec3 c = naturalSky(d) * mix(1.0, 0.5, uSkyMix * uNight);   // a night realm is night, whatever the photo
    if (uNight > 0.0) { vec3 cc = floor(d * 220.0); c += vec3(step(0.9975, h13(cc)) * smoothstep(0.0, 0.15, h) * uNight * (1.0 - uCloud)); }
    if (uMoonOn > 0.001) {                        // the moon, a soft halo round it, dimmed by cloud
      float md = max(dot(d, uMoonDir), 0.0), clear = 1.0 - 0.75 * clamp(uCloud, 0.0, 1.0);
      float disc = smoothstep(0.99955, 0.99972, md), mare = 0.82 + 0.18 * vn(d.xy * 900.0);
      c += uMoonOn * clear * (vec3(0.93, 0.95, 1.0) * disc * 1.5 * mare + vec3(0.45, 0.55, 0.8) * (pow(md, 900.0) * 0.35 + pow(md, 40.0) * 0.05));
    }
    if (uMetT > 0.0 && uMetT < 1.0) {             // a shooting star: a short streak crossing the night sky
      vec3 hd = normalize(mix(uMetA, uMetB, uMetT)), tl = normalize(mix(uMetA, uMetB, max(0.0, uMetT - 0.22)));
      vec3 ab = hd - tl; float s = clamp(dot(d - tl, ab) / max(dot(ab, ab), 1e-6), 0.0, 1.0);
      float dist = length(d - (tl + ab * s));
      c += vec3(0.9, 0.95, 1.0) * smoothstep(0.0022, 0.0, dist) * s * s * sin(3.14159 * uMetT) * uNight * (1.0 - uCloud);
    }
    gl_FragColor = vec4(tone(grade(c) * 1.05), 1.0);
    #include <colorspace_fragment>
    return;
  }
  vec3 col = h < 0.0 ? uHorizon : mix(uHorizon, uTop, pow(clamp(h * 1.3 + 0.05, 0.0, 1.0), 0.7));
  float sd = max(dot(d, uSunDir), 0.0);
  col += uSunColor * (pow(sd, 600.0) * 2.0 + pow(sd, 12.0) * 0.25);
  if (uNeon > 0.5 && sd > 0.985 && d.y > uSunDir.y - 0.18) {
    float k = clamp((d.y - uSunDir.y + 0.18) / 0.36, 0.0, 1.0);
    float stripe = d.y < uSunDir.y ? step(0.35, fract((uSunDir.y - d.y) * 55.0)) : 1.0;
    col = mix(col, mix(uAccent, vec3(1.0, 0.85, 0.35), k), stripe);
  }
  if (uNight > 0.0) {
    vec3 c = floor(d * 220.0);
    float star = step(0.9975, h13(c)) * smoothstep(0.0, 0.15, h);
    col += vec3(star * uNight * (0.6 + 0.4 * h13(c + 1.7)));
  }
  gl_FragColor = vec4(grade(col), 1.0);
  #include <colorspace_fragment>
}`;

// ---------------------------------------------------------------- time of day and weather
type Tod = { sun: THREE.Vector3; sunColor: string; sunI: number; amb: number; sky: [string, number]; hor: [string, number]; night: number; glow: number };
const TOD: Record<WorldSpec["time"], Tod> = {
  dawn: { sun: new THREE.Vector3(0.8, 0.18, 0.3), sunColor: "#ffd9b8", sunI: 0.9, amb: 0.5, sky: ["#6f78b8", 0.25], hor: ["#ffc6a8", 0.45], night: 0, glow: 0.4 },
  day: { sun: new THREE.Vector3(0.4, 0.85, 0.3), sunColor: "#fff4e0", sunI: 1.1, amb: 0.55, sky: ["#000000", 0], hor: ["#000000", 0], night: 0, glow: 0.2 },
  sunset: { sun: new THREE.Vector3(-0.8, 0.13, 0.35), sunColor: "#ffb27a", sunI: 0.9, amb: 0.45, sky: ["#5b5a9a", 0.3], hor: ["#ff9a5a", 0.55], night: 0, glow: 0.5 },
  night: { sun: new THREE.Vector3(0.3, 0.6, -0.5), sunColor: "#8ea6d8", sunI: 0.35, amb: 0.3, sky: ["#070b1a", 0.85], hor: ["#1b2340", 0.75], night: 1, glow: 1 },
};
Object.values(TOD).forEach(t => t.sun.normalize());

type WType = Exclude<Weather, "mood">;
const WX: Record<WType, { color: string; size: number; vy: number; drift: number; add: boolean; opacity: number }> = {
  none: { color: "#ffffff", size: 0.3, vy: 0, drift: 0, add: false, opacity: 0 },
  stars: { color: "#ffffff", size: 0.3, vy: 0, drift: 0, add: false, opacity: 0 },
  rain: { color: "#a9c4e0", size: 0.18, vy: -24, drift: 0.1, add: false, opacity: 0.55 },
  snow: { color: "#ffffff", size: 0.32, vy: -2.4, drift: 0.7, add: false, opacity: 0.9 },
  fireflies: { color: "#ffe680", size: 0.35, vy: 0, drift: 1, add: true, opacity: 0.95 },
  petals: { color: "#ffb3cf", size: 0.3, vy: -1.4, drift: 1.4, add: false, opacity: 0.9 },
  embers: { color: "#ff8a3d", size: 0.26, vy: 2.6, drift: 0.7, add: true, opacity: 0.9 },
};
/** Weather for a calibrated personal state (main.ts passes the dominant one). */
const STATE_WEATHER: Record<string, WType> = { calm: "fireflies", stress: "rain", anxiety: "none", anger: "embers", low_mood: "snow", drowsy: "stars" };
/** Weather the decoded state asks for, by quadrant of the affect circle. */
export function moodWeather(v: number, a: number): WType {
  if (v >= 0.2) return a >= 0.1 ? "petals" : "fireflies";
  if (v <= -0.2) return a >= 0.1 ? "rain" : "snow";
  return "none";
}

const MAP_SPAN = 320;     // world units across the chart
const MARK_SCALE = 1.8;   // imprints stand out among the island's own trees
/** Where the moon hangs on a night sea (low, so its path lies across the water ahead of a ship sailing out). */
const MOON_DIR = new THREE.Vector3(0.55, 0.3, -0.78).normalize();
const MOON_COL = new THREE.Color(0.42, 0.5, 0.72);

/** The six personal states each turn the voyage into a chapter of its own: a realm with its own sky, sea and weather. */
export type RealmName = "calm" | "stress" | "anxiety" | "anger" | "low_mood" | "drowsy";
type Realm = { title: string; line: string; culture: Culture; sky: string; hor: string; tint: [number, number, number]; sat: number; bright: number;
  fog: number; cloud: number; storm: number; foam: number; water: string; night: number; weather: WType };
const SAIL_COLOR: Record<RealmName, string> = { calm: "#f3ead6", stress: "#9aa6b0", anxiety: "#c9cdd0", anger: "#a8342a", low_mood: "#8a8580", drowsy: "#4a4f86" };
const REALM_LABEL: Record<RealmName, string> = { calm: "Calm", stress: "Stress", anxiety: "Anxiety", anger: "Anger", low_mood: "Low mood", drowsy: "Drowsy" };
type Stage = { realm: RealmName; title: string; culture: Culture; ref: string; start: number; phase: "storm" | "gate";
  gate: THREE.Group | null; gx: number; gz: number; gateAt: number; breathe: boolean; breathed: boolean };
export const REALMS: Record<RealmName, Realm> = {
  calm: { title: "Hawaiki", line: "Calm. Clear water and a steady wind.", culture: "polynesian", sky: "#76b2e6", hor: "#ffe0ad", tint: [1.05, 1, 0.92], sat: 1.12, bright: 1.05, fog: 0.8, cloud: 0.12, storm: 0, foam: 0, water: "#1fb5c0", night: 0, weather: "none" },   // calm is clear air
  stress: { title: "The Strait of Scylla", line: "Stress. Rough water between the rocks.", culture: "greek", sky: "#3b4552", hor: "#878d93", tint: [0.92, 0.96, 1.05], sat: 0.75, bright: 0.85, fog: 1.6, cloud: 0.92, storm: 0.85, foam: 1, water: "#3e4d57", night: 0, weather: "rain" },
  anxiety: { title: "The Mists of Avalon", line: "Anxiety. Fog hides the way.", culture: "celtic", sky: "#8d969c", hor: "#c9cdd0", tint: [0.97, 0.98, 1], sat: 0.6, bright: 0.95, fog: 4.5, cloud: 0.6, storm: 0.1, foam: 0.2, water: "#5a6b73", night: 0, weather: "none" },
  anger: { title: "Muspelheim", line: "Anger. Fire on the water.", culture: "norse", sky: "#5a1d12", hor: "#ff7a3d", tint: [1.15, 0.88, 0.78], sat: 1.15, bright: 0.9, fog: 1.3, cloud: 0.55, storm: 0.4, foam: 0.6, water: "#5a2a22", night: 0, weather: "embers" },
  low_mood: { title: "The Island of the Ka", line: "Low mood. Grey sky, still water.", culture: "egyptian", sky: "#4a5260", hor: "#8d949c", tint: [0.9, 0.94, 1.04], sat: 0.45, bright: 0.8, fog: 1.8, cloud: 0.75, storm: 0.1, foam: 0.1, water: "#3b4a55", night: 0, weather: "snow" },
  drowsy: { title: "Ryūgū-jō", line: "Drowsy. Night, and the sea goes quiet.", culture: "japanese", sky: "#0d1430", hor: "#2b3560", tint: [0.85, 0.9, 1.1], sat: 0.8, bright: 0.62, fog: 1.2, cloud: 0.08, storm: 0, foam: 0, water: "#0f2440", night: 1, weather: "stars" },
};
/** Each state has several myths to sail into; one is drawn at random every time the state takes hold, so the
 * same feeling can open a different sea. The state sets the weather and light; the myth sets the islands. */
/** A sea of one tradition. `ref` names the text or tradition the place comes from (shown when the ship enters it). */
export type Myth = { title: string; line: string; culture: Culture; ref: string; sky?: string; hor?: string; water?: string;
  /** The story in two or three sentences, from the source in ref. */
  story?: string };
export const MYTHS: Record<RealmName, Myth[]> = {
  calm: [
    { title: "Hawaiki", story: "In Māori and wider Polynesian tradition, Hawaiki is the homeland the great voyaging canoes set out from, and where the spirits of the dead return. Navigators crossed the Pacific by reading stars, swells and the flight of birds.", line: "Clear water and a steady wind.", culture: "polynesian", ref: "The ancestral homeland in Māori and wider Polynesian oral tradition" },
    { title: "Penglai", story: "Chinese tradition placed Penglai among the isles of the immortals in the eastern sea, where the herb of deathlessness grew. Sima Qian records that the First Emperor of Qin sent Xu Fu with a fleet to find it; he never came back.", line: "The isle of the immortals rises from still water.", culture: "chinese", hor: "#fbe7c6", ref: "Sima Qian, Shiji: the voyage of Xu Fu to the isles of the immortals" },
    { title: "Tír na nÓg", story: "Niamh of the golden hair carried the hero Oisín over the sea to Tír na nÓg, the land of youth, where no one grows old. When he rode home to Ireland after what felt like three years, three hundred had passed; he touched the ground and became an old man.", line: "The land of youth, green and bright.", culture: "celtic", water: "#2aa7a0", ref: "Laoi Oisín i dTír na nÓg, Fenian Cycle (Mícheál Coimín, c. 1750)" },
    { title: "Dilmun", story: "In the Sumerian poem Enki and Ninhursag, Dilmun is a pure, bright land where the lion does not kill and no one says “I am old”. Enki gives it fresh water from the ground. Historians link the name with Bahrain and the Gulf coast.", line: "The pure land, where no one grows old.", culture: "mesopotamian", hor: "#ffe2b0", water: "#28b0b8", ref: "Enki and Ninhursag, a Sumerian poem of the early 2nd millennium BCE" },
    { title: "Buyan", story: "East Slavic charms open with the island: “On the sea, on the ocean, on the island of Buyan…”. On it lies Alatyr, the white stone at the centre of the world, and in some tales the hidden death of Koschei the Deathless.", line: "The island in the sea, and the white stone.", culture: "slavic", water: "#2e9fa8", ref: "East Slavic charms and tales of the isle of Buyan and the Alatyr stone" },
  ],
  stress: [
    { title: "The Strait of Scylla", story: "Circe warns Odysseus that the strait runs between Scylla, a six-headed monster in a cliff cave, and Charybdis, a whirlpool that swallows the sea three times a day. He hugs Scylla's side and loses six men rather than risk the whole ship.", line: "Rough water between the rocks.", culture: "greek", ref: "Homer, Odyssey, Book 12" },
    { title: "Rán's Net", story: "In Norse myth Rán, wife of the sea giant Ægir, gathers drowning sailors in her net; their nine daughters are the waves. In Friðþjófs saga, sailors carry gold so as not to come to her hall empty-handed.", line: "The sea goddess casts her net over the waves.", culture: "norse", ref: "Prose Edda, Skáldskaparmál: Rán catches drowning sailors in her net" },
    { title: "Susanoo's Storm", story: "In the Kojiki, Susanoo, god of storms, rampages through the High Plain of Heaven, wrecking his sister Amaterasu's rice fields and weaving hall. The sun goddess hides in the Rock Cave of Heaven and the world goes dark until the gods draw her out.", line: "The storm god tears at the sky.", culture: "japanese", ref: "Kojiki (712 CE): Susanoo's rampage, before Amaterasu hides in the cave" },
    { title: "The Clashing Rocks", story: "The Symplegades were two cliffs at the mouth of the Black Sea that crashed together on anything between them. On Phineus's advice the Argonauts first sent a dove through; it lost only tail feathers, and the Argo rowed through on the rebound. After that the rocks stood still.", line: "Two cliffs slam shut on the passage.", culture: "greek", ref: "Apollonius of Rhodes, Argonautica, Book 2: the Symplegades" },
    { title: "Tiamat's Deep", story: "In the Enūma Eliš, Tiamat, the salt sea, rises against the younger gods with an army of monsters. Marduk drives the winds into her, splits her body in two, and makes the sky and the earth from the halves.", line: "The salt sea of chaos churns.", culture: "mesopotamian", sky: "#3a4150", water: "#1f3d4a", ref: "Enūma Eliš, the Babylonian creation epic, Tablets I-IV" },
  ],
  anxiety: [
    { title: "The Isle of Avalon", story: "In Geoffrey of Monmouth's Vita Merlini, the Isle of Apples bears fruit by itself and is ruled by Morgen and her eight sisters, skilled in healing. After his last battle the wounded Arthur is carried there to be cured.", line: "Fog hides the way.", culture: "celtic", ref: "Geoffrey of Monmouth, Vita Merlini (c. 1150): the Isle of Apples" },
    { title: "The Sea of the Umibōzu", story: "Edo-period accounts tell of the umibōzu, a vast dark shape with a round, shaven-looking head that rises from a calm sea at night and can capsize boats. Some tellings say it asks for a barrel; sailors hand over one with no bottom, so it cannot fill the boat.", line: "Something vast moves under the fog.", culture: "japanese", water: "#3f5660", ref: "Japanese yōkai lore recorded in the Edo period" },
    { title: "The Edge of Erebus", story: "In Hesiod's Theogony, Chaos comes first, and from it Erebus, the darkness, and black Night. Night, joined with Erebus, gives birth to Aether, the bright upper air, and to Day.", line: "Darkness gathers at the world's edge.", culture: "greek", sky: "#6d7880", ref: "Hesiod, Theogony: Erebus and Night born from Chaos" },
    { title: "The Qalupalik's Shore", story: "In Inuit oral tradition the qalupalik lives in the sea under the ice, with long hair and green skin, and hums when she is near. She takes children who wander to the floe edge, carrying them off in her amauti. The story keeps children away from dangerous ice.", line: "Something waits under the ice edge.", culture: "inuit", hor: "#9db3bb", water: "#2e4a52", ref: "Inuit oral tradition: the sea creature that takes children who stray to the floe edge" },
  ],
  anger: [
    { title: "Muspelheim", story: "In Snorri's Gylfaginning, Muspelheim is the bright, burning realm in the south, guarded by the giant Surtr with a flaming sword. At Ragnarök he rides out and his fire consumes the world.", line: "Fire on the water.", culture: "norse", ref: "Prose Edda, Gylfaginning: the realm of fire in the south" },
    { title: "Pele's Fire", story: "In Hawaiian chants, Pele, goddess of fire and volcanoes, came across the sea from Kahiki and made her home in the crater of Kīlauea. In the epic of her sister Hiʻiaka, Pele grows angry that Hiʻiaka is slow to return and burns her beloved lehua groves.", line: "Lava meets the sea.", culture: "polynesian", hor: "#ff8a3d", ref: "Hawaiian chants of Pele and her sister Hiʻiaka" },
    { title: "The Burning of Lanka", story: "In the Sundara Kāṇḍa of Vālmīki's Rāmāyaṇa, Hanuman leaps the ocean to Lanka to find Sītā. Captured, his tail is set alight; he breaks free and leaps from roof to roof, setting the city ablaze.", line: "Hanuman's fire sweeps the city.", culture: "hindu", sky: "#6a2410", ref: "Vālmīki, Rāmāyaṇa, Sundara Kāṇḍa" },
    { title: "Sedna's Storm", story: "In Inuit oral tradition, Sedna is the mother of the sea animals and lives at the bottom of the sea. When she is angry she keeps the animals and the people go hungry; a shaman travels down to her and combs and braids her hair, which she cannot do herself, and she lets them go.", line: "The sea mother is angry and the hunt is gone.", culture: "inuit", sky: "#2a3340", hor: "#7a8fa0", water: "#24414e", ref: "Inuit oral tradition: Sedna is calmed when a shaman combs her hair" },
  ],
  low_mood: [
    { title: "The Island of the Ka", story: "In the Middle Kingdom Tale of the Shipwrecked Sailor, a sailor is washed up alone on an island ruled by a great serpent who has lost all its kin. The serpent comforts him and foretells his rescue; when he leaves, the island sinks back into the waves.", line: "Grey sky, still water.", culture: "egyptian", ref: "The Tale of the Shipwrecked Sailor, Middle Kingdom (Papyrus Hermitage 1115)" },
    { title: "The Waters of Lethe", story: "In Plato's Myth of Er, souls about to be reborn cross the hot, dry plain of Lethe and drink from the River of Unmindfulness; they forget everything they have seen. Er, who is not allowed to drink, returns to life and tells it.", line: "The river of forgetting runs grey.", culture: "greek", ref: "Plato, Republic, Book 10: the Myth of Er" },
    { title: "The Road to Mictlān", story: "In the Florentine Codex, most of the dead travel for four years through the levels of the underworld to Mictlān, the realm of Mictlantecuhtli, past mountains that crash together and winds of knives. A dog carries them across the last river.", line: "The long road through the land of the dead.", culture: "aztec", sky: "#4d4a58", ref: "Florentine Codex, Book 3 (Bernardino de Sahagún, 16th century)" },
    { title: "Kitezh", story: "The Kitezh Chronicle tells that when Batu Khan's army came, the town of Kitezh sank beneath the waters of Lake Svetloyar and was never taken. It is said that on quiet nights the faithful can still hear its bells.", line: "Bells ring under the lake.", culture: "slavic", water: "#3b4c52", ref: "The legend of Kitezh and Lake Svetloyar, in the 18th-century Kitezh Chronicle" },
    { title: "The Descent to Kur", story: "In the Sumerian poem, Inanna descends to Kur, the underworld ruled by her sister Ereshkigal. At each of seven gates she gives up a garment or jewel; she arrives bare and is struck dead. Enki's envoys bring her back to life.", line: "Seven gates, and the light grows thin.", culture: "mesopotamian", sky: "#3a3640", ref: "Inanna's Descent to the Netherworld, a Sumerian poem" },
  ],
  drowsy: [
    { title: "Ryūgū-jō", story: "Urashima Tarō frees a turtle and is carried to Ryūgū-jō, the Dragon Palace under the sea. When he goes home with a box he was told never to open, centuries have passed; he opens it and grows old at once.", line: "Night, and the sea goes quiet.", culture: "japanese", ref: "Urashima Tarō, first recorded in the Nihon Shoki (720 CE)" },
    { title: "The Isle of Hypnos", story: "In the Iliad, Hera persuades Hypnos, Sleep, to lull Zeus; Hesiod makes Sleep and Death twin children of Night. Ovid sets Sleep's cave where poppies grow at the door and the river of forgetting murmurs.", line: "Poppies by the cave of the god of sleep.", culture: "greek", ref: "Homer, Iliad, Book 14; Hesiod, Theogony" },
    { title: "The Dream of Huaxu", story: "In the Liezi, the Yellow Emperor dreams of Huaxu, a land with no rulers and no cravings, where people walk on air and fire and water cannot harm them. He wakes, and governs by what the dream taught.", line: "The Yellow Emperor's dream country.", culture: "chinese", sky: "#141a3a", ref: "Liezi, chapter 2: the Yellow Emperor dreams of Huaxu" },
    { title: "Utnapishtim's Island", story: "In Tablet XI of the Epic of Gilgamesh, Utnapishtim, who survived the flood, lives on a far island. He tells Gilgamesh he may win eternal life if he stays awake six days and seven nights; Gilgamesh falls asleep at once.", line: "Stay awake seven nights, if you can.", culture: "mesopotamian", sky: "#1a1f3d", ref: "Epic of Gilgamesh, Tablet XI" },
  ],
};

/** Without a calibrated personal-state model, the realm comes from the affect map. */
export function realmFromVA(v: number, a: number): RealmName | null {
  if (a <= -0.55) return "drowsy";
  if (v >= 0.15 && a < 0.45) return "calm";
  if (v <= -0.2) return a >= 0.55 ? "anger" : a >= 0.1 ? "stress" : "low_mood";
  if (a >= 0.45 && v < 0.15) return "anxiety";
  return null;
}

// ---------------------------------------------------------------- image library (app/assets, embedded at build)
function blankTexture(): THREE.Texture {
  const t = new THREE.DataTexture(new Uint8Array([200, 200, 200, 255]), 1, 1);
  t.needsUpdate = true;
  return t;
}
/** A lofted wooden hull: stations from stern to stem, each a curved section from the keel up to the sheer line,
 * with deadrise (a V bottom), flare and a sheer that rises toward bow and stern, closed by a transom. The plan view
 * follows `halfBreadth`, so the deck outline sits inside it. UVs run along the planks for the plank texture. */
function loftedHull(halfBreadth: (x: number) => number, x0: number, x1: number, stations = 34, ring = 12): THREE.BufferGeometry {
  const pos: number[] = [], uv: number[] = [], idx: number[] = [];
  const sheer = (x: number) => { const u = (x - x0) / (x1 - x0); return 0.52 + 0.36 * Math.pow(Math.max(0, u - 0.55) / 0.45, 2) + 0.2 * Math.pow(Math.max(0, 0.25 - u) / 0.25, 2); };
  const keel = (x: number) => { const u = (x - x0) / (x1 - x0); return -1.0 + 0.55 * Math.pow(Math.max(0, u - 0.8) / 0.2, 1.6) + 0.25 * Math.pow(Math.max(0, 0.08 - u) / 0.08, 1.4); };
  const cols = ring * 2 + 1;   // port sheer -> keel -> starboard sheer
  for (let i = 0; i <= stations; i++) {
    const x = x0 + (x1 - x0) * i / stations, b = Math.max(0.02, halfBreadth(x)), top = sheer(x), bot = keel(x);
    for (let j = 0; j < cols; j++) {
      const side = j < ring ? -1 : 1, t = Math.abs(j - ring) / ring;      // t: 0 at the keel, 1 at the sheer
      const y = bot + (top - bot) * (0.12 + 0.88 * Math.pow(t, 0.85)) * (t > 0 ? 1 : 0) + (t === 0 ? 0 : 0);
      const w = b * (Math.pow(Math.sin(t * Math.PI / 2), 0.55) * (1 - 0.04 * Math.max(0, t - 0.85) / 0.15));   // round bilge, a little tumblehome
      pos.push(x, t === 0 ? bot : y, side * w);
      uv.push((x - x0) / 1.6, t * 1.3);
    }
  }
  for (let i = 0; i < stations; i++) for (let j = 0; j < cols - 1; j++) {
    const a = i * cols + j, b2 = a + cols;
    idx.push(a, b2, a + 1, a + 1, b2, b2 + 1);
  }
  const base = pos.length / 3;   // transom: fan from the stern section's centre
  const cx = x0, cy = (sheer(x0) + keel(x0)) / 2;
  pos.push(cx, cy, 0); uv.push(0, 0.6);
  for (let j = 0; j < cols - 1; j++) idx.push(base, j + 1, j);
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
  g.setIndex(idx);
  g.computeVertexNormals();
  return g;
}

/** Weathered sea-rock geometry: a subdivided icosahedron with smooth noise displacement (shared positions move
 * together, so no cracks), coloured dark and wet with algae below the waterline, lighter and dry above. */
/** Welds the duplicated corners of a non-indexed geometry so displacement moves them together (no cracks). */
function mergeVerticesLite(g: THREE.BufferGeometry): THREE.BufferGeometry {
  const p = g.attributes.position as THREE.BufferAttribute, uv = g.attributes.uv as THREE.BufferAttribute;
  const key = new Map<string, number>(), pos: number[] = [], uvs: number[] = [], idx: number[] = [];
  for (let i = 0; i < p.count; i++) {
    const k = `${p.getX(i).toFixed(4)},${p.getY(i).toFixed(4)},${p.getZ(i).toFixed(4)}`;
    let j = key.get(k);
    if (j === undefined) { j = pos.length / 3; key.set(k, j); pos.push(p.getX(i), p.getY(i), p.getZ(i)); uvs.push(uv.getX(i), uv.getY(i)); }
    idx.push(j);
  }
  const out = new THREE.BufferGeometry();
  out.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  out.setAttribute("uv", new THREE.Float32BufferAttribute(uvs, 2));
  out.setIndex(idx);
  return out;
}
function rockGeometry(): THREE.BufferGeometry {
  const geo = mergeVerticesLite(new THREE.IcosahedronGeometry(1, 4));
  const p = geo.attributes.position as THREE.BufferAttribute, col = new Float32Array(p.count * 3);
  for (let i = 0; i < p.count; i++) {
    const x = p.getX(i), y = p.getY(i), z = p.getZ(i);
    const r = 1 + 0.16 * Math.sin(3.1 * x + 1.7 * y) * Math.cos(2.3 * z + 0.4) + 0.08 * Math.sin(7.3 * x - 5.1 * z + 2.1 * y) + 0.05 * Math.cos(11 * y + 3 * x)
      + 0.025 * Math.sin(23 * x + 17 * z) * Math.cos(19 * y - 7 * x) + 0.012 * Math.sin(41 * y + 37 * z);   // finer weathering
    p.setXYZ(i, x * r, y * r * (y > 0.55 ? 0.9 : 1), z * r);
    const yy = y * r, n = 0.5 + 0.5 * Math.sin(9 * x + 4 * z + 6 * y);
    const wet = clamp((0.05 - yy) / 0.5, 0, 1), dry = clamp((yy + 0.1) / 1.0, 0, 1);
    const base = 0.3 + 0.22 * dry + 0.06 * n;
    col[i * 3] = base * (1.02 - 0.3 * wet); col[i * 3 + 1] = base * (1.0 - 0.12 * wet); col[i * 3 + 2] = base * (0.95 - 0.25 * wet);
  }
  geo.setAttribute("color", new THREE.BufferAttribute(col, 3));
  geo.computeVertexNormals();
  return geo;
}
function flatNormal(): THREE.Texture {
  const t = new THREE.DataTexture(new Uint8Array([128, 128, 255, 255]), 1, 1);
  t.needsUpdate = true;
  return t;
}
type SkyInfo = { tex: THREE.Texture; horizon: THREE.Color; top: THREE.Color; sunU: number; sunV: number };
/** Sky photographs by time of day; a session picks one of the candidates from its seed. */
export const SKIES: Record<WorldSpec["time"], string[]> = {
  day: ["sky_day", "sky_clouds"], dawn: ["sky_dawn"], sunset: ["sky_dawn"], night: ["sky_night"],
};
const assets = (): Record<string, string> => ((globalThis as { __EMOTIF_ASSETS?: Record<string, string> }).__EMOTIF_ASSETS ?? {});

/** Ship materials: physically based on the medium and high tiers, Lambert (as before) on the low tier. */
type ShipMat = THREE.MeshStandardMaterial | THREE.MeshLambertMaterial;

const S = 0.06;           // world units per millimetre for the arm twin
const PEDESTAL = 6;       // pedestal height (world units)
const SHOULDER_MM = 126;  // base plate to shoulder joint (firmware ARM_L1_LENGTH_MM)
const RADIUS = 3;         // chunks loaded around the explorer in each direction (2 on slow GPUs)
const NEAR = 1;           // chunks within this ring get full detail (grass, fine crowns); the rest lod 1
const MAX_JOBS = 4;       // chunk jobs in flight to the worker
const NP = 1600, BOX_W = 70, BOX_H = 34;
const NB = 14;            // seabirds (most when the decoded state is pleasant)
const DISCOVER_R = 40;    // how close the explorer comes to a landmark to discover it
const MAST = 3.6;         // ship: water line to the lantern at the masthead

/** A landmark found on this voyage (the logbook). */
export type Discovery = { name: string; kind: Landmark["kind"]; x: number; z: number; t: number; v: number; a: number };

export class World {
  ok = false;
  renderer!: THREE.WebGLRenderer;
  cur = { v: 0, a: 0 };
  target = { v: 0, a: 0 };
  armPose: Pose = { ...INIT };
  armTarget: Pose | null = null;
  reducedMotion = false;
  autoRotate = true;            // camera swings behind the explorer when nobody is dragging it
  explore = true;               // explorer moves on its own
  paused = false;               // set while an opaque overlay covers the canvas
  private mode: "world" | "arm" = "world";
  private radius = RADIUS;
  private host: HTMLElement | null = null;
  private ro: ResizeObserver | null = null;
  private last = 0;
  private lastRender = 0;
  private time = 0;
  private waterTime = 0;
  // adaptive resolution: keep ~30+ fps on weak GPUs by lowering the render scale
  private maxPR = 1;
  private baseMaxPR = 1;
  private perf = false;
  /** Performance mode (laptops on battery, older GPUs): at most 75 % render scale and a nearer horizon. */
  get performanceMode(): boolean { return this.perf; }
  set performanceMode(on: boolean) {
    this.perf = on;
    this.maxPR = on ? Math.min(this.baseMaxPR, 0.75) : this.baseMaxPR;
    this.radius = on ? Math.min(RADIUS, 2) : RADIUS;
    // the plain render and the Lambert ship: the governor's ladder is rebuilt without any effect to raise again
    if (this.ok && this.gfx) { this.gfx.configure(this.maxPR, on); this.applyPBR(this.gfx.pbr); this.applyRung(true); }
  }
  private pr = 1;
  /** Quality tier, effects and the governor that sheds them (graphics.ts). */
  private gfx: Graphics | null = null;
  get graphics() { return this.gfx?.state ?? null; }
  private dummy = new THREE.Object3D();

  // inner world
  private scene = new THREE.Scene();
  private camera = new THREE.PerspectiveCamera(60, 1, 0.3, 900);
  private controls!: OrbitControls;
  private specV: WorldSpec = validateSpec(DEFAULT_SPEC);
  private terrain = new Terrain(this.specV);
  private chunks = new Map<string, { mesh: THREE.Mesh; features: number; lod: number; solids: Float32Array }>();
  // chunk building runs in a Web Worker when one can be started (chunkworker.ts); otherwise on this thread
  private worker: Worker | null = null;
  private gen = 0;                                    // world generation: replies for an older world are dropped
  private pending = new Map<string, number>();        // chunk key -> lod requested from the worker
  private U = {
    uTime: { value: 0 }, uSway: { value: 0.5 }, uWaterTime: { value: 0 }, uWave: { value: 0.6 },
    uSunDir: { value: new THREE.Vector3(0.4, 0.85, 0.3).normalize() }, uSunColor: { value: new THREE.Color() },
    uAmbSky: { value: new THREE.Color() }, uAmbGround: { value: new THREE.Color() }, uAccent: { value: new THREE.Color() },
    uFogColor: { value: new THREE.Color() }, uFogDensity: { value: 0.02 }, uTint: { value: new THREE.Vector3(1, 1, 1) },
    uSat: { value: 1 }, uBright: { value: 1 }, uGlow: { value: 0.3 }, uBloom: { value: 1 },
    uBlock: { value: 1 }, uToon: { value: 0 }, uNeon: { value: 0 },
    uWater: { value: new THREE.Color() }, uSky: { value: new THREE.Color() },
    uTop: { value: new THREE.Color() }, uHorizon: { value: new THREE.Color() }, uNight: { value: 0 },
    uNatural: { value: 1 }, uSnow: { value: 1e4 }, uCloud: { value: 0.3 }, uCloudT: { value: 0 }, uStorm: { value: 0 },
    uSkyRot: { value: 0 }, uSkyOn: { value: 0 }, uSkyMix: { value: 0 }, uMoonOn: { value: 0 }, uMoonDir: { value: MOON_DIR.clone() },
    uMetT: { value: -1 }, uMetA: { value: new THREE.Vector3(0, 1, 0) }, uMetB: { value: new THREE.Vector3(0, 1, 0) }, uWaterY: { value: 0 }, uMist: { value: 0 }, uMistT: { value: 0 }, uFoam: { value: 0 }, uFar: { value: 60 }, uSink: { value: 0 }, uEmerge: { value: 1 },
    tGrass: { value: blankTexture() }, tGrassN: { value: flatNormal() }, tRock: { value: blankTexture() }, tRockN: { value: flatNormal() },
    tDirt: { value: blankTexture() }, tSand: { value: blankTexture() }, tBark: { value: blankTexture() }, tLeaves: { value: blankTexture() },
    tSky: { value: blankTexture() },
    // graphics.ts: tone mapping moved to the post pass, procedural detail, and the sea's planar reflection
    uPost: { value: 0 }, uDetail: { value: 0 },
    tRefl: { value: null as THREE.Texture | null }, uReflMat: { value: new THREE.Matrix4() }, uReflOn: { value: 0 },
  };
  private brainState: string | null = null;            // dominant personal state (states.ts), if any
  private skies = new Map<string, SkyInfo>();
  private skyInfo: SkyInfo | null = null;
  libraryLoaded = 0;
  private chunkMood = new Map<string, ChunkMood>();   // state when each chunk was first generated: the world remembers
  private cloudT = 0;
  private chunkMat!: THREE.ShaderMaterial;
  private leafMat!: THREE.ShaderMaterial;
  private water!: THREE.Mesh;
  private sky!: THREE.Mesh;
  private orb!: THREE.Mesh;
  private halo!: THREE.Sprite;
  // brain-controlled objects (interact.ts): crystals near the path that focus lifts and relaxing sets down
  private dotTex!: THREE.Texture;
  private carried: Landmark | null = null;
  private aim: Landmark | null = null;
  private ring!: THREE.Mesh;
  private lit = new Set<string>();
  private beacons2 = new Map<string, THREE.Sprite>();
  private spark!: THREE.Sprite;
  private realmName: RealmName | null = null;
  private realmPending: RealmName | null = null;
  private realmPendingFor = 0;
  private realmW = 0;
  private chapters: { realm: RealmName; title: string; t: number }[] = [];
  onChapter: ((realm: RealmName, title: string, line: string) => void) | null = null;
  private mapCanvas: HTMLCanvasElement | null = null;
  private mapLand: HTMLCanvasElement | null = null;
  private mapCx = 1e9;
  private mapCz = 1e9;
  private mapTick = 0;
  private camFloor = 0;
  private mapJob: { cx: number; cz: number; row: number; img: ImageData } | null = null;
  private control: { command: "idle" | "focus" | "relax"; level: number } = { command: "idle", level: 0 };
  interactive = true;
  onInteract: ((type: "dodge" | "hit" | "calm" | "lift" | "place" | "helm" | "sail" | "stage" | "gate" | "cleared" | "ashore" | "board" | "imprint" | "clearglass", info: { x: number; z: number; t: number; placed: number }) => void) | null = null;
  get placedCount(): number { return this.lit.size; }
  get carrying(): boolean { return !!this.carried; }
  get aiming(): boolean { return !!this.hazardNow; }   // rocks ahead: focus to steer clear
  // voyage: in sea worlds the explorer is a spirit ship whose lantern is the glowing orb; it sails to landmarks
  private ship!: THREE.Group;
  private planks: THREE.Texture | null = null;
  private sail!: THREE.Mesh;
  private pennant!: THREE.Mesh;
  private pennantBase!: Float32Array;
  private lanternLight!: THREE.PointLight;
  private wakes: Ribbon[] = [];
  private wakeAcc = 0;
  private wakeLast = new THREE.Vector3(1e9, 0, 1e9);
  private foamTex: THREE.Texture | null = null;
  private spray!: THREE.Points;
  private sprayV!: Float32Array;   // per particle: vx, vy, vz, life left
  private shipParts: Record<string, THREE.Object3D> = {};
  private sailBands!: THREE.Group;
  private hullMat!: ShipMat;
  private plankPBR: PBRMaps | null = null;
  /** Each ship material's twin (physically based <-> Lambert), for switching with performance mode. */
  private shipTwins = new Map<THREE.Material, ShipMat>();
  private rockRough: THREE.Texture | null = null;
  /** Physically based ship and rock materials on or off (performance mode switches them at run time). */
  private applyPBR(on: boolean) {
    if (this.ship) this.ship.traverse(o => {
      const m = o as THREE.Mesh;
      if (!(m instanceof THREE.Mesh) || Array.isArray(m.material)) return;
      const cur = m.material as ShipMat, tw = this.shipTwins.get(cur);
      if (!tw || (cur instanceof THREE.MeshStandardMaterial) === on) return;
      tw.color.copy(cur.color); tw.emissive.copy(cur.emissive); tw.map = cur.map; tw.needsUpdate = true;
      if (tw instanceof THREE.MeshStandardMaterial) {   // the hull's skin / planks state (updateShipLook) follows the map
        const P = this.plankPBR, planked = !!tw.map && tw.map === this.planks;
        if (tw.normalMap === P?.normalMap || tw.roughnessMap === P?.roughnessMap || planked) {
          tw.normalMap = planked ? P?.normalMap ?? null : null; tw.roughnessMap = planked ? P?.roughnessMap ?? null : null; tw.roughness = planked ? 1 : tw.roughness;
        }
      }
      m.material = tw;
      if (cur === this.hullMat) this.hullMat = tw;
    });
    const r = this.rockMat;
    if (r) { r.roughnessMap = on ? (this.rockRough ??= rockRoughnessMap()) : null; r.roughness = on ? 1 : 0.82; r.needsUpdate = true; }
  }
  private reef = 1;
  private shipMode = false;
  private hemi!: THREE.HemisphereLight;
  private sunLight!: THREE.DirectionalLight;
  private birds!: THREE.InstancedMesh;
  private found = new Map<string, Discovery>();
  private log: Discovery[] = [];
  private goal: Landmark | null = null;
  private goalSince = 0;
  private skip = new Set<string>();
  private labels = new Map<string, THREE.Sprite>();
  private toast: HTMLDivElement | null = null;
  private toastTimer = 0;
  private stuck = 0;
  onDiscover: ((d: Discovery, total: number) => void) | null = null;
  /** Landmarks discovered in this world, in order. */
  get discoveries(): Discovery[] { return this.log.slice(); }
  /** The landmark the explorer is heading for, if any. */
  get goalName(): string | null { return this.goal?.name ?? null; }
  get sailing(): boolean { return this.shipMode; }
  /** Name of the landmark whose beacon is in reach (or whose flame the lantern carries). */
  get targetName(): string | null { return (this.carried ?? this.aim)?.name ?? null; }
  private beacons!: THREE.InstancedMesh;
  private beaconCount = 0;
  private readonly beaconMax = 1800;
  private points!: THREE.Points;
  private pMat!: THREE.PointsMaterial;
  private pVel = new Float32Array(NP);
  private wType: WType = "none";
  private wOpacity = 0;
  private wPending: WType = "none";
  private wPendingFor = 0;
  private pos = new THREE.Vector3();
  private heading = 0;
  private keys = new Set<string>();
  private lastInteract = -1e9;
  private tmpC = new THREE.Color();

  // arm scene
  private armScene = new THREE.Scene();
  private armCamera = new THREE.PerspectiveCamera(50, 1, 0.5, 600);
  private armControls!: OrbitControls;
  private arm = new THREE.Group();
  private parts: Record<string, THREE.Object3D> = {};
  private paper!: THREE.Mesh;
  private trailLine!: THREE.Line;
  private trailGeom = new THREE.BufferGeometry();
  private targetMarker!: THREE.Mesh;
  private pen!: THREE.Mesh;
  private penLenMm = 66;
  private moodDisc!: THREE.Mesh;

  init(): boolean {
    // quality tier from device signals (or ?quality=low|medium|high), read from a throwaway context first: a
    // canvas that will show the HDR post pass needs no multisampling of its own (the post pass resolves its own
    // multisampled target); the plain render (low tier, performance mode) keeps the multisampled canvas
    const sig = probeSignals(location.search, this.perf);
    const canvasAA = pickTier(sig).tier === "low";
    try {
      this.renderer = new THREE.WebGLRenderer({ antialias: canvasAA, powerPreference: "high-performance" });
    } catch {
      return false;
    }
    // with multisampling (4 samples a pixel) native resolution is already smooth; supersampling on top of it cost
    // ~1.6x the pixels for little gain. Without multisampling (high-DPI screens) allow a little more.
    // High-DPI phones now multisample too (rope, mast and horizon edges were visibly stair-stepped without it), and get
    // up to 1.5x render scale so the water is not soft; adapt() still drops the scale if frames slow down.
    // the tier caps the render scale at 2 / 1.5 / 1; edges are multisampled either by the canvas or by the HDR target
    this.gfx = new Graphics(this.renderer, sig);
    const dpr = window.devicePixelRatio || 1, msaa = !!this.renderer.getContext().getContextAttributes()?.antialias || (!canvasAA && sig.samples > 0);
    Object.assign(this.U, this.gfx.reflU);
    this.baseMaxPR = Math.min(msaa ? (dpr >= 2 ? 1.5 : 1) : Math.min(dpr, 1.25), this.gfx.prCap());
    this.maxPR = this.perf ? Math.min(this.baseMaxPR, 0.75) : this.baseMaxPR;
    this.gfx.configure(this.maxPR, this.perf);
    this.pr = this.gfx.gov.rung.pr;            // start modest (at most 1x); the governor raises it when frames are fast
    this.renderer.setPixelRatio(this.pr);
    this.startWorker();
    const el = this.renderer.domElement;
    el.className = "world-canvas";
    el.tabIndex = 0;
    el.setAttribute("role", "img");
    el.setAttribute("aria-label", "3-D view. In the inner world, arrow keys or W A S D steer the explorer while this view has focus.");
    el.addEventListener("keydown", e => this.onKey(e, true));
    el.addEventListener("keyup", e => this.onKey(e, false));
    el.addEventListener("blur", () => this.keys.clear());

    this.controls = new OrbitControls(this.camera, el);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.minDistance = 8;
    this.controls.maxDistance = 90;
    this.controls.maxPolarAngle = Math.PI * 0.48;
    this.controls.enablePan = false;
    this.controls.addEventListener("start", () => { this.lastInteract = this.time; });
    // deck view: drag (mouse, pen or touch) to look around from the bow
    let drag: { x: number; y: number; id: number } | null = null;
    el.addEventListener("pointerdown", e => { if (this.deckView) { drag = { x: e.clientX, y: e.clientY, id: e.pointerId }; el.setPointerCapture(e.pointerId); } });
    el.addEventListener("pointermove", e => {
      if (!drag || e.pointerId !== drag.id || !this.deckView) return;
      const k = 2.4 / Math.max(300, el.clientHeight);   // a full-height drag turns the head ~140 degrees
      this.lookYaw += (e.clientX - drag.x) * k; this.lookPitch = clamp(this.lookPitch + (e.clientY - drag.y) * k, -1.2, 1.1);
      drag.x = e.clientX; drag.y = e.clientY;
      this.lastInteract = this.time;
    });
    const end = (e: PointerEvent) => { if (drag && e.pointerId === drag.id) drag = null; };
    el.addEventListener("pointerup", end); el.addEventListener("pointercancel", end);
    // a tap (not a drag) on a landmark opens its card; hovering one shows a pointer
    let tap: { x: number; y: number; t: number } | null = null;
    el.addEventListener("pointerdown", e => { tap = { x: e.clientX, y: e.clientY, t: performance.now() }; });
    el.addEventListener("pointerup", e => {
      if (!tap || Math.hypot(e.clientX - tap.x, e.clientY - tap.y) > 8 || performance.now() - tap.t > 600) { tap = null; return; }
      tap = null;
      if (this.mode === "world" && this.landRisen) this.onPick?.(this.pickLandmark(e.clientX, e.clientY));
    });
    el.addEventListener("pointermove", e => {
      if (e.buttons || this.mode !== "world" || (this.hoverTick++ & 3)) return;
      el.style.cursor = this.landRisen && this.pickLandmark(e.clientX, e.clientY) ? "pointer" : "";
    });
    this.buildInnerWorld();

    this.armControls = new OrbitControls(this.armCamera, el);
    this.armControls.enableDamping = true;
    this.armControls.dampingFactor = 0.08;
    this.armControls.minDistance = 12;
    this.armControls.maxDistance = 160;
    this.armControls.maxPolarAngle = Math.PI * 0.49;
    this.armControls.enabled = false;
    this.buildArmScene();

    this.setSpec(this.specV);
    this.updateEnv(true);   // before warmUp, so the PBR materials compile with the environment map they will use
    this.warmUp();
    this.gfx.warm();
    this.applyRung(true);
    // VR: the camera rides a rig; on a headset the rig stands you on the deck and your head moves the view
    this.renderer.xr.enabled = true;
    this.scene.add(this.rig);
    this.rig.add(this.camera);
    // comfort vignette: in a headset, walking by focus narrows the edges of the view (less motion sickness)
    const vg = new THREE.Mesh(new THREE.RingGeometry(0.34, 2.2, 48, 1), new THREE.MeshBasicMaterial({ color: 0x000000, transparent: true, opacity: 0, depthTest: false, depthWrite: false }));
    vg.position.set(0, 0, -0.5); vg.renderOrder = 10; vg.visible = false; vg.frustumCulled = false;
    this.camera.add(vg);
    this.vignette = vg;
    this.ok = true;
    this.last = performance.now();
    this.renderer.setAnimationLoop(t => this.frame(t));
    return true;
  }

  // ---------------------------------------------------------------- phone VR: any phone, with or without a viewer
  /** "look": turn the phone to look around (a window into the world). "stereo": the screen splits into two eyes
   * for a slide-in phone viewer (Cardboard-style); turning your head turns the view. Works where WebXR doesn't
   * (iPhone Safari, older Android) because it needs only the phone's orientation sensor. */
  phoneMode: "off" | "look" | "stereo" = "off";
  private orient: { a: number; b: number; g: number } | null = null;
  private orientYaw0: number | null = null;
  private stereo = new THREE.StereoCamera();
  private onOrient = (e: DeviceOrientationEvent) => {
    if (e.alpha === null || e.beta === null || e.gamma === null) return;
    this.orient = { a: e.alpha, b: e.beta, g: e.gamma };
  };
  /** Turn phone VR on or off. Call from a tap (iOS asks for motion permission then). Returns an error message or null. */
  async setPhoneMode(mode: "off" | "look" | "stereo"): Promise<string | null> {
    if (mode !== "off") {
      const D = (window as unknown as { DeviceOrientationEvent?: { requestPermission?: () => Promise<string> } }).DeviceOrientationEvent;
      if (!D) return "This device has no motion sensor the browser can read.";
      let asked: "granted" | "refused" | "none" = "none";
      if (typeof D.requestPermission === "function") {
        try { asked = (await D.requestPermission()) === "granted" ? "granted" : "refused"; } catch { asked = "refused"; }
      }
      window.addEventListener("deviceorientation", this.onOrient);
      if (asked === "refused" && !this.orient) {   // some browsers answer "denied" yet still send readings: wait briefly for one
        await new Promise(r => setTimeout(r, 1200));
        if (!this.orient) {
          window.removeEventListener("deviceorientation", this.onOrient);
          return "Motion access was declined or needs a tap first. Allow motion in the browser settings to look around by moving the phone.";
        }
      }
      this.orientYaw0 = null;
      if (this.viewMode !== "deck" && !this.ashore) this.setViewMode("deck");
    } else {
      window.removeEventListener("deviceorientation", this.onOrient);
      this.orient = null;
    }
    this.phoneMode = mode;
    this.phoneQ = null;
    if (this.camera && this.viewMode === "deck") {   // viewer lenses spread each eye's image wide: a 90° view looks natural
      this.camera.fov = mode === "stereo" ? 90 : 72;
      this.camera.updateProjectionMatrix();
    }
    if (mode === "stereo" && this.ok && !this.vrHud) this.buildVrHud();
    if (this.vrHud && !this.inVR) this.vrHud.mesh.visible = mode === "stereo";   // the deck dashboard, as in a headset
    if (this.renderer && mode !== "stereo") { this.renderer.setScissorTest(false); this.resize(); }
    return null;
  }
  /** Face forward again (the direction the phone points becomes straight ahead). */
  recentrePhone() { this.orientYaw0 = null; this.phoneQ = null; }
  private static readonly Q_TILT = new THREE.Quaternion(-Math.sqrt(0.5), 0, 0, Math.sqrt(0.5));   // -90° about X: the camera looks out of the back of the phone
  /** Camera orientation from the phone's sensor (the standard device-orientation to camera mapping), with the yaw
   * at the moment phone VR began taken as straight ahead. */
  private phoneQuaternion(out: THREE.Quaternion): boolean {
    const o = this.orient;
    if (!o) return false;
    const d = Math.PI / 180, scr = (window.screen?.orientation?.angle ?? (window as unknown as { orientation?: number }).orientation ?? 0) * d;
    const eu = new THREE.Euler(o.b * d, o.a * d, -o.g * d, "YXZ");
    out.setFromEuler(eu).multiply(World.Q_TILT).multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), -scr));
    const fwd = new THREE.Vector3(0, 0, -1).applyQuaternion(out), yaw = Math.atan2(-fwd.x, -fwd.z);
    if (this.orientYaw0 === null) this.orientYaw0 = yaw;
    out.premultiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), -this.orientYaw0));
    // light smoothing of sensor jitter: most of each new reading at once, so head turns still feel immediate
    if (this.phoneQ && this.phoneQ.angleTo(out) < 0.35) out.copy(this.phoneQ.slerp(out, 0.55));
    this.phoneQ = (this.phoneQ ?? new THREE.Quaternion()).copy(out);
    return true;
  }
  private phoneQ: THREE.Quaternion | null = null;

  // ---------------------------------------------------------------- deck view: first person, 360 degrees, on the ship
  /** "chase" follows the ship from behind and above; "deck" stands you at the bow (the VR rig, on a screen) and you
   * look around by dragging. Only a sea world has a deck to stand on. */
  viewMode: "chase" | "deck" = "chase";
  private lookYaw = 0;
  private lookPitch = -0.16;   // a little down, so the bow is in view
  private get deckView(): boolean { return (this.viewMode === "deck" || this.ashore) && this.mode === "world" && this.shipMode && !this.inVR; }
  setViewMode(m: "chase" | "deck") {
    if (m === this.viewMode) return;
    this.viewMode = m;
    this.lookYaw = 0; this.lookPitch = -0.16;
    if (m === "chase") {
      this.rig.position.set(0, 0, 0); this.rig.rotation.set(0, 0, 0); this.rig.updateMatrixWorld();
      this.camera.rotation.set(0, 0, 0);
      this.camera.position.set(this.pos.x - Math.cos(this.heading) * 30, this.pos.y + 12, this.pos.z - Math.sin(this.heading) * 30);
      this.camera.fov = 60;
    } else this.camera.fov = 72;
    this.camera.updateProjectionMatrix();
    this.controls.enabled = this.mode === "world" && m === "chase";
  }

  // ---------------------------------------------------------------- VR (WebXR: Meta Quest browser and other headsets)
  private rig = new THREE.Group();
  private vrHud: { mesh: THREE.Mesh; ctx: CanvasRenderingContext2D; tex: THREE.CanvasTexture; t: number; text: string } | null = null;
  private vrSession: XRSession | null = null;
  /** Whether a headset is showing the world now. */
  get inVR(): boolean { return !!this.renderer?.xr?.isPresenting; }
  /** Whether this browser offers immersive VR (a headset browser, or a desktop with a headset attached). */
  static async vrSupported(): Promise<boolean> {
    try { return !!(navigator as Navigator & { xr?: XRSystem }).xr && await (navigator as Navigator & { xr: XRSystem }).xr.isSessionSupported("immersive-vr"); }
    catch { return false; }
  }
  /** Enter VR on the ship's deck. Returns an error message, or null. */
  async enterVR(): Promise<string | null> {
    const xr = (navigator as Navigator & { xr?: XRSystem }).xr;
    if (!this.ok || !xr) return "This browser has no WebXR. Open the app in the Meta Quest browser.";
    if (this.vrSession) { await this.vrSession.end(); return null; }
    try {
      const session = await xr.requestSession("immersive-vr", { optionalFeatures: ["local-floor"] });
      this.vrSession = session;
      session.addEventListener("end", () => this.exitedVR());
      this.renderer.xr.setReferenceSpaceType("local-floor");
      await this.renderer.xr.setSession(session);
      this.controls.enabled = false;
      if (!this.vrHud) this.buildVrHud();
      this.vrHud!.mesh.visible = true;
      return null;
    } catch (e) {
      this.vrSession = null;
      return `Couldn't start VR: ${(e as Error).message}`;
    }
  }
  private exitedVR() {
    this.vrSession = null;
    this.rig.position.set(0, 0, 0); this.rig.rotation.set(0, 0, 0); this.rig.updateMatrixWorld();
    this.camera.quaternion.identity(); this.camera.scale.set(1, 1, 1);
    this.camera.position.set(this.pos.x - Math.cos(this.heading) * 30, this.pos.y + 12, this.pos.z - Math.sin(this.heading) * 30);
    this.controls.enabled = this.mode === "world";
    if (this.vrHud) this.vrHud.mesh.visible = false;
    this.resize();
  }
  /** A small dashboard on the deck, a metre ahead and below eye level: stage, calm meter and what a command does. */
  private buildVrHud() {
    const c = document.createElement("canvas");
    c.width = 1024; c.height = 256;
    const ctx = c.getContext("2d")!;
    const tex = new THREE.CanvasTexture(c);
    tex.colorSpace = THREE.SRGBColorSpace;
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(1.0, 0.25), displayReferred(new THREE.MeshBasicMaterial({ map: tex, transparent: true, depthTest: false, fog: false })));
    mesh.position.set(0, 1.0, -1.1);
    mesh.rotation.x = -0.45;
    mesh.renderOrder = 10;
    this.rig.add(mesh);
    this.vrHud = { mesh, ctx, tex, t: 0, text: "" };
  }
  private updateVrHud(dt: number) {
    const H = this.vrHud;
    if (!H) return;
    H.t -= dt;
    if (H.t > 0) return;
    H.t = 0.25;
    const S = this.stageInfo, lan = this.lantern, helm = this.helm, course = this.helmCourse;
    const title = S ? S.title : this.realm.title;
    const dw = this.dwellProgress, cl = this.clearing;
    const hint = this.aiming ? "Rocks ahead · focus to steer clear"
      : this.ashore ? (cl !== null ? "Calm is clearing the stormglass" : this.stormglassNear ? "Stay calm here to clear the stormglass"
        : dw !== null ? "Hold still · a mark is forming" : this.walking ? "Walking · relax to stop" : "Focus to walk · stand still to leave a mark")
      : this.shoreAction === "land" && !lan ? "Land close by · focus to go ashore"
      : S?.phase === "gate" ? "The way is open"
      : S ? (S.breathe ? "Breathe with the swell" : "Settle to leave") : lan?.step === "kindle" ? "Focus to light the lantern"
      : lan?.step === "send" ? "Relax to send the flame"
      : course?.turning ? `Focus is turning you to ${course.dir < 0 ? "port" : "starboard"}`
      : course ? `Holding course to ${course.dir < 0 ? "port" : "starboard"} · ${Math.ceil(course.left)} s`
      : helm ? `Helm: ${helm === "ahead" ? "full sail" : helm} · focus to take it` : "";
    const key = `${title}|${hint}|${S ? Math.round(S.progress * 50) : -1}|${Math.round((dw ?? cl ?? -1) * 20)}`;
    if (key === H.text) return;
    H.text = key;
    const g = H.ctx, W = 1024;
    g.clearRect(0, 0, W, 256);
    g.fillStyle = "rgba(10,13,18,0.72)";
    g.beginPath(); g.roundRect(8, 8, W - 16, 240, 36); g.fill();
    g.fillStyle = "#ffd58a"; g.font = "600 54px Georgia, serif"; g.textBaseline = "top";
    g.fillText(title, 44, 34, W - 88);
    g.fillStyle = "#eef2f5"; g.font = "500 40px system-ui, sans-serif";
    g.fillText(hint, 44, 112, W - 88);
    if (S) {
      g.fillStyle = "rgba(255,255,255,0.18)"; g.fillRect(44, 190, W - 88, 22);
      g.fillStyle = "#8fd0c8"; g.fillRect(44, 190, (W - 88) * S.progress, 22);
    }
    H.tex.needsUpdate = true;
  }
  /** Stand the rig on the foredeck just ahead of the sail, facing forward: the bow and both rails sit in the lower
   * field of view and the sail fills the view behind. The ship carries you; your head looks around. */
  private placeRig() {
    if (this.ashore) {   // on foot: eye height above the ground you stand on, facing the way you came ashore
      this.rig.position.set(this.walk.x, this.walkY, this.walk.z);
      this.rig.rotation.set(0, -this.walk.yaw - Math.PI / 2, 0);
      this.rig.updateMatrixWorld();
      return;
    }
    // ship-local x: the sail at 0.45, the mast at 0.3, the stem at 3.4; stand a little to starboard of the
    // centreline, so the forestay and the stem sit to one side of the view instead of splitting it
    const h = this.heading, back = 1.2, side = 0.42;
    this.rig.position.set(this.pos.x + Math.cos(h) * back - Math.sin(h) * side, this.terrain.waterY + 0.3 + (this.ship.position.y - this.terrain.waterY) * 0.3, this.pos.z + Math.sin(h) * back + Math.cos(h) * side);
    this.rig.rotation.set(0, -h - Math.PI / 2, 0);   // the rig's forward (-z) along the ship's heading
    this.rig.updateMatrixWorld();
  }

  // ---------------------------------------------------------------- inner world
  /** Load the image library: ground photographs (repeating), leaves, bark, and the sky photographs (analysed for
   * their horizon and zenith colours and where the sun is). Missing images leave neutral placeholders. */
  private loadLibrary() {
    const A = assets(), U = this.U as unknown as Record<string, { value: THREE.Texture }>;
    const loader = new THREE.TextureLoader();
    const aniso = Math.min(8, this.renderer.capabilities.getMaxAnisotropy());
    const tex: [string, string, boolean][] = [["tGrass", "grass", true], ["tGrassN", "grass_n", false], ["tRock", "rock", true], ["tRockN", "rock_n", false],
      ["tDirt", "dirt", true], ["tSand", "sand", true], ["tBark", "bark", true], ["tLeaves", "leaves", true]];
    for (const [u, name, color] of tex) {
      if (!A[name]) continue;
      loader.load(A[name], t => {
        t.wrapS = t.wrapT = THREE.RepeatWrapping;
        t.colorSpace = color ? THREE.SRGBColorSpace : THREE.NoColorSpace;
        t.anisotropy = aniso;
        t.needsUpdate = true;
        U[u].value = t;
        if (this.rockMat && (u === "tRock" || u === "tRockN")) this.updateRockMat();
        this.libraryLoaded++;
      });
    }
    for (const name of new Set(Object.values(SKIES).flat())) {
      if (!A[name]) continue;
      const img = new Image();
      img.onload = () => {
        const c = document.createElement("canvas");
        c.width = 256; c.height = 64;
        const g = c.getContext("2d", { willReadFrequently: true });
        if (!g) return;
        g.drawImage(img, 0, 0, 256, 64);
        const d = g.getImageData(0, 0, 256, 64).data;
        const avg = (y0: number, y1: number) => {
          let r = 0, gg = 0, b = 0, n = 0;
          for (let y = y0; y < y1; y++) for (let x = 0; x < 256; x++) { const i = (y * 256 + x) * 4; r += d[i]; gg += d[i + 1]; b += d[i + 2]; n++; }
          return new THREE.Color().setRGB(r / n / 255, gg / n / 255, b / n / 255, THREE.SRGBColorSpace);
        };
        let best = -1, bu = 0.5, bv = 0.3;
        for (let y = 0; y < 60; y++) for (let x = 0; x < 256; x++) {
          const i = (y * 256 + x) * 4, l = d[i] + d[i + 1] + d[i + 2];
          if (l > best) { best = l; bu = (x + 0.5) / 256; bv = 1 - (y + 0.5) / 64; }
        }
        const t = new THREE.Texture(img);
        t.colorSpace = THREE.SRGBColorSpace;
        t.wrapS = THREE.RepeatWrapping;
        t.needsUpdate = true;
        this.skies.set(name, { tex: t, horizon: avg(52, 62), top: avg(0, 20), sunU: bu, sunV: bv });
        this.applySky();
      };
      img.src = A[name];
    }
  }

  /** The sky photograph for this world: one of the candidates for its time of day, chosen by its seed. */
  private applySky() {
    const list = SKIES[this.specV.time], name = list[this.specV.seed % list.length];
    const sky = this.specV.style === "natural" ? this.skies.get(name) : undefined;
    this.skyInfo = sky ?? null;
    this.U.uSkyOn.value = sky ? 1 : 0;
    if (sky) this.U.tSky.value = sky.tex;
  }

  private buildInnerWorld() {
    const U = this.U;
    this.loadLibrary();
    // two materials on one shader: everything solid (no discard, so hidden pixels are rejected before shading),
    // and the leaf cards, cut out with soft edges from the renderer's multisampling
    this.chunkMat = new THREE.ShaderMaterial({ uniforms: U, vertexShader: CHUNK_VS, fragmentShader: CHUNK_FS, side: THREE.DoubleSide });
    this.leafMat = new THREE.ShaderMaterial({
      uniforms: U, vertexShader: CHUNK_VS, fragmentShader: CHUNK_FS, side: THREE.DoubleSide, defines: { CUTOUT: 1 }, alphaToCoverage: true,
    });
    this.sky = new THREE.Mesh(new THREE.SphereGeometry(500, 32, 16), new THREE.ShaderMaterial({
      uniforms: U, vertexShader: SKY_VS, fragmentShader: SKY_FS, side: THREE.BackSide, depthWrite: false,
    }));
    this.sky.frustumCulled = false;
    this.sky.renderOrder = 1;   // after the opaque world (see SKY_VS), before anything transparent
    this.scene.add(this.sky);
    const span = 1800;   // reaches the horizon (camera far plane 900), so the sea never shows an edge
    const wg = new THREE.PlaneGeometry(span, span);
    wg.rotateX(-Math.PI / 2);
    this.water = new THREE.Mesh(wg, new THREE.ShaderMaterial({
      uniforms: U, vertexShader: WATER_VS, fragmentShader: WATER_FS, transparent: true,
    }));
    this.water.frustumCulled = false;
    this.scene.add(this.water);

    const dot = document.createElement("canvas");
    dot.width = dot.height = 64;
    const dg = dot.getContext("2d")!;
    const grad = dg.createRadialGradient(32, 32, 0, 32, 32, 32);
    grad.addColorStop(0, "rgba(255,255,255,1)"); grad.addColorStop(0.35, "rgba(255,255,255,0.5)"); grad.addColorStop(1, "rgba(255,255,255,0)");
    dg.fillStyle = grad; dg.fillRect(0, 0, 64, 64);
    const dotTex = new THREE.CanvasTexture(dot);
    this.dotTex = dotTex;

    // explorer: a soft light with a halo
    // (emissive parts are glow() materials: brighter under the HDR pass, so they bloom; graphics.ts)
    this.orb = new THREE.Mesh(new THREE.SphereGeometry(0.7, 24, 16), glow(new THREE.MeshBasicMaterial({ color: 0xffffff }), 3));
    this.halo = new THREE.Sprite(glow(new THREE.SpriteMaterial({ map: dotTex, transparent: true, opacity: 0.55, depthWrite: false, blending: THREE.AdditiveBlending })));
    this.halo.scale.set(5, 5, 1);
    this.orb.add(this.halo);
    this.scene.add(this.orb);
    this.buildShip();
    this.buildCourseArrow();
    this.buildWake();
    this.buildSeaLife();
    this.hemi = new THREE.HemisphereLight(0xffffff, 0x444444, 1);
    this.sunLight = new THREE.DirectionalLight(0xffffff, 1.2);
    this.scene.add(this.hemi, this.sunLight, this.sunLight.target);
    const wing = new THREE.BufferGeometry();
    wing.setAttribute("position", new THREE.BufferAttribute(new Float32Array([0.3, 0, 0, -0.35, 0, 0, -0.1, 0.05, 1.25]), 3));
    this.birds = new THREE.InstancedMesh(wing, new THREE.MeshBasicMaterial({ color: 0x56616b, side: THREE.DoubleSide }), NB * 2);
    this.birds.frustumCulled = false;
    this.birds.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.birds.count = 0;
    this.scene.add(this.birds);
    this.ring = new THREE.Mesh(new THREE.TorusGeometry(1.6, 0.07, 8, 48), glow(new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.7, depthWrite: false }), 2));
    this.ring.visible = false;
    this.spark = new THREE.Sprite(glow(new THREE.SpriteMaterial({ map: dotTex, color: new THREE.Color("#ffc46b"), transparent: true, depthWrite: false, blending: THREE.AdditiveBlending })));
    this.spark.scale.set(4, 4, 1);
    this.spark.visible = false;
    this.scene.add(this.spark);
    this.scene.add(this.ring);

    // beacons: one per second of session, left along the explorer's path
    // the wake: small floating lights on the water, additive so they glow against the sea and fade into the fog
    this.beacons = new THREE.InstancedMesh(new THREE.SphereGeometry(0.32, 12, 6),
      glow(new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.28, blending: THREE.AdditiveBlending, depthWrite: false }), 1.6), this.beaconMax);
    this.beacons.count = 0;
    this.beacons.frustumCulled = false;
    this.beacons.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.scene.add(this.beacons);

    // weather
    const pg = new THREE.BufferGeometry(), pp = new Float32Array(NP * 3);
    for (let i = 0; i < NP; i++) {
      pp[i * 3] = (Math.random() - 0.5) * BOX_W; pp[i * 3 + 1] = (Math.random() - 0.5) * BOX_H; pp[i * 3 + 2] = (Math.random() - 0.5) * BOX_W;
      this.pVel[i] = 0.7 + 0.6 * Math.random();
    }
    pg.setAttribute("position", new THREE.BufferAttribute(pp, 3));
    this.pMat = glow(new THREE.PointsMaterial({ size: 0.3, map: dotTex, transparent: true, opacity: 0, depthWrite: false }), 1.3);
    this.points = new THREE.Points(pg, this.pMat);
    this.points.frustumCulled = false;
    this.scene.add(this.points);
    this.scene.fog = new THREE.FogExp2(0xffffff, 0.02);
  }

  // ---------------------------------------------------------------- sea life: each realm has its own creatures
  private life: Record<string, THREE.Group> = {};
  private lifeW: Record<string, number> = {};
  private lanterns: THREE.Object3D[] = [];
  private lanternBoxes!: THREE.InstancedMesh;
  private lanternGlows!: THREE.InstancedMesh;
  private dolphins: THREE.Group[] = [];
  private pod!: THREE.InstancedMesh;
  private whale!: THREE.Group;
  private whaleSpout!: THREE.Sprite;
  private whaleT0 = -1;          // start of the current surfacing, or -1
  private whaleNext = 30;        // world time of the next one
  private whaleSide = 1;
  private whaleCalled = false;
  /** Sounds the world asks for (main.ts passes them to the soundscape). */
  onSound: ((cue: "whale" | "ashore" | "imprint" | "cleared") => void) | null = null;

  /** 16 s: rise and blow, cruise, then dive nose-down so the flukes lift clear of the water. */
  private updateWhale() {
    const ok = this.shipMode && this.landRisen && !this.paused && !["stress", "anxiety", "anger"].includes(this.realmName ?? "");
    if (this.whaleT0 < 0) {
      this.whale.visible = false; this.whaleSpout.visible = false;
      if (ok && this.time > this.whaleNext) { this.whaleT0 = this.time; this.whaleSide = Math.random() < 0.5 ? -1 : 1; this.whaleCalled = false; }
      else if (!ok) this.whaleNext = Math.max(this.whaleNext, this.time + 20);
      return;
    }
    const p = (this.time - this.whaleT0) / 16;
    if (p >= 1) { this.whaleT0 = -1; this.whaleNext = this.time + 55 + Math.random() * 60; return; }
    const P = this.pos, hx = Math.cos(this.heading), hz = Math.sin(this.heading), wy = this.terrain.waterY;
    const fwd = 62 - 30 * p, side = this.whaleSide * 27;
    const sm = (a: number, b: number, x: number) => { const k = clamp((x - a) / (b - a), 0, 1); return k * k * (3 - 2 * k); };
    const y = wy - 5 + 4.1 * sm(0, 0.3, p) - 3.0 * sm(0.62, 1, p);
    const pitch = 0.12 * (1 - sm(0.2, 0.35, p)) - 0.8 * sm(0.6, 0.92, p);
    this.whale.visible = true;
    this.whale.position.set(P.x + hx * fwd - hz * side, y, P.z + hz * fwd + hx * side);
    this.whale.rotation.set(0, -this.heading, pitch, "YXZ");
    // the blow: a column of mist from the blowhole that rises and thins
    const s = sm(0.27, 0.32, p) * (1 - sm(0.36, 0.48, p));
    this.whaleSpout.visible = s > 0.01;
    if (this.whaleSpout.visible) {
      const bh = new THREE.Vector3(4.2, 1.9, 0).applyMatrix4(this.whale.matrixWorld);
      this.whaleSpout.position.copy(bh);
      const rise = sm(0.27, 0.4, p);
      this.whaleSpout.scale.set(1.6 + 2.2 * rise, 2 + 6 * rise, 1);
      (this.whaleSpout.material as THREE.SpriteMaterial).opacity = 0.75 * s;
    }
    if (!this.whaleCalled && p > 0.3) { this.whaleCalled = true; this.onSound?.("whale"); }
  }

  /** Dolphins (calm), a sea serpent (stress), the Umibōzu's vast shape in the fog (anxiety), a ferryman's boat
   * (low mood) and floating lanterns (drowsy). Low-poly, lit like the ship, faded in with the realm. */
  private buildSeaLife() {
    const std = (c: number, e = 0) => new THREE.MeshLambertMaterial({ color: c, emissive: e, transparent: true });
    // dolphins
    // (the pod is one instanced draw; this.dolphins hold each one's pose)
    const dg = new THREE.Group(), dolphin = dolphinGeometry();
    for (let i = 0; i < 4; i++) {
      const d = new THREE.Group();
      d.scale.setScalar(1.05 + 0.1 * (i % 2));
      this.dolphins.push(d);
    }
    this.pod = instanced(dolphin, new THREE.MeshLambertMaterial({ vertexColors: true, transparent: true }), this.dolphins.map(() => new THREE.Matrix4()), true);
    this.pod.frustumCulled = false;
    dg.add(this.pod);
    // a humpback that sometimes surfaces off the beam in open water, blows, and dives with its flukes up
    const wg = new THREE.Group();
    wg.add(new THREE.Mesh(whaleGeometry(), new THREE.MeshLambertMaterial({ vertexColors: true })));
    this.whaleSpout = new THREE.Sprite(new THREE.SpriteMaterial({ map: this.dotTex, color: 0xf4f8fb, transparent: true, opacity: 0, depthWrite: false }));
    this.whaleSpout.center.set(0.5, 0);
    this.scene.add(this.whaleSpout);
    wg.visible = false;
    this.whale = wg;
    this.scene.add(wg);
    // sea serpent: humps of a coil breaking the surface
    const sg = new THREE.Group(), sm = std(0x2f4a3c);
    for (let i = 0; i < 5; i++) {
      const hump = new THREE.Mesh(new THREE.TorusGeometry(2.6 - i * 0.25, 0.75 - i * 0.08, 10, 24, Math.PI), sm);
      hump.position.set(-i * 5.2, 0, Math.sin(i) * 1.5);
      sg.add(hump);
    }
    const head = new THREE.Mesh(new THREE.ConeGeometry(0.9, 3.2, 8), sm);
    head.rotation.z = -Math.PI / 2.6; head.position.set(3.4, 2.4, 0);
    sg.add(head);
    sg.scale.setScalar(1.8);
    // Umibōzu: a vast dark shoulder and head rising from the fog, two faint eyes
    const ug = new THREE.Group(), um = std(0x151a1f);
    const bulk = new THREE.Mesh(new THREE.SphereGeometry(1, 24, 16), um); bulk.scale.set(13, 22, 11); bulk.position.y = 4;
    ug.add(bulk);
    for (const s of [-1, 1]) {
      const eye = new THREE.Sprite(glow(new THREE.SpriteMaterial({ map: this.dotTex, color: 0xcfe6ff, transparent: true, opacity: 0.6, depthWrite: false, blending: THREE.AdditiveBlending }), 2));
      eye.position.set(s * 4.5, 22, 12); eye.scale.set(3, 3, 1); ug.add(eye);
    }
    // the ferryman: a narrow dark boat, a hooded figure with a pole and a lantern
    const fg = new THREE.Group(), fw = std(0x2a2420), robe = std(0x1d1f24);
    const hull = new THREE.Mesh(new THREE.BoxGeometry(6, 0.6, 1.4), fw); hull.position.y = 0.2; fg.add(hull);
    const fig = new THREE.Mesh(new THREE.ConeGeometry(0.55, 2.2, 8), robe); fig.position.set(-1.6, 1.6, 0); fg.add(fig);
    const hood = new THREE.Mesh(new THREE.SphereGeometry(0.32, 10, 8), robe); hood.position.set(-1.6, 2.85, 0); fg.add(hood);
    const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.05, 5, 6), fw); pole.position.set(-1.2, 2, 0.3); pole.rotation.z = 0.35; fg.add(pole);
    const lamp = new THREE.Sprite(glow(new THREE.SpriteMaterial({ map: this.dotTex, color: 0xffc46b, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending })));
    lamp.position.set(2.6, 1.6, 0); lamp.scale.set(2.2, 2.2, 1); fg.add(lamp);
    // floating lanterns (tōrō nagashi)
    // (two instanced draws for all 22: the paper boxes and their glow cards, where there were 44 draws)
    const lg = new THREE.Group(), box = new THREE.BoxGeometry(0.55, 0.65, 0.55);
    for (let i = 0; i < 22; i++) this.lanterns.push(new THREE.Object3D());
    this.lanternBoxes = instanced(box, glow(new THREE.MeshBasicMaterial({ color: 0xffb35c, transparent: true }), 2.2), this.lanterns.map(() => new THREE.Matrix4()), true);
    this.lanternGlows = instancedGlow(this.dotTex, 0xffa04a, 22, 2.4, 0.5);
    this.lanternBoxes.frustumCulled = false;
    lg.add(this.lanternBoxes, this.lanternGlows);
    this.life = { calm: dg, stress: sg, anxiety: ug, low_mood: fg, drowsy: lg };
    for (const [k, g] of Object.entries(this.life)) { g.visible = false; this.lifeW[k] = 0; this.scene.add(g); }
  }

  private updateSeaLife(dt: number, motion: number) {
    this.updateWhale();
    const P = this.pos, T = this.terrain, t = this.time, hx = Math.cos(this.heading), hz = Math.sin(this.heading);
    const at = (fwd: number, side: number): [number, number] => [P.x + hx * fwd - hz * side, P.z + hz * fwd + hx * side];
    for (const [k, g] of Object.entries(this.life)) {
      const want = this.shipMode && this.landRisen && this.realmName === k ? this.realmW : 0;
      this.lifeW[k] += (want - this.lifeW[k]) * Math.min(1, dt * 0.6);
      const w = this.lifeW[k];
      g.visible = w > 0.02;
      if (!g.visible) continue;
      g.traverse(o => { const m = (o as THREE.Mesh).material as THREE.Material & { opacity: number } | undefined; if (m && "opacity" in m && !(o instanceof THREE.Sprite)) m.opacity = w; });
      const wy = T.waterY;
      if (k === "calm") this.dolphins.forEach((d, i) => {
        const ph = (t * 0.32 * motion + i * 0.27) % 1, [x, z] = at(9 + i * 3 + ph * 6, (i % 2 ? 1 : -1) * (6 + i * 1.5));
        const arc = Math.sin(ph * Math.PI * 2);   // leap out (positive), then swim under
        d.position.set(x, wy - 1.2 + Math.max(-0.6, arc) * 2.6, z);
        d.rotation.set(0, -this.heading, Math.cos(ph * Math.PI * 2) * 0.9, "YXZ");
        d.updateMatrix(); this.pod.setMatrixAt(i, d.matrix);
      });
      if (k === "calm") this.pod.instanceMatrix.needsUpdate = true;
      if (k === "stress") {
        const [x, z] = at(40, -18);
        g.position.set(x, wy - 0.4 + Math.sin(t * 0.8 * motion) * 0.5, z);
        g.rotation.y = -this.heading + 0.4;
        g.children.forEach((c, i) => { if (i < 5) c.position.y = Math.sin(t * 1.3 * motion - i * 0.9) * 0.9 - 0.3; });
      }
      if (k === "anxiety") {
        const [x, z] = at(80, 34);
        g.position.set(x, wy - 30 + 30 * w + Math.sin(t * 0.2) * 1.5, z);
        g.rotation.y = -this.heading - Math.PI / 2;
      }
      if (k === "low_mood") {
        const [x, z] = at(30 + Math.sin(t * 0.05) * 6, 15);
        g.position.set(x, wy + Math.sin(t * 0.9) * 0.08, z);
        g.rotation.y = -this.heading;
      }
      if (k === "drowsy") this.lanterns.forEach((l, i) => {
        const a = i * 2.4, r = 9 + (i % 7) * 4.5, [x, z] = at(Math.cos(a) * r + 8, Math.sin(a) * r);
        l.position.set(x, wy + 0.3 + Math.sin(t * 1.1 + i) * 0.08, z);
        l.updateMatrix(); this.lanternBoxes.setMatrixAt(i, l.matrix); this.lanternGlows.setMatrixAt(i, l.matrix);
      });
      if (k === "drowsy") { this.lanternBoxes.instanceMatrix.needsUpdate = true; this.lanternGlows.instanceMatrix.needsUpdate = true; }
    }
  }

  /** The spirit ship: a pointed hull, a mast and a billowing sail; the explorer's light is its masthead lantern. */
  // ---------------------------------------------------------------- the course you picked, drawn on the water
  /** A glowing chevron trail on the sea from the bow toward the course focus picked, so you can see your mind
   * turning the ship (on screen, in a headset and in phone VR alike). Brighter while focus keeps turning it. */
  private courseArrow: THREE.Group | null = null;
  private chevrons: THREE.InstancedMesh | null = null;
  private chevron = new THREE.Object3D();
  private buildCourseArrow() {
    const g = new THREE.Group(), shape = new THREE.Shape();
    shape.moveTo(0, 1.1); shape.lineTo(1.3, -0.4); shape.lineTo(0.55, -0.4); shape.lineTo(0, 0.35);
    shape.lineTo(-0.55, -0.4); shape.lineTo(-1.3, -0.4); shape.closePath();
    const geo = new THREE.ShapeGeometry(shape).rotateX(-Math.PI / 2);   // lies flat, pointing along -z
    // one instanced draw for the four chevrons; each one's colour carries its brightness (additive, so colour
    // and opacity scale alike), and they glow under the HDR pass
    const m = instanced(geo, glow(new THREE.MeshBasicMaterial({ color: 0xffc46b, transparent: true, opacity: 0,
      depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide }), 2.4), [0, 1, 2, 3].map(() => new THREE.Matrix4()), true);
    for (let i = 0; i < 4; i++) m.setColorAt(i, new THREE.Color(1 - i * 0.12, 1 - i * 0.12, 1 - i * 0.12));
    m.renderOrder = 3;
    m.frustumCulled = false;
    g.add(m);
    this.chevrons = m;
    g.visible = false;
    this.courseArrow = g;
    this.scene.add(g);
  }
  private updateCourseArrow() {
    const g = this.courseArrow, c = this.helmCourse;
    if (!g) return;
    g.visible = !!c && this.mode === "world" && this.shipMode;
    if (!g.visible || !c) return;
    const h = this.helmHeading, y = this.terrain.waterY + 0.25, beat = 0.5 + 0.5 * Math.sin(this.time * (c.turning ? 7 : 3));
    const fade = Math.min(1, c.left / 3);   // fades out over the last 3 s of the hold
    const I = this.chevrons!, m = this.chevron;
    for (let i = 0; i < 4; i++) {
      const r = 7 + i * 3.2, bow = 3.4;
      // chevrons curve from the bow's line toward the new course, the farthest along it
      const a = this.heading + Math.atan2(Math.sin(h - this.heading), Math.cos(h - this.heading)) * Math.min(1, (i + 1) / 3);
      m.position.set(this.pos.x + Math.cos(this.heading) * bow + Math.cos(a) * r, y, this.pos.z + Math.sin(this.heading) * bow + Math.sin(a) * r);
      m.rotation.set(0, -a - Math.PI / 2, 0);
      const k = 1.6 + i * 0.35;
      m.scale.set(k, 1, k);
      m.updateMatrix(); I.setMatrixAt(i, m.matrix);
    }
    I.instanceMatrix.needsUpdate = true;
    (I.material as THREE.MeshBasicMaterial).opacity = fade * (c.turning ? 0.55 + 0.35 * beat : 0.35 + 0.15 * beat);
  }

  private buildShip() {
    const g = new THREE.Group();
    const sh = new THREE.Shape();
    sh.moveTo(-2.5, -0.95); sh.lineTo(1.1, -1.1); sh.quadraticCurveTo(2.6, -0.95, 3.4, 0); sh.quadraticCurveTo(2.6, 0.95, 1.1, 1.1);
    sh.lineTo(-2.5, 0.95); sh.quadraticCurveTo(-2.95, 0, -2.5, -0.95);
    // the hull's plan view comes from the deck outline (plus the planking's thickness), so the two always match
    const outline = sh.getPoints(60);
    const halfB = (x: number) => {
      let best = 0;
      for (let k = 0; k < outline.length; k++) {
        const a = outline[k], b = outline[(k + 1) % outline.length];
        if ((a.x - x) * (b.x - x) <= 0 && a.x !== b.x) best = Math.max(best, Math.abs(a.y + (b.y - a.y) * (x - a.x) / (b.x - a.x)));
      }
      return best + 0.1;
    };
    const hullG = loftedHull(halfB, -2.62, 3.42);
    // physically based materials (graphics.ts): procedural plank colour, normal and roughness maps; the sky's
    // environment map gives the wood its sheen and the iron its glint (medium and high tiers)
    const pbr = this.plankPBR = plankMaps(), planks = this.planks = pbr?.map ?? null;
    // on the low tier (and in performance mode) the ship keeps the cheaper Lambert materials it had (colour and
    // plank map only), so a slow device pays what it paid before; each material has both twins (applyPBR swaps)
    const pbrOn = !!this.gfx && this.gfx.pbr;
    const std = (o: THREE.MeshStandardMaterialParameters): ShipMat => {
      const s = new THREE.MeshStandardMaterial({ metalness: 0, roughness: 0.8, envMapIntensity: 0.55, ...o });
      const l = new THREE.MeshLambertMaterial(Object.fromEntries(Object.entries({ color: o.color, emissive: o.emissive, map: o.map, side: o.side })
        .filter(([, v]) => v !== undefined)) as THREE.MeshLambertMaterialParameters);
      this.shipTwins.set(s, l); this.shipTwins.set(l, s);
      return pbrOn ? s : l;
    };
    const wood = std({ color: 0x7a5434, emissive: 0x1e140c, roughness: 0.72 });
    const hullWood = std({ color: planks ? 0xd9b899 : 0x7a5434, emissive: 0x1e140c, map: planks, normalMap: pbr?.normalMap ?? null, roughnessMap: pbr?.roughnessMap ?? null, roughness: 1, normalScale: new THREE.Vector2(0.8, 0.8) });
    const hull = new THREE.Mesh(hullG, hullWood);
    hullWood.side = THREE.DoubleSide;   // the open top shows the inside of the planking from the deck
    const deckG = new THREE.ShapeGeometry(sh, 10);
    deckG.rotateX(-Math.PI / 2);
    deckG.translate(0, 0.17, 0);
    const deck = new THREE.Mesh(deckG, std({ color: planks ? 0xffffff : 0xb08a5c, map: planks, normalMap: pbr?.normalMap ?? null, roughnessMap: pbr?.roughnessMap ?? null, roughness: 1 }));
    deck.scale.set(0.92, 1, 0.88);
    const mast = new THREE.Mesh(new THREE.CylinderGeometry(0.07, 0.1, MAST + 0.4, 8), wood);
    mast.position.set(0.3, MAST / 2, 0);
    const spar = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.05, 3.2, 6), wood);
    spar.rotation.x = Math.PI / 2;
    spar.position.set(0.38, MAST - 0.55, 0);
    const sg = new THREE.PlaneGeometry(2.9, 2.5, 8, 6);
    const sp = sg.attributes.position as THREE.BufferAttribute;
    for (let i = 0; i < sp.count; i++) { const u = sp.getX(i) / 1.45, v = sp.getY(i) / 1.25; sp.setZ(i, 0.55 * (1 - u * u) * (1 - 0.5 * v * v)); }
    sg.computeVertexNormals();
    sg.rotateY(Math.PI / 2);
    const cloth = clothMaps();
    this.sail = new THREE.Mesh(sg, std({ color: 0xf3ead6, emissive: 0x3d3a33, side: THREE.DoubleSide, map: cloth?.map ?? null, normalMap: cloth?.normalMap ?? null,
      roughnessMap: cloth?.roughnessMap ?? null, roughness: 1, envMapIntensity: 0.35, normalScale: new THREE.Vector2(0.6, 0.6) }));
    this.sail.position.set(0.45, MAST - 1.85, 0);
    const bow = new THREE.Group();   // the stem post now comes from the lofted hull and the bowsprit below
    // gunwale: a rounded rail along the hull's top edge, so the ship frames the view from the deck
    const sheerY = (x: number) => { const u = (x + 2.62) / 6.04; return 0.52 + 0.36 * Math.pow(Math.max(0, u - 0.55) / 0.45, 2) + 0.2 * Math.pow(Math.max(0, 0.25 - u) / 0.25, 2); };
    const rim = sh.getPoints(24).map(p => new THREE.Vector3(p.x * 1.03, sheerY(p.x) + 0.02, -p.y * 1.09));
    const rail = new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(rim, true), 120, 0.06, 6, true),
      std({ color: 0x4a3322, emissive: 0x120c07, roughness: 0.6 }));
    g.add(hull, deck, rail, mast, spar, this.sail, bow);
    // standing rigging: forestay, backstay and two shrouds a side, from the masthead to the rails
    // (one instanced draw: a unit rope stretched to each length)
    const rope = std({ color: 0x6b5638, roughness: 0.95 }), up = new THREE.Vector3(0, 1, 0);
    const top = new THREE.Vector3(0.3, MAST + 0.15, 0), stays: THREE.Matrix4[] = [];
    for (const [x, y, z] of [[3.35, 0.6, 0], [-2.55, 0.6, 0], [0.05, 0.52, 1.07], [0.05, 0.52, -1.07], [-0.75, 0.52, 1.0], [-0.75, 0.52, -1.0]]) {
      const end = new THREE.Vector3(x, y, z), d = end.clone().sub(top), L = d.length();
      stays.push(new THREE.Matrix4().compose(top.clone().addScaledVector(d, 0.5), new THREE.Quaternion().setFromUnitVectors(up, d.normalize()), new THREE.Vector3(1, L, 1)));
    }
    g.add(instanced(new THREE.CylinderGeometry(0.012, 0.012, 1, 4, 1, true), rope, stays));
    // working detail: dark wales along the topsides, a stern rudder, a bowsprit, an aft deckhouse with a door, a
    // cargo hatch, barrels lashed by the mast, and a coil of rope; all Lambert, a few hundred triangles in all
    const darkWood = std({ color: 0x3b281a, emissive: 0x0d0805, roughness: 0.85 });
    for (const [lift, out] of [[0.18, 1.0], [0.36, 1.02]] as const) {
      const pts = sh.getPoints(40).map(p => new THREE.Vector3(p.x * 1.02, sheerY(p.x) - lift, -p.y * out * 1.1));
      g.add(new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts, true), 160, 0.045, 5, true), darkWood));
    }
    const rudder = new THREE.Mesh(new THREE.BoxGeometry(0.5, 1.3, 0.07), darkWood);
    rudder.position.set(-2.82, -0.25, 0);
    const tiller = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.035, 1.1, 6), wood);
    tiller.rotation.z = Math.PI / 2 - 0.12; tiller.position.set(-2.3, 0.86, 0);
    const sprit = new THREE.Mesh(new THREE.CylinderGeometry(0.045, 0.07, 2.0, 7), wood);
    sprit.rotation.z = -Math.PI / 2 + 0.12; sprit.position.set(4.15, 0.98, 0);   // low and nearly level, so it never blocks the view ahead
    const house = new THREE.Group();
    const walls = new THREE.Mesh(new THREE.BoxGeometry(1.15, 0.62, 1.2), hullWood);
    walls.position.y = 0.31;
    const roof = new THREE.Mesh(new THREE.BoxGeometry(1.32, 0.07, 1.36), darkWood);
    roof.position.y = 0.65; roof.rotation.z = 0.04;
    const door = new THREE.Mesh(new THREE.PlaneGeometry(0.34, 0.46), darkWood);
    door.position.set(0.58, 0.25, 0); door.rotation.y = Math.PI / 2;
    house.add(walls, roof, door);
    house.position.set(-1.65, 0.17, 0);
    const hatch = new THREE.Mesh(new THREE.BoxGeometry(0.8, 0.12, 0.7), darkWood);
    hatch.position.set(1.45, 0.23, 0);
    const barrelG = new THREE.CylinderGeometry(0.17, 0.17, 0.44, 10);
    { const bp = barrelG.attributes.position as THREE.BufferAttribute;   // bulge the staves
      for (let i = 0; i < bp.count; i++) { const k = 1 + 0.16 * Math.cos(bp.getY(i) / 0.22 * Math.PI / 2); bp.setX(i, bp.getX(i) * k); bp.setZ(i, bp.getZ(i) * k); }
      barrelG.computeVertexNormals(); }
    g.add(instanced(barrelG, wood, [[-0.35, 0.62], [-0.35, 0.25], [-0.72, 0.6]].map(([x, z]) => trs({ x, y: 0.39, z }))));
    const coil = new THREE.Mesh(new THREE.TorusGeometry(0.2, 0.045, 5, 14), rope);
    coil.rotation.x = Math.PI / 2; coil.position.set(0.9, 0.22, -0.6);
    g.add(rudder, tiller, sprit, house, hatch, coil);
    // a pennant above the lantern, streaming aft and rippling with the wind (vertices moved in updateShipLook)
    const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.025, 0.03, 0.75, 5), wood);
    pole.position.set(0.3, MAST + 0.55, 0);
    const pg = new THREE.PlaneGeometry(1.3, 0.26, 14, 1);
    pg.translate(-0.65, 0, 0);
    const pp = pg.attributes.position as THREE.BufferAttribute;
    for (let i = 0; i < pp.count; i++) { const u = -pp.getX(i) / 1.3; pp.setY(i, pp.getY(i) * (1 - 0.85 * u)); }
    this.pennantBase = Float32Array.from(pp.array as ArrayLike<number>);
    this.pennant = new THREE.Mesh(pg, std({ color: 0xa8322a, emissive: 0x2a0806, side: THREE.DoubleSide, normalMap: cloth?.normalMap ?? null, roughness: 0.9 }));
    this.pennant.position.set(0.28, MAST + 0.78, 0);
    g.add(pole, this.pennant);
    // the masthead lantern's cage around the glowing orb: a cap, a base and four posts in dark iron
    const iron = std({ color: 0x2a2622, metalness: 0.75, roughness: 0.45, envMapIntensity: 1 }), cage = new THREE.Group();
    const cap = new THREE.Mesh(new THREE.ConeGeometry(0.3, 0.24, 8), iron); cap.position.y = 0.33;
    const ring = new THREE.Mesh(new THREE.CylinderGeometry(0.24, 0.26, 0.06, 8), iron); ring.position.y = -0.27;
    cage.add(cap, ring);
    cage.add(instanced(new THREE.CylinderGeometry(0.014, 0.014, 0.56, 4), iron, [0, 1, 2, 3].map(k => { const a = k * Math.PI / 2 + Math.PI / 4; return trs({ x: Math.cos(a) * 0.22, y: 0.03, z: Math.sin(a) * 0.22 }); })));
    cage.position.set(0.3, MAST + 0.35, 0);
    g.add(cage);
    // parts that morph in with the tradition of the sea (scaled from 0 to 1 when it changes)
    const dark = std({ color: 0x3a2a1e }), paint = std({ color: 0xf1ede4, roughness: 0.5 }), ink = new THREE.MeshBasicMaterial({ color: 0x111111 });
    const dragon = new THREE.Group();                                         // Norse: a carved dragon head on a high stem
    const neck = new THREE.Mesh(new THREE.CylinderGeometry(0.09, 0.16, 1.5, 7), dark);
    neck.rotation.z = -0.5; neck.position.set(3.55, 1.1, 0);
    const head = new THREE.Mesh(new THREE.ConeGeometry(0.2, 0.75, 6), dark);
    head.rotation.z = -Math.PI / 2; head.position.set(4.15, 1.75, 0);
    dragon.add(neck, head);
    const outrigger = new THREE.Group();                                     // Polynesian: a float on two booms
    const ama = new THREE.Mesh(new THREE.CylinderGeometry(0.16, 0.16, 4.2, 8), wood);
    ama.rotation.z = Math.PI / 2; ama.position.set(0.3, -0.25, 2.6);
    outrigger.add(ama);
    outrigger.add(instanced(new THREE.BoxGeometry(0.1, 0.1, 2.7), wood, [-0.9, 1.5].map(x => trs({ x, y: 0.2, z: 1.35 }))));
    // a strip that follows the sail's curve at height y (sail space, before its quarter turn), lifted off it by `off`
    const strip = (y: number, h: number, off: number, mat: THREE.Material) => {
      const g2 = new THREE.PlaneGeometry(2.9, h, 10, 1), q = g2.attributes.position as THREE.BufferAttribute;
      for (let i = 0; i < q.count; i++) { const u = q.getX(i) / 1.45, v = (q.getY(i) + y) / 1.25; q.setY(i, q.getY(i) + y); q.setZ(i, 0.55 * (1 - u * u) * (1 - 0.5 * v * v) + off); }
      g2.computeVertexNormals(); g2.rotateY(Math.PI / 2);
      return new THREE.Mesh(g2, mat);
    };
    const battens = new THREE.Group();                                       // Chinese and Japanese junk rig: battened sail
    const battenMat = std({ color: 0x3a2a1e, side: THREE.DoubleSide });
    for (let k = 0; k < 5; k++) { battens.add(strip(-1.0 + k * 0.5, 0.07, 0.03, battenMat), strip(-1.0 + k * 0.5, 0.07, -0.03, battenMat)); }
    this.sail.add(battens);
    const oculus = new THREE.Group();                                        // Greek: painted eyes on the bow
    for (const z of [-0.98, 0.98]) {
      const w = new THREE.Mesh(new THREE.CircleGeometry(0.2, 12), paint), p = new THREE.Mesh(new THREE.CircleGeometry(0.09, 10), ink);
      w.position.set(2.75, -0.05, z * 0.93); p.position.set(2.75, -0.05, z * 0.95);
      const face = z > 0 ? 0 : Math.PI; w.rotation.y = face; p.rotation.y = face;
      oculus.add(w, p);
    }
    const stern = new THREE.Group();                                         // Egyptian: papyrus-bundle stern curling inboard
    stern.add(instanced(new THREE.CylinderGeometry(0.1, 0.12, 0.42, 6), wood, [0, 1, 2, 3, 4, 5].map(k => { const a = k / 5; return trs({ x: -2.7 - 0.25 * Math.sin(a * 2.2), y: 0.4 + a * 1.6, z: 0 }, new THREE.Euler(0, 0, 0.4 + a * 1.6)); })));
    this.shipParts = { norse: dragon, polynesian: outrigger, junk: battens, greek: oculus, egyptian: stern };
    for (const part of Object.values(this.shipParts)) { part.scale.setScalar(0.001); part.visible = false; if (part !== battens) g.add(part); }
    this.sailBands = new THREE.Group();                                      // one gold band per stage cleared, sewn on both faces
    const gold = glow(new THREE.MeshBasicMaterial({ color: 0xffcf6b, side: THREE.DoubleSide }), 1.5);
    for (let k = 0; k < 5; k++) {
      const band = new THREE.Group();
      band.add(strip(0.95 - k * 0.2, 0.09, 0.02, gold), strip(0.95 - k * 0.2, 0.09, -0.02, gold));
      band.visible = false; this.sailBands.add(band);
    }
    this.sail.add(this.sailBands);
    this.hullMat = hullWood;
    g.visible = false;
    this.ship = g;
    this.scene.add(g);
  }

  /** The lantern's light on the deck and sails (always in the scene, so adding it never recompiles a material),
   * the foam wake (a stern trail and the two arms of the bow wave) and spray thrown up at the bow. */
  private foamMat: THREE.MeshBasicMaterial | null = null;
  private vignette: THREE.Mesh | null = null;
  private vignetteK = 0;
  private buildWake() {
    this.lanternLight = new THREE.PointLight(0xffc46b, 0, 12, 1.5);
    this.lanternLight.position.set(0.3, MAST + 0.35, 0);
    this.ship.add(this.lanternLight);
    this.foamTex = foamTexture();
    const foam = this.foamMat = glow(new THREE.MeshBasicMaterial({ map: this.foamTex, vertexColors: true, transparent: true, depthWrite: false, fog: true, side: THREE.DoubleSide,
      color: this.foamTex ? 0xffffff : 0xe8eef2, opacity: this.foamTex ? 0.9 : 0.35 }), 1.15);   // (keeps its white through the tone curve)
    this.wakes = [new Ribbon(70, foam, 0.55, 0.35, 0, 7), new Ribbon(30, foam, 0.25, 0.25, 1.1, 2.6), new Ribbon(30, foam, 0.25, 0.25, 1.1, 2.6)];
    for (const r of this.wakes) { r.mesh.renderOrder = 2; this.scene.add(r.mesh); }
    const N = 90, pos = new Float32Array(N * 3).fill(0);
    this.sprayV = new Float32Array(N * 4);
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3).setUsage(THREE.DynamicDrawUsage));
    this.spray = new THREE.Points(g, glow(new THREE.PointsMaterial({ size: 0.08, map: this.dotTex, color: 0xf2f7fa, transparent: true, opacity: 0.6, depthWrite: false }), 1.3));
    this.spray.frustumCulled = false;
    this.spray.visible = false;
    this.scene.add(this.spray);
  }

  private updateWake(dt: number) {
    const M = this.ship.matrixWorld, y = this.terrain.waterY + 0.035, sp = this.shipSpeed;
    const k = clamp(sp / 6, 0, 1);
    const at = (x: number, z: number) => new THREE.Vector3(x, 0, z).applyMatrix4(M);
    const stern = at(-2.7, 0), bowL = at(2.7, -0.75), bowR = at(2.7, 0.75);
    if (Math.hypot(stern.x - this.wakeLast.x, stern.z - this.wakeLast.z) > 15) for (const r of this.wakes) r.clear();   // moved, not sailed
    this.wakeLast.set(stern.x, 0, stern.z);
    for (const r of this.wakes) r.mesh.visible = true;
    const c = Math.cos(this.heading), s = Math.sin(this.heading);   // forward (x, z); starboard is (-s, c)
    this.wakeAcc += dt;
    if (this.wakeAcc > 0.09) {
      this.wakeAcc = 0;
      if (k > 0.03) {
        this.wakes[0].push(stern.x, stern.z, this.time, 0, 0, k * 0.7);
        this.wakes[1].push(bowL.x, bowL.z, this.time, s - c * 0.3, -c - s * 0.3, k);   // port arm drifts out to port and astern
        this.wakes[2].push(bowR.x, bowR.z, this.time, -s - c * 0.3, c - s * 0.3, k);
      }
    }
    const scroll = -this.time * 0.08;
    this.wakes[0].update(this.time, y, stern, scroll);
    this.wakes[1].update(this.time, y + 0.005, bowL, scroll);
    this.wakes[2].update(this.time, y + 0.005, bowR, scroll);
    // spray: thrown up and forward at the stem, more with speed and rough water
    const P = this.spray.geometry.attributes.position as THREE.BufferAttribute, V = this.sprayV, n = P.count;
    const rate = (k * 26 + this.U.uFoam.value * 30) * (this.reducedMotion ? 0.3 : 1);   // droplets a second
    let want = rate * dt;
    const tip = at(3.3, 0);
    let alive = 0;
    for (let i = 0; i < n; i++) {
      if (V[i * 4 + 3] > 0) {
        V[i * 4 + 3] -= dt; V[i * 4 + 1] -= 9.8 * dt;
        P.setXYZ(i, P.getX(i) + V[i * 4] * dt, P.getY(i) + V[i * 4 + 1] * dt, P.getZ(i) + V[i * 4 + 2] * dt);
        if (V[i * 4 + 3] <= 0 || P.getY(i) < this.terrain.waterY) { V[i * 4 + 3] = 0; P.setXYZ(i, 0, -999, 0); } else alive++;
      } else if (want > Math.random()) {
        want -= 1;
        const side = Math.random() < 0.5 ? -1 : 1, lat = (0.6 + Math.random()) * side;
        P.setXYZ(i, tip.x - s * side * 0.3, this.terrain.waterY + 0.25, tip.z + c * side * 0.3);
        V[i * 4] = c * sp * 0.6 - s * lat; V[i * 4 + 2] = s * sp * 0.6 + c * lat;
        V[i * 4 + 1] = 1.6 + Math.random() * 1.8 * (0.5 + k); V[i * 4 + 3] = 0.5 + Math.random() * 0.5;
        alive++;
      } else P.setXYZ(i, 0, -999, 0);
    }
    P.needsUpdate = true;
    this.spray.visible = alive > 0;
  }

  // ---------------------------------------------------------------- the ship reflects you
  /** Sail colour follows the state; in a stage the sail is reefed and unfurls as calm builds (the ship itself shows
   * the regulation); it billows with speed; a gold band is sewn on for each stage cleared; and the rig takes the
   * form of the tradition whose sea it sails (dragon prow, outrigger, junk battens, painted eyes, papyrus stern). */
  private updateShipLook(dt: number) {
    const k = 1 - Math.exp(-dt * 1.5);
    const name = this.realmName;
    const S = this.stage;
    const reefT = S && S.phase === "storm" ? 0.42 + 0.58 * this.calmMeter : name === "drowsy" ? 0.75 : 1;
    this.reef += (reefT - this.reef) * k;
    const billow = clamp(0.35 + this.shipSpeed / 8, 0.35, 1.25);
    this.sail.scale.set(billow, this.reef, 1);
    this.sail.position.y = MAST - 0.6 - 1.25 * this.reef;
    const sailC = this.tmpC.set(SAIL_COLOR[name ?? "calm"]);
    const sm = this.sail.material as ShipMat;
    sm.color.lerp(sailC, k);
    // the hull colour multiplies the planking; an Inuit sea gets a seal-skin hull (umiak), so no planks
    const skin = this.myth?.culture === "inuit";
    if (this.planks && (this.hullMat.map === null) !== skin) {
      const P = this.plankPBR;
      const H = this.hullMat;
      H.map = skin ? null : this.planks;
      if (H instanceof THREE.MeshStandardMaterial) {
        H.normalMap = skin ? null : P?.normalMap ?? null; H.roughnessMap = skin ? null : P?.roughnessMap ?? null;
        H.roughness = skin ? 0.6 : 1;
      }
      H.needsUpdate = true;
    }
    this.hullMat.color.lerp(this.tmpC2.set(skin ? 0xb79a72 : !this.planks ? (name === "low_mood" ? 0x5e4a38 : 0x7a5434) : name === "low_mood" ? 0x9a8470 : 0xd9b899), k);
    const cul = this.myth?.culture ?? null;
    const want: Record<string, boolean> = { norse: cul === "norse", polynesian: cul === "polynesian", junk: cul === "chinese" || cul === "japanese",
      greek: cul === "greek", egyptian: cul === "egyptian" };
    for (const [key, part] of Object.entries(this.shipParts)) {
      const target = want[key] ? 1 : 0, sc = part.scale.x + (target - part.scale.x) * k;
      part.scale.setScalar(Math.max(0.001, sc));
      part.visible = sc > 0.01;
    }
    this.sailBands.children.forEach((b, i) => { b.visible = i < this.stages.length; });
    // the pennant streams aft and ripples, faster in wind
    const pa = this.pennant.geometry.attributes.position as THREE.BufferAttribute, B = this.pennantBase, wv = 0.5 + 1.2 * this.U.uSway.value;
    for (let i = 0; i < pa.count; i++) {
      const u = -B[i * 3] / 1.3;
      pa.setZ(i, Math.sin(this.time * (5 + 3 * wv) - u * 6) * 0.14 * u * wv);
      pa.setY(i, B[i * 3 + 1] - u * u * 0.12 / wv);
    }
    pa.needsUpdate = true;
    // the lantern lights the deck and sail, strongly at night, softly by day
    this.lanternLight.intensity = (0.6 + 5 * this.U.uNight.value) * (0.85 + 0.15 * this.breathPhase);
    // the lantern swells with the breathing pace
    const hb = this.carried ? 9 + Math.sin(this.time * 5) * 0.8 : 5 + 2.5 * this.paceK * this.breathPhase;
    this.halo.scale.setScalar(hb);
  }
  private shipSpeed = 0;
  /** What the soundscape follows (ambience.ts). */
  get audioState(): AudioState {
    const U = this.U;
    return { storm: U.uStorm.value, wind: clamp((U.uSway.value - 0.25) / 1.6, 0, 1), speed: this.shipSpeed,
      breath: this.paceK > 0.15 ? this.breathPhase : null, rough: U.uFoam.value };
  }
  private tmpC2 = new THREE.Color();
  /** Breathing pace, 0 (out) .. 1 (in), one breath per 10 s: 4 s in, 6 s out. paceK is how strongly the sea shows it. */
  breathPhase = 0;
  /** A HUD dot that grows and shrinks with the pace (set by the app). */
  breathEl: HTMLElement | null = null;
  private paceK = 0;
  private breathT = 0;
  private updateBreath(dt: number) {
    const want = this.stage?.phase === "storm" ? (this.stage.breathe ? 1 : 0.55) : 0;
    this.paceK += (want - this.paceK) * Math.min(1, dt * 0.8);
    this.breathT = (this.breathT + dt) % 10;
    const u = this.breathT;
    this.breathPhase = u < 4 ? Math.sin((Math.PI / 2) * (u / 4)) ** 2 : Math.cos((Math.PI / 2) * ((u - 4) / 6)) ** 2;
    if (this.breathEl && !this.breathEl.hidden) this.breathEl.style.transform = `scale(${(0.55 + 0.75 * this.breathPhase).toFixed(3)})`;
  }

  /** The tradition new waters take on: the current realm's (Greek on the open sea). */
  private cultureNow(): Culture { return this.myth?.culture ?? "greek"; }
  private myth: Myth | null = null;   // the myth drawn for the current realm
  /** The myth of the sea you are in now (null on the open sea), for its story card. */
  get currentMyth(): Myth | null { return this.realmName ? this.myth ?? MYTHS[this.realmName][0] : null; }

  /** Discover landmarks the explorer comes close to; choose the next one to head for. */
  private updateVoyage(dt: number) {
    const P = this.pos, T = this.terrain;
    T.claimRegions(P.x, P.z, 130, this.cultureNow());   // waters coming into view take the tradition of the state you are in
    if (!this.landRisen) { this.goal = null; return; }   // nothing to discover on the open sea
    if (this.specV.landmarks <= 0) { this.goal = null; return; }
    for (const L of T.landmarksNear(P.x, P.z, this.shipMode ? DISCOVER_R * 1.6 : DISCOVER_R)) {
      if (this.found.has(L.key)) continue;
      const d: Discovery = { name: L.name, kind: L.kind, x: L.x, z: L.z, t: this.time, v: this.cur.v, a: this.cur.a };
      this.found.set(L.key, d);
      this.log.push(d);
      this.showToast(L.name, this.log.length, undefined, undefined, L);
      this.addLabel(L);
      this.onDiscover?.(d, this.log.length);
      if (this.goal?.key === L.key) this.goal = null;
    }
    if (this.goal && (this.found.has(this.goal.key) || this.time - this.goalSince > 50)) {   // reached, or out of reach
      if (!this.found.has(this.goal.key)) this.skip.add(this.goal.key);
      this.goal = null;
    }
    if (!this.goal) {
      let best: Landmark | null = null, bd = 1e9;
      for (const L of T.landmarksNear(P.x, P.z, 300)) {
        if (this.found.has(L.key) || this.skip.has(L.key)) continue;
        const d = Math.hypot(L.x - P.x, L.z - P.z);
        if (d < bd) { bd = d; best = L; }
      }
      if (best) { this.goal = best; this.goalSince = this.time; }
    }
    // labels: names float over discovered landmarks nearby
    for (const [k, sp] of this.labels) {
      const d = Math.hypot(sp.position.x - P.x, sp.position.z - P.z);
      if (d > 260) { this.scene.remove(sp); (sp.material as THREE.SpriteMaterial).map?.dispose(); sp.material.dispose(); this.labels.delete(k); continue; }
      (sp.material as THREE.SpriteMaterial).opacity = clamp(1.4 - d / 140, 0, 0.95) * clamp((d - 30) / 30, 0, 1);   // fades out up close
    }
    void dt;
  }

  private addLabel(L: Landmark) {
    if (this.labels.has(L.key) || typeof document === "undefined") return;
    const c = document.createElement("canvas");
    c.width = 512; c.height = 96;
    const g = c.getContext("2d");
    if (!g) return;
    g.font = "600 44px Georgia, 'Times New Roman', serif";
    g.textAlign = "center"; g.textBaseline = "middle";
    g.shadowColor = "rgba(0,0,0,0.85)"; g.shadowBlur = 10;
    g.fillStyle = "#fff4d8";
    g.fillText(L.name, 256, 48);
    const tex = new THREE.CanvasTexture(c);
    tex.colorSpace = THREE.SRGBColorSpace;
    const sp = new THREE.Sprite(displayReferred(new THREE.SpriteMaterial({ map: tex, transparent: true, depthWrite: false, fog: false })));
    sp.scale.set(17, 3.2, 1);
    sp.position.set(L.x, L.y + 22 * L.size, L.z);
    this.scene.add(sp);
    this.labels.set(L.key, sp);
  }

  showToast(name: string, n: number, kicker = "Discovered", sub = `${n} in the logbook · tap here to read its story`, story?: Landmark) {
    if (!this.toast) return;
    this.toast.textContent = "";
    // a discovery card opens the landmark's story when tapped: far landmarks are hard to hit on a phone
    this.toastStory = story ?? null;
    this.toast.style.pointerEvents = story ? "auto" : "none";
    this.toast.style.cursor = story ? "pointer" : "";
    const a = document.createElement("div");
    a.textContent = kicker;
    a.style.cssText = "font:600 11px var(--font-sans,system-ui),sans-serif;letter-spacing:.14em;text-transform:uppercase;color:#ffd58a";
    const b = document.createElement("div");
    b.textContent = name;
    b.style.cssText = "font:700 18px var(--font-display,Georgia),serif;margin-top:1px";
    const c = document.createElement("div");
    c.textContent = sub;
    c.style.cssText = "font:13px var(--font-sans,system-ui),sans-serif;opacity:.85;margin-top:2px;max-width:320px";
    this.toast.append(a, b, c);
    this.toast.style.opacity = "1";
    this.toast.style.transform = "translate(-50%, 0)";
    this.toastTimer = story ? 6 : 3;
  }

  /** Seabirds circle the explorer: a flock when the state is pleasant, a few when it is not, almost none at night. */
  private updateBirds(va: number) {
    const night = this.specV.time === "night" || this.specV.style === "neon";
    const n = Math.round(NB * clamp(0.15 + 0.85 * va, 0, 1) * (night ? 0.15 : 1) * (this.reducedMotion ? 0.5 : 1));
    this.birds.count = n * 2;
    if (!n) return;
    const T = this.terrain, P = this.pos, m = new THREE.Matrix4(), r = new THREE.Matrix4(), f = new THREE.Matrix4(), sc = new THREE.Matrix4();
    const base = Math.max(T.waterY, T.surface(P.x, P.z));
    for (let i = 0; i < n; i++) {
      const w = 0.18 + 0.05 * (i % 4), ph = i * 2.399, R = 12 + (i % 5) * 5, t = this.time;
      const a = t * w * (i % 2 ? 1 : -1) + ph;
      const x = P.x + Math.cos(a) * R + Math.sin(t * 0.07 + i) * 6, z = P.z + Math.sin(a) * R;
      const y = base + 24 + (i % 3) * 5 + Math.sin(t * 0.5 + ph) * 1.5;   // above the chase camera
      const dir = a + (i % 2 ? Math.PI / 2 : -Math.PI / 2);
      const flap = Math.sin(t * (7 + (i % 3)) + ph) * 0.55;
      for (const side of [1, -1]) {
        m.makeTranslation(x, y, z);
        r.makeRotationY(-dir);
        f.makeRotationX(flap);
        sc.makeScale(0.75, 1, side * 0.75);
        m.multiply(r).multiply(sc).multiply(f);
        this.birds.setMatrixAt(i * 2 + (side > 0 ? 0 : 1), m);
      }
    }
    this.birds.instanceMatrix.needsUpdate = true;
  }

  private startWorker() {
    const src = (globalThis as { __EMOTIF_CHUNK_WORKER?: string }).__EMOTIF_CHUNK_WORKER;
    if (!src || typeof Worker === "undefined" || typeof Blob === "undefined") return;
    try {
      const url = URL.createObjectURL(new Blob([src], { type: "text/javascript" }));
      const w = new Worker(url);
      w.onmessage = e => this.onChunk(e.data);
      w.onerror = () => { w.terminate(); if (this.worker === w) { this.worker = null; this.pending.clear(); } };   // fall back to this thread
      w.postMessage({ type: "spec", spec: this.specV, gen: this.gen });
      this.worker = w;
    } catch { this.worker = null; }
  }

  /** Replace the inner world. The explorer stays where it is if there is land there. */
  setSpec(spec: WorldSpec) {
    this.qualityGrace();   // a new world builds and streams in: not a measure of the device
    this.specV = validateSpec(spec);
    this.terrain = new Terrain(this.specV);
    for (const c of this.chunks.values()) { this.scene.remove(c.mesh); c.mesh.geometry.dispose(); }
    this.chunks.clear();
    this.gen++;
    this.pending.clear();
    this.arrived = [];
    this.worker?.postMessage({ type: "spec", spec: this.specV, gen: this.gen });
    const st = this.specV.style;
    this.U.uBlock.value = st === "voxel" ? 1 : 0;
    this.U.uToon.value = st === "dream" ? 1 : 0;
    this.U.uNeon.value = st === "neon" ? 1 : 0;
    this.U.uNatural.value = st === "natural" ? 1 : 0;
    // the natural sea is opaque and drawn before the land, so the sea floor under it is never shaded (most of the
    // world in ship mode lies under water; at 94 % opacity it was shaded in full and then painted over)
    const wm = this.water.material as THREE.ShaderMaterial;
    if (wm.transparent !== (st !== "natural")) { wm.transparent = st !== "natural"; wm.needsUpdate = true; }
    this.water.renderOrder = st === "natural" ? -0.5 : 0;
    this.U.uSnow.value = this.specV.terrain.height * 0.86;
    this.chunkMood.clear();
    this.applySky();
    if (this.ring) this.clearProps();
    this.water.position.y = this.terrain.waterY;
    this.U.uWaterY.value = this.terrain.waterY;
    // voyage state belongs to one world
    for (const sp of this.labels.values()) { this.scene.remove(sp); (sp.material as THREE.SpriteMaterial).map?.dispose(); sp.material.dispose(); }
    this.labels.clear(); this.found.clear(); this.log = []; this.skip.clear(); this.goal = null;
    this.mapLand = null; this.mapJob = null; this.chapters = [];
    const sea = this.specV.terrain.islands && this.specV.terrain.water >= 0.45 ? (this.terrain.spawnSea(this.pos.x, this.pos.z, 26) ?? this.terrain.spawnSea(this.pos.x, this.pos.z)) : null;
    this.shipMode = !!sea;
    if (this.ship) this.ship.visible = this.shipMode;
    const sp = sea ?? this.terrain.spawn(this.pos.x, this.pos.z);
    const old = this.pos.clone();
    this.pos.set(sp.x, this.terrain.surface(sp.x, sp.z) + (this.shipMode ? MAST : 4), sp.z);
    if (this.controls) {
      const off = this.camera.position.clone().sub(this.controls.target);
      // natural: a low, grounded view that shows the horizon and sky
      const [back, up] = this.shipMode ? [30, 12] : this.specV.style === "natural" ? [20, 6.5] : [24, 14];   // ship: a high chase view over the coast
      if (off.lengthSq() < 1 || old.lengthSq() === 0) off.set(-Math.cos(this.heading) * back, up, -Math.sin(this.heading) * back);
      this.controls.target.copy(this.pos);
      this.camera.position.copy(this.pos).add(off);
      this.controls.update();
    }
  }
  get spec(): WorldSpec { return this.specV; }
  /** The person's dominant calibrated state (or null). It picks the weather and thickens haze or cloud. */
  setBrainState(name: string | null, live = name !== null, pCalm: number | null = null) { this.brainState = name; this.statesLive = live; this.calmP = pCalm; }
  private calmP: number | null = null;   // personal-state model's probability of calm (feeds the calm meter when live)
  private statesLive = false;   // a personal-state model is decoding: the realm follows it alone
  get chunkCount(): number { return this.chunks.size; }
  get viewRadius(): number { return this.radius; }
  get featureCount(): number { let n = 0; for (const c of this.chunks.values()) n += c.features; return n; }

  private onKey(e: KeyboardEvent, down: boolean) {
    if (this.mode !== "world") return;
    if (this.lookKey(e.code, down)) { e.preventDefault(); return; }
    const k = ({ ArrowUp: "f", KeyW: "f", ArrowDown: "b", KeyS: "b", ArrowLeft: "l", KeyA: "l", ArrowRight: "r", KeyD: "r" } as Record<string, string>)[e.code];
    if (!k) return;
    e.preventDefault();
    if (down) { this.keys.add(k); this.lastInteract = this.time; } else this.keys.delete(k);
  }

  /** Bring the chunks around the explorer up to date: missing chunks first (nearest first), then near chunks still
   * at low detail. With a worker the jobs are queued (at most MAX_JOBS in flight) and arrive in onChunk; without one,
   * or when sync is set, chunks are built here until budgetMs is spent. */
  private streamChunks(budgetMs: number, sync = false) {
    const ccx = Math.floor(this.pos.x / CHUNK), ccz = Math.floor(this.pos.z / CHUNK);
    for (const [k, c] of this.chunks) {
      const [x, z] = k.split(",").map(Number);
      if (Math.max(Math.abs(x - ccx), Math.abs(z - ccz)) > this.radius + 1) { this.scene.remove(c.mesh); c.mesh.geometry.dispose(); this.chunks.delete(k); }
    }
    const need: [number, number, number, number][] = [];
    for (let dz = -this.radius; dz <= this.radius; dz++) for (let dx = -this.radius; dx <= this.radius; dx++) {
      const key = `${ccx + dx},${ccz + dz}`, lod = Math.max(Math.abs(dx), Math.abs(dz)) <= NEAR ? 0 : 1, c = this.chunks.get(key);
      if (!c) need.push([dx * dx + dz * dz, ccx + dx, ccz + dz, lod]);
      else if (c.lod > lod) need.push([1000 + dx * dx + dz * dz, ccx + dx, ccz + dz, lod]);
    }
    if (!need.length) return;
    need.sort((p, q) => p[0] - q[0]);
    if (this.worker && !sync) {
      for (const [, cx, cz, lod] of need) {
        if (this.pending.size >= MAX_JOBS) break;
        const key = `${cx},${cz}`;
        if (this.pending.get(key) === lod) continue;
        this.pending.set(key, lod);
        this.worker.postMessage({ type: "job", gen: this.gen, key, cx, cz, mood: this.moodFor(key), lod });
      }
      return;
    }
    const t0 = performance.now();
    for (const [, cx, cz, lod] of need) {
      const key = `${cx},${cz}`;
      this.placeChunk(key, buildChunk(this.terrain, cx, cz, this.moodFor(key), lod), lod);
      if (performance.now() - t0 > budgetMs) break;
    }
  }

  /** The state a chunk grows from: fixed the first time the chunk is made, so revisited land looks the same. */
  private moodFor(key: string): ChunkMood {
    let mood = this.chunkMood.get(key);
    if (!mood) {   // rounded so a rebuild is identical
      mood = { v: Math.round(clamp(this.cur.v, -1, 1) * 10) / 10, a: Math.round(clamp(this.cur.a, -1, 1) * 10) / 10 };
      if (this.chunkMood.size > 20000) this.chunkMood.clear();
      this.chunkMood.set(key, mood);
    }
    // the region's tradition (fixed once its waters come into view) travels with the job, so the worker dresses
    // its landmark the same way
    const [cx, cz] = key.split(",").map(Number), rx = Math.floor(cx * CHUNK / REGION), rz = Math.floor(cz * CHUNK / REGION);
    if (!this.terrain.hasCulture(rx, rz)) this.terrain.setCulture(rx, rz, this.cultureNow());
    return { ...mood, culture: this.terrain.cultureAt(rx, rz) };
  }

  private placeChunk(key: string, g: ChunkGeometry, lod: number) {
    const old = this.chunks.get(key);
    if (old) { this.scene.remove(old.mesh); old.mesh.geometry.dispose(); }
    const geom = new THREE.BufferGeometry();
    geom.setAttribute("position", new THREE.BufferAttribute(g.position, 3));
    geom.setAttribute("normal", new THREE.BufferAttribute(g.normal, 3));
    geom.setAttribute("aColor", new THREE.BufferAttribute(g.color, 3));
    geom.setAttribute("aExtra", new THREE.BufferAttribute(g.extra, 2));
    geom.setAttribute("aUv", new THREE.BufferAttribute(g.uv, 2));
    geom.setIndex(new THREE.BufferAttribute(g.index, 1));
    geom.computeBoundingSphere();
    const nIdx = g.index.length, cut = Math.min(g.cutout ?? nIdx, nIdx);
    geom.addGroup(0, cut, 0);
    if (cut < nIdx) geom.addGroup(cut, nIdx - cut, 1);
    const mesh = new THREE.Mesh(geom, [this.chunkMat, this.leafMat]);
    mesh.matrixAutoUpdate = false;
    this.scene.add(mesh);
    this.chunks.set(key, { mesh, features: g.features, lod, solids: g.solids ?? new Float32Array(0) });
  }

  private onChunk(m: { gen: number; key: string; cx: number; cz: number; lod: number; g: ChunkGeometry }) {
    if (m.gen !== this.gen) return;
    const drop = () => { if (this.pending.get(m.key) === m.lod) this.pending.delete(m.key); };
    const ccx = Math.floor(this.pos.x / CHUNK), ccz = Math.floor(this.pos.z / CHUNK);
    if (Math.max(Math.abs(m.cx - ccx), Math.abs(m.cz - ccz)) > this.radius + 1) { drop(); return; }   // explorer has moved on
    const have = this.chunks.get(m.key);
    if (have && have.lod <= m.lod) { drop(); return; }                                                // already as detailed
    this.arrived.push(m);   // placed by placeArrived (still counted as pending, so it is not requested again)
  }
  private arrived: { key: string; cx: number; cz: number; lod: number; g: ChunkGeometry }[] = [];
  private placeArrived() {
    for (let n = 0; n < 1 && this.arrived.length; n++) {   // one GPU upload a frame: no hitches while sailing
      const m = this.arrived.shift()!, have = this.chunks.get(m.key);
      if (this.pending.get(m.key) === m.lod) this.pending.delete(m.key);
      if (have && have.lod <= m.lod) { n--; continue; }
      this.placeChunk(m.key, m.g, m.lod);
    }
  }

  /** Whether chunks are being built in a worker (tests). */
  get workerActive(): boolean { return !!this.worker; }

  /** Build every chunk around the explorer now (tests and screenshots). */
  buildAll() { if (this.ok) this.streamChunks(1e9, true); }

  private moveExplorer(dt: number, motion: number, ar: number, va: number) {
    const T = this.terrain, m = this.specV.mood;
    if (this.ashore) { this.shipSpeed = 0; return; }   // the ship rides at anchor while you walk
    const turn = (this.keys.has("l") ? 1 : 0) - (this.keys.has("r") ? 1 : 0);
    let speed = 0;
    if (this.explore) {
      // a steady course: the mind doesn't have to steer. Focus fills the sails; near an unlit beacon the ship heaves to
      // the wind follows the mood: a pleasant state fills the sails, an unpleasant one is a headwind
      speed = this.shipMode ? (3 + 3.4 * va * m + 1.4 * ar * m + 2 * (1 - m)) * motion : (4.5 + 2.5 * ar * m) * motion;
      if (this.slowT > 0) speed *= 0.25;                 // scraped the rocks
      if (this.stage?.phase === "storm") speed *= 0.35 + 0.65 * this.calmMeter;   // the storm holds the ship until the mind settles
      if (this.time < this.sailUntil) speed *= this.sailK;
      if (this.time < this.offerUntil) speed *= 0.25;   // a landing is offered: the ship heaves to off the beach
      if (!this.goal) this.heading += (Math.sin(this.time * 0.13) * 0.5 + Math.sin(this.time * 0.051 + 1.3) * 0.5) * 0.25 * dt;
      if (!this.specV.terrain.islands) {         // keep to land: steer toward higher ground when the sea is ahead
        const ahead = (a: number) => T.surface(this.pos.x + Math.cos(a) * 14, this.pos.z + Math.sin(a) * 14);
        if (ahead(this.heading) <= T.waterY + 0.01) this.heading += (ahead(this.heading + 0.6) >= ahead(this.heading - 0.6) ? 1 : -1) * 0.9 * dt;
      }
    }
    if (this.shipMode && this.explore && !this.keys.size) speed *= this.navigate(dt);   // pilot: open water toward the next landmark
    else if (this.explore && this.goal && !this.keys.size) {   // on land: head for the next landmark
      const want = Math.atan2(this.goal.z - this.pos.z, this.goal.x - this.pos.x);
      const d = Math.atan2(Math.sin(want - this.heading), Math.cos(want - this.heading));
      this.heading += d * Math.min(1, dt * (this.shipMode ? 0.6 : 0.4));
    }
    if (this.keys.has("f")) speed = Math.max(speed, 6) * 1.8;
    if (this.keys.has("b")) speed = -4;
    this.heading -= turn * 1.4 * dt;
    const nx = this.pos.x + Math.cos(this.heading) * speed * dt, nz = this.pos.z + Math.sin(this.heading) * speed * dt;
    const bowX = nx + Math.cos(this.heading) * 4, bowZ = nz + Math.sin(this.heading) * 4;   // the bow, not just the mast, stays in deep water
    if (this.shipMode && (T.height(nx, nz) > T.waterY - 0.8 || T.height(bowX, bowZ) > T.waterY - 0.8)) {   // shallows: stop and come about
      this.stuck += dt;
      this.heading += 1.2 * dt;
    } else {
      this.stuck = 0;
      this.pos.x = nx; this.pos.z = nz;
    }
    if (this.shipMode && this.stuck > 6) {              // boxed into a cove: back out to open sea
      const sea = T.spawnSea(this.pos.x, this.pos.z);
      if (sea) { this.pos.x = sea.x; this.pos.z = sea.z; }
      this.stuck = 0;
    }
    const alt = this.shipMode ? T.waterY + MAST : T.surface(this.pos.x, this.pos.z) + 3.5 + 2.5 * va * m;
    this.pos.y += (alt - this.pos.y) * Math.min(1, dt * 2);
    this.shipSpeed = speed / Math.max(motion, 1e-3);
  }

  /** The ship's pilot. Every 0.15 s it scores headings within ±100° of the bow: open water along the heading
   * (shore and rocks it has decided to avoid count as obstacles) and closeness to the course for the next
   * landmark's anchorage. It turns smoothly toward the best and slows when the water ahead is tight. Returns a
   * speed factor. Rocks still "ahead" (not yet avoided) are not obstacles: avoiding them is up to the mind. */
  private navigate(dt: number): number {
    const T = this.terrain, P = this.pos;
    this.navT -= dt;
    if (this.navT <= 0) {
      this.navT = 0.15;
      const rocks = this.hazards.filter(h => h.state !== "ahead");
      const clear = (a: number) => {
        const cx = Math.cos(a), cz = Math.sin(a);
        for (let r = 3; r <= 48; r += 3) {
          const x = P.x + cx * r, z = P.z + cz * r;
          if (T.height(x, z) > T.waterY - 1.6) return r - 3;                  // shallows count as shore (keeps the hull off the beach)
          for (const h of rocks) if (Math.hypot(h.x - x, h.z - z) < 8) return r - 3;
        }
        return 48;
      };
      let want = this.heading;
      if (this.stage?.phase === "gate") want = Math.atan2(this.stage.gz - P.z, this.stage.gx - P.x);
      else if (this.time < this.helmUntil) want = this.helmHeading;
      else if (this.goal) {
        if (!this.goalPt || this.goalPtKey !== this.goal.key) {
          this.goalPt = T.spawnSea(this.goal.x, this.goal.z, 10); this.goalPtKey = this.goal.key;   // anchorage off the landmark
        }
        if (this.goalPt) want = Math.atan2(this.goalPt.z - P.z, this.goalPt.x - P.x);
      }
      let best = this.heading, bs = -1e9;
      for (let k = -9; k <= 9; k++) {
        const a = this.heading + k * 0.19, c = clear(a);
        const s = 1.3 * Math.min(1, c / 36) + 0.7 * Math.cos(a - want) - 0.03 * Math.abs(k) - (c < 15 ? 2.5 : 0);
        if (s > bs) { bs = s; best = a; }
      }
      this.navWant = best;
      this.navClear = clear(this.heading);
    }
    const d = Math.atan2(Math.sin(this.navWant - this.heading), Math.cos(this.navWant - this.heading));
    this.heading += clamp(d, -1, 1) * Math.min(1, dt * 1.6);
    return clamp((this.navClear - 4) / 14, 0.45, 1);
  }
  private navT = 0;
  private navWant = 0;
  private navClear = 48;
  private goalPt: { x: number; z: number } | null = null;
  private goalPtKey = "";

  private updateWorld(dt: number, motion: number) {
    const v = this.cur.v, a = this.cur.a, ar = (a + 1) / 2, va = (v + 1) / 2, neg = Math.max(0, -v), pos = Math.max(0, v);
    const spec = this.specV, m = spec.mood, U = this.U, tod = TOD[spec.time], neon = spec.style === "neon";
    const [aTop, aHor, , , aAcc] = paletteAt(v, a);
    const P = spec.palette;

    // light and colour: the prompt's palette, the time of day, then the decoded state (scaled by spec.mood)
    const top = new THREE.Color(P.sky).lerp(new THREE.Color(tod.sky[0]), tod.sky[1]).lerp(aTop, m * 0.3);
    const hor = new THREE.Color(P.horizon).lerp(new THREE.Color(tod.hor[0]), tod.hor[1]).lerp(aHor, m * 0.3);
    if (neon) { top.lerp(new THREE.Color("#0a0418"), 0.85); hor.lerp(new THREE.Color(P.accent).lerp(new THREE.Color("#2a0f3f"), 0.55), 0.8); }
    if (spec.style === "natural" && this.skyInfo) {   // match the photo (at night only a little: its horizon is town glow)
      const k = spec.time === "night" ? 0.25 : 0.75;
      top.lerp(this.skyInfo.top, k); hor.lerp(this.skyInfo.horizon, k);
      if (spec.time === "night") hor.multiplyScalar(0.55);
    }
    this.updateRealm(dt);
    const R = this.realmName ? REALMS[this.realmName] : null, rw = R ? this.realmW * (0.4 + 0.6 * m) : 0;
    if (R) { top.lerp(new THREE.Color(this.myth?.sky ?? R.sky), 0.9 * rw); hor.lerp(new THREE.Color(this.myth?.hor ?? R.hor), 0.85 * rw); }
    U.uTop.value.copy(top);
    U.uHorizon.value.copy(hor);
    U.uFogColor.value.copy(hor);
    if (spec.style === "natural") U.uFogColor.value.lerp(top, 0.35);   // haze takes the sky's blue, not the horizon's glow
    if (neon) U.uFogColor.value.set("#12081f").lerp(new THREE.Color(P.accent), 0.08);
    U.uSky.value.copy(hor).lerp(top, 0.5);
    U.uSunDir.value.copy(tod.sun);
    if (spec.style === "natural" && spec.time === "day") U.uSunDir.value.set(0.62, 0.52, 0.58).normalize();   // lower sun: shaped light
    const sky = this.skyInfo;
    if (spec.style === "natural" && sky) {
      // light comes from where the photographed sun is (its elevation), the sky turned to put it at our azimuth
      const az = Math.atan2(U.uSunDir.value.z, U.uSunDir.value.x);
      if (spec.time !== "night") {
        const el = clamp(sky.sunV, 0.06, 0.95) * Math.PI / 2;
        U.uSunDir.value.set(Math.cos(el) * Math.cos(az), Math.sin(el), Math.cos(el) * Math.sin(az));
      }
      U.uSkyRot.value = sky.sunU - (az / (2 * Math.PI) + 0.5);
    }
    U.uSunColor.value.set(tod.sunColor).multiplyScalar(tod.sunI * (0.85 + 0.3 * va * m) * (neon ? 0.5 : 1));
    U.uAmbSky.value.copy(top).lerp(hor, 0.5).multiplyScalar(tod.amb * 1.2);
    U.uAmbGround.value.set(P.low).multiplyScalar(tod.amb * 0.5);
    U.uAccent.value.set(P.accent).lerp(aAcc, m * 0.25);
    // the sea follows the state: grey and rough when unpleasant and aroused, clear turquoise when pleasant
    U.uWater.value.set(P.water).lerp(new THREE.Color("#46545c"), clamp(m * neg * (0.45 + 0.55 * ar), 0, 0.8)).lerp(new THREE.Color("#22c7c4"), clamp(0.35 * m * pos, 0, 0.35));
    U.uFoam.value = clamp(m * neg * ar * 2 + (this.brainState === "anger" || this.brainState === "stress" ? 0.4 * m : 0), 0, 1);
    U.uNight.value = neon ? 1 : tod.night;
    U.uGlow.value = clamp(tod.glow + 0.3 * m * pos, 0, 1);
    U.uBloom.value = clamp(1 + 0.5 * m * v, 0.4, 1.5);
    U.uSat.value = clamp((spec.style === "dream" ? 0.92 : 1) + 0.4 * m * v, 0.55, 1.4);
    U.uBright.value = 1 + 0.12 * m * v;
    const warm = m * pos, cool = m * neg;
    U.uTint.value.set((1 + 0.06 * warm) * (1 - 0.1 * cool), (1) * (1 - 0.04 * cool), (1 - 0.1 * warm) * (1 + 0.08 * cool));
    U.uFogDensity.value = (1.15 / (this.radius * CHUNK)) * (1 + 0.9 * m * neg) * (spec.style === "natural" ? 0.5 : 1) * (this.shipMode ? 0.7 : 1);   // clear sea air
    U.uSway.value = (0.25 + 1.6 * ar * m) * motion;
    U.uWave.value = (0.3 + 0.9 * ar + 0.5 * U.uFoam.value) * (1 + 0.45 * this.paceK * (this.breathPhase - 0.5));
    // sky: cloud cover follows unpleasantness, storms need unpleasant + aroused; clouds move with arousal
    U.uCloud.value = clamp(0.22 + 0.55 * m * neg + 0.12 * m * ar * neg, 0, 0.95);
    U.uStorm.value = clamp(m * neg * ar * 1.6, 0, 1);
    // sea mist rolls in on some calm, clear stretches: low arousal, no storm, waxing and waning over a few minutes
    const mistWant = clamp((1 - ar) * (1 - U.uStorm.value) * 1.4 - 0.35, 0, 1) * clamp(Math.sin(this.time / 70) * 1.6 - 0.2, 0, 1) * (spec.style === "natural" ? 1 : 0);
    U.uMist.value += (mistWant * 0.55 - U.uMist.value) * Math.min(1, dt * 0.15);
    U.uMistT.value += dt * 0.05 * motion;
    if (R) {   // the chapter's realm (one of the six states) reshapes light, sky and sea
      const mixv = (x: number, y: number) => x + (y - x) * rw;
      U.uTint.value.set(U.uTint.value.x * mixv(1, R.tint[0]), U.uTint.value.y * mixv(1, R.tint[1]), U.uTint.value.z * mixv(1, R.tint[2]));
      U.uSat.value = mixv(U.uSat.value, R.sat);
      U.uBright.value *= mixv(1, R.bright);
      U.uFogDensity.value *= mixv(1, R.fog);
      const calmed = this.stage ? this.calmMeter : 0;   // regulating visibly calms the stage's sea
      U.uFogDensity.value *= 1 - 0.45 * calmed * (R.fog > 1 ? 1 : 0);
      U.uCloud.value = mixv(U.uCloud.value, R.cloud + (0.2 - R.cloud) * calmed);
      U.uStorm.value = mixv(U.uStorm.value, R.storm * (1 - calmed));
      const f0 = U.uFoam.value;
      U.uFoam.value = mixv(f0, R.foam * (1 - 0.85 * calmed));
      U.uWave.value += 0.5 * (U.uFoam.value - f0);
      U.uWater.value.lerp(new THREE.Color(this.myth?.water ?? R.water), 0.8 * rw);
      U.uNight.value = Math.max(U.uNight.value, R.night * rw);
      U.uSunColor.value.multiplyScalar(mixv(1, R.bright));
      const nk = R.night * rw;   // a night sea is lit by the moon: its light and its path on the water
      if (nk > 0) { U.uSunDir.value.lerp(MOON_DIR, nk).normalize(); U.uSunColor.value.lerp(MOON_COL, nk); }
    }
    // overcast and storm take the sun off the water (no bright glint under a grey sky)
    U.uSunColor.value.multiplyScalar(1 - 0.55 * U.uStorm.value - 0.25 * clamp((U.uCloud.value - 0.5) / 0.45, 0, 1));
    U.uSkyMix.value = this.skyInfo ? 0.85 * rw : 0;
    U.uMoonOn.value = clamp(U.uNight.value * (spec.style === "natural" ? 1 : 0) * (1 - U.uStorm.value), 0, 1);
    this.updateMeteor(dt);
    const glow = clamp(U.uNight.value, 0, 1);   // at night the wake and spray glow: bioluminescent plankton
    if (this.foamMat) this.foamMat.color.setRGB(1 - 0.5 * glow, 1 + 0.25 * glow, 1 - 0.1 * glow);
    if (this.spray) (this.spray.material as THREE.PointsMaterial).color.setRGB(0.95 - 0.45 * glow, 0.97 + 0.2 * glow, 0.98);
    this.cloudT += dt * (0.004 + 0.03 * ar) * motion;
    U.uCloudT.value = this.cloudT;
    this.waterTime += dt * (0.4 + 1.2 * ar) * motion;
    U.uWaterTime.value = this.waterTime;
    U.uTime.value = this.time;
    // built-in materials (explorer, beacons, weather) use three's fog: give it the graded horizon
    const g = this.tmpC.copy(U.uFogColor.value), l = 0.2126 * g.r + 0.7152 * g.g + 0.0722 * g.b, s = U.uSat.value, tint = U.uTint.value, b = U.uBright.value;
    g.setRGB((l + (g.r - l) * s) * tint.x * b, (l + (g.g - l) * s) * tint.y * b, (l + (g.b - l) * s) * tint.z * b);
    (this.scene.fog as THREE.FogExp2).color.copy(g);
    (this.scene.fog as THREE.FogExp2).density = U.uFogDensity.value;
    U.uFar.value = (this.radius + 0.35) * CHUNK;
    U.uSink.value = this.shipMode ? 1 : 0;
    const em = this.openSea ? 0 : 1;   // islands rise over ~6 s, smoothly
    if (U.uEmerge.value !== em) {
      U.uEmerge.value = em > U.uEmerge.value ? Math.min(1, U.uEmerge.value + dt * 0.17) : Math.max(0, U.uEmerge.value - dt * 0.5);
      if (em === 1 && U.uEmerge.value === 1) this.showToast(this.specV.name, 1, "Land ahead", "Grown from your resting brain signal");
    }

    this.hemi.color.copy(U.uAmbSky.value).multiplyScalar(1.6);
    this.hemi.groundColor.copy(U.uAmbGround.value).multiplyScalar(1.6);
    this.sunLight.color.copy(U.uSunColor.value);
    this.sunLight.position.copy(this.pos).addScaledVector(U.uSunDir.value, 50);
    this.sunLight.target.position.copy(this.pos);
    this.updateVoyage(dt);
    this.moveExplorer(dt, motion, ar, va);
    this.updateShore(dt);
    const vr = this.inVR, deck = this.deckView, firstPerson = vr || deck;
    const prev = this.controls.target.clone();
    this.controls.target.copy(this.pos);
    if (!firstPerson) this.camera.position.add(this.pos.clone().sub(prev));
    if (!firstPerson && this.autoRotate && this.time - this.lastInteract > 3 && (this.explore || this.keys.size)) {
      const off = this.camera.position.clone().sub(this.pos);
      const az = Math.atan2(off.z, off.x), want = this.heading + Math.PI;
      let d = want - az;
      d = Math.atan2(Math.sin(d), Math.cos(d));
      const rot = d * Math.min(1, dt * 0.6);
      const r = Math.hypot(off.x, off.z);
      off.x = Math.cos(az + rot) * r; off.z = Math.sin(az + rot) * r;
      this.camera.position.copy(this.pos).add(off);
    }
    // never inside trees or buildings: over land at sea the camera keeps above the canopy
    const gnd = this.terrain.surface(this.camera.position.x, this.camera.position.z);
    const floor = gnd + (this.shipMode && gnd > this.terrain.waterY + 0.3 ? 17 : 1.5);
    this.camFloor = floor > this.camFloor ? this.camFloor + (floor - this.camFloor) * Math.min(1, dt * 4) : floor;   // rise smoothly at the coast
    if (!firstPerson && this.camera.position.y < this.camFloor) this.camera.position.y = this.camFloor;
    if (this.mode === "world" && !firstPerson) {   // keep the explorer in sight: rise over any hill between the camera and it
      const t = this.controls.target, c = this.camera.position;
      let need = -Infinity;
      for (let k = 1; k <= 8; k++) {
        const f = k / 9, gs = this.terrain.surface(t.x + (c.x - t.x) * f, t.z + (c.z - t.z) * f), g = gs + (this.shipMode && gs > this.terrain.waterY + 0.3 ? 14 : 1.2);
        need = Math.max(need, t.y + (g - t.y) / f);
      }
      need = Math.min(need, t.y + 70);
      if (need > c.y) c.y += (need - c.y) * Math.min(1, dt * 5);
    }
    if (deck) {   // stand on the foredeck: eye height on the rig, looking where you've dragged or turned
      const K = this.keys;
      this.lookYaw -= ((K.has("lookLeft") ? 1 : 0) - (K.has("lookRight") ? 1 : 0)) * 1.6 * dt;
      this.lookPitch = clamp(this.lookPitch + ((K.has("lookUp") ? 1 : 0) - (K.has("lookDown") ? 1 : 0)) * 1.1 * dt, -1.2, 1.1);
      this.camera.position.set(0, 1.6, 0);
      if (this.phoneMode === "off" || !this.phoneQuaternion(this.camera.quaternion)) this.camera.rotation.set(this.lookPitch, -this.lookYaw, 0, "YXZ");
    }
    if (!firstPerson) this.controls.update();
    const eye = firstPerson ? this.rig.position : this.camera.position;   // in VR the camera's own position is relative to the rig
    this.sky.position.copy(eye);
    this.water.position.x = Math.round(eye.x / CHUNK) * CHUNK;
    this.water.position.z = Math.round(eye.z / CHUNK) * CHUNK;

    (this.orb.material as THREE.MeshBasicMaterial).color.copy(U.uAccent.value).lerp(new THREE.Color(0xffffff), 0.35);
    (this.halo.material as THREE.SpriteMaterial).color.copy(U.uAccent.value);
    this.orb.position.copy(this.pos);
    if (this.shipMode) {   // the ship rides the waves; the orb is its masthead lantern
      const w = U.uWave.value * motion, t = this.time;
      // in a stage the sea breathes: a slow swell at 6 breaths a minute (4 s up, 6 s down) to breathe along with
      const pace = this.paceK * (this.breathPhase - 0.5);
      const roll = Math.sin(t * 1.1) * 0.05 * w, pitch = Math.sin(t * 0.8 + 1) * 0.04 * w, bob = Math.sin(t * 1.3) * 0.12 * w + pace * 0.9;
      this.ship.position.set(this.pos.x, this.terrain.waterY + bob, this.pos.z);
      this.ship.rotation.set(roll, -this.heading, pitch, "YXZ");
      this.ship.updateMatrixWorld();
      this.orb.position.set(0.3, MAST + 0.35, 0).applyMatrix4(this.ship.matrixWorld);
      if (this.inVR) { this.placeRig(); this.updateVrHud(dt); } else if (this.phoneMode === "stereo") this.updateVrHud(dt);
      else if (this.deckView) this.placeRig();
      this.orb.scale.setScalar(0.3);   // the flame inside the masthead lantern's cage
      this.updateShipLook(dt);
      this.updateCourseArrow();
      this.updateWake(dt);
    } else {
      for (const r of this.wakes) r.mesh.visible = false;
      if (this.spray) this.spray.visible = false;
      this.orb.scale.setScalar(1);
      this.orb.position.y += Math.sin(this.time * 1.4) * 0.25;
    }
    this.updateBirds(va);
    this.updateSeaLife(dt, motion);
    if (this.mapCanvas && (this.mapTick++ % 6 === 0)) { this.mapCanvas.hidden = this.mode !== "world" || !this.landRisen; this.drawMap(); }
    if (this.toast && this.toastTimer > 0) {
      this.toastTimer -= dt;
      if (this.toastTimer <= 0) { this.toast.style.pointerEvents = "none"; this.toastStory = null; this.toast.style.opacity = "0"; this.toast.style.transform = "translate(-50%, -8px)"; }
    }

    this.updateWeather(dt, motion, v, a);
    this.updateProps(dt, motion);
    this.updateBreath(dt);
  }

  /** Now and then on a clear night a shooting star crosses the sky (never with reduced motion). */
  private updateMeteor(dt: number) {
    const U = this.U, t = U.uMetT.value as number;
    if (t >= 0) { U.uMetT.value = t + dt / 0.9; if (U.uMetT.value >= 1) { U.uMetT.value = -1; this.meteorIn = 9 + Math.random() * 14; } return; }
    if (this.reducedMotion || U.uNight.value < 0.6 || U.uCloud.value > 0.5 || U.uStorm.value > 0.2) { this.meteorIn = Math.max(this.meteorIn, 4); return; }
    this.meteorIn -= dt;
    if (this.meteorIn > 0) return;
    const az = Math.random() * Math.PI * 2, el = 0.45 + Math.random() * 0.5, len = 0.25 + Math.random() * 0.2, dir = Math.random() < 0.5 ? -1 : 1;
    const at = (a: number, e: number) => new THREE.Vector3(Math.cos(e) * Math.cos(a), Math.sin(e), Math.cos(e) * Math.sin(a));
    (U.uMetA.value as THREE.Vector3).copy(at(az, el)); (U.uMetB.value as THREE.Vector3).copy(at(az + dir * len, el - len * 0.6));
    U.uMetT.value = 0;
  }
  private meteorIn = 6;

  private updateWeather(dt: number, motion: number, v: number, a: number) {
    const spec = this.specV;
    let want: WType = spec.weather === "mood" ? (this.realmName ? REALMS[this.realmName].weather : (this.brainState && STATE_WEATHER[this.brainState]) || moodWeather(v, a)) : spec.weather;
    if (spec.weather === "mood") {   // the state must hold for 3 s before the weather changes
      if (want !== this.wPending) { this.wPending = want; this.wPendingFor = 0; }
      this.wPendingFor += dt;
      if (this.wPendingFor < 3 && want !== this.wType) want = this.wType;
    }
    const p = WX[this.wType];
    if (want !== this.wType) {
      this.wOpacity = Math.max(0, this.wOpacity - 0.8 * dt);
      if (this.wOpacity === 0) {
        this.wType = want;
        const q = WX[want];
        this.pMat.color.set(q.color);
        this.pMat.size = q.size;
        this.pMat.blending = q.add ? THREE.AdditiveBlending : THREE.NormalBlending;
        this.pMat.needsUpdate = true;
      }
    } else {
      const intensity = spec.weather === "mood" ? clamp(0.35 + Math.hypot(v, a), 0.35, 1) : 1;
      const goal = p.opacity * intensity;
      this.wOpacity += clamp(goal - this.wOpacity, -0.8 * dt, 0.8 * dt);
    }
    this.pMat.opacity = this.wOpacity;
    this.points.visible = this.wOpacity > 0.005;
    if (!this.points.visible) return;
    const arr = this.points.geometry.attributes.position.array as Float32Array;
    const c = this.camera.position, t = this.time, wind = (0.4 + 1.2 * (a + 1) / 2) * motion;
    const wrap = (x: number, w: number) => ((x % w) + w * 1.5) % w - w / 2;
    for (let i = 0; i < NP; i++) {
      const k = this.pVel[i], ph = i * 0.618;
      let x = arr[i * 3] + Math.sin(t * 0.7 + ph) * p.drift * wind * dt;
      let y = arr[i * 3 + 1] + (p.vy * k + (this.wType === "fireflies" ? Math.sin(t * 0.9 + ph * 3) * 0.6 : 0)) * motion * dt;
      let z = arr[i * 3 + 2] + Math.cos(t * 0.5 + ph) * p.drift * wind * dt;
      x = c.x + wrap(x - c.x, BOX_W); y = c.y + wrap(y - c.y, BOX_H); z = c.z + wrap(z - c.z, BOX_W);
      arr[i * 3] = x; arr[i * 3 + 1] = y; arr[i * 3 + 2] = z;
    }
    this.points.geometry.attributes.position.needsUpdate = true;
  }

  /** Leave one second of history on the explorer's path. */
  /** Brain command for the objects (from interact.AlphaControl, every decoded window). */
  setControl(command: "idle" | "focus" | "relax" | null, level: number) { this.control = { command: command ?? "idle", level }; }   // no command yet = idle

  // ---------------------------------------------------------------- beacons (brain-controlled objects)
  /** Each landmark has a fire. Near an unlit one, focusing (posterior alpha below baseline, interact.ts) kindles the
   * masthead lantern; relaxing (alpha above baseline) sends the flame across to light the landmark's beacon. */
  private beaconAt(L: Landmark): THREE.Vector3 { return new THREE.Vector3(L.beacon[0], L.beacon[1], L.beacon[2]); }

  // ---------------------------------------------------------------- play: steer clear with focus, calm the sea with relaxing
  /** Free play (not during a study protocol): rocks appear on the course, and unpleasant realms can be calmed. */
  gameOn = true;
  private hazards: { g: THREE.Group; x: number; z: number; state: "ahead" | "dodged" | "hit" }[] = [];
  private nextHazardAt = 25;
  private slowT = 0;
  private lastCmd = "";
  private relaxCool = 0;
  private calmMeter = 0;
  private regFrom: RealmName | null = null;
  private rockGeo: THREE.BufferGeometry | null = null;
  private rockMat: THREE.MeshStandardMaterial | null = null;
  /** Sea rock: photographed rock with its normal map, smooth shading, matte where dry and glossier where wet. */
  private makeRockMat(): THREE.MeshStandardMaterial {
    const pbr = !!this.gfx && this.gfx.pbr;   // procedural roughness: glossy wet base, matte dry top
    const m = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: pbr ? 1 : 0.82, metalness: 0, normalScale: new THREE.Vector2(1.1, 1.1),
      roughnessMap: pbr ? (this.rockRough ??= rockRoughnessMap()) : null, envMapIntensity: 0.6 });
    this.rockMat = m; this.updateRockMat(); return m;
  }
  private updateRockMat() {
    const m = this.rockMat; if (!m) return;
    const U = this.U as unknown as Record<string, { value: THREE.Texture }>;
    const set = (t: THREE.Texture) => { const c = t.clone(); c.repeat.set(3, 3); c.needsUpdate = true; return c; };
    if (U.tRock.value.image && (U.tRock.value.image as HTMLImageElement).width > 4) m.map = set(U.tRock.value);
    if (U.tRockN.value.image && (U.tRockN.value.image as HTMLImageElement).width > 4) m.normalMap = set(U.tRockN.value);
    m.needsUpdate = true;
  }
  /** Rocks dodged and hit, and each recovery from an unpleasant realm (seconds from entering it to calm). */
  dodges = 0;
  calmDodges = 0;
  hits = 0;
  recoveries: { realm: RealmName; seconds: number; t: number }[] = [];
  /** 0-1 progress of calming the current unpleasant realm (null when the realm is not one to calm). */
  get calmProgress(): number | null { return this.gameOn && this.regFrom ? this.calmMeter : null; }

  // ---------------------------------------------------------------- stages: the sea lets you go when your mind settles
  /** An unpleasant realm is a stage. The decoder can't leave it: the storm holds the ship (headwind) until the calm
   * meter is full, i.e. until calm has been sustained, not just glimpsed. Then a sea gate opens ahead, the ship sails
   * through it, and a calm haven (12 s) follows. A paced-breathing guide (4 s in, 6 s out) appears if the meter stalls. */
  private stage: Stage | null = null;
  private havenUntil = 0;
  private stageArm = 0;
  /** Adaptive difficulty (shaping, as in clinical neurofeedback): the calm evidence a stage needs rises after a quick
   * clear without the breathing guide and eases after a slow one, so training stays at the edge of what you can do. */
  private calmBar = 0.35;
  get calmLevel(): number { return Math.round((this.calmBar - 0.25) / 0.05) + 1; }
  private gateMats: THREE.Material[] = [];
  /** Cleared stages: seconds from entering to sailing out, and whether the breathing guide was shown. */
  stages: { realm: RealmName; title: string; culture: Culture; seconds: number; breath: boolean; level: number; t: number }[] = [];
  get stageInfo(): { title: string; ref: string; realm: RealmName; phase: "storm" | "gate"; progress: number; breathe: boolean; seconds: number; level: number } | null {
    const S = this.stage;
    return S ? { title: S.title, ref: S.ref, realm: S.realm, phase: S.phase, progress: this.calmMeter, breathe: S.breathe && S.phase === "storm", seconds: this.time - S.start, level: this.calmLevel } : null;
  }

  // ---------------------------------------------------------------- the brain helm and the lantern
  /** Brain-only steering with one control signal: the helm sweeps port, ahead, starboard, ahead (2.2 s each) and a
   * focus command takes the highlighted one (a scanning selector, as in single-switch interfaces). Port and
   * starboard swing the course 45 degrees and hold it for 25 s; keep focusing and it keeps turning that way. Ahead
   * sets full sail. A relax command (outside a stage, without a flame
   * to send) shortens sail. Near an unlit monument, focus kindles the masthead lantern; relaxing sends the flame. */
  static readonly HELM = ["port", "ahead", "starboard", "ahead"] as const;
  /** Control level (half the default focus threshold) above which the helm selector waits for the command. */
  static readonly HELM_HOLD = 0.35;
  private helmT = 0;
  private helmUntil = 0;
  private helmHeading = 0;
  /** -1 port, +1 starboard while a course you picked is being held; 0 otherwise. Holding focus keeps turning. */
  private helmDir = 0;
  /** How long a picked course holds before the pilot returns to the voyage goal (renewed while you keep focusing). */
  static readonly HELM_HOLD_S = 25;
  /** Extra turn per second while focus is held after picking port or starboard (radians). */
  static readonly HELM_TURN_RATE = 0.35;
  private sailUntil = 0;
  private sailK = 1;
  private nearUnlit: Landmark | null = null;
  private nearT = 0;
  private flight: { from: THREE.Vector3; L: Landmark; t: number } | null = null;
  /** The helm option under the selector now, or null when the helm isn't the thing focus would do. */
  get helm(): "port" | "ahead" | "starboard" | null {
    if (!this.helmLive) return null;
    return World.HELM[Math.floor(this.helmT / 2.2) % 4];
  }
  private helmLive = false;
  private playNow = false;
  /** The course you are holding, for the HUD and the arrow on the water: which way, how far the bow still has to
   * swing (degrees, signed: negative is to port), whether focus is turning it further, and seconds left. */
  get helmCourse(): { dir: -1 | 1; offDeg: number; turning: boolean; left: number } | null {
    if (!this.helmDir || this.time >= this.helmUntil) return null;
    const d = Math.atan2(Math.sin(this.helmHeading - this.heading), Math.cos(this.helmHeading - this.heading));
    return { dir: this.helmDir as -1 | 1, offDeg: Math.round(d * 180 / Math.PI), turning: this.control.command === "focus",
      left: Math.max(0, this.helmUntil - this.time) };
  }
  /** What a brain command does next near a monument: focus kindles the lantern, relax sends the flame. */
  get lantern(): { step: "kindle" | "send"; name: string } | null {
    if (this.carried) return { step: "send", name: this.carried.name };
    return this.playNow && this.nearUnlit && !this.flight && !this.stage ? { step: "kindle", name: this.nearUnlit.name } : null;
  }
  get sailTrim(): "full" | "short" | null { return this.time < this.sailUntil ? (this.sailK > 1 ? "full" : "short") : null; }

  private hazardAhead(): { g: THREE.Group; x: number; z: number; state: string } | null {
    const P = this.pos, fx = Math.cos(this.heading), fz = Math.sin(this.heading);
    for (const h of this.hazards) {
      if (h.state !== "ahead") continue;
      const dx = h.x - P.x, dz = h.z - P.z, d = Math.hypot(dx, dz);
      if (d < 48 && (dx * fx + dz * fz) / Math.max(d, 1e-6) > 0.35) return h;
    }
    return null;
  }

  /** Put a cluster of sea rocks on the course ahead (also used by tests). Returns false if no open water there. */
  spawnHazard(dist = 55): boolean {
    const T = this.terrain, P = this.pos;
    const open = (x: number, z: number) => { for (let q = 0; q < 6; q++) if (T.surface(x + Math.cos(q) * 7, z + Math.sin(q) * 7) > T.waterY + 0.05) return false; return true; };
    let x = 0, z = 0, ok = false;
    for (const dd of [dist, dist - 8, dist + 8]) for (const da of [0, 0.18, -0.18, 0.32, -0.32]) {   // somewhere ahead in open water
      if (ok) break;
      const a = this.heading + da + (Math.random() - 0.5) * 0.1;
      x = P.x + Math.cos(a) * dd; z = P.z + Math.sin(a) * dd; ok = open(x, z);
    }
    if (!ok) return false;
    if (!this.rockGeo) {
      this.rockGeo = rockGeometry();
      this.rockMat = this.makeRockMat();
    }
    const g = new THREE.Group();
    const n = 3 + Math.floor(Math.random() * 3), rocks: THREE.Matrix4[] = [];
    for (let k = 0; k < n; k++) {   // one instanced draw per cluster
      const m = new THREE.Object3D();
      const s = 1.6 + Math.random() * 1.8;
      m.scale.set(s * (0.8 + Math.random() * 0.4), s * (1.4 + Math.random() * 1.6), s * (0.8 + Math.random() * 0.4));
      m.position.set((Math.random() - 0.5) * 6, T.waterY + m.scale.y * 0.35, (Math.random() - 0.5) * 6);
      m.rotation.set(Math.random() * 0.4, Math.random() * 6.28, Math.random() * 0.4);
      m.updateMatrix(); rocks.push(m.matrix.clone());
    }
    g.add(instanced(this.rockGeo, this.rockMat!, rocks));
    g.position.set(x, 0, z);
    this.scene.add(g);
    this.hazards.push({ g, x, z, state: "ahead" });
    return true;
  }

  // ---------------------------------------------------------------- ashore: walk the islands, leave imprints
  /** Near an island with a monument, focus puts you ashore. On foot, sustained focus walks you the way you look;
   * standing still while one state holds (IMPRINT_SEC) leaves a lasting mark there (imprints.ts); calm held beside
   * a stormglass clears it. Walking back into the shallows where you landed takes you aboard again. */
  ashore = false;
  /** Offer landings at anchorages (free play; off in tests that need the helm). */
  landingOffers = true;
  private walk = { x: 0, z: 0, yaw: 0 };
  private walkY = 0;
  private landing = { x: 0, z: 0 };
  private landAt: { x: number; z: number } | null = null;
  private landT = 0;
  private offerUntil = 0;
  private offered = new Set<string>();
  private walkedFar = false;
  private walkSpeedNow = 0;
  private dwell = new Dwell();
  private clearT = 0;
  private isleSeed = -1;
  private isleTick = 0;
  /** The marks left on this world's islands. */
  isles = new Isles();
  private isleMeshes = new Map<Imprint, { g: THREE.Group; grow: number }>();
  private isleMats: { body: THREE.Material; glow: THREE.Material } | null = null;
  private isleGeo = new Map<string, ReturnType<typeof imprintGeometry>>();
  /** What a brain command does next about the shore: "land" (focus goes ashore) or "board" (you are at the landing). */
  get shoreAction(): "land" | "board" | null {
    if (this.ashore) return Math.hypot(this.walk.x - this.landing.x, this.walk.z - this.landing.z) < 8 ? "board" : null;
    return this.landAt && !this.stage && !this.nearUnlit && !this.carried && !this.flight && !this.hazardNow ? "land" : null;
  }
  /** 0-1 while standing still ashore and a mark is forming, else null. */
  get dwellProgress(): number | null { return this.ashore && this.dwell.seconds > 0.5 ? this.dwell.progress : null; }
  /** 0-1 while calm is clearing a stormglass beside you, else null. */
  get clearing(): number | null { return this.ashore && this.clearT > 0 ? Math.min(1, this.clearT / CLEAR_SEC) : null; }
  /** Whether an uncleared stormglass stands within reach. */
  get stormglassNear(): boolean { return this.ashore && !!this.isles.near(this.walk.x, this.walk.z, CLEAR_RADIUS, m => m.kind === "stormglass" && !m.cleared); }
  /** Whether you are walking ashore now. */
  get walking(): boolean { return this.ashore && this.walkSpeedNow > 0.05; }
  /** Where you stand ashore (tests). */
  get walker(): { x: number; z: number; y: number } { return { x: this.walk.x, z: this.walk.z, y: this.walkY }; }

  /** A dry, gently sloping spot near the ship to step ashore, if the ship is off an island with a monument. */
  private findLanding(maxR = 22): { x: number; z: number } | null {
    const T = this.terrain, P = this.pos, w = T.waterY;
    let best: { x: number; z: number } | null = null, bd = Infinity;
    for (let r = 6; r <= maxR; r += 4) {
      for (let k = 0; k < 16; k++) {
        const a = (k / 16) * Math.PI * 2, x = P.x + Math.cos(a) * r, z = P.z + Math.sin(a) * r, g = T.surface(x, z);
        if (g < w + 0.5 || g > w + 6) continue;
        const ix = x + Math.cos(a) * 2, iz = z + Math.sin(a) * 2;   // a step inland must be walkable too
        if (T.surface(ix, iz) < w + 0.4 || Math.abs(T.surface(ix, iz) - g) > 1.6) continue;
        if (r < bd) { bd = r; best = { x, z }; }
      }
      if (best) break;
    }
    return best;
  }

  /** Step ashore at the offered spot (or, with force, the nearest dry land: tests and the G key). */
  goAshore(force = false): boolean {
    if (this.ashore || !this.shipMode || this.stage) return false;
    let at = this.landAt;
    if (!at && force) at = this.findLanding(60) ?? this.terrain.spawn(this.pos.x, this.pos.z);
    if (!at || this.terrain.surface(at.x, at.z) <= this.terrain.waterY + 0.3) return false;
    this.ashore = true;
    this.walk = { x: at.x, z: at.z, yaw: Math.atan2(at.z - this.pos.z, at.x - this.pos.x) };   // facing inland
    this.walkY = this.terrain.surface(at.x, at.z);
    this.landing = { x: at.x, z: at.z };
    this.walkedFar = false; this.dwell.reset(); this.clearT = 0; this.landAt = null; this.offerUntil = 0;
    this.lookYaw = 0; this.lookPitch = -0.05;
    this.controls.enabled = false;
    this.camera.fov = 72; this.camera.updateProjectionMatrix();
    this.onInteract?.("ashore", { x: at.x, z: at.z, t: this.time, placed: this.isles.marks.length });
    this.onSound?.("ashore");
    return true;
  }

  /** Back aboard: the view you had at sea returns. */
  board(): boolean {
    if (!this.ashore) return false;
    this.ashore = false;
    this.dwell.reset(); this.clearT = 0;
    this.lookYaw = 0; this.lookPitch = -0.16;
    if (this.viewMode === "chase") {
      this.viewMode = "deck";   // let setViewMode restore the chase camera behind the ship
      this.setViewMode("chase");
    } else this.controls.enabled = false;
    this.onInteract?.("board", { x: this.walk.x, z: this.walk.z, t: this.time, placed: this.isles.marks.length });
    this.onSound?.("ashore");
    return true;
  }
  toggleAshore(): boolean { return this.ashore ? this.board() : this.goAshore(true); }
  /** W on a screen: walk while held (ashore only). */
  walkKey(down: boolean) { if (down && this.ashore) this.keys.add("f"); else this.keys.delete("f"); }

  private updateShore(dt: number) {
    const T = this.terrain;
    if (this.specV.seed !== this.isleSeed) this.loadIsles();
    if (this.isleTick++ % 20 === 0) this.cullIsles();
    for (const [m, e] of this.isleMeshes) if (e.grow < 1) {   // a new mark grows out of the ground
      e.grow = Math.min(1, e.grow + dt / 2.4);
      const k = 1 - Math.pow(1 - e.grow, 3);
      e.g.scale.setScalar(Math.max(0.01, k) * MARK_SCALE);
      void m;
    }
    if (!this.ashore) {
      if (this.vignetteK > 0) { this.walkSpeedNow = 0; this.updateVignette(dt); }
      this.landT -= dt;
      if (this.landT <= 0) {
        this.landT = 0.5;
        // a landing is offered once per anchorage (a monument close by, its lantern task done), for 12 s while the
        // ship heaves to; then focus goes back to the helm (G still lands, on a screen)
        const ok = this.landingOffers && this.interactive && this.gameOn && this.shipMode && this.landRisen && !this.stage && !this.paused
          && this.mode === "world" && !this.nearUnlit && !this.carried && !this.flight;
        const L = ok ? this.terrain.landmarksNear(this.pos.x, this.pos.z, 70)[0] : undefined;
        if (L && !this.offered.has(L.key) && this.findLanding()) { this.offered.add(L.key); this.offerUntil = this.time + 12; }
        this.landAt = ok && this.time < this.offerUntil ? this.findLanding() : null;
      }
      return;
    }
    // on foot: sustained focus walks you where you look (W walks too, for a screen without a headset)
    const c = this.control, drive = c.command === "focus" ? 0.55 + 0.45 * clamp(Math.abs(c.level) / 1.5, 0, 1) : 0;
    const key = this.keys.has("f") ? 1 : this.keys.has("b") ? -0.6 : 0;
    const sp = 2.4 * (key !== 0 ? key : drive);
    const d = new THREE.Vector3();
    this.camera.getWorldDirection(d);
    let dx = d.x, dz = d.z;
    const n = Math.hypot(dx, dz);
    if (n < 0.2) { dx = Math.cos(this.walk.yaw); dz = Math.sin(this.walk.yaw); } else { dx /= n; dz /= n; }
    let moved = 0;
    if (sp !== 0) {
      const step = Math.abs(sp * dt), g0 = T.surface(this.walk.x, this.walk.z);
      const stuck = this.solidAt(this.walk.x, this.walk.z);   // landed inside a trunk's margin: let the walker out
      const free = (x: number, z: number) => {
        const g1 = T.surface(x, z);
        return g1 > T.waterY + 0.12 && g1 - g0 <= 1.0 * step + 0.05 && (stuck || !this.solidAt(x, z));
      };
      const nx = this.walk.x + dx * sp * dt, nz = this.walk.z + dz * sp * dt;
      if (T.surface(nx, nz) <= T.waterY + 0.12 && this.walkedFar && Math.hypot(nx - this.landing.x, nz - this.landing.z) < 8) { this.board(); return; }   // into the shallows at the landing: aboard
      // blocked straight ahead (a trunk, a stone, a cliff): slide along it instead of stopping dead
      if (free(nx, nz)) { this.walk.x = nx; this.walk.z = nz; moved = step; }
      else if (Math.abs(dx) > 0.2 && free(nx, this.walk.z)) { this.walk.x = nx; moved = Math.abs(dx) * step; }
      else if (Math.abs(dz) > 0.2 && free(this.walk.x, nz)) { this.walk.z = nz; moved = Math.abs(dz) * step; }
    }
    this.walkSpeedNow = moved / Math.max(dt, 1e-6);
    this.updateVignette(dt);
    if (Math.hypot(this.walk.x - this.landing.x, this.walk.z - this.landing.z) > 12) this.walkedFar = true;
    const g = T.surface(this.walk.x, this.walk.z);
    this.walkY += (g - this.walkY) * Math.min(1, dt * 8);
    // standing still: calm beside a stormglass clears it; otherwise the held state leaves a mark
    const still = moved === 0 && drive === 0 && key === 0 && !this.paused;
    const v = this.cur.v, a = this.cur.a;
    const sg = still ? this.isles.near(this.walk.x, this.walk.z, CLEAR_RADIUS, m => m.kind === "stormglass" && !m.cleared) : null;
    if (sg) {
      this.dwell.reset();
      this.clearT = isCalm(v, a) ? this.clearT + dt : Math.max(0, this.clearT - dt);
      if (this.clearT >= CLEAR_SEC) {
        this.clearT = 0; sg.cleared = true;
        this.removeIsleMesh(sg); this.addIsleMesh(sg, true); this.saveIsles();
        this.onInteract?.("clearglass", { x: sg.x, z: sg.z, t: this.time, placed: this.isles.counts().cleared });
        this.onSound?.("cleared");
      }
      return;
    }
    this.clearT = 0;
    const k = this.dwell.feed(dt, still, v, a);
    if (k) this.imprint(k);
  }

  /** Fades the comfort vignette in while walking in a headset (up to 0.6 opacity) and out when you stop. */
  private updateVignette(dt: number) {
    const vg = this.vignette;
    if (!vg) return;
    const want = this.inVR && this.ashore ? Math.min(1, this.walkSpeedNow / 2.4) : 0;
    this.vignetteK += (want - this.vignetteK) * Math.min(1, dt * 4);
    (vg.material as THREE.MeshBasicMaterial).opacity = 0.6 * this.vignetteK;
    vg.visible = this.vignetteK > 0.01;
  }

  /** Whether a walker of radius r at (x, z) would stand inside a trunk, stone or ruin (from the chunks around it). */
  private solidAt(x: number, z: number, r = 0.25): boolean {
    const cx = Math.floor(x / CHUNK), cz = Math.floor(z / CHUNK);
    for (let dz = -1; dz <= 1; dz++) for (let dx = -1; dx <= 1; dx++) {
      const c = this.chunks.get(`${cx + dx},${cz + dz}`);
      if (!c) continue;
      const S = c.solids;
      for (let k = 0; k < S.length; k += 3) {
        const ex = S[k] - x, ez = S[k + 1] - z, rr = S[k + 2] + r;
        if (ex * ex + ez * ez < rr * rr) return true;
      }
    }
    return false;
  }

  /** Leave a mark of this kind a couple of steps ahead of where you stand. Returns it, or null (too close to another,
   * or the spot is water). Also the test hook. */
  imprint(kind: ImprintKind): Imprint | null {
    if (!this.ashore) return null;
    const d = new THREE.Vector3();
    this.camera.getWorldDirection(d);
    const n = Math.hypot(d.x, d.z) || 1;
    const x = this.walk.x + (d.x / n) * 2.4, z = this.walk.z + (d.z / n) * 2.4;
    if (this.terrain.surface(x, z) <= this.terrain.waterY + 0.3) return null;
    const m = this.isles.add(x, z, kind, Date.now());
    if (!m) return null;
    this.addIsleMesh(m, true);
    this.saveIsles();
    this.onInteract?.("imprint", { x, z, t: this.time, placed: this.isles.marks.length });
    this.onSound?.("imprint");
    return m;
  }

  private addIsleMesh(m: Imprint, grow: boolean) {
    if (!this.ok) return;
    if (!this.isleMats) this.isleMats = {
      body: new THREE.MeshLambertMaterial({ vertexColors: true, flatShading: true }),
      glow: glow(new THREE.MeshBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.95, depthWrite: false, blending: THREE.AdditiveBlending }), 2.2),
    };
    const gk = `${m.kind}|${m.cleared}`;
    let G = this.isleGeo.get(gk);
    if (!G) { G = imprintGeometry(m.kind, m.cleared); this.isleGeo.set(gk, G); }
    const g = new THREE.Group();
    g.add(new THREE.Mesh(G.body, this.isleMats.body), new THREE.Mesh(G.glow, this.isleMats.glow));
    g.position.set(m.x, this.terrain.surface(m.x, m.z) - 0.05, m.z);
    g.rotation.y = (Math.abs(Math.sin(m.x * 12.9898 + m.z * 78.233)) * 43758.5453) % (Math.PI * 2);   // each faces its own way
    g.scale.setScalar(grow ? 0.01 : MARK_SCALE);
    this.scene.add(g);
    this.isleMeshes.set(m, { g, grow: grow ? 0 : 1 });
  }
  private removeIsleMesh(m: Imprint) {
    const e = this.isleMeshes.get(m);
    if (e) { this.scene.remove(e.g); this.isleMeshes.delete(m); }
  }
  /** Marks are drawn only near you and once the land has risen (distant land sinks below the horizon in the shader). */
  private cullIsles() {
    const eye = this.ashore ? this.walk : this.pos, R = Math.min(140, (this.U.uFar.value as number) * 0.55), up = this.landRisen;
    for (const [m, e] of this.isleMeshes) e.g.visible = up && Math.hypot(m.x - eye.x, m.z - eye.z) < R;
  }
  /** Read this world's marks (one store per seed) and draw them. */
  loadIsles() {
    for (const m of [...this.isleMeshes.keys()]) this.removeIsleMesh(m);
    this.isleSeed = this.specV.seed;
    let raw: unknown = [];
    try { raw = JSON.parse(localStorage.getItem(`emotif.isles.v1.${this.isleSeed}`) ?? "[]"); } catch { raw = []; }
    this.isles = new Isles(parseImprints(raw));
    for (const m of this.isles.marks) this.addIsleMesh(m, false);
    this.cullIsles();
  }
  private saveIsles() {
    try {
      localStorage.setItem(`emotif.isles.v1.${this.isleSeed}`, JSON.stringify(this.isles.marks));
      localStorage.setItem("emotif.isles.home", JSON.stringify({ seed: this.isleSeed, n: this.isles.marks.length }));
    } catch { /* storage full or blocked: the marks last this session */ }
  }
  /** The world that holds your marks, if any: its seed and how many marks it has. */
  static homeIsles(): { seed: number; n: number } | null {
    try {
      const h = JSON.parse(localStorage.getItem("emotif.isles.home") ?? "null") as { seed?: unknown; n?: unknown } | null;
      const seed = Number(h?.seed), n = Number(h?.n);
      return Number.isInteger(seed) && seed >= 0 && seed < 1e9 && Number.isFinite(n) && n > 0 ? { seed, n } : null;
    } catch { return null; }
  }

  private updateProps(dt: number, motion: number) {
    const P = this.pos, cmd = this.control.command, edge = cmd !== this.lastCmd;
    this.lastCmd = cmd;
    this.relaxCool = Math.max(0, this.relaxCool - dt);
    this.slowT = Math.max(0, this.slowT - dt);
    const play = this.interactive && this.gameOn && this.shipMode && this.landRisen && !this.ashore;
    // rocks on the course
    if (play && this.explore && this.time > this.nextHazardAt && !this.hazards.some(h => h.state === "ahead")) {
      this.nextHazardAt = this.time + (this.spawnHazard() ? 22 + Math.random() * 16 : 3);
    }
    const ahead = play ? this.hazardAhead() : null;
    // what a command does depends on the moment: rocks first, then the lantern, then the helm
    this.nearT -= dt;
    if (this.nearT <= 0) {
      this.nearT = 0.3;
      this.nearUnlit = play ? this.terrain.landmarksNear(P.x, P.z, 75).filter(L => !this.lit.has(L.key))
        .sort((a, b) => Math.hypot(a.x - P.x, a.z - P.z) - Math.hypot(b.x - P.x, b.z - P.z))[0] ?? null : null;
    }
    if (!play) { this.carried = null; this.flight = null; }
    this.playNow = play;
    const gateOn = this.stage?.phase === "gate";
    this.helmLive = play && !ahead && !this.carried && !this.flight && !this.nearUnlit && !gateOn && !this.landAt;
    // the highlighted course holds still while focus is building toward a command (the decoder needs about a
    // second of focus before it fires), so focus takes the course the wearer was looking at, not the next one
    const building = this.control.command !== "focus" && this.control.command !== "relax" && this.control.level > World.HELM_HOLD;
    if (this.helmLive) { if (!building) this.helmT += dt * motion; } else this.helmT = 0;
    if (cmd === "focus" && edge && play) {
      if (ahead) {                                           // focus: steer clear
        ahead.state = "dodged";
        this.dodges++;
        this.onInteract?.("dodge", { x: ahead.x, z: ahead.z, t: this.time, placed: this.dodges });
      } else if (this.nearUnlit && !this.carried && !this.flight && !this.stage) {   // focus: kindle the masthead lantern
        this.carried = this.nearUnlit;
        this.onInteract?.("lift", { x: P.x, z: P.z, t: this.time, placed: this.lit.size });
      } else if (this.landAt && !this.stage) {               // focus: go ashore
        this.goAshore();
      } else if (this.helmLive) {
        const opt = World.HELM[Math.floor(this.helmT / 2.2) % 4];
        if (opt === "ahead") { this.sailK = 1.6; this.sailUntil = this.time + 8; }
        else {   // heading grows to starboard
          this.helmDir = opt === "port" ? -1 : 1;
          this.helmHeading = this.heading + this.helmDir * 0.8;
          this.helmUntil = this.time + World.HELM_HOLD_S;
        }
        if (opt === "ahead") this.helmDir = 0;
        this.helmT = 0;
        this.onInteract?.("helm", { x: P.x, z: P.z, t: this.time, placed: opt === "port" ? -1 : opt === "starboard" ? 1 : 0 });
      }
    }
    // keep focusing after taking port or starboard and the course keeps swinging that way, so you can feel focus
    // steering the ship; letting go holds the course you reached until the hold runs out
    if (this.helmDir && this.time < this.helmUntil && cmd === "focus" && !edge && play && !ahead) {
      this.helmHeading += this.helmDir * World.HELM_TURN_RATE * dt * motion;
      this.helmUntil = Math.max(this.helmUntil, this.time + World.HELM_HOLD_S);
    }
    if (this.helmDir && this.time >= this.helmUntil) this.helmDir = 0;
    // a calm mind sees the rocks in time and the pilot steers round them; a stressed one needs to focus
    const calmness = clamp(0.5 + 0.6 * this.cur.v - 0.5 * Math.max(0, this.cur.a), 0, 1);
    if (ahead && ahead.state === "ahead" && Math.hypot(ahead.x - P.x, ahead.z - P.z) < 30 && calmness > 0.55) {
      ahead.state = "dodged"; this.calmDodges++;
    }
    for (let i = this.hazards.length - 1; i >= 0; i--) {
      const h = this.hazards[i], d = Math.hypot(h.x - P.x, h.z - P.z);
      if (h.state === "ahead" && d < 7.5) {                  // too late: the hull scrapes the rocks
        h.state = "hit"; this.hits++; this.slowT = 2.2;
        this.onInteract?.("hit", { x: h.x, z: h.z, t: this.time, placed: this.hits });
      }
      const behind = (h.x - P.x) * Math.cos(this.heading) + (h.z - P.z) * Math.sin(this.heading) < -10;
      if ((h.state !== "ahead" && behind && d > 30) || d > 160 || !play) {
        this.scene.remove(h.g); this.disposeGroup(h.g); this.hazards.splice(i, 1);
      }
    }
    this.aim = null;
    this.ring.visible = !!ahead;
    if (ahead) {
      this.ring.position.set(ahead.x, this.terrain.waterY + 0.3, ahead.z);
      this.ring.rotation.set(-Math.PI / 2, 0, 0);
      const s = 5 + 0.4 * Math.sin(this.time * 4 * motion);
      this.ring.scale.set(s, s, s);
      (this.ring.material as THREE.MeshBasicMaterial).color.set("#ffd27a");
    }
    this.hazardNow = ahead;
    // the lantern: relaxing sends the kindled flame across to the monument's beacon
    if (cmd === "relax" && edge && play && this.carried && !this.flight && !this.stage) {
      this.flight = { from: this.orb.position.clone(), L: this.carried, t: 0 };
      this.carried = null;
    }
    if (this.flight) {
      const f = this.flight, to = this.beaconAt(f.L);
      f.t += dt / 1.6;
      const k = Math.min(1, f.t), e = k * k * (3 - 2 * k);
      this.spark.visible = true;
      this.spark.position.lerpVectors(f.from, to, e);
      this.spark.position.y += Math.sin(Math.PI * k) * 14;
      if (k >= 1) {
        this.spark.visible = false; this.flight = null;
        if (!this.lit.has(f.L.key)) this.lightBeacon(f.L);
        this.onInteract?.("place", { x: f.L.x, z: f.L.z, t: this.time, placed: this.lit.size });
      }
    }
    // regulation: an unpleasant realm is a stage the decoder can't leave; sustained calm fills the meter
    const neg = this.realmName === "stress" || this.realmName === "anxiety" || this.realmName === "anger" || this.realmName === "low_mood";
    if (this.stage && (!play || !this.gameOn)) this.endStage(false);
    // a stage starts once the realm is in full and the decoded state still agrees for 2 s (not on a passing blip)
    const agrees = neg && this.realmW >= 0.99 && (this.realmHeld || (this.statesLive ? this.brainState === this.realmName
      : realmFromVA(this.cur.v, this.cur.a) === this.realmName));
    this.stageArm = agrees && play && !this.stage ? this.stageArm + dt : 0;
    if (!this.stage && play && neg && this.realmName && this.stageArm >= 2) {
      const list = MYTHS[this.realmName], M = this.myth && list.includes(this.myth) ? this.myth : list[0];
      this.stage = { realm: this.realmName, title: M.title, culture: M.culture, ref: M.ref, start: this.time, phase: "storm",
        gate: null, gx: 0, gz: 0, gateAt: 0, breathe: false, breathed: false };
      this.regFrom = this.realmName; this.calmMeter = 0;
      this.onInteract?.("stage", { x: P.x, z: P.z, t: this.time, placed: this.stages.length });
    }
    const S = this.stage;
    if (S && S.phase === "storm") {
      // calm evidence: the personal-state model's P(calm) when one is decoding, else the affect estimate
      const calmness = this.statesLive && this.calmP !== null ? this.calmP : clamp(0.5 + 0.6 * this.cur.v - 0.5 * Math.max(0, this.cur.a), 0, 1);
      this.calmMeter = clamp(this.calmMeter + dt * 0.09 * (calmness - this.calmBar), 0, 1);
      if (cmd === "relax" && edge && this.relaxCool === 0) {   // relaxing (alpha up) helps at once
        this.calmMeter = Math.min(1, this.calmMeter + 0.12); this.relaxCool = 3;
        this.onInteract?.("calm", { x: P.x, z: P.z, t: this.time, placed: Math.round(this.calmMeter * 100) });
      }
      if (!S.breathe && this.time - S.start > 25 && this.calmMeter < 0.6) { S.breathe = true; S.breathed = true; }
      if (this.calmMeter >= 1) this.openGate(S);
    } else if (S && S.phase === "gate") {
      this.calmMeter = 1;
      const d = Math.hypot(S.gx - P.x, S.gz - P.z);
      const beam = S.gate?.getObjectByName("gate-beam");
      if (beam) beam.rotation.y += dt * 0.6;
      if (d < 11 || this.time - S.gateAt > 45) this.endStage(true);
    } else if (cmd === "relax" && edge && play && !this.carried && !this.flight && this.helmLive) {   // shorten sail
      this.sailK = 0.45; this.sailUntil = this.time + 6;
      this.onInteract?.("sail", { x: P.x, z: P.z, t: this.time, placed: 0 });
    }
    // lit beacons pulse gently
    for (const b of this.beacons2.values()) {
      (b.material as THREE.SpriteMaterial).opacity = 0.75 + 0.15 * Math.sin(this.time * 1.7 * motion + b.position.x);
      b.visible = Math.hypot(b.position.x - P.x, b.position.z - P.z) < 420;
    }
  }
  private hazardNow: { x: number; z: number } | null = null;

  private ensureGateMats() {
    if (!this.gateMats.length) this.gateMats = [
      new THREE.MeshLambertMaterial({ color: 0xcfc6b4 }),
      glow(new THREE.MeshBasicMaterial({ color: 0xffd58a, transparent: true, opacity: 0.22, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide }), 2),
    ];
  }

  /** On deck the arrow keys turn your head (the ship is steered by the brain). True when the key was used. */
  lookKey(code: string, down: boolean): boolean {
    if (!code.startsWith("Arrow")) return false;
    const k = "look" + code.slice(5);
    if (!down) { this.keys.delete(k); return this.deckView; }   // always released, so a view change can't leave it held
    if (!this.deckView) return false;
    this.keys.add(k); this.lastInteract = this.time;
    return true;
  }
  /** The landmark under a screen point (within 56 px of its beacon, nearest first), or null. */
  pickLandmark(clientX: number, clientY: number): Landmark | null {
    const r = this.renderer.domElement.getBoundingClientRect(), P = this.pos, v = new THREE.Vector3();
    this.camera.updateMatrixWorld();
    let best: Landmark | null = null, bestD = 56;
    for (const L of this.terrain.landmarksNear(P.x, P.z, 260)) {
      v.set(L.beacon[0], L.beacon[1] - 1.5 - (1 - this.U.uEmerge.value) * 48, L.beacon[2]).project(this.camera);
      if (v.z > 1 || v.z < -1) continue;   // behind the camera or past the far plane
      const sx = r.left + (v.x + 1) / 2 * r.width, sy = r.top + (1 - v.y) / 2 * r.height;
      const d = Math.hypot(sx - clientX, sy - clientY);
      if (d < bestD) { bestD = d; best = L; }
    }
    return best;
  }
  /** Facts for a landmark's card. */
  landmarkCard(L: Landmark): { name: string; culture: string; text: string; ref: string; lit: boolean } {
    const info = LANDMARK_INFO[L.kind];
    return { name: L.name, culture: L.culture, text: info.text, ref: info.ref, lit: this.lit.has(L.key) };
  }
  /** A tap on the world: the landmark there, or null (tapped elsewhere). */
  onPick: ((L: Landmark | null) => void) | null = null;
  private toastStory: Landmark | null = null;
  private hoverTick = 0;

  /** Compile every material the voyage can show later (ship parts, rocks, gates, sea life, leaf cards) while the
   * world loads: a shader program compiled the first time it comes into view stalls that frame by 50-200 ms. */
  private warmUp() {
    if (!this.rockGeo) { this.rockGeo = rockGeometry(); this.rockMat = this.makeRockMat(); }
    this.ensureGateMats();
    const box = new THREE.BoxGeometry(0.01, 0.01, 0.01), tmp = new THREE.Group();
    tmp.add(new THREE.Mesh(this.rockGeo, this.rockMat!), ...this.gateMats.map(m => new THREE.Mesh(box, m)),
      new THREE.Mesh(box, this.chunkMat), new THREE.Mesh(box, this.leafMat),
      // sea rocks and gate pillars are drawn instanced (graphics.ts): their instanced programs too
      instanced(this.rockGeo, this.rockMat!, [new THREE.Matrix4()]), instanced(box, this.gateMats[0], [new THREE.Matrix4()]));
    this.scene.add(tmp);
    const hidden: THREE.Object3D[] = [];
    this.scene.traverse(o => { if (!o.visible) { hidden.push(o); o.visible = true; } });
    // three keys programs on the output colour space: the screen (plain render) is sRGB, the HDR scene and
    // reflection targets are linear. The variant the first frames use compiles now; the other one, needed only
    // if the governor or performance mode switches the post pass, compiles in parallel where the GPU allows it
    const r = this.renderer, G = this.gfx, postFirst = !!G && G.features().post;
    try {
      if (postFirst) G!.withLinearTarget(() => r.compile(this.scene, this.camera));
      else r.compile(this.scene, this.camera);
      const other = () => { r.compileAsync(this.scene, this.camera).catch(() => { /* compiled on first use */ }); };
      if (postFirst) other();
      else if (G && G.deviceTier !== "low") G.withLinearTarget(other);
    }
    catch { /* a context that can't compile up front still compiles on first draw */ }
    finally { for (const o of hidden) o.visible = false; this.scene.remove(tmp); tmp.traverse(o => { if (o instanceof THREE.InstancedMesh) o.dispose(); }); box.dispose(); }
  }

  /** Frees what a removed rock cluster or gate owns: instance buffers, and geometry not shared with others. */
  private disposeGroup(g: THREE.Object3D) {
    g.traverse(o => {
      if (o instanceof THREE.InstancedMesh) o.dispose();
      if (o instanceof THREE.Mesh && o.geometry !== this.rockGeo) o.geometry.dispose();
    });
  }

  /** The stage's way out: a pair of stone pillars and a column of light in open water ahead. */
  private openGate(S: Stage) {
    const T = this.terrain, P = this.pos;
    const open = (x: number, z: number) => { for (let q = 0; q < 8; q++) if (T.height(x + Math.cos(q * 0.785) * 10, z + Math.sin(q * 0.785) * 10) > T.waterY - 1.6) return false; return true; };
    let gx = 0, gz = 0, ok = false;
    for (const dd of [70, 55, 90, 40]) for (const da of [0, 0.3, -0.3, 0.6, -0.6, 1, -1]) {
      if (ok) break;
      gx = P.x + Math.cos(this.heading + da) * dd; gz = P.z + Math.sin(this.heading + da) * dd; ok = open(gx, gz);
    }
    S.phase = "gate"; S.gateAt = this.time; S.breathe = false;
    if (!ok) { this.endStage(true); return; }
    this.ensureGateMats();
    const [stone, light] = this.gateMats, g = new THREE.Group(), y = T.waterY;
    const a = Math.atan2(gz - P.z, gx - P.x);
    g.add(instanced(new THREE.CylinderGeometry(0.9, 1.2, 16, 10), stone, [-1, 1].map(sw => trs({ x: -Math.sin(a) * sw * 7, y: y + 6, z: Math.cos(a) * sw * 7 }))));
    const beam = new THREE.Mesh(new THREE.CylinderGeometry(5.5, 5.5, 70, 20, 1, true), light);
    beam.name = "gate-beam";   // it turns slowly (updateStage); found by name, as the instanced pillars changed the children
    beam.position.y = y + 30;
    g.add(beam);
    const lintel = new THREE.Mesh(new THREE.BoxGeometry(2.2, 1.4, 17), stone);
    lintel.position.y = y + 14.6; lintel.rotation.y = -a;   // its long (z) axis spans the two pillars
    g.add(lintel);
    g.position.set(gx, 0, gz);
    this.scene.add(g);
    S.gate = g; S.gx = gx; S.gz = gz;
    this.showToast("The way is open", this.stages.length + 1, S.title, "Sail through the gate");
    this.onInteract?.("gate", { x: P.x, z: P.z, t: this.time, placed: this.stages.length });
  }

  /** Leave the stage: sailed through the gate (cleared) or abandoned (a study protocol started, a new world). */
  private endStage(cleared: boolean) {
    const S = this.stage;
    if (!S) return;
    if (S.gate) { this.scene.remove(S.gate); this.disposeGroup(S.gate); }
    this.stage = null; this.regFrom = null;
    if (!cleared) { this.calmMeter = 0; return; }
    const P = this.pos, secs = Math.round(this.time - S.start);
    this.stages.push({ realm: S.realm, title: S.title, culture: S.culture, seconds: secs, breath: S.breathed, level: this.calmLevel, t: this.time });
    if (secs < 40 && !S.breathed) this.calmBar = Math.min(0.55, this.calmBar + 0.05);
    else if (secs > 90 || S.breathed) this.calmBar = Math.max(0.25, this.calmBar - 0.05);
    this.recoveries.push({ realm: S.realm, seconds: secs, t: this.time });
    this.calmMeter = 0;
    const near = this.terrain.landmarksNear(P.x, P.z, 160).filter(L => !this.lit.has(L.key))
      .sort((a, b) => Math.hypot(a.x - P.x, a.z - P.z) - Math.hypot(b.x - P.x, b.z - P.z))[0];
    if (near) this.lightBeacon(near, false);
    this.showToast(`${S.title} cleared`, this.stages.length, `Stage ${this.stages.length} cleared`, `Regulated in ${secs} s`);
    this.onInteract?.("cleared", { x: P.x, z: P.z, t: this.time, placed: secs });
    if (!this.realmHeld) {   // a calm haven follows, whatever the decoder says for the next 12 s
      const list = MYTHS.calm;
      this.realmName = "calm"; this.myth = list[Math.floor(Math.random() * list.length)];
      this.realmPending = "calm"; this.realmPendingFor = 0; this.havenUntil = this.time + 12;
      this.chapters.push({ realm: "calm", title: this.myth.title, t: this.time });
      this.onChapter?.("calm", this.myth.title, this.myth.line);
    }
  }

  private lightBeacon(L: Landmark, toast = true) {
    this.lit.add(L.key);
    const sp = new THREE.Sprite(glow(new THREE.SpriteMaterial({ map: this.dotTex, color: new THREE.Color("#ffb347"), transparent: true, opacity: 0.85, depthWrite: false, blending: THREE.AdditiveBlending }), 2.2));
    sp.position.copy(this.beaconAt(L));
    sp.scale.set(16, 16, 1);
    this.scene.add(sp);
    this.beacons2.set(L.key, sp);
    if (toast) this.showToast(L.name, this.lit.size, "Beacon lit", `${this.lit.size} burning`);
  }

  /** Put out every beacon (a new session or a new world). */
  clearProps() {
    for (const b of this.beacons2.values()) { this.scene.remove(b); b.material.dispose(); }
    this.beacons2.clear(); this.lit.clear();
    this.carried = null; this.aim = null;
    for (const h of this.hazards) { this.scene.remove(h.g); this.disposeGroup(h.g); }
    this.hazards = []; this.dodges = 0; this.hits = 0; this.recoveries = []; this.regFrom = null; this.calmMeter = 0;
    if (this.stage) this.endStage(false);
    this.stages = []; this.havenUntil = 0; this.calmBar = 0.35; this.flight = null; this.helmUntil = 0; this.helmDir = 0; this.sailUntil = 0;
    if (this.spark) this.spark.visible = false;
  }

  // ---------------------------------------------------------------- realms: the six states retell the voyage
  private updateRealm(dt: number) {
    if (this.realmHeld) return;
    if (this.stage || this.time < this.havenUntil) {   // a stage holds until it is cleared; the haven holds 12 s
      this.realmPending = this.realmName; this.realmPendingFor = 0;
      if (this.realmName) this.realmW = Math.min(1, this.realmW + dt * 0.25);
      return;
    }
    const want = (this.statesLive ? (this.brainState && REALMS[this.brainState as RealmName] ? this.brainState : this.realmPending)
      : realmFromVA(this.cur.v, this.cur.a)) as RealmName | null;
    if (want !== this.realmPending) { this.realmPending = want; this.realmPendingFor = 0; }
    this.realmPendingFor += dt;
    if (this.realmPendingFor > 3 && want !== this.realmName) {          // a state must hold 3 s to change the chapter
      if (this.realmW > 0.02 && this.realmName) this.realmW = Math.max(0, this.realmW - dt * 0.35);
      else {
        this.realmName = want;
        const list = want ? MYTHS[want] : [];
        this.myth = want ? list[Math.floor(Math.random() * list.length)] : null;   // a new sea each time
        if (want && this.myth) {
          const R = this.myth;
          this.chapters.push({ realm: want, title: R.title, t: this.time });
          this.showToast(R.title, this.chapters.length, `${REALM_LABEL[want]} · chapter ${this.chapters.length}`, R.ref);
          this.onChapter?.(want, R.title, R.line);
        }
      }
    } else if (this.realmName) this.realmW = Math.min(1, this.realmW + dt * 0.25);   // slow fade: no flashes
  }
  /** Open sea: while the resting baseline is recorded the ship sails an empty ocean; when it ends, the world
   * grown from that baseline rises out of the sea. */
  setOpenSea(on: boolean) { this.openSea = on; }
  private openSea = false;
  get landRisen(): boolean { return (this.U.uEmerge.value as number) >= 1; }

  /** Hold a realm and one of its myths regardless of the decoder (demos, tests, filming); null releases it. */
  holdRealm(name: RealmName | null, myth = 0) {
    this.realmHeld = !!name;
    if (!name) return;
    const list = MYTHS[name];
    this.realmName = name; this.myth = list[((myth % list.length) + list.length) % list.length]; this.realmW = 1;
  }
  private realmHeld = false;

  /** The realm (one of the six states) the voyage is in now, and how fully. */
  get realm(): { name: RealmName | null; title: string; line: string; weight: number } {
    const R = this.realmName ? (this.myth ?? REALMS[this.realmName]) : null;
    return { name: this.realmName, title: R?.title ?? "The open sea", line: R?.line ?? "", weight: this.realmW };
  }
  get chapterLog(): { realm: RealmName; title: string; t: number }[] { return this.chapters.slice(); }
  /** Seconds the world has run (the clock chapters and stages are timed on). */
  get clock(): number { return this.time; }

  // ---------------------------------------------------------------- chart (minimap)
  private drawMap() {
    const c = this.mapCanvas, g = c?.getContext("2d");
    if (!c || !g || !this.terrain) return;
    const T = this.terrain, P = this.pos, S = MAP_SPAN, W = c.width;
    // re-chart the land around the ship a few rows at a time (one full chart in one frame would stutter)
    if (!this.mapJob && (!this.mapLand || Math.hypot(P.x - this.mapCx, P.z - this.mapCz) > S * 0.22)) {
      const N = 72;
      this.mapJob = { cx: Math.round(P.x / 24) * 24, cz: Math.round(P.z / 24) * 24, row: 0, img: new ImageData(N, N) };
    }
    const job = this.mapJob;
    if (job) {
      const N = 72, sea = new THREE.Color(this.specV.palette.water), land = new THREE.Color(this.specV.palette.high), sand = new THREE.Color("#e6d6a4"), col = new THREE.Color();
      for (const end = Math.min(N, job.row + (this.mapLand ? 6 : N)); job.row < end; job.row++) {
        const j = job.row;
        for (let i = 0; i < N; i++) {
          const x = job.cx + (i / N - 0.5) * S * 1.5, z = job.cz + (j / N - 0.5) * S * 1.5;
          const hgt = T.height(x, z), k = (j * N + i) * 4;
          if (hgt <= T.waterY + 0.02) col.copy(sea).multiplyScalar(0.75 + 0.25 * clamp(1 + hgt / 8, 0, 1));
          else if (hgt < 1.2) col.copy(sand);
          else col.copy(land).multiplyScalar(0.8 + 0.5 * clamp(hgt / Math.max(2, this.specV.terrain.height), 0, 1));
          job.img.data[k] = col.r * 255; job.img.data[k + 1] = col.g * 255; job.img.data[k + 2] = col.b * 255; job.img.data[k + 3] = 255;
        }
      }
      if (job.row >= N) {
        const off = this.mapLand ?? document.createElement("canvas");
        off.width = off.height = N;
        off.getContext("2d")!.putImageData(job.img, 0, 0);
        this.mapLand = off; this.mapCx = job.cx; this.mapCz = job.cz; this.mapJob = null;
      }
    }
    if (!this.mapLand) return;
    const px = (x: number) => W / 2 + (x - P.x) / S * W, pz = (z: number) => W / 2 + (z - P.z) / S * W;
    g.save();
    g.clearRect(0, 0, W, W);
    g.beginPath(); g.arc(W / 2, W / 2, W / 2 - 2, 0, Math.PI * 2); g.clip();
    g.imageSmoothingEnabled = true;
    const span = S * 1.5;
    g.drawImage(this.mapLand, px(this.mapCx - span / 2), pz(this.mapCz - span / 2), span / S * W, span / S * W);
    // course to the next landmark
    const goal = this.goal;
    if (goal) {
      g.setLineDash([4, 4]); g.strokeStyle = "rgba(255,255,255,0.9)"; g.lineWidth = 1.5;
      g.beginPath(); g.moveTo(W / 2, W / 2); g.lineTo(px(goal.x), pz(goal.z)); g.stroke(); g.setLineDash([]);
    }
    for (const L of T.landmarksNear(P.x, P.z, S * 0.75)) {
      const x = px(L.x), z = pz(L.z), on = this.lit.has(L.key), seen = this.found.has(L.key);
      g.beginPath(); g.arc(x, z, on ? 5 : 4, 0, Math.PI * 2);
      g.fillStyle = on ? "#ffb347" : seen ? "#ffffff" : "rgba(255,255,255,0.45)";
      g.fill(); g.lineWidth = 1.5; g.strokeStyle = "#1b2430"; g.stroke();
      if (goal && L.key === goal.key) { g.beginPath(); g.arc(x, z, 8, 0, Math.PI * 2); g.strokeStyle = "#ffffff"; g.stroke(); }
    }
    // the ship (or explorer): an arrow along the heading
    g.translate(W / 2, W / 2); g.rotate(this.heading);
    g.beginPath(); g.moveTo(9, 0); g.lineTo(-6, -5); g.lineTo(-3, 0); g.lineTo(-6, 5); g.closePath();
    g.fillStyle = "#ffd58a"; g.fill(); g.strokeStyle = "#1b2430"; g.lineWidth = 1.5; g.stroke();
    g.restore();
    g.beginPath(); g.arc(W / 2, W / 2, W / 2 - 2, 0, Math.PI * 2); g.lineWidth = 3; g.strokeStyle = "rgba(255,255,255,0.85)"; g.stroke();
    g.fillStyle = "#ffffff"; g.font = "600 11px system-ui, sans-serif"; g.textAlign = "center"; g.fillText("N", W / 2, 13);
  }

  pushStrata(v: number, a: number) {
    if (!this.ok) return;
    const i = this.beaconCount % this.beaconMax;
    // the wake of the voyage: small floating lights, coloured by mood, larger when energy was higher
    const k = 0.45 + 0.6 * (clamp(a, -1, 1) + 1) / 2;
    const gy = this.terrain.surface(this.pos.x, this.pos.z);
    this.dummy.position.set(this.pos.x, gy + 0.06, this.pos.z);
    this.dummy.scale.set(k, 0.3 * k, k);   // a flat glowing disc riding the water
    this.dummy.updateMatrix();
    this.beacons.setMatrixAt(i, this.dummy.matrix);
    this.beacons.setColorAt(i, paletteAt(v, a)[4]);
    this.beaconCount++;
    this.beacons.count = Math.min(this.beaconCount, this.beaconMax);
    this.beacons.instanceMatrix.needsUpdate = true;
    if (this.beacons.instanceColor) this.beacons.instanceColor.needsUpdate = true;
  }
  clearStrata() { this.beaconCount = 0; if (this.beacons) this.beacons.count = 0; }

  // ---------------------------------------------------------------- arm scene
  private buildArmScene() {
    const sc = this.armScene;
    sc.background = new THREE.Color("#d9dee2");
    sc.fog = new THREE.Fog("#d9dee2", 120, 320);
    sc.add(new THREE.HemisphereLight(0xffffff, 0x8a8f94, 1.1));
    const sun = new THREE.DirectionalLight(0xffffff, 1.3);
    sun.position.set(60, 120, 40);
    sc.add(sun);
    const grid = new THREE.GridHelper(400, 80, 0xa9b0b6, 0xc3c9ce);
    sc.add(grid);
    this.moodDisc = new THREE.Mesh(new THREE.CircleGeometry(34, 64), new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.35 }));
    this.moodDisc.rotation.x = -Math.PI / 2;
    this.moodDisc.position.y = 0.02;
    sc.add(this.moodDisc);
    const pedestal = new THREE.Mesh(new THREE.CylinderGeometry(20, 22, PEDESTAL, 64), new THREE.MeshStandardMaterial({ color: 0xeceeea, roughness: 0.9 }));
    pedestal.position.y = PEDESTAL / 2;
    sc.add(pedestal);
    this.paper = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.MeshStandardMaterial({ color: 0xf7f6f1, roughness: 1, side: THREE.DoubleSide }));
    this.paper.rotation.x = -Math.PI / 2;
    this.paper.visible = false;
    sc.add(this.paper);
    this.trailGeom.setAttribute("position", new THREE.BufferAttribute(new Float32Array(6000 * 3), 3));
    this.trailGeom.setDrawRange(0, 0);
    this.trailLine = new THREE.Line(this.trailGeom, new THREE.LineBasicMaterial({ color: 0x1f2a36 }));
    this.trailLine.frustumCulled = false;
    sc.add(this.trailLine);
    this.pen = new THREE.Mesh(new THREE.CylinderGeometry(4 * S, 4 * S, 1, 12), new THREE.MeshStandardMaterial({ color: 0x2f5d8a, roughness: 0.5 }));
    this.pen.visible = false;
    sc.add(this.pen);
    this.buildArm();
    this.targetMarker = new THREE.Mesh(new THREE.SphereGeometry(0.6, 16, 12), new THREE.MeshBasicMaterial({ color: 0x2f5d8a, transparent: true, opacity: 0.6 }));
    sc.add(this.targetMarker);
    this.armCamera.position.set(42, 30, 42);
    this.armControls.target.set(0, 16, 0);
    this.armControls.update();
  }

  private buildArm() {
    const shell = new THREE.MeshStandardMaterial({ color: 0xf1f2ef, roughness: 0.45, metalness: 0.05 });
    const dark = new THREE.MeshStandardMaterial({ color: 0x2b2f33, roughness: 0.6, metalness: 0.2 });
    const base = new THREE.Mesh(new THREE.CylinderGeometry(70 * S, 78 * S, 40 * S, 48), dark);
    base.position.y = 20 * S;
    const turret = new THREE.Group();
    const column = new THREE.Mesh(new THREE.BoxGeometry(60 * S, (SHOULDER_MM - 40) * S, 70 * S), shell);
    column.position.y = 40 * S + (SHOULDER_MM - 40) * S / 2;
    const shoulder = new THREE.Mesh(new THREE.CylinderGeometry(24 * S, 24 * S, 80 * S, 32), dark);
    shoulder.rotation.x = Math.PI / 2;
    shoulder.position.y = SHOULDER_MM * S;
    turret.add(column, shoulder);
    const upper = new THREE.Mesh(new THREE.BoxGeometry(34 * S, 34 * S, 1), shell);
    const fore = new THREE.Mesh(new THREE.BoxGeometry(26 * S, 26 * S, 1), shell);
    const elbow = new THREE.Mesh(new THREE.CylinderGeometry(20 * S, 20 * S, 60 * S, 28), dark);
    const jawA = new THREE.Mesh(new THREE.BoxGeometry(8 * S, 40 * S, 14 * S), dark);
    const jawB = jawA.clone();
    this.arm.add(base, turret, upper, fore, elbow, jawA, jawB);
    this.arm.position.y = PEDESTAL;
    this.parts = { turret, upper, fore, elbow, jawA, jawB };
    this.armScene.add(this.arm);
  }

  /** Arm frame (mm, x fwd / y left / z up from the shoulder plane) -> world. */
  armToWorld(x: number, y: number, z: number): THREE.Vector3 {
    return new THREE.Vector3(x * S, PEDESTAL + (SHOULDER_MM + z) * S, -y * S);
  }

  private poseArm(p: Pose) {
    const j = inverse(p.x, p.y, p.z) ?? { b: 0, s: 0, e: Math.PI / 2 };
    const { turret, upper, fore, elbow, jawA, jawB } = this.parts;
    turret.rotation.y = j.b;
    const sh = this.armToWorld(0, 0, 0);
    const a1 = Math.PI / 2 - (j.s + T2);
    const r1 = L2 * Math.cos(a1), z1 = L2 * Math.sin(a1);
    const el = this.armToWorld(r1 * Math.cos(j.b), r1 * Math.sin(j.b), z1);
    const ee = forward(j);
    const end = this.armToWorld(ee.x, ee.y, ee.z);
    const place = (m: THREE.Object3D, a: THREE.Vector3, b: THREE.Vector3) => {
      const local = (v: THREE.Vector3) => v.clone().sub(this.arm.position);
      const la = local(a), lb = local(b);
      m.position.copy(la).add(lb).multiplyScalar(0.5);
      m.scale.z = la.distanceTo(lb);
      m.lookAt(b);
    };
    place(upper, sh, el);
    place(fore, el, end);
    elbow.position.copy(el.clone().sub(this.arm.position));
    elbow.rotation.order = "YXZ";
    elbow.rotation.set(Math.PI / 2, j.b, 0);
    const open = clamp((Math.PI - p.t) / (Math.PI - 1.08), 0, 1);
    const side = new THREE.Vector3(-Math.sin(j.b), 0, -Math.cos(j.b)).multiplyScalar((6 + 26 * open) * S);
    const tip = end.clone().sub(this.arm.position).add(new THREE.Vector3(0, -14 * S, 0));
    jawA.position.copy(tip).add(side);
    jawB.position.copy(tip).sub(side);
    jawA.rotation.y = jawB.rotation.y = j.b;
  }

  /** The paper lies on the table (the arm's base plate, z = -SHOULDER_MM); the pen hangs from the gripper
   * with its tip at the table when the end effector is at penZ. */
  setDrawing(show: boolean, d: { cx: number; cy: number; size: number; penZ: number }, trail: { x: number; y: number; z: number }[]) {
    if (!this.ok) return;
    this.paper.visible = show;
    this.pen.visible = show;
    this.penLenMm = Math.max(10, d.penZ + SHOULDER_MM);
    if (show) {
      this.paper.position.copy(this.armToWorld(d.cx, d.cy, -SHOULDER_MM + 0.6));
      this.paper.scale.set((d.size + 20) * S, (d.size + 20) * S, 1);
    }
    const arr = this.trailGeom.attributes.position.array as Float32Array;
    const n = Math.min(trail.length, 6000);
    for (let i = 0; i < n; i++) {
      const w = this.armToWorld(trail[trail.length - n + i].x, trail[trail.length - n + i].y, -SHOULDER_MM + 1.2);
      arr[i * 3] = w.x; arr[i * 3 + 1] = w.y; arr[i * 3 + 2] = w.z;
    }
    this.trailGeom.setDrawRange(0, show ? n : 0);
    this.trailGeom.attributes.position.needsUpdate = true;
  }

  private updateArm() {
    this.poseArm(this.armPose);
    if (this.pen.visible) {
      const tip = this.armToWorld(this.armPose.x, this.armPose.y, this.armPose.z - this.penLenMm);
      const top = this.armToWorld(this.armPose.x, this.armPose.y, this.armPose.z);
      this.pen.position.copy(tip).add(top).multiplyScalar(0.5);
      this.pen.scale.y = this.penLenMm * S;
    }
    if (this.armTarget) {
      this.targetMarker.visible = true;
      this.targetMarker.position.copy(this.armToWorld(this.armTarget.x, this.armTarget.y, this.armTarget.z));
    } else this.targetMarker.visible = false;
    (this.moodDisc.material as THREE.MeshBasicMaterial).color.copy(paletteAt(this.cur.v, this.cur.a)[4]);
    this.armControls.update();
  }

  // ---------------------------------------------------------------- shared
  attach(host: HTMLElement) {
    if (!this.ok || this.host === host) return;
    this.ro?.disconnect();
    this.host = host;
    host.appendChild(this.renderer.domElement);
    if (!this.toast) {
      const t = document.createElement("div");
      t.className = "world-toast";
      t.setAttribute("role", "status");
      t.setAttribute("aria-live", "polite");
      t.style.cssText = "position:absolute;left:50%;top:12px;transform:translate(-50%,-8px);opacity:0;transition:opacity .6s,transform .6s;" +
        "pointer-events:none;background:rgba(12,16,24,.82);color:#fff;padding:10px 18px;border-radius:12px;text-align:center;" +
        "border:1px solid rgba(255,213,138,.45);box-shadow:0 6px 24px rgba(0,0,0,.35);z-index:3;max-width:80%";
      t.addEventListener("click", () => { if (this.toastStory) { this.onPick?.(this.toastStory); this.toastTimer = 0.01; } });
      this.toast = t;
    }
    if (!this.mapCanvas) {
      const m = document.createElement("canvas");
      m.width = m.height = 300;
      m.className = "world-map";
      m.setAttribute("role", "img");
      m.setAttribute("aria-label", "Chart: the ship, nearby landmarks (gold when their beacon is lit) and the course to the next one");
      m.style.cssText = "position:absolute;right:12px;top:52px;width:96px;height:96px;border-radius:50%;z-index:2;pointer-events:none;box-shadow:0 6px 20px rgba(0,0,0,.35)";
      this.mapCanvas = m;
    }
    if (getComputedStyle(host).position === "static") host.style.position = "relative";
    host.appendChild(this.toast);
    host.appendChild(this.mapCanvas);
    this.ro = new ResizeObserver(() => this.resize());
    this.ro.observe(host);
    this.resize();
  }

  private resize() {
    if (!this.host || this.inVR) return;
    const w = Math.max(1, this.host.clientWidth), h = Math.max(1, this.host.clientHeight);
    this.renderer.setSize(w, h, false);
    const db = this.renderer.getDrawingBufferSize(new THREE.Vector2());
    this.gfx?.setSize(db.x, db.y);   // frees the post targets; they are made again at the new size
    for (const c of [this.camera, this.armCamera]) { c.aspect = w / h; c.updateProjectionMatrix(); }
  }

  /** Arm view shows the arm scene; every other view shows the inner world. */
  focusArm(on: boolean) {
    if (!this.ok) return;
    this.mode = on ? "arm" : "world";
    this.controls.enabled = !on;
    this.armControls.enabled = on;
    this.keys.clear();
  }

  /** Put the camera back behind the explorer. */
  resumeAutoRotate() {
    if (!this.ok) return;
    this.autoRotate = true;
    this.lastInteract = -1e9;
    if (this.mode === "world") {
      this.camera.position.set(this.pos.x - Math.cos(this.heading) * 24, this.pos.y + 14, this.pos.z - Math.sin(this.heading) * 24);
      this.controls.target.copy(this.pos);
      this.controls.update();
    } else {
      this.armCamera.position.set(42, 30, 42);
      this.armControls.target.set(0, 16, 0);
      this.armControls.update();
    }
  }

  private frameErr = false;
  /** One animation frame. An exception is reported once and the loop goes on, so one bad frame can't freeze the world. */
  private frame(t: number) {
    try { this.frameBody(t); }
    catch (e) { if (!this.frameErr) { this.frameErr = true; console.error("world frame failed:", e); } }
  }
  private drawSig = "";
  private lastAdapt = -1;
  /** Time since the last frame the governor saw (unclamped: a slow software-GL frame counts in full). */
  private rawDt(t: number): number { const d = this.lastAdapt < 0 ? 0 : (t - this.lastAdapt) / 1000; this.lastAdapt = t; return d; }
  private frameBody(t: number) {
    const dt = Math.max(0, Math.min(0.25, (t - this.last) / 1000));
    this.last = t;
    const motion = this.reducedMotion ? 0.3 : 1;
    this.time += dt * motion;
    // smoothing + slew limit: brightness can never flash (see safety.ts, WCAG 2.3.1)
    this.cur.v = slewToward(this.cur.v, this.target.v, dt);
    this.cur.a = slewToward(this.cur.a, this.target.a, dt);
    const vr = this.inVR;
    // (frames not drawn are not frame times: the governor's clock starts again on the next frame drawn)
    if (!vr && (!this.host || this.host.clientWidth === 0 || document.hidden)) { this.lastAdapt = -1; return; }   // view not on screen
    if (this.paused && t - this.lastRender < 1000) { this.lastAdapt = -1; return; }   // ~1 fps while hidden behind a card
    if (this.mode === "world") {
      this.updateWorld(dt, motion);
      this.streamChunks(this.chunks.size < 9 ? 40 : 6);
      this.placeArrived();
    } else this.updateArm();
    // a different way of drawing (phone VR, a headset, the arm view, a pause) gives the governor a few seconds' grace
    const sig = `${this.mode}|${this.phoneMode}|${vr}|${this.paused}`;
    if (sig !== this.drawSig) { this.drawSig = sig; this.qualityGrace(); this.applyRung(false); }
    if (!this.paused && !vr) this.adapt(this.rawDt(t));   // the headset sets its own resolution
    else this.lastAdapt = -1;
    this.lastRender = t;
    this.draw(vr, dt);
  }

  /** The frame: plain (low tier, a headset, the arm view) or through graphics.ts (reflection, HDR scene, bloom,
   * tone curve and grade), on one screen or both eyes of phone VR. */
  private draw(vr: boolean, dt: number) {
    const r = this.renderer, P = POST_UNIFORMS, U = this.U, G = this.gfx;
    const stereo = this.mode === "world" && this.phoneMode === "stereo" && !vr;
    const natural = U.uNatural.value > 0.5;
    const want = G && this.mode === "world" && !vr ? G.features(stereo) : { post: false, bloom: false, refl: 0 };
    // the reflection only where it is seen: the natural style's water samples it; and only with the sea on screen
    const fx = G ? G.frame(dt, want, natural && want.refl > 0 && this.seaOnScreen()) : null;
    const post = !!fx && fx.post;
    U.uPost.value = post ? 1 : 0; U.uDetail.value = post ? 1 : 0;
    P.uPostFX.value = post ? 1 : 0; P.uPostAces.value = post && natural ? 1 : 0;
    U.uReflOn.value = 0;
    if (this.mode !== "world") { r.render(this.armScene, this.armCamera); return; }
    if (!vr) this.updateEnv(false);   // kept current while the post pass is shed: the PBR materials still use it
    if (!G || !fx || !post) { if (stereo) this.renderStereo(); else r.render(this.scene, this.camera); return; }
    // medium: a nearer mirror (fewer far chunks) without the small moving things
    const lite = G.deviceTier !== "high";
    if (fx.refl > 0) G.renderReflection(this.scene, this.camera, this.terrain.waterY, fx.refl, fx.kRefl, lite ? this.noReflectLite : this.noReflect, lite ? 320 : Infinity);
    // the grade follows the world's light: shadows lean to the sky's hue, highlights to the sun's; lanterns glow
    // more at night; phone viewer lenses vignette already, so stereo gets less
    const tint = (c: THREE.Color, out: THREE.Color, k: number) => { const l = Math.max(1e-3, (c.r + c.g + c.b) / 3); out.setRGB(0.5 + k * (c.r / l - 1), 0.5 + k * (c.g / l - 1), 0.5 + k * (c.b / l - 1)); };
    tint(U.uTop.value, G.grade.shadowTint, 0.3); tint(U.uSunColor.value, G.grade.highTint, 0.3);
    G.grade.vignette = stereo ? 0.1 : 0.22;
    // a little more glow at night (lanterns against the dark), never a haze; the stylised worlds bloom from a lower
    // threshold so their emissive bits (neon lines, glowing features) glow
    G.bloom.strength = 0.38 + 0.17 * U.uNight.value;
    G.bloom.threshold = natural ? 2.0 : 1.5;
    const size = r.getSize(new THREE.Vector2());
    if (stereo) { this.updateStereoCams(); G.renderPost(this.scene, [this.stereo.cameraL, this.stereo.cameraR], fx, natural, size); }
    else G.renderPost(this.scene, [this.camera], fx, natural, size);
  }
  private frustumCorner = new THREE.Vector3();
  /** Whether any of the sea is in view: some corner of the view frustum lies below the water plane. */
  private seaOnScreen(): boolean {
    const c = this.frustumCorner, wy = this.terrain.waterY;
    this.camera.updateMatrixWorld();
    for (const x of [-1, 1]) for (const y of [-1, 1]) for (const z of [-1, 1]) {
      c.set(x, y, z).unproject(this.camera);
      if (c.y < wy) return true;
    }
    return false;
  }
  /** What the sea never mirrors: itself, the sky (the water shader reflects that already), and the small
   * transparent things (sprites, particles, the wake and the course chevrons) a low-resolution mirror would smear. */
  private lifeSet: Set<THREE.Object3D> | null = null;
  private noReflectLite = (o: THREE.Object3D): boolean =>
    this.noReflect(o) || o === this.birds || (this.lifeSet ??= new Set(Object.values(this.life))).has(o);
  private noReflect = (o: THREE.Object3D): boolean =>
    o === this.water || o === this.sky || o === this.beacons || o === this.rig || o === this.courseArrow
    || o instanceof THREE.Sprite || o instanceof THREE.Points || this.wakes.some(w => w.mesh === o);
  private envSky: THREE.Mesh | null = null;
  private envCheck = -1e9;
  /** The sky as a prefiltered environment map for the ship's and rocks' PBR materials (medium and high tiers),
   * rendered again when the sky's colours have moved (a mood shift, a new world), at most every few seconds. */
  private updateEnv(force: boolean) {
    const G = this.gfx, U = this.U;
    if (!G || !G.envOn || this.inVR || (!force && this.time - this.envCheck < 1)) return;
    this.envCheck = this.time;
    if (!this.envSky) this.envSky = new THREE.Mesh(new THREE.SphereGeometry(50, 32, 16), this.sky.material);
    const q = (c: THREE.Color) => `${Math.round(c.r * 20)},${Math.round(c.g * 20)},${Math.round(c.b * 20)}`;
    const d = U.uSunDir.value;
    const key = `${q(U.uTop.value)}|${q(U.uHorizon.value)}|${q(U.uSunColor.value)}|${Math.round(d.x * 10)},${Math.round(d.y * 10)},${Math.round(d.z * 10)}|${U.uSkyOn.value}|${(U.tSky.value as THREE.Texture).id}|${Math.round(U.uNight.value * 10)}|${Math.round(U.uSkyMix.value * 10)}`;
    const post = U.uPost.value;
    const tex = G.updateEnv(this.envSky, key, force ? 0 : G.deviceTier === "high" ? 5 : 12, () => { U.uPost.value = 1; }, () => { U.uPost.value = post; });
    if (tex && this.scene.environment !== tex) this.scene.environment = tex;
  }

  /** Phone viewer fit: eye spacing in mm (the lenses sit at it), lens correction on or off, guide lines while
   * fitting. Kept on this phone. */
  lensFit = { ipd: 63, correct: true, guide: false };
  /** CSS pixels per mm of this screen. iPhones report no physical size, so this goes by pixel density: 3x screens
   * are about 460 ppi (153 CSS px per inch), the mini about 476, 2x screens 326 (163 per inch). */
  static cssPxPerMm(): number {
    const dpr = window.devicePixelRatio || 1, a = Math.min(screen.width, screen.height), b = Math.max(screen.width, screen.height);
    const perInch = dpr >= 3 ? (a === 375 && b === 812 ? 156 : 153.3) : dpr >= 2 ? 163 : 96;
    return perInch / 25.4;
  }
  /** Each eye's picture as a rectangle centred under its lens: as wide as the smaller of the eye spacing and
   * (screen width minus eye spacing), never more than half the screen. Screen fractions. */
  eyeRects(): THREE.Vector4 {
    const cssW = this.renderer ? this.renderer.domElement.clientWidth || window.innerWidth : window.innerWidth;
    const ipd = this.lensFit.ipd * World.cssPxPerMm();
    const w = Math.max(40, Math.min(ipd, cssW - ipd, cssW / 2));
    const cl = cssW / 2 - ipd / 2, cr = cssW / 2 + ipd / 2;
    const x0 = Math.max(0, cl - w / 2), x1 = Math.min(cssW - w, cr - w / 2);
    return new THREE.Vector4(x0 / cssW, w / cssW, x1 / cssW, w / cssW);
  }
  private updateStereoCams() {
    const E = this.eyeRects();
    if (this.gfx) { this.gfx.lens.eyes.copy(E); this.gfx.lens.k = this.lensFit.correct ? 1 : 0; this.gfx.lens.guide = false; }
    this.camera.updateMatrixWorld();
    this.stereo.eyeSep = this.lensFit.ipd / 1000;
    this.stereo.aspect = E.y;   // the eye picture's share of the screen width
    this.stereo.update(this.camera);
  }

  /** Split screen for a phone viewer without the post pass: each eye's picture under its lens (no distortion
   * correction on this path), black between and around them. */
  private renderStereo() {
    const r = this.renderer, size = r.getSize(new THREE.Vector2()), hgt = size.y;
    this.updateStereoCams();
    const E = this.eyeRects();
    r.setScissorTest(false); r.setViewport(0, 0, size.x, hgt);
    const cc = r.getClearColor(new THREE.Color()), ca = r.getClearAlpha();
    r.setClearColor(0x000000, 1); r.clear(); r.setClearColor(cc, ca);
    r.setScissorTest(true);
    for (const [x, w, cam] of [[E.x, E.y, this.stereo.cameraL], [E.z, E.w, this.stereo.cameraR]] as const) {
      const px = Math.round(x * size.x), pw = Math.round(w * size.x);
      r.setScissor(px, 0, pw, hgt); r.setViewport(px, 0, pw, hgt); r.render(this.scene, cam);
    }
    r.setScissorTest(false); r.setViewport(0, 0, size.x, hgt);
  }

  /** The quality governor (graphics.ts) decides; this applies its rung: effects, render scale and horizon. */
  private adapt(rawDt: number) {
    const G = this.gfx;
    if (!G) return;
    const stereo = this.phoneMode === "stereo", cap = Math.min(this.maxPR, G.prCap(stereo));
    const r = G.gov.tick(rawDt, (a, b) => G.same(a, b, stereo, cap));
    if (r === "probe") G.snapFx();
    if (r) this.applyRung(false);
  }
  private wasNear = false;
  /** A few seconds without quality decisions (an interrupted probe puts its rung back at once). */
  private qualityGrace() {
    const G = this.gfx;
    if (!G) return;
    const probing = G.gov.probing;
    G.gov.grace(3);
    if (probing) { G.snapFx(); if (this.ok) this.applyRung(false); }
  }
  /** Set the render scale and horizon of the governor's current rung (effects are read from it each frame). */
  private applyRung(force: boolean) {
    const G = this.gfx;
    if (!G || !this.renderer) return;
    const R = G.gov.rung, stereo = this.phoneMode === "stereo";
    const pr = Math.min(R.pr, this.maxPR, G.prCap(stereo));
    // the nearer horizon only changes when the rung's does (so a horizon set from outside is left alone)
    if (R.near !== this.wasNear || force) {
      if (R.near) this.radius = Math.min(this.radius, 2);
      else if (this.wasNear) this.radius = this.perf ? Math.min(RADIUS, 2) : RADIUS;
      this.wasNear = R.near;
    }
    if (pr !== this.pr || force) { this.pr = pr; this.renderer.setPixelRatio(pr); this.resize(); }
  }

  get renderScale(): number { return this.pr; }
}
