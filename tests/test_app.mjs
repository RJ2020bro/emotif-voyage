// Node tests for app modules that have no Python twin: intent detection, environment director,
// in-app personalization, and the live engine end to end. Run after `node app/build.mjs --test-bundles`.
import { createRequire } from "node:module";
import { readFileSync } from "node:fs";
import assert from "node:assert/strict";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);
const D = join(here, "..", "app", "dist-test");
const { StreamFilter } = require(join(D, "dsp.cjs"));
const { IntentDetector } = require(join(D, "intent.cjs"));
const { Director, mulberry32 } = require(join(D, "director.cjs"));
const { fitLogistic, personalizationCv, forward } = require(join(D, "model.cjs"));
const { N_FEATURES } = require(join(D, "montage.cjs"));
const { Engine, markers } = require(join(D, "engine.cjs"));

let seed = 7;
const rnd = mulberry32(seed);
function gauss() { const u = Math.max(1e-12, rnd()), v = rnd(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }

// ---------------------------------------------------------------- intent detector
{
  const fs = 256, ch = ["TP9", "AF7", "AF8", "TP10"];
  const det = new IntentDetector(fs, ch);
  assert.deepEqual(det.frontalIdx, [1, 2]);
  assert.deepEqual(det.temporalIdx, [0, 3]);
  const f = new StreamFilter(fs, 4);
  const events = [];
  det.listeners.add(e => events.push(e));
  const blinkAt = [5.0, 5.35, 12.0];            // a double blink, then a single blink
  const T = 25 * fs;
  for (let n = 0; n < T; n++) {
    const t = n / fs;
    let blink = 0;
    for (const b of blinkAt) { const d = t - b; if (Math.abs(d) < 0.4) blink += 160 * Math.exp(-(d * d) / (2 * 0.05 * 0.05)); }
    const emg = t >= 17 && t < 18.5 ? 35 : 0;
    const row = [0, 1, 2, 3].map(c => 8 * gauss() + 10 * Math.sin(2 * Math.PI * 10 * t + c) + (c === 1 || c === 2 ? blink : 0) + ((c === 0 || c === 3) && emg ? emg * gauss() : 0));
    det.process(f.process(row));
  }
  const kinds = events.map(e => `${e.kind}@${e.t.toFixed(1)}`);
  assert.equal(events.filter(e => e.kind === "double_blink").length, 1, kinds.join(" "));
  assert.ok(events.find(e => e.kind === "double_blink").t > 5.3 && events.find(e => e.kind === "double_blink").t < 5.8, kinds.join(" "));
  assert.equal(events.filter(e => e.kind === "blink").length, 2, kinds.join(" "));   // first half of the pair + the single one
  assert.equal(events.filter(e => e.kind === "clench_start").length, 1, kinds.join(" "));
  assert.equal(events.filter(e => e.kind === "clench_end").length, 1, kinds.join(" "));
  const cs = events.find(e => e.kind === "clench_start").t, ce = events.find(e => e.kind === "clench_end").t;
  assert.ok(cs > 17 && cs < 17.6 && ce > 18.5 && ce < 19.2, kinds.join(" "));
  console.log(`intent OK: ${kinds.join(", ")}`);
}

// ---------------------------------------------------------------- director
{
  const a = new Director(), b = new Director();
  a.mode = b.mode = "sham";
  a.setSham(42); b.setSham(42);
  for (let i = 0; i < 600; i++) { a.update(0.05, { v: 1, a: 1 }); b.update(0.05, { v: -1, a: -1 }); }
  assert.deepEqual(a.env, b.env, "sham must ignore the brain and be reproducible from its seed");
  const g = new Director();
  g.mode = "guide"; g.target = { v: 0.6, a: -0.6 };
  for (let i = 0; i < 400; i++) g.update(0.05, { v: -0.6, a: 0.6 });
  assert.ok(Math.abs(g.env.v - 0) < 1e-9 && Math.abs(g.env.a - 0) < 1e-9, JSON.stringify(g.env));  // halfway at gain 0.5
  const m = new Director();
  m.update(0.1, { v: 1, a: 1 });
  assert.ok(Math.abs(m.env.v - 0.025) < 1e-12, "rate limit 0.25/s");
  console.log("director OK: sham reproducible and brain-independent, guide = halfway to target, rate-limited");
}

// ---------------------------------------------------------------- personalization
{
  const data = [];
  for (let blk = 0; blk < 6; blk++) {
    const y = blk % 2 ? 1 : -1;
    for (let k = 0; k < 40; k++) {
      const x = new Float64Array(N_FEATURES);
      for (let i = 0; i < N_FEATURES; i++) x[i] = 0.5 * gauss();
      x[12] += y * 1.2; x[40] -= y * 0.8;
      data.push({ x, y, block: blk });
    }
  }
  const one = personalizationCv(data.filter(d => d.block < 3), [-1, 1], null);
  assert.ok(Number.isNaN(one.personal), "one block of a class -> no estimate");
  const cv = personalizationCv(data, [-1, 1], null);
  assert.ok(cv.personal > 0.85, JSON.stringify(cv));
  const prior = { W: Array.from({ length: N_FEATURES }, () => [0.1, -0.1]), b: [0.2, -0.2], act: "softmax" };
  const stay = fitLogistic(data, [-1, 1], prior, { lambda: 1e6, iters: 50, lr: 1e-7 });
  assert.ok(Math.abs(stay.W[3][0] - 0.1) < 1e-4, "strong prior keeps the pretrained weights");
  const p = forward([fitLogistic(data, [-1, 1], null)], data[41].x);
  assert.ok(Math.abs(p[0] + p[1] - 1) < 1e-12);
  console.log(`personalization OK: leave-one-block-out balanced accuracy ${cv.personal.toFixed(2)} on separable data`);
}

// ---------------------------------------------------------------- engine end to end
function runEngine(channels, model, seconds, va, artifactsEvery = 0) {
  const eng = new Engine();
  eng.settings.calibSec = 10;
  eng.setStream(256, channels);
  if (model) eng.setModel(model);
  const fs = 256;
  for (let n = 0; n < seconds * fs; n++) {
    const t = n / fs;
    const cur = t < 10 ? { v: 0, a: 0 } : va;
    const row = channels.map((c, i) => {
      const right = /[02468]$/.test(c) || /10$/.test(c), frontal = /^(Fp|AF|F)\d/.test(c);
      let alpha = 9 * (1 - 0.4 * cur.a);
      if (frontal) alpha *= right ? 1 + 0.3 * cur.v : 1 - 0.3 * cur.v;
      let x = 3 * gauss() + alpha * Math.sin(2 * Math.PI * 10 * t + i) + 2.5 * (1 + 0.6 * cur.a) * Math.sin(2 * Math.PI * 20 * t + 2 * i) + 4 * Math.sin(2 * Math.PI * 6 * t);
      if (artifactsEvery && Math.floor(t) % artifactsEvery === 0 && t % 1 < 0.2) x += 400;
      return x;
    });
    eng.push([row]);
  }
  return eng;
}
{
  const eng = runEngine(["Fp1", "Fp2", "F7", "F3", "F4", "F8", "O1", "O2"], null, 40, { v: 0.8, a: 0.7 });
  assert.ok(eng.windows > 100 && eng.last, "engine decodes");
  assert.ok(eng.last.v > 0.2 && eng.last.a > 0.2, JSON.stringify(eng.last));
  const neg = runEngine(["Fp1", "Fp2", "F7", "F3", "F4", "F8", "O1", "O2"], null, 40, { v: -0.8, a: -0.7 });
  assert.ok(neg.last.v < -0.2 && neg.last.a < -0.2, JSON.stringify(neg.last));
  const art = runEngine(["Fp1", "Fp2", "O1", "O2"], null, 30, { v: 0, a: 0 }, 3);
  assert.ok(art.rejected > 10, `artifacts should be rejected (${art.rejected})`);
  const muse = JSON.parse(readFileSync(join(here, "..", "models", "muse_mental_logreg.json"), "utf8"));
  const m1 = runEngine(["TP9", "AF7", "AF8", "TP10"], muse, 30, { v: 0, a: 0.8 });
  assert.equal(m1.last.source, "model");
  assert.ok(m1.last.conf > 0.3 && m1.last.conf <= 1, JSON.stringify(m1.last));
  const m2 = runEngine(["Fp1", "Fp2", "C3", "C4", "P7", "P8", "O1", "O2"], muse, 30, { v: 0, a: 0.8 });
  assert.equal(m2.last.source, "model", "a Muse-trained model must still run on an OpenBCI layout");
  const x = m2.lastEvent.features;
  assert.equal(x.length, N_FEATURES);
  const mk = markers(x);
  assert.ok(Number.isFinite(mk.v) && Number.isFinite(mk.a));
  console.log(`engine OK: positive (${eng.last.v.toFixed(2)}, ${eng.last.a.toFixed(2)}), negative (${neg.last.v.toFixed(2)}, ${neg.last.a.toFixed(2)}), ` +
    `${art.rejected} artifact windows rejected, Muse model runs on Muse and on OpenBCI layouts`);
}
// ---------------------------------------------------------------- OpenBCI Cyton packet parser
{
  const { CytonParser, CYTON_UV_PER_COUNT } = require(join(D, "sources.cjs"));
  const packet = (sn, vals) => {
    const p = new Uint8Array(33);
    p[0] = 0xa0; p[1] = sn & 255;
    vals.forEach((v, c) => { const u = v < 0 ? v + 0x1000000 : v; p[2 + 3 * c] = (u >> 16) & 255; p[3 + 3 * c] = (u >> 8) & 255; p[4 + 3 * c] = u & 255; });
    p[32] = 0xc0;
    return p;
  };
  const truth = [], bytes = [Uint8Array.from([0x13, 0xa0, 0x00, 0xc0, 0x55])];     // leading garbage incl. a fake header
  for (let k = 0; k < 300; k++) {
    if (k === 150) continue;                                                       // one packet lost on the radio
    const vals = Array.from({ length: 8 }, (_, c) => Math.round(Math.sin(k / 7 + c) * 4e6) - (c === 7 ? 8388608 - 4e6 : 0));
    truth.push(vals.map(v => v * CYTON_UV_PER_COUNT));
    bytes.push(packet(k, vals));
  }
  const all = new Uint8Array(bytes.reduce((n, b) => n + b.length, 0));
  let o = 0; for (const b of bytes) { all.set(b, o); o += b.length; }
  const parser = new CytonParser(), rows = [];
  for (let i = 0; i < all.length;) { const n = 1 + Math.floor(rnd() * 70); rows.push(...parser.push(all.slice(i, i + n))); i += n; }
  assert.equal(rows.length, truth.length);
  rows.forEach((r, i) => r.forEach((v, c) => assert.ok(Math.abs(v - truth[i][c]) < 1e-9)));
  assert.equal(parser.lost, 1);
  assert.ok(Math.abs(8388607 * CYTON_UV_PER_COUNT - 187500) < 1e-6);   // full scale = 4.5 V / gain 24
  console.log(`cyton OK: ${rows.length} samples decoded across random chunk boundaries, garbage skipped, 1 lost packet counted`);
}

// ---------------------------------------------------------------- photosensitive safety
{
  const { slewToward, maxFlashesPerSecond, TAU } = require(join(D, "safety.cjs"));
  const fps = 60, dt = 1 / fps;
  // adaptive adversary on both axes at once: flip the targets as soon as the displayed luminance has moved
  // 0.1. Luminance model: L = 0.79 * ((v + 1) / 2 + (a + 1) / 2) / 2, i.e. the full range of either axis spans
  // 40 % of the screen's luminance range (steeper than the real scene) and the darker end stays below 0.8.
  const run = step => {
    let v = 0, a = 0, tv = 1, ta = 1, anchor = null;
    const luma = [];
    for (let i = 0; i < fps * 10; i++) {
      v = step(v, tv); a = step(a, ta);
      const L = 0.79 * ((v + 1) / 2 + (a + 1) / 2) / 2;
      if (anchor === null) anchor = L;
      if (Math.abs(L - anchor) >= 0.1) { tv = -tv; ta = -ta; anchor = L; }
      luma.push(L);
    }
    return maxFlashesPerSecond(luma, fps);
  };
  const unlimited = run((c, t) => c + (t - c) * (1 - Math.exp(-dt / TAU)));
  const limited = run((c, t) => slewToward(c, t, dt));
  assert.ok(limited <= 3, `slew-limited world flashes ${limited} times per second`);
  // square-wave target at 5 Hz for 10 s
  let c = 0; const sq = [];
  for (let i = 0; i < fps * 10; i++) { c = slewToward(c, Math.floor(i / (fps / 10)) % 2 ? 1 : -1, dt); sq.push((c + 1) / 2 * 0.75); }
  assert.equal(maxFlashesPerSecond(sq, fps), 0);
  // the counter itself: a 5 Hz full-contrast flicker is 5 flashes per second
  const flicker = Array.from({ length: fps * 2 }, (_, i) => (Math.floor(i / 6) % 2 ? 0.7 : 0.05));
  assert.equal(maxFlashesPerSecond(flicker, fps), 5);
  console.log(`photosafety OK: worst-case adversary ${limited} flashes/s with the limiter (${unlimited}/s with smoothing only); WCAG limit is 3`);
}

// ---------------------------------------------------------------- inner world: prompt -> spec -> terrain
{
  const W = require(join(D, "worldspec.cjs"));
  const T = require(join(D, "terrain.cjs"));
  // validation never throws and always yields renderable values
  for (const junk of [null, 42, "x", [], { style: "photoreal", seed: -3.7, terrain: { height: 1e9, water: "lots", islands: 1 }, palette: { sky: "red", low: "#12345G", high: "#ABCDEF" }, features: ["trees", { kind: "dragons" }, { kind: "trees" }, "rocks", "flowers", "cacti", "palms"], weather: "hail", time: "noon", mood: 9 }]) {
    const s = W.validateSpec(junk);
    assert.ok(W.STYLES.includes(s.style) && W.WEATHERS.includes(s.weather) && W.TIMES.includes(s.time));
    assert.ok(s.terrain.height >= 2 && s.terrain.height <= 48 && s.terrain.water >= 0 && s.terrain.water <= 1 && typeof s.terrain.islands === "boolean");
    assert.ok(Object.values(s.palette).every(c => /^#[0-9a-f]{6}$/.test(c)));
    assert.ok(s.features.length <= 4 && new Set(s.features.map(f => f.kind)).size === s.features.length && s.features.every(f => W.FEATURES.includes(f.kind)));
    assert.ok(s.mood >= 0 && s.mood <= 1 && Number.isInteger(s.seed) && s.seed >= 0);
  }
  const j = W.validateSpec({ style: "photoreal", terrain: { height: 1e9 }, palette: { high: "#ABCDEF" }, features: ["trees", { kind: "dragons" }, "trees", "rocks"] });
  assert.equal(j.terrain.height, 48); assert.equal(j.palette.high, "#abcdef"); assert.equal(j.style, W.DEFAULT_SPEC.style);
  assert.deepEqual(j.features.map(f => f.kind), ["trees", "rocks"]);
  // the on-device interpreter reads styles, biomes, time and weather
  const cases = [
    ["Minecraft forest with a lake", { style: "voxel", has: "trees" }], ["low poly desert canyon at sunset", { style: "lowpoly", time: "sunset", has: "cacti" }],
    ["dreamy cherry blossom islands", { style: "dream", weather: "petals", islands: true }], ["neon synthwave mountains", { style: "neon", has: "pines" }],
    ["snowy pine forest at night", { time: "night", weather: "snow" }], ["volcano", { weather: "embers" }],
  ];
  for (const [p, want] of cases) {
    const s = W.interpretPrompt(p);
    if (want.style) assert.equal(s.style, want.style, p);
    if (want.time) assert.equal(s.time, want.time, p);
    if (want.weather) assert.equal(s.weather, want.weather, p);
    if (want.islands) assert.equal(s.terrain.islands, true, p);
    if (want.has) assert.ok(s.features.some(f => f.kind === want.has), p);
    assert.deepEqual(W.interpretPrompt(p), s, "interpreter must be deterministic");
  }
  assert.equal(W.interpretPrompt("Minecraft forest", "neon").style, "neon", "chosen style overrides the prompt");
  assert.notEqual(W.interpretPrompt("a forest").seed, W.interpretPrompt("a quiet forest").seed);
  // terrain: deterministic, seamless across chunk borders, finite, and every style builds
  for (const style of W.STYLES) {
    const spec = { ...W.interpretPrompt("mountains and a lake with trees, flowers and lanterns"), style };
    const t1 = new T.Terrain(spec), t2 = new T.Terrain(JSON.parse(JSON.stringify(spec)));
    for (let i = 0; i < 50; i++) { const x = i * 13.7 - 300, z = i * -7.3 + 90; assert.equal(t1.height(x, z), t2.height(x, z)); }
    let land = 0;
    for (let i = 0; i < 400; i++) if (t1.height((i % 20) * 9, Math.floor(i / 20) * 9) > 0) land++;
    assert.ok(land > 40 && land < 400, `${style}: land share ${land}/400`);
    const a = T.buildChunk(t1, 0, 0), b = T.buildChunk(t2, 0, 0);
    assert.deepEqual(a.position, b.position);
    let feats = 0, solidCount = 0;
    for (const [cx, cz] of [[0, 0], [1, 0], [-2, 3], [40, -17]]) {
      const g = T.buildChunk(t1, cx, cz);
      const nv = g.position.length / 3;
      assert.equal(g.normal.length, nv * 3); assert.equal(g.color.length, nv * 3); assert.equal(g.extra.length, nv * 2);
      for (const arr of [g.position, g.normal, g.color, g.extra]) for (const v of arr) assert.ok(Number.isFinite(v));
      for (const i of g.index) assert.ok(i < nv);
      for (let i = 0; i < nv; i++) { const l = Math.hypot(g.normal[i * 3], g.normal[i * 3 + 1], g.normal[i * 3 + 2]); assert.ok(Math.abs(l - 1) < 1e-3, `${style}: normal length ${l}`); }
      for (const c of g.color) assert.ok(c >= 0 && c <= 1.5);
      // collision circles for walkers: x, z inside (or at the edge of) this chunk, a positive radius
      assert.equal(g.solids.length % 3, 0);
      for (let k = 0; k < g.solids.length; k += 3) {
        const [sx, sz, sr] = [g.solids[k], g.solids[k + 1], g.solids[k + 2]];
        assert.ok(sx >= cx * T.CHUNK - 1e-6 && sx <= (cx + 1) * T.CHUNK + 1 && sz >= cz * T.CHUNK - 1e-6 && sz <= (cz + 1) * T.CHUNK + 1, `${style}: solid outside its chunk`);
        assert.ok(sr > 0.2 && sr < 2, `${style}: solid radius ${sr}`);
      }
      solidCount += g.solids.length / 3;
      feats += g.features;
    }
    assert.ok(feats > 0, `${style}: no features placed`);
    assert.ok(solidCount > 0, `${style}: no solid features to walk around`);
    // seam: ground vertices on the shared edge x = CHUNK have the same height in both chunks
    if (style === "dream" || style === "neon" || style === "natural") {
      const edge = (g) => { const m = new Map(); for (let i = 0; i < g.position.length / 3; i++) if (g.extra[i * 2] === 0 && g.position[i * 3] === T.CHUNK) m.set(g.position[i * 3 + 2], g.position[i * 3 + 1]); return m; };
      // neighbours generated in opposite states still meet: the state changes what grows, never the land
      const L = edge(T.buildChunk(t1, 0, 0, { v: 1, a: 1 })), R = edge(T.buildChunk(t1, 1, 0, { v: -1, a: -1 }));
      assert.ok(L.size === T.CHUNK + 1);
      for (const [z, y] of L) assert.equal(R.get(z), y);
    }
    if (style === "natural") {   // the state at generation time shapes what grows
      const count = (mood, kind) => { let n = 0; for (const [cx, cz] of [[0, 0], [1, 0], [2, 1], [-1, 2], [3, -2], [-3, -1]]) { const g = T.buildChunk(t1, cx, cz, mood); for (let i = 0; i < g.extra.length; i += 2) if (g.extra[i] === kind) n++; } return n; };
      const happy = { v: 0.9, a: 0.2 }, sad = { v: -0.9, a: 0.2 };
      assert.ok(count(happy, T.KIND.grass) > 1.2 * count(sad, T.KIND.grass), "pleasant states grow denser grass");
      assert.ok(count(happy, T.KIND.bloom) > count(sad, T.KIND.bloom), "pleasant states grow more flowers");
      assert.ok(T.moodRates("rocks", sad) > T.moodRates("rocks", happy) && T.moodRates("crystals", { v: 0, a: 1 }) > T.moodRates("crystals", { v: 0, a: -1 }));
      assert.deepEqual(T.buildChunk(t1, 2, 1, sad).position, T.buildChunk(t2, 2, 1, sad).position, "same state, same chunk");
      // level of detail: a far (lod 1) chunk has no grass and fewer triangles, the same ground and the same features
      const near = T.buildChunk(t1, 2, 1, happy, 0), far = T.buildChunk(t1, 2, 1, happy, 1);
      const kinds = (g, k) => { let n = 0; for (let i = 0; i < g.extra.length; i += 2) if (g.extra[i] === k) n++; return n; };
      assert.equal(kinds(far, T.KIND.grass), 0);
      assert.ok(far.index.length < 0.7 * near.index.length, `lod 1 triangles ${far.index.length / 3} vs ${near.index.length / 3}`);
      assert.equal(far.features + Math.round(kinds(near, T.KIND.grass) / 3 / 25), near.features, "same features at both levels");
      const groundOf = (g) => { const out = []; for (let i = 0; i < g.position.length / 3; i++) if (g.extra[i * 2] === 0) out.push(g.position[i * 3], g.position[i * 3 + 1], g.position[i * 3 + 2]); return out; };
      assert.deepEqual(groundOf(far), groundOf(near), "ground mesh identical at both levels, so mixed-detail neighbours meet");
    }
    const sp = t1.spawn(0, 0);
    assert.ok(t1.surface(sp.x, sp.z) >= 1.5, `${style}: spawn on land`);
  }
  console.log(`inner world OK: spec validation, interpreter, ${W.STYLES.length} styles build seamless chunks`);
}

// ---------------------------------------------------------------- brain-only decoder in the live engine
{
  const { Simulator } = require(join(D, "sources.cjs"));
  const brain = JSON.parse(readFileSync(join(here, "..", "models", "gameemo_brain.json"), "utf8"));
  const std = JSON.parse(readFileSync(join(here, "..", "models", "gameemo_logreg.json"), "utf8"));
  const art = JSON.parse(readFileSync(join(here, "..", "models", "artifact_detector.json"), "utf8"));
  globalThis.window = globalThis.window ?? { setInterval: () => 0, clearInterval: () => {} };
  const run = holdZ => {
    const m = JSON.parse(JSON.stringify(brain));
    if (holdZ !== null) for (const h of Object.values(m.heads)) h.face.hold_z = holdZ;
    const sim = new Simulator(); sim.mode = "manual"; sim.montage = "muse";
    const e = new Engine(); e.setArtifactModel(art);
    sim.start({ onMeta: (fs, ch) => e.setStream(fs, ch), onStatus: () => {}, onRows: () => {} });
    e.setModel(m); e.setCompareModel(std); e.settings.calibSec = 20;
    let last = null;
    for (let i = 0; i < 256 * 40; i++) e.push([sim.sample()]);
    last = e.last;
    return { e, last };
  };
  const normal = run(null), always = run(1e-6);
  assert.ok(normal.last && normal.last.source === "model" && normal.last.cmp, "brain model decodes with the comparison running");
  const decoded = r => r.e.history.length;          // windows decoded after the baseline
  assert.ok(decoded(normal) > 25 && normal.e.faceHolds < 0.2 * decoded(normal), `holds ${normal.e.faceHolds} of ${decoded(normal)}`);
  assert.ok(always.e.faceHolds === decoded(always), "every window holds when the face is always out of range");
  assert.ok(Math.abs(always.last.v) < 1e-9 && Math.abs(always.last.a) < 1e-9, "a held output never moves");
  assert.ok(normal.e.lastEvent.face.length === 4 && normal.e.lastEvent.faceRegion.length === 51);
  // an extra head ("stress") is decoded, smoothed and held like the others
  {
    const m = JSON.parse(JSON.stringify(brain));
    m.heads.stress = JSON.parse(JSON.stringify(m.heads.arousal));
    const sim = new Simulator(); sim.mode = "manual"; sim.montage = "muse";
    const e = new Engine(); e.setArtifactModel(art);
    sim.start({ onMeta: (fs, ch) => e.setStream(fs, ch), onStatus: () => {}, onRows: () => {} });
    e.setModel(m); e.settings.calibSec = 20;
    for (let i = 0; i < 256 * 40; i++) e.push([sim.sample()]);
    const x = e.last.extra.stress;
    assert.ok(Number.isFinite(x) && Math.abs(x) <= 1, `stress head ${x}`);
    assert.ok(Math.abs(x - e.last.a) < 0.25, `a copy of the arousal head tracks arousal (${x} vs ${e.last.a})`);
    assert.deepEqual(Object.keys(normal.last.extra), [], "valence/arousal-only models report no extra heads");
    const bad = JSON.parse(JSON.stringify(brain)); bad.heads["Bad Name"] = bad.heads.arousal;
    assert.throws(() => new Engine().setModel(bad), /head name/);
  }
  console.log(`brain-only engine OK: decodes with face input, standard decoder alongside, holds ${normal.e.faceHolds}/${decoded(normal)} windows on the simulator, hold logic verified, extra heads decoded`);
}

// ---------------------------------------------------------------- Emotiv Cortex source against a scripted fake service
{
  const { CortexSource, eegColumns, explainCortex } = require(join(D, "cortex.cjs"));
  const cols = ["COUNTER", "INTERPOLATED", "AF3", "T7", "Pz", "T8", "AF4", "RAW_CQ", "MARKER_HARDWARE", "MARKERS"];
  assert.deepEqual(eegColumns(cols), { names: ["AF3", "T7", "Pz", "T8", "AF4"], index: [2, 3, 4, 5, 6] });
  assert.deepEqual(eegColumns(cols, ["AF3", "AF4"]).index, [2, 6]);
  assert.match(explainCortex(-32016, "x"), /licence/);
  const run = async ({ grantAfter = 1, connected = false, refuseEeg = false }) => {
    const calls = [];
    let ws;
    let accessAsks = 0, hsStatus = connected ? "connected" : "discovered";
    const reply = (id, result) => setTimeout(() => ws.onmessage?.({ data: JSON.stringify({ id, jsonrpc: "2.0", result }) }), 1);
    const make = () => {
      ws = { readyState: 0, onopen: null, onmessage: null, onerror: null, onclose: null,
        close() { this.readyState = 3; },
        send(raw) {
          const m = JSON.parse(raw); calls.push(m.method);
          const hs = [{ id: "INSIGHT-A1B2C3D4", status: hsStatus, sensors: ["AF3", "T7", "Pz", "T8", "AF4"], settings: { eegRate: 128 } }];
          if (m.method === "requestAccess") reply(m.id, { accessGranted: ++accessAsks >= grantAfter, message: "" });
          else if (m.method === "authorize") { assert.equal(m.params.clientId, "cid"); reply(m.id, { cortexToken: "tok" }); }
          else if (m.method === "queryHeadsets") reply(m.id, hs);
          else if (m.method === "controlDevice") { assert.equal(m.params.headset, "INSIGHT-A1B2C3D4"); hsStatus = "connected"; reply(m.id, { command: "connect" }); }
          else if (m.method === "createSession") { assert.equal(m.params.status, "open"); reply(m.id, { id: "ses1" }); }
          else if (m.method === "updateSession") reply(m.id, {});
          else if (m.method === "subscribe") {
            assert.deepEqual(m.params.streams, ["eeg"]); assert.equal(m.params.session, "ses1");
            reply(m.id, refuseEeg ? { success: [], failure: [{ streamName: "eeg", code: -32016, message: "The stream is unavailable or unsupported." }] }
              : { success: [{ streamName: "eeg", cols, sid: "ses1" }], failure: [] });
            if (!refuseEeg) for (let k = 0; k < 40; k++) setTimeout(() => ws.onmessage?.({ data: JSON.stringify({ eeg: [k % 128, 0, 4100 + k, 4200, 4300, 4400, 4500 - k, 0, 0, []], sid: "ses1", time: k / 128 }) }), 5 + k);
          }
        } };
      setTimeout(() => { ws.readyState = 1; ws.onopen({}); }, 1);
      return ws;
    };
    const src = new CortexSource({ clientId: "cid", clientSecret: "sec" }, make);
    src.pollMs = 5;
    const got = { meta: null, rows: [], status: [] };
    await src.start({ onMeta: (fs, ch, label) => { got.meta = { fs, ch, label }; }, onRows: r => got.rows.push(...r), onStatus: (t, k) => got.status.push([t, k]), onEnd: () => {} });
    await new Promise(r => setTimeout(r, 200));
    src.stop();
    return { calls, got };
  };
  const ok = await run({ grantAfter: 2 });
  assert.deepEqual(ok.got.meta, { fs: 128, ch: ["AF3", "T7", "Pz", "T8", "AF4"], label: "Emotiv · INSIGHT-A1B2C3D4" });
  assert.equal(ok.got.rows.length, 40);
  assert.deepEqual(ok.got.rows[3], [4103, 4200, 4300, 4400, 4497]);
  assert.ok(ok.calls.filter(c => c === "requestAccess").length === 2 && ok.calls.includes("controlDevice"));
  assert.equal(ok.calls.at(-1), "updateSession", "the session is closed on stop");
  const refused = await run({ connected: true, refuseEeg: true });
  assert.equal(refused.got.meta, null);
  assert.match(refused.got.status.at(-1)[0], /licence/);
  assert.ok(!refused.calls.includes("controlDevice"), "an already connected headset is not reconnected");
  console.log("Emotiv Cortex source OK: access approval wait, connect, session, eeg columns, licence refusal, close on stop");

  // no raw-EEG licence: debit refused -> authorize without, session stays open, band power instead of eeg
  const { powColumns, powFrame } = require(join(D, "cortex.cjs"));
  const sensors = ["AF3", "T7", "Pz", "T8", "AF4"], bands = ["theta", "alpha", "betaL", "betaH", "gamma"];
  const pcols = sensors.flatMap(s => bands.map(b => `${s}/${b}`));
  const pc = powColumns(pcols, sensors);
  assert.deepEqual(pc.names, sensors);
  assert.deepEqual(pc.index[1], [5, 6, 7, 8, 9]);
  assert.deepEqual(powColumns(["AF3/theta", "AF3/alpha"]).names, [], "a sensor missing bands is left out");
  const fr = powFrame(pcols.map((_, i) => i + 1), pc.index);
  assert.equal(fr.length, 25); assert.ok(Number.isNaN(fr[0]));
  assert.deepEqual(fr.slice(1, 5), [1, 2, 3 + 4, 5], "beta = betaL + betaH");
  assert.equal(powFrame(["x"], pc.index), null);
  {
    const calls = [];
    let ws;
    const reply = (id, result) => setTimeout(() => ws.onmessage?.({ data: JSON.stringify({ id, jsonrpc: "2.0", result }) }), 1);
    const fail = (id, code, message) => setTimeout(() => ws.onmessage?.({ data: JSON.stringify({ id, jsonrpc: "2.0", error: { code, message } }) }), 1);
    const make = () => {
      ws = { readyState: 0, onopen: null, onmessage: null, onerror: null, onclose: null, close() { this.readyState = 3; },
        send(raw) {
          const m = JSON.parse(raw); calls.push([m.method, m.params?.debit ?? m.params?.status ?? m.params?.streams?.join()]);
          if (m.method === "requestAccess") reply(m.id, { accessGranted: true });
          else if (m.method === "authorize") m.params.debit ? fail(m.id, -32024, "No license to debit") : reply(m.id, { cortexToken: "tok" });
          else if (m.method === "queryHeadsets") reply(m.id, [{ id: "INSIGHT-A1B2C3D4", status: "connected", sensors }]);
          else if (m.method === "createSession") reply(m.id, { id: "ses1" });
          else if (m.method === "updateSession") reply(m.id, {});
          else if (m.method === "subscribe") {
            assert.deepEqual(m.params.streams, ["pow"], "no eeg request on a session that was never activated");
            reply(m.id, { success: [{ streamName: "pow", cols: pcols, sid: "ses1" }], failure: [] });
            for (let k = 0; k < 16; k++) setTimeout(() => ws.onmessage?.({ data: JSON.stringify({ pow: pcols.map((_, i) => 1 + (i % 5) + (k % 2)), sid: "ses1", time: 1000 + k / 8 }) }), 5 + k);
          }
        } };
      setTimeout(() => { ws.readyState = 1; ws.onopen({}); }, 1);
      return ws;
    };
    const src = new CortexSource({ clientId: "cid", clientSecret: "sec" }, make);
    src.pollMs = 5;
    const got = { meta: null, band: null, frames: [], status: [] };
    await src.start({ onMeta: () => { got.meta = true; }, onRows: () => {}, onBandMeta: (ch, label) => { got.band = { ch, label }; },
      onBands: f => got.frames.push(...f), onStatus: (t, k) => got.status.push([t, k]), onEnd: () => {} });
    await new Promise(r => setTimeout(r, 250));
    src.stop();
    assert.equal(got.meta, null, "no raw meta in band mode");
    assert.deepEqual(got.band, { ch: sensors, label: "Emotiv · INSIGHT-A1B2C3D4 · band power" });
    assert.deepEqual(calls.filter(c => c[0] === "authorize").map(c => c[1] ?? 0), [1, 0], "debit tried, then authorize without");
    assert.ok(!calls.some(c => c[0] === "updateSession" && c[1] === "active"), "an undebited session is not activated");
    // 16 samples at 8 Hz over 2 s: 0.25 s buckets of 2 samples each, the last one still open
    assert.equal(got.frames.length, 7);
    assert.ok(Number.isNaN(got.frames[0][0][0]));
    assert.deepEqual(got.frames[0][0].slice(1), [1.5, 2.5, 3.5 + 4.5, 5.5], "each frame averages its 0.25 s of samples");
    assert.match(got.status.find(s => s[1] === "warn" && /band power/.test(s[0]))[0], /No raw-EEG licence/);
  }
  console.log("Emotiv free tier OK: debit refused -> undebited authorize, open session, pow columns, beta = betaL + betaH, 0.25 s frames");

  // engine on band power: calibrates on frames, decodes with the markers, ignores raw-trained decoders
  {
    const e = new Engine();
    e.settings.calibSec = 10;
    e.setBandStream(sensors);
    assert.equal(e.bandMode, true); assert.equal(e.fs, 4);
    const rnd = mulberry32(3);
    const frame = (alphaR, beta) => sensors.map(s => [NaN, 4 + rnd(), (s === "AF4" ? alphaR : 6) + rnd(), beta + rnd(), 1 + rnd() * 0.2]);
    for (let i = 0; i < 40; i++) e.pushBands(frame(6, 3));
    assert.ok(e.calibrated, "40 frames = 10 s baseline");
    let n = 0; e.listeners.add(ev => { if (ev.out) n++; });
    for (let i = 0; i < 40; i++) e.pushBands(frame(14, 9));
    assert.equal(n, 40);
    assert.equal(e.last.source, "markers");
    assert.ok(e.last.v > 0, `more right-frontal alpha reads as positive valence (v=${e.last.v.toFixed(2)})`);
    assert.ok(e.last.a > 0, `more beta reads as higher arousal (a=${e.last.a.toFixed(2)})`);
    e.push([[1, 2, 3, 4, 5]]);
    assert.equal(e.total, 80, "raw rows are ignored in band mode");
    e.setStream(128, sensors);
    assert.equal(e.bandMode, false, "a raw stream leaves band mode");
  }
  console.log("engine band mode OK: baseline from frames, marker valence/arousal, raw rows ignored, raw stream resets it");
}

// ---------------------------------------------------------------- personal state calibration: known answers
{
  const S = require(join(D, "states.cjs"));
  const { N_FEATURES: NF } = require(join(D, "montage.cjs"));
  const NR = 51, K = 6, per = 3, W = 30;
  const r = mulberry32(11);
  const g = () => { const u = Math.max(1e-12, r()), v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
  // features seen by an Insight-like layout: only some columns vary
  const live = Array.from({ length: 50 }, (_, i) => i * 2);
  const sig = Array.from({ length: K }, () => live.map(() => g()));      // each state's brain pattern
  const fsig = Array.from({ length: K }, () => Array.from({ length: NR }, () => g()));
  const mix = Array.from({ length: NR }, () => live.map(() => 0.6 * g()));   // how the face leaks into the features
  const make = (where) => {
    const data = [];
    let block = 0;
    for (let rep = 0; rep < per; rep++) for (let k = 0; k < K; k++) {
      block++;
      for (let w = 0; w < W; w++) {
        const f = new Float64Array(NR), x = new Float64Array(NF);
        for (let i = 0; i < NR; i++) f[i] = 0.8 * g() + (where === "face" ? 1.0 * fsig[k][i] : 0);
        live.forEach((c, t) => {
          let v = 1.0 * g() + (where === "brain" ? 0.9 * sig[k][t] : 0);
          for (let i = 0; i < NR; i++) v += 0.15 * mix[i][t] * f[i];
          x[c] = v;
        });
        data.push({ x, f, y: k, block });
      }
    }
    return data;
  };
  const t0 = Date.now();
  const brain = S.calibrateStates(make("brain"), S.STATES, { perms: 99 });
  const ms = Date.now() - t0;
  const face = S.calibrateStates(make("face"), S.STATES, { perms: 99 });
  const none = S.calibrateStates(make("none"), S.STATES, { perms: 99 });
  const on = m => S.STATES.filter(s => m.checks[s].on).length;
  assert.equal(on(brain), 6, `brain-coded states all pass: ${JSON.stringify(brain.checks)}`);
  assert.ok(brain.bacc > 0.8 && brain.baccP <= 0.02, `brain bacc ${brain.bacc} p ${brain.baccP}`);
  assert.ok(on(face) <= 1 && face.faceOnly.bacc > 0.8 && face.faceOnly.p <= 0.02, `face-coded: brain-only gate ${on(face)}, face-only ${face.faceOnly.bacc}`);
  assert.ok(on(none) <= 1 && none.baccP > 0.05, `no signal: ${on(none)} states on, p ${none.baccP}`);
  // the folded layer reproduces the model on new windows and validates
  const m = S.validateStates(JSON.parse(JSON.stringify(brain)));
  const test = make("brain").filter(d => d.block <= 6);
  let right = 0;
  for (const d of test) { const p = S.stateProbs(m, d.x, d.f); let a = 0; for (let k = 1; k < K; k++) if (p[k] > p[a]) a = k; if (a === d.y) right++; }
  assert.ok(right / test.length > 0.9, `fitted model on fresh windows ${right / test.length}`);
  assert.throws(() => S.calibrateStates(make("brain").filter(d => d.block !== 1 && d.block !== 7), S.STATES), /two calibration blocks/);
  assert.throws(() => S.validateStates({ format: "emotif-states-v1", states: ["a"], head: { layers: [{ W: [[1]], b: [0] }] } }), /shape/);
  // the live engine reports only the states that passed, as probabilities
  {
    const { Simulator } = require(join(D, "sources.cjs"));
    const art = JSON.parse(readFileSync(join(here, "..", "models", "artifact_detector.json"), "utf8"));
    const pm = JSON.parse(JSON.stringify(brain));
    S.STATES.forEach((n, i) => { pm.checks[n].on = i < 2; });
    const sim = new Simulator(); sim.mode = "manual"; sim.montage = "emotiv_insight";
    const e = new Engine(); e.setArtifactModel(art);
    sim.start({ onMeta: (fs, ch) => e.setStream(fs, ch), onStatus: () => {}, onRows: () => {} });
    e.settings.calibSec = 20;
    e.personalStates = S.validateStates(pm);
    assert.equal(sim.fs, 128, "the simulated Insight streams at 128 Hz");
    for (let i = 0; i < sim.fs * 35; i++) e.push([sim.sample()]);
    const st = e.last.states;
    assert.deepEqual(Object.keys(st), ["calm", "stress"]);
    for (const v of Object.values(st)) assert.ok(v >= 0 && v <= 1);
  }
  console.log(`personal states OK: brain-coded 6/6 on (bacc ${brain.bacc.toFixed(2)}), face-coded ${on(face)}/6 on while face alone scores ${face.faceOnly.bacc.toFixed(2)}, no signal ${on(none)}/6; calibration with 99 permutations ${ms} ms`);
}

// ---------------------------------------------------------------- daily check-in markers and trends
{
  const Ck = require(join(D, "checkin.cjs"));
  assert.equal(Ck.spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1);
  assert.equal(Ck.spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1);
  assert.ok(Math.abs(Ck.spearman([1, 2, 2, 3], [1, 3, 2, 4]) - 0.9486832980505138) < 1e-12);   // ties: average ranks
  const acc = new Ck.CheckinAccumulator(["AF3", "T7", "Pz", "T8", "AF4"]);
  for (let w = 0; w < 30; w++) acc.add([[1, 1, 2, 1, 1], [1, 1, 1, 1, 1], [1, 1, 4, 1, 1], [1, 1, 1, 1, 1], [1, 1, 8, 1, 1]], [false, false, false, w % 2 === 0, false]);
  const sm = acc.summarize();
  assert.ok(Math.abs(sm.markers["frontal alpha asymmetry"] - (Math.log(8 / 12) - Math.log(2 / 6))) < 1e-12, "AF4 minus AF3 relative alpha");
  assert.ok(Math.abs(sm.markers["posterior alpha"] - Math.log(4 / 8)) < 1e-12, "Pz relative alpha");
  assert.equal(new Ck.CheckinAccumulator(["AF3"]).summarize(), null, "needs 20 windows");
  const r = mulberry32(3);
  const day = (i, link) => { const mood = Math.round(r() * 10); return { date: `2026-11-${String(i + 1).padStart(2, "0")}`, answers: { mood, sleepHours: 7, sleepQuality: Math.round(r() * 10) },
    markers: { "frontal alpha asymmetry": link ? mood * 0.1 + 0.05 * r() : r(), "relative theta": r(), "relative alpha": r(), "relative beta": r(), "posterior alpha": r() }, windows: 100, channels: [] }; };
  assert.deepEqual(Ck.trends(Array.from({ length: 6 }, (_, i) => day(i, true))), [], "nothing before 7 days");
  const linked = Ck.trends(Array.from({ length: 14 }, (_, i) => day(i, true)));
  const faa = linked.find(t => t.marker === "frontal alpha asymmetry" && t.answer === "mood");
  assert.ok(faa.rho > 0.9 && faa.pHolm < 0.05, `planted link found: rho ${faa.rho}, Holm p ${faa.pHolm}`);
  const constant = linked.find(t => t.answer === "sleepHours");
  assert.ok(Number.isNaN(constant.rho) && constant.p === 1, "a constant answer gives no correlation");
  const nulls = Ck.trends(Array.from({ length: 14 }, (_, i) => day(i, false)));
  assert.ok(nulls.every(t => t.pHolm > 0.05), "no planted link, nothing survives Holm");
  console.log("daily check-in OK: Spearman with ties, markers from named channels, 7-day minimum, planted link found, null survives nothing");
}

// ---------------------------------------------------------------- brain control of objects (alpha focus / relax)
{
  const I = require(join(D, "interact.cjs"));
  const Mo = require(join(D, "montage.cjs"));
  const R = Mo.REGIONS.length, x = new Float64Array(Mo.N_FEATURES);
  const set = (region, alpha) => { const r = Mo.REGIONS.indexOf(region); x[r * 5 + 2] = alpha; x[R * 5 + 35 + r] = 1; };
  set("Pz", -2); set("Fp1", 5);
  assert.equal(I.alphaZ(x), -2, "posterior alpha preferred when Pz is observed");
  const y = new Float64Array(Mo.N_FEATURES); y[Mo.REGIONS.indexOf("Fp1") * 5 + 2] = 1; y[R * 5 + 35 + Mo.REGIONS.indexOf("Fp1")] = 1;
  assert.equal(I.alphaZ(y), 1, "falls back to the observed regions");
  assert.equal(I.alphaZ(new Float64Array(Mo.N_FEATURES)), null);
  const c = new I.AlphaControl(0.7, 1.0, 1.5);
  let st;
  for (let t = 0; t < 0.5; t += 0.25) st = c.update(x, false, 0.25);
  assert.equal(st.command, "idle", "a command needs the dwell time");
  for (let t = 0; t < 6; t += 0.25) st = c.update(x, false, 0.25);
  assert.equal(st.command, "focus", "alpha below baseline -> focus");
  for (let t = 0; t < 4; t += 0.25) st = c.update(x, true, 0.25);
  assert.equal(st.command, "focus", "held (face activity) keeps the last command and level");
  const relaxed = new Float64Array(x); relaxed[Mo.REGIONS.indexOf("Pz") * 5 + 2] = 2.5;
  for (let t = 0; t < 1.0; t += 0.25) st = c.update(relaxed, false, 0.25);
  assert.notEqual(st.command, "relax", "no jump straight from focus to relax");
  for (let t = 0; t < 8; t += 0.25) st = c.update(relaxed, false, 0.25);
  assert.equal(st.command, "relax", "alpha above baseline -> relax");
  const n = new I.AlphaControl(); let flips = 0, prev = "idle";
  const r2 = mulberry32(5);
  for (let t = 0; t < 120; t += 0.25) {          // noise around the baseline alone
    const z = new Float64Array(x); z[Mo.REGIONS.indexOf("Pz") * 5 + 2] = (r2() - 0.5) * 1.2;
    const s2 = n.update(z, false, 0.25); if (s2.command !== prev) { flips++; prev = s2.command; }
  }
  assert.ok(flips <= 2, `baseline noise rarely issues commands (${flips} changes in 2 min)`);
  console.log(`brain control OK: posterior alpha, dwell, hold on face activity, hysteresis, ${flips} command changes from 2 min of baseline noise`);
}

// ---------------------------------------------------------------- synthetic Emotiv Insight streams (simulator)
{
  globalThis.window = globalThis.window ?? { setInterval: () => 0, clearInterval: () => {} };
  const So = require(join(D, "sources.cjs"));
  const S = require(join(D, "states.cjs"));
  const I = require(join(D, "interact.cjs"));
  const { bandPowers } = require(join(D, "dsp.cjs"));
  const art = JSON.parse(readFileSync(join(here, "..", "models", "artifact_detector.json"), "utf8"));
  const sink = got => ({ onMeta: (fs, ch) => { got.fs = fs; got.ch = ch; }, onStatus: () => {}, onRows: () => {}, onEnd: () => {} });
  const make = (montage, seed, mode = "manual", calibSec = 30) => {
    const sim = new So.Simulator(); sim.montage = montage; sim.seed = seed; sim.mode = mode; sim.calibSec = calibSec;
    const got = {}; sim.start(sink(got)); sim.stop();
    return { sim, got };
  };
  // sampling rate per layout, reproducible from a seed
  {
    const { sim, got } = make("emotiv_insight", 9);
    assert.equal(sim.fs, 128); assert.equal(got.fs, 128); assert.deepEqual(got.ch, ["AF3", "AF4", "T7", "T8", "Pz"]);
    assert.equal(make("muse", 9).got.fs, 256); assert.equal(make("lab8", 9).got.fs, 256);
    const a = make("emotiv_insight", 9).sim, b = make("emotiv_insight", 9).sim, c = make("emotiv_insight", 10).sim;
    let same = true, differ = false;
    for (let i = 0; i < 2000; i++) { const x = a.sample(), y = b.sample(), z = c.sample(); if (x.some((v, k) => v !== y[k])) same = false; if (x.some((v, k) => v !== z[k])) differ = true; }
    assert.ok(same && differ, "same seed, same signal; another seed, another signal");
    assert.ok(sim.sample().every(Number.isFinite));
  }
  // block mapping from protocol block_start values
  assert.equal(So.simBlockFor({ task: "breathing" }), "calm");
  assert.equal(So.simBlockFor({ task: "recall_anger", state: "anger" }), "anger");
  assert.equal(So.simBlockFor({ task: "rest", state: "checkin" }), "eyes_open", "an unknown state falls back to the task");
  assert.equal(So.simBlockFor({ task: "watch" }), null, "closed-loop recovery: respond to the world");
  assert.equal(So.simBlockFor({ task: "toString" }), null);
  assert.equal(So.simBlockFor(null), null);
  // six states with distinct, physiologically ordered spectra at 128 Hz (AF3 AF4 T7 T8 Pz)
  const RANGES = [[1, 4], [4, 8], [8, 13], [13, 30], [30, 45], [25, 45]];
  const spectra = {};
  for (const st of S.STATES) {
    const { sim } = make("emotiv_insight", 21);
    sim.state = st;
    const fs = sim.fs, N = 2 * fs;
    for (let i = 0; i < 15 * fs; i++) sim.sample();            // transition into the state
    assert.equal(sim.activeState, st);
    const halves = [0, 1].map(() => {
      const acc = Array.from({ length: 5 }, () => new Float64Array(RANGES.length));
      let n = 0;
      for (let w = 0; w < 30; w++) {
        const win = Array.from({ length: 5 }, () => new Float64Array(N));
        for (let i = 0; i < N; i++) { const r = sim.sample(); for (let c = 0; c < 5; c++) win[c][i] = r[c]; }
        bandPowers(win, fs, RANGES).forEach((p, c) => p.forEach((v, b) => { acc[c][b] += Math.log(v); }));
        n++;
      }
      return acc.map(r => Array.from(r, v => v / n));
    });
    spectra[st] = { h: halves, m: halves[0].map((r, c) => r.map((v, b) => (v + halves[1][c][b]) / 2)) };
  }
  // distance over theta..gamma (delta at AF3/AF4 is dominated by blinks, which the decoders regress out)
  const dist = (p, q) => Math.sqrt(p.reduce((s, r, c) => s + r.slice(1, 5).reduce((t, v, b) => t + (v - q[c][b + 1]) ** 2, 0), 0));
  // every pair of states differs by well over each state's own half-to-half variation
  const within = Object.fromEntries(S.STATES.map(s => [s, dist(spectra[s].h[0], spectra[s].h[1])]));
  let worst = Infinity, pair = "";
  for (const s1 of S.STATES) for (const s2 of S.STATES) if (s1 < s2) {
    const r = dist(spectra[s1].m, spectra[s2].m) / Math.max(within[s1], within[s2]);
    if (r < worst) { worst = r; pair = `${s1}/${s2}`; }
  }
  assert.ok(worst > 1.5, `closest states ${pair}: ${worst.toFixed(2)}x their within-state variation`);
  const P = (st, c, b) => spectra[st].m[c][b], [AF3, AF4, T7, , Pz] = [0, 1, 2, 3, 4];
  const mean = (st, b) => [0, 1, 2, 3, 4].reduce((s, c) => s + P(st, c, b), 0) / 5;
  assert.ok(P("calm", Pz, 2) > P("stress", Pz, 2) + 0.4, "calm: more posterior alpha than stress");
  assert.ok(mean("stress", 3) > mean("calm", 3) + 0.5, "stress: more beta than calm");
  assert.ok(mean("anxiety", 3) > mean("calm", 3) + 0.5 && mean("anxiety", 4) > mean("calm", 4) + 0.1 && mean("anxiety", 1) > mean("stress", 1) + 0.1,
    "anxiety: high beta and gamma up, more theta than stress");
  assert.ok(P("anger", AF3, 3) - P("calm", AF3, 3) > 0.25 && P("anger", AF4, 3) - P("calm", AF4, 3) > 0.8, "anger: frontal beta, more on the right");
  assert.ok(Math.abs(P("anger", Pz, 3) - P("calm", Pz, 3)) < 0.35, "anger beta is frontal, not posterior");
  assert.ok(P("anger", T7, 5) > P("calm", T7, 5) + 0.3 && Math.abs(P("anger", T7, 1) - P("calm", T7, 1)) < 0.3, "jaw tension: temporal power above 25 Hz, theta untouched");
  assert.ok(P("low_mood", AF3, 2) - P("low_mood", AF4, 2) > P("calm", AF3, 2) - P("calm", AF4, 2) + 0.6, "low mood: left frontal alpha up");
  assert.ok(mean("drowsy", 1) > mean("calm", 1) + 0.4 && P("drowsy", Pz, 2) < P("calm", Pz, 2) - 0.5, "drowsy: theta up, posterior alpha down");
  // in-app calibration ("states" protocol) trains on the virtual participant: participant mode acts out each block
  {
    const { sim } = make("emotiv_insight", 4, "participant", 40);
    const e = new Engine(); e.setArtifactModel(art); e.settings.calibSec = 40;
    e.setStream(sim.fs, So.SIM_MONTAGES.emotiv_insight.channels);
    const run = sec => { for (let i = 0; i < sim.fs * sec; i++) e.push([sim.sample()]); };
    run(40);
    const data = [];
    let block = 0;
    for (let round = 0; round < 3; round++) for (const st of S.STATES) {
      block++; sim.block = So.simBlockFor({ task: "x", state: st });
      assert.equal(sim.block, st);
      const n0 = e.featureLog.length; run(30);
      assert.equal(sim.activeState, st);
      e.featureLog.slice(n0 + 20).forEach(w => data.push({ x: w.x, f: w.f, y: S.STATES.indexOf(st), block }));
      sim.block = So.simBlockFor({ task: "rest" }); run(10); sim.block = null;
    }
    const m = S.calibrateStates(data, S.STATES, { perms: 49 });
    const on = S.STATES.filter(s => m.checks[s].on).length;
    assert.ok(m.bacc > 0.8 && on >= 5, `virtual participant calibration: bacc ${m.bacc}, ${on}/6 on ${JSON.stringify(m.checks)}`);
    console.log(`synthetic states OK: Insight at 128 Hz, closest states ${pair} ${worst.toFixed(1)}x apart vs within-state, in-app calibration on the virtual participant bacc ${m.bacc.toFixed(2)}, ${on}/6 states pass`);
  }
  // focus = +1 / -1 drives brain control of objects (AlphaControl) through the live engine
  {
    const { sim } = make("emotiv_insight", 6);
    const e = new Engine(); e.setArtifactModel(art); e.settings.calibSec = 30;
    e.setStream(sim.fs, So.SIM_MONTAGES.emotiv_insight.channels);
    const ctl = new I.AlphaControl();
    let cmd = "idle";
    e.listeners.add(ev => { if (ev.calibrated) cmd = ctl.update(ev.features, ev.reject || !!ev.out?.faceHold, 0.25).command; });
    const run = sec => { for (let i = 0; i < sim.fs * sec; i++) e.push([sim.sample()]); };
    run(40);
    sim.focus = 1; run(8);
    assert.ok(sim.focusLevel > 0.95, `focus level ${sim.focusLevel}`);
    assert.equal(cmd, "focus", "focus = +1 lifts");
    sim.focus = 0; run(14);
    sim.focus = -1; run(8);
    assert.equal(cmd, "relax", "focus = -1 sets down");
    console.log("synthetic brain control OK: focus +1 -> focus command, -1 -> relax command (Insight, Pz alpha)");
  }
  // story mode: loops through its segments after the baseline and exercises lift / set down
  {
    const { sim } = make("emotiv_insight", 8, "story", 30);
    const e = new Engine(); e.setArtifactModel(art); e.settings.calibSec = 30;
    e.setStream(sim.fs, So.SIM_MONTAGES.emotiv_insight.channels);
    const ctl = new I.AlphaControl();
    const seen = [], cmds = new Map();
    e.listeners.add(ev => {
      if (!ev.calibrated) return;
      const c = ctl.update(ev.features, ev.reject || !!ev.out?.faceHold, 0.25).command;
      const k = So.STORY[So.storyIndex(sim.time - sim.calibSec)]?.label;
      if (!cmds.has(k)) cmds.set(k, new Set());
      cmds.get(k).add(c);
    });
    assert.equal(sim.storySegment, "Resting baseline");
    const total = sim.calibSec + So.STORY_SECONDS + 10;          // into the first segment again (14 s long)
    for (let i = 0; i < sim.fs * total; i++) {
      e.push([sim.sample()]);
      if (seen.at(-1) !== sim.storySegment) seen.push(sim.storySegment);
      if (sim.storySegment === "Stress: a storm holds the ship") assert.equal(sim.activeState, "stress");
    }
    const labels = So.STORY.map(s => s.label);
    const expect = ["Resting baseline", ...labels.filter((l, i) => i === 0 || l !== labels[i - 1]), labels[0]];
    assert.deepEqual(seen, expect, "story order, then it loops");
    assert.ok(Math.abs(So.STORY_SECONDS - 180) <= 30, `about three minutes (${So.STORY_SECONDS} s)`);
    assert.ok(cmds.get("Focus: take the helm").has("focus") && cmds.get("Slow breaths: calm the storm").has("relax"), JSON.stringify([...cmds].map(([k, v]) => [k, [...v]])));
    console.log(`story mode OK: ${labels.length} segments over ${So.STORY_SECONDS} s, loops, focus and relax segments issue focus and relax`);
  }
  // valence / arousal targeting still reads back through the neuro-markers (the browser test relies on it)
  {
    for (const montage of ["lab8", "emotiv_insight"]) {
      const { sim } = make(montage, 12);
      const e = new Engine(); e.setArtifactModel(art); e.settings.calibSec = 25;
      e.setStream(sim.fs, sim.fs === 128 ? So.SIM_MONTAGES.emotiv_insight.channels : So.SIM_MONTAGES[montage].channels);
      const run = sec => { for (let i = 0; i < sim.fs * sec; i++) e.push([sim.sample()]); };
      run(25);
      let hits = 0;
      for (const [v, a] of [[0.8, 0.7], [0.8, -0.7], [-0.8, -0.7], [-0.8, 0.7]]) {
        sim.target = { v, a }; run(15);
        let mv = 0, ma = 0;
        for (let k = 0; k < 4; k++) { run(1.5); mv += e.last.rawV / 4; ma += e.last.rawA / 4; }
        if (Math.sign(mv) === Math.sign(v) && Math.sign(ma) === Math.sign(a)) hits++;
      }
      assert.ok(hits >= (montage === "lab8" ? 4 : 3), `${montage}: markers recover ${hits}/4 quadrants`);
    }
    console.log("synthetic affect OK: markers recover the steered quadrants (lab8 4/4, Insight >= 3/4)");
  }
}

// ---------------------------------------------------------------- voyage: wake strips, yoked-sham traces, creatures
{
  const { Ribbon } = require(join(D, "wake.cjs"));
  const r = new Ribbon(10, undefined, 0.5, 0.3, 1, 7);   // three's default material
  for (let i = 0; i < 50; i++) r.push(i, 0, i * 0.09, 0, 1, 1);   // far more samples than slots, all still alive
  r.update(50 * 0.09, 0, { x: 50, z: 0 }, 0);                       // plus the live head point
  const g = r.mesh.geometry, pos = g.attributes.position.array;
  assert.ok(g.drawRange.count > 0 && g.drawRange.count <= (10 - 1) * 6, `wake draws within its buffer (${g.drawRange.count})`);
  assert.ok(Array.from(pos).every(Number.isFinite), "wake positions are finite");
  r.update(100, 0, null, 0);
  assert.equal(g.drawRange.count, 0, "old samples fade out");

  const Y = require(join(D, "yoke.cjs"));
  const s = { v: 2, a: -0.3, cmd: "focus", lvl: 9, st: "stress", live: true, calm: 1.5 };
  const t = Y.parseTrace({ kind: "emotif-yoke", version: 1, hop: 0.25, recorded: "x", samples: Array(12).fill(s) });
  assert.ok(t.samples[0].v === 1 && t.samples[0].lvl === 3 && t.samples[0].calm === 1, "trace values clamped");
  for (const bad of [null, { kind: "other" }, { kind: "emotif-yoke", version: 1, hop: 0.25, samples: [s] }, { kind: "emotif-yoke", version: 1, hop: 0.25, samples: Array(12).fill({ ...s, cmd: "jump" }) }])
    assert.throws(() => Y.parseTrace(bad), undefined, "bad trace refused");
  const yk = new Y.Yoke(0.25);
  assert.equal(yk.snapshot(), null, "nothing recorded yet");
  for (let i = 0; i < 9; i++) yk.record({ ...s, v: i / 10, calm: null });
  yk.load(yk.snapshot());
  const first = yk.next();
  for (let i = 0; i < 8; i++) yk.next();
  assert.ok(first.v === 0 && yk.next().v === 0, "replay loops back to the start of the trace");

  const C = require(join(D, "creatures.cjs"));
  for (const [name, geo] of [["dolphin", C.dolphinGeometry()], ["whale", C.whaleGeometry()]]) {
    const p = geo.attributes.position, c = geo.attributes.color;
    assert.ok(p.count > 100 && c.count === p.count && Array.from(p.array).every(Number.isFinite), `${name} geometry`);
  }
  console.log("voyage OK: wake stays in its buffer, yoke traces validated and replayed, creature geometry sound");
}

// ---------------------------------------------------------------- imprints: what the mind leaves on the islands
{
  const I = require(join(D, "imprints.cjs"));
  assert.equal(I.kindFor(0.4, -0.3), "bloom");
  assert.equal(I.kindFor(0.4, 0.5), "beacon");
  assert.equal(I.kindFor(-0.4, -0.3), "cairn");
  assert.equal(I.kindFor(-0.4, 0.3), "stormglass");
  assert.ok(I.isCalm(0.1, -0.1) && !I.isCalm(-0.1, -0.1));
  // dwell: needs IMPRINT_SEC of stillness; the mean state decides; moving resets; bad input never imprints
  const d = new I.Dwell();
  let k = null;
  for (let t = 0; t < I.IMPRINT_SEC - 0.5; t += 0.25) k = d.feed(0.25, true, 0.5, -0.5) ?? k;
  assert.equal(k, null);
  d.feed(0.25, false, 0.5, -0.5);
  assert.equal(d.seconds, 0);
  k = null;
  for (let t = 0; t < I.IMPRINT_SEC / 2 - 1e-9; t += 0.25) k = d.feed(0.25, true, 0.6, -0.4) ?? k;   // calm half...
  for (let t = 0; t < I.IMPRINT_SEC / 2 + 0.3 && !k; t += 0.25) k = d.feed(0.25, true, 0.1, 0.9) ?? k;  // ...then bright: mean v > 0, a > 0.15
  assert.equal(k, "beacon");
  assert.equal(d.seconds, 0);
  assert.equal(d.feed(0.25, true, NaN, 0), null);
  assert.equal(d.feed(-1, true, 0, 0), null);
  // isles: spacing, cap, counts
  const S = new I.Isles();
  assert.ok(S.add(0, 0, "bloom", 1));
  assert.equal(S.add(I.IMPRINT_SPACING - 0.1, 0, "cairn", 2), null);
  assert.ok(S.add(I.IMPRINT_SPACING + 0.1, 0, "stormglass", 3));
  assert.equal(S.add(NaN, 0, "bloom", 4), null);
  assert.deepEqual(S.counts(), { bloom: 1, beacon: 0, cairn: 0, stormglass: 1, cleared: 0 });
  assert.equal(S.near(5.2, 0, 1, m => m.kind === "stormglass").kind, "stormglass");
  for (let i = 0; i < I.IMPRINT_MAX + 20; i++) S.add(100 + i * 10, 0, "beacon", i);
  assert.equal(S.marks.length, I.IMPRINT_MAX);
  // parse: drops malformed marks, keeps cleared only on stormglass, caps the list
  const P = I.parseImprints([{ x: 1, z: 2, kind: "bloom", cleared: true, t: 5 }, { x: "a", z: 0, kind: "bloom" }, { x: 0, z: 0, kind: "dragon" },
    { x: 3, z: 4, kind: "stormglass", cleared: true }, null, { x: 1e9, z: 0, kind: "cairn" }]);
  assert.deepEqual(P, [{ x: 1, z: 2, kind: "bloom", cleared: false, t: 5 }, { x: 3, z: 4, kind: "stormglass", cleared: true, t: 0 }]);
  assert.deepEqual(I.parseImprints("nope"), []);
  assert.equal(I.parseImprints(Array.from({ length: I.IMPRINT_MAX + 5 }, (_, i) => ({ x: i, z: 0, kind: "cairn" }))).length, I.IMPRINT_MAX);
  console.log("imprints OK: kinds by state, dwell timing and reset, spacing, cap, stored marks validated");
}

// ---------------------------------------------------------------- graphics: tier pick and the quality governor
{
  const Gx = require(join(D, "graphics.cjs"));
  const sig = (o) => ({ param: null, software: false, mobile: false, ios: false, headset: false, cores: 8, memoryGB: 8, floatTargets: true, perfMode: false, ...o });
  assert.deepEqual(Gx.pickTier(sig({})), { tier: "high", pinned: false });
  assert.equal(Gx.pickTier(sig({ cores: 2 })).tier, "medium");
  assert.equal(Gx.pickTier(sig({ mobile: true, ios: true, cores: 2, memoryGB: null })).tier, "medium", "iPhone: capped core count ignored");
  assert.equal(Gx.pickTier(sig({ mobile: true, memoryGB: 2 })).tier, "low");
  assert.equal(Gx.pickTier(sig({ headset: true })).tier, "medium", "VR headsets get the medium material path");
  assert.equal(Gx.pickTier(sig({ perfMode: true })).tier, "low", "performance mode is seen by the tier pick");
  assert.equal(Gx.pickTier(sig({ software: true })).tier, "low");
  assert.equal(Gx.pickTier(sig({ floatTargets: false })).tier, "low", "no half-float targets: no HDR pass");
  assert.deepEqual(Gx.pickTier(sig({ param: "medium", software: true })), { tier: "medium", pinned: true });
  assert.deepEqual(Gx.pickTier(sig({ param: "high", floatTargets: false })), { tier: "low", pinned: true });
  assert.deepEqual(Gx.effectLadder("high", false, true), [{ post: false, bloom: false, refl: 0 }], "performance mode: the plain render only");

  const tag = (r) => `${r.post ? "P" : "-"}${r.bloom ? "B" : "-"}${r.refl ? "R" : "-"}@${r.pr}${r.near ? "n" : ""}`;
  const phone = Gx.buildLadder(Gx.effectLadder("medium", false, false), 1.5, true);
  assert.equal(phone.rungs.map(tag).join(" "), "PBR@1.5 PBR@1.27 PBR@1.08 PBR@1 PB-@1 P--@1 P--@0.8 ---@0.8 ---@0.64 ---@0.6 ---@0.6n ---@0.45n");
  assert.equal(tag(phone.rungs[phone.start]), "PBR@1", "start modest at 1x with every effect");
  const desk = Gx.buildLadder(Gx.effectLadder("high", false, false), 2, false);
  assert.equal(desk.rungs.slice(desk.start).map(tag).join(" "), "PBR@1 PB-@1 P--@1 ---@1 ---@0.8 ---@0.64 ---@0.6 ---@0.6n ---@0.45n");
  for (const [m, hz] of [[1 / 30, 30], [1 / 60, 60], [0.0111, 90], [1 / 120, 120], [0.025, 60], [0.04, 60], [0.2, 60]]) assert.equal(Math.round(1 / Gx.snapInterval(m)), hz, `snap ${m}`);

  // a frame-time model: the GPU cost of a rung, presented on the display's next vsync (or a cap)
  const costOf = (base) => (r) => base * r.pr * r.pr + (r.post ? 0.001 : 0) + (r.bloom ? 0.0015 : 0) + (r.refl ? 0.003 : 0);
  function run(gov, seconds, interval, cost, opts = {}) {
    const log = [];
    let t = 0, n = 0;
    while (t < seconds) {
      let dt = Math.ceil((cost(gov.rung) - 1e-9) / interval) * interval;
      if (opts.jitter) dt += (n % 7 === 3 ? interval : 0);
      if (opts.spikeEvery && n > 0 && n % opts.spikeEvery === 0) dt = 0.3;
      const r = gov.tick(dt, opts.same);
      if (r) log.push(`${r}:${tag(gov.rung)}`);
      t += dt; n++;
    }
    return log;
  }
  const fresh = (L = phone) => new Gx.Governor(L.rungs, L.start);

  // iPhone in Low Power Mode: steady 30 fps from the start is the cap, not slowness: nothing is shed
  let g = fresh();
  let log = run(g, 120, 1 / 30, costOf(0.008));
  assert.equal(Math.round(1 / g.baseline), 30);
  assert.deepEqual(log.slice(0, 2).map(x => x.split(":")[0]), ["probe", "probe"], `one-second warm-up probe: ${log}`);
  assert.ok(!log.some(x => x.startsWith("shed")), `30 fps cap must not shed: ${log}`);
  assert.ok(g.rung.post && g.rung.bloom && g.rung.refl && g.rung.pr === 1, `every effect kept at 30 fps, no supersampling: ${tag(g.rung)}`);
  // a 90 Hz screen with headroom: stays put (and may supersample)
  g = fresh(); log = run(g, 120, 1 / 90, costOf(0.004));
  assert.equal(Math.round(1 / g.baseline), 90);
  assert.ok(g.rung.post && g.rung.bloom && g.rung.refl && g.rung.pr >= 1, `90 Hz keeps every effect: ${tag(g.rung)} ${log}`);
  // a real GPU overload on a 60 Hz phone: one step at a time, in ladder order, until frames fit
  g = fresh(); log = run(g, 12, 1 / 60, costOf(0.016));
  // (it ran at a steady 30 fps: the warm-up probe found that 60 is possible without the post pass)
  assert.equal(Math.round(1 / g.baseline), 60);
  assert.deepEqual(log.filter(x => !x.startsWith("probe")).slice(0, 3), ["shed:PB-@1", "shed:P--@1", "shed:P--@0.8"], `overload order: ${log}`);
  assert.ok(costOf(0.016)(g.rung) <= 1 / 60 + 1e-9, `ends on a rung that fits: ${tag(g.rung)}`);
  // recovery: the load goes away (a heavy scene left behind) and the effects come back
  log = run(g, 240, 1 / 60, costOf(0.003));
  assert.ok(g.rung.post && g.rung.bloom && g.rung.refl, `recovered: ${tag(g.rung)} ${log}`);
  // no oscillation: a load right at the edge of one step sheds and raises it at most twice, then it stays off
  g = fresh(); log = run(g, 600, 1 / 60, costOf(0.0125));
  const sheds = log.filter(x => x === "shed:PB-@1").length;
  assert.ok(sheds >= 1 && sheds <= 2, `edge step shed ${sheds} times: ${log}`);
  assert.ok(log.length <= 6, `no ping-pong over 10 minutes: ${log}`);
  assert.equal(tag(g.rung), "PB-@1");
  // Low Power Mode switched on mid-session: one shed is tried, nothing changes, so it is a cap: the step comes back
  g = fresh(); run(g, 30, 1 / 60, costOf(0.003));
  log = run(g, 60, 1 / 30, costOf(0.003));
  assert.equal(Math.round(1 / g.baseline), 30, `cap adopted: ${log}`);
  assert.ok(log.some(x => x.startsWith("probe")) && g.rung.post && g.rung.bloom && g.rung.refl, `effects kept after the cap probe: ${tag(g.rung)} ${log}`);
  // lone long frames (shader compiles, GC) and a hidden tab are ignored
  g = fresh(); log = run(g, 120, 1 / 60, costOf(0.003), { spikeEvery: 150 });
  assert.ok(!log.some(x => x.startsWith("shed")), `spikes must not shed: ${log}`);
  g = fresh(); run(g, 10, 1 / 60, costOf(0.003)); assert.equal(g.tick(8), null); assert.equal(g.tick(0.3), null);
  // a crawling page (software GL at about one frame a second): no ten-frame warm-up wait, every frame counts
  const lowL = Gx.buildLadder(Gx.effectLadder("low", false, false), 1, false);
  g = new Gx.Governor(lowL.rungs, lowL.start);
  for (let tt = 0; tt < 20; tt += 0.8) g.tick(0.8);
  assert.equal(tag(g.rung), "---@0.45n", "a crawling page reaches the last resort");
  // phone VR draws no reflection: shedding it would change nothing, so that noop step is skipped
  const same = (a, b) => a.post === b.post && a.bloom === b.bloom && a.pr === b.pr && a.near === b.near;
  g = fresh(); log = run(g, 20, 1 / 60, costOf(0.0125), { same });
  assert.equal(log.filter(x => !x.startsWith("probe"))[0], "shed:P--@1", `stereo skips the reflection step: ${log}`);
  // a new ladder (performance mode off again) starts over at its start and can climb the scale steps
  g = fresh(); run(g, 60, 1 / 60, costOf(0.016));
  g.reset(phone.rungs, phone.start);
  assert.equal(g.level, phone.start);
  log = run(g, 120, 1 / 60, costOf(0.002));
  assert.ok(g.level < phone.start, `climbs above 1x when there is headroom: ${tag(g.rung)} ${log}`);
  console.log("graphics OK: tier pick, ladders, display-rate baseline (30 fps cap and 90 Hz kept), overload sheds in order, recovery, no oscillation, mid-session cap, spikes ignored, crawling page steps down, stereo noop skipped");
}

console.log("all app tests passed");
