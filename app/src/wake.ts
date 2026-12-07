// The ship's wake: foam strips on the water that trail points on the hull (stern wake, the two arms of the bow wave).
import * as THREE from "three";

/** Foam for the wake: soft-edged across the strip (u), streaky and broken along it (v). Null outside a browser. */
export function foamTexture(): THREE.Texture | null {
  if (typeof document === "undefined") return null;
  const W = 64, H = 256, c = document.createElement("canvas");
  c.width = W; c.height = H;
  const g = c.getContext("2d");
  if (!g) return null;
  const img = g.createImageData(W, H);
  let seed = 11;
  const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
  const blobs: [number, number, number][] = [];
  for (let k = 0; k < 140; k++) blobs.push([rnd() * W, rnd() * H, 2 + rnd() * 7]);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const u = x / (W - 1), edge = Math.sin(Math.PI * u) ** 1.5;
    let f = 0.25 + 0.2 * Math.sin(y * 0.21 + Math.sin(x * 0.4) * 2) * Math.sin(x * 0.7);
    for (const [bx, by, r] of blobs) { let dy = Math.abs(y - by); dy = Math.min(dy, H - dy); const d = Math.hypot(x - bx, dy); if (d < r) f += (1 - d / r) * 0.6; }
    const i = (y * W + x) * 4;
    img.data[i] = img.data[i + 1] = img.data[i + 2] = 255;
    img.data[i + 3] = Math.round(255 * Math.min(1, f) * edge);
  }
  g.putImageData(img, 0, 0);
  const t = new THREE.CanvasTexture(c);
  t.wrapT = THREE.RepeatWrapping;
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

/** A foam strip on the water that trails a point on the ship: samples age, drift sideways and widen, then fade. */
export class Ribbon {
  readonly mesh: THREE.Mesh;
  private s: { x: number; z: number; t: number; dx: number; dz: number; k: number }[] = [];
  private pos: Float32Array; private col: Float32Array; private uv: Float32Array;
  constructor(private n: number, mat: THREE.Material, private w0: number, private grow: number, private drift: number, private life: number) {
    const g = new THREE.BufferGeometry();
    this.pos = new Float32Array(n * 2 * 3); this.col = new Float32Array(n * 2 * 4); this.uv = new Float32Array(n * 2 * 2);
    g.setAttribute("position", new THREE.BufferAttribute(this.pos, 3).setUsage(THREE.DynamicDrawUsage));
    g.setAttribute("color", new THREE.BufferAttribute(this.col, 4).setUsage(THREE.DynamicDrawUsage));
    g.setAttribute("uv", new THREE.BufferAttribute(this.uv, 2).setUsage(THREE.DynamicDrawUsage));
    const idx: number[] = [];
    for (let i = 0; i < n - 1; i++) { const a = i * 2; idx.push(a, a + 1, a + 2, a + 1, a + 3, a + 2); }
    g.setIndex(idx);
    g.setDrawRange(0, 0);
    this.mesh = new THREE.Mesh(g, mat);
    this.mesh.frustumCulled = false;
  }
  /** A new sample at (x, z), drifting along (dx, dz); k = 0..1 strength (speed). */
  push(x: number, z: number, t: number, dx: number, dz: number, k: number) {
    this.s.push({ x, z, t, dx, dz, k });
    if (this.s.length > this.n - 1) this.s.shift();   // one slot stays free for the live head point
  }
  clear() { this.s = []; this.mesh.geometry.setDrawRange(0, 0); }
  update(now: number, y: number, head: { x: number; z: number } | null, scroll: number) {
    const S = this.s;
    while (S.length && now - S[0].t > this.life) S.shift();
    while (S.length + (head ? 1 : 0) > this.n) S.shift();
    const m = S.length + (head ? 1 : 0);
    if (m < 2) { this.mesh.geometry.setDrawRange(0, 0); return; }
    let len = 0, px = 0, pz = 0;
    for (let j = 0; j < m; j++) {
      const i = m - 1 - j;   // newest first, so the strip starts at the ship
      const q = i < S.length ? S[i] : null;
      const age = q ? now - q.t : 0, k = q ? q.k : (S.length ? S[S.length - 1].k : 0);
      const x = q ? q.x + q.dx * age * this.drift : head!.x, z = q ? q.z + q.dz * age * this.drift : head!.z;
      if (j > 0) len += Math.hypot(x - px, z - pz);
      // across the strip: perpendicular to the strip direction
      const nxt = i - 1 >= 0 ? S[i - 1] : null;
      let tx = nxt ? (nxt.x + nxt.dx * (now - nxt.t) * this.drift) - x : x - px, tz = nxt ? (nxt.z + nxt.dz * (now - nxt.t) * this.drift) - z : z - pz;
      const tl = Math.hypot(tx, tz) || 1; tx /= tl; tz /= tl;
      const hw = this.w0 + age * this.grow, fade = (1 - age / this.life) ** 1.5 * k * Math.min(1, j / 2 + 0.3);
      const o = j * 2;
      this.pos.set([x - tz * hw, y, z + tx * hw, x + tz * hw, y, z - tx * hw], o * 3);
      this.col.set([1, 1, 1, fade, 1, 1, 1, fade], o * 4);
      const v = len * 0.12 + scroll;
      this.uv.set([0, v, 1, v], o * 2);
      px = x; pz = z;
    }
    const g = this.mesh.geometry;
    (g.attributes.position as THREE.BufferAttribute).needsUpdate = true;
    (g.attributes.color as THREE.BufferAttribute).needsUpdate = true;
    (g.attributes.uv as THREE.BufferAttribute).needsUpdate = true;
    g.setDrawRange(0, (m - 1) * 6);
  }
}
