// The look of each imprint (imprints.ts): a solid body lit like the land, and a glowing part drawn additively so it
// reads at night. One merged geometry per part (two draw calls a mark), shared by every mark of that kind.
import * as THREE from "three";
import { merge } from "./creatures";
import type { ImprintKind } from "./imprints";

type RGB = [number, number, number];
const hex = (h: string): RGB => { const c = new THREE.Color(h); return [c.r, c.g, c.b]; };
const mix = (a: RGB, b: RGB, t: number): RGB => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
const at = (g: THREE.BufferGeometry, x: number, y: number, z: number, sx = 1, sy = 1, sz = 1, ry = 0) => {
  g.scale(sx, sy, sz); g.rotateY(ry); g.translate(x, y, z); return g;
};

export interface ImprintGeometry { body: THREE.BufferGeometry; glow: THREE.BufferGeometry; height: number }

/** Geometry for a mark of this kind (a cleared stormglass turns from storm-dark to clear). Deterministic. */
export function imprintGeometry(kind: ImprintKind, cleared = false): ImprintGeometry {
  if (kind === "bloom") {   // a flowering tree: a slim trunk and a cloud of blossom
    const bark = hex("#5b4334"), lo = hex("#d98ca3"), hi = hex("#f7dde5");
    const parts = [at(new THREE.CylinderGeometry(0.07, 0.13, 1.7, 7), 0, 0.85, 0)];
    const crowns: [number, number, number, number][] = [[0, 2.05, 0, 0.78], [0.5, 1.8, 0.2, 0.55], [-0.45, 1.85, -0.25, 0.58], [0.1, 1.75, -0.5, 0.5], [-0.2, 2.45, 0.25, 0.5]];
    for (const [x, y, z, r] of crowns) parts.push(at(new THREE.IcosahedronGeometry(r, 1), x, y, z, 1, 0.82, 1));
    const body = merge(parts, (_x, y) => (y < 1.35 ? bark : mix(lo, hi, Math.min(1, (y - 1.3) / 1.4))));
    const petals: THREE.BufferGeometry[] = [];
    for (let i = 0; i < 9; i++) {
      const a = i * 2.399, r = 0.55 + (i % 3) * 0.22;
      petals.push(at(new THREE.OctahedronGeometry(0.06, 0), Math.cos(a) * r, 1.55 + (i % 4) * 0.28, Math.sin(a) * r));
    }
    return { body, glow: merge(petals, () => hex("#ffc6d6")), height: 2.9 };
  }
  if (kind === "beacon") {   // a standing stone, a light resting on top
    const stone = hex("#8d8a82"), dark = hex("#6b6862");
    const g = new THREE.CylinderGeometry(0.24, 0.36, 2.4, 5);
    const body = merge([at(g, 0, 1.2, 0, 1, 1, 0.75, 0.4), at(new THREE.DodecahedronGeometry(0.32, 0), 0.4, 0.12, 0.25, 1, 0.5, 1)], (_x, y) => mix(dark, stone, Math.min(1, y / 2.4)));
    const glow = merge([at(new THREE.IcosahedronGeometry(0.2, 1), 0, 2.62, 0), at(new THREE.IcosahedronGeometry(0.34, 1), 0, 2.62, 0)], (x, y) => (Math.hypot(x, y - 2.62) < 0.22 ? hex("#fff1c4") : hex("#d79a3c")));
    return { body, glow, height: 3 };
  }
  if (kind === "cairn") {   // stacked stones with glowing moss at the foot
    const s0 = hex("#6f6a64"), s1 = hex("#9a948b");
    const rs = [0.46, 0.38, 0.31, 0.24, 0.17];
    const parts: THREE.BufferGeometry[] = [];
    let y = 0;
    rs.forEach((r, i) => { y += r * (i === 0 ? 0.7 : 1.25); parts.push(at(new THREE.DodecahedronGeometry(r, 0), (i % 2 ? 0.04 : -0.03), y, (i % 2 ? -0.03 : 0.02), 1, 0.62, 1, i * 0.7)); });
    const body = merge(parts, (_x, yy) => mix(s0, s1, Math.min(1, yy / 1.6)));
    const moss: THREE.BufferGeometry[] = [];
    for (let i = 0; i < 6; i++) { const a = i * 1.047 + 0.3; moss.push(at(new THREE.IcosahedronGeometry(0.13, 0), Math.cos(a) * 0.55, 0.05, Math.sin(a) * 0.55, 1.3, 0.45, 1.3)); }
    return { body, glow: merge(moss, () => hex("#7fe0c4")), height: 1.9 };
  }
  // stormglass: tall crystals leaning out of one root; dark and lit from within by a red core until calm clears it
  const deep = cleared ? hex("#9fd8e4") : hex("#2a2440"), edge = cleared ? hex("#e8fbff") : hex("#5c3b6e");
  const xs: [number, number, number, number, number][] = [[0, 0.95, 0, 1.1, 0], [0.35, 0.7, 0.1, 0.8, 0.45], [-0.3, 0.75, 0.2, 0.85, -0.4], [0.1, 0.6, -0.35, 0.7, 0.3], [-0.15, 0.55, -0.25, 0.6, -0.2]];
  const parts = xs.map(([x, y, z, s, lean]) => { const g = new THREE.OctahedronGeometry(0.32 * s, 0); g.scale(1, 2.6, 1); g.rotateZ(lean); return at(g, x, y * s, z); });
  const body = merge(parts, (_x, y) => mix(deep, edge, Math.min(1, y / 2)));
  const glow = merge([at(new THREE.OctahedronGeometry(0.16, 0), 0, 0.9, 0, 1, 2.2, 1)], () => (cleared ? hex("#9ff6ff") : hex("#ff4d5e")));
  return { body, glow, height: 2.4 };
}
