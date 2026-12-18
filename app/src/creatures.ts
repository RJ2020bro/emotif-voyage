// Low-poly sea creatures built from a few lathed and extruded parts, merged into one geometry each (one draw call)
// and coloured per vertex: dark above, pale below (countershading), as the real animals are.
import * as THREE from "three";

type RGB = [number, number, number];

/** Concatenates non-indexed geometries that carry position and normal into one, adding a colour per vertex. */
export function merge(parts: THREE.BufferGeometry[], colour: (x: number, y: number, z: number) => RGB): THREE.BufferGeometry {
  const ps: number[] = [], ns: number[] = [], cs: number[] = [];
  for (const g0 of parts) {
    const g = g0.index ? g0.toNonIndexed() : g0;
    g.computeVertexNormals();
    const p = g.attributes.position as THREE.BufferAttribute, n = g.attributes.normal as THREE.BufferAttribute;
    for (let i = 0; i < p.count; i++) {
      const x = p.getX(i), y = p.getY(i), z = p.getZ(i);
      ps.push(x, y, z); ns.push(n.getX(i), n.getY(i), n.getZ(i)); cs.push(...colour(x, y, z));
    }
  }
  const out = new THREE.BufferGeometry();
  out.setAttribute("position", new THREE.Float32BufferAttribute(ps, 3));
  out.setAttribute("normal", new THREE.Float32BufferAttribute(ns, 3));
  out.setAttribute("color", new THREE.Float32BufferAttribute(cs, 3));
  out.computeBoundingSphere();
  return out;
}

/** A body of revolution along +x (head forward), from a profile of [radius, position along the body]. */
function body(profile: [number, number][], segs: number, widthK: number): THREE.BufferGeometry {
  const g = new THREE.LatheGeometry(profile.map(([r, y]) => new THREE.Vector2(r, y)), segs);
  g.rotateZ(-Math.PI / 2);   // the lathe axis (y) becomes the body axis (x)
  g.scale(1, 1, widthK);
  return g;
}

/** A thin fin from a 2-D outline in the x-y plane, given a thickness, then placed by the caller. */
function fin(outline: [number, number][], thick: number): THREE.BufferGeometry {
  const s = new THREE.Shape(outline.map(([x, y]) => new THREE.Vector2(x, y)));
  const g = new THREE.ExtrudeGeometry(s, { depth: thick, bevelEnabled: false });
  g.translate(0, 0, -thick / 2);
  return g;
}

const lerp3 = (a: RGB, b: RGB, k: number): RGB => [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k, a[2] + (b[2] - a[2]) * k];
const counter = (top: RGB, belly: RGB, y0: number, y1: number) => (_x: number, y: number) => lerp3(belly, top, Math.max(0, Math.min(1, (y - y0) / (y1 - y0))));

/** Bottlenose dolphin, 3.5 units nose to flukes: beak, melon, dorsal fin, flippers, flukes. */
export function dolphinGeometry(): THREE.BufferGeometry {
  const b = body([[0.0, -1.75], [0.1, -1.55], [0.2, -1.2], [0.36, -0.6], [0.46, 0.0], [0.46, 0.45], [0.38, 0.9], [0.27, 1.2], [0.12, 1.36], [0.08, 1.62], [0.0, 1.76]], 14, 0.82);
  const dorsal = fin([[-0.35, 0], [0.25, 0], [-0.05, 0.25], [-0.45, 0.62], [-0.3, 0.3]], 0.07); dorsal.translate(0.05, 0.38, 0);
  const flipL = fin([[0, 0], [0.32, 0], [-0.25, -0.5]], 0.05); flipL.rotateX(-0.9); flipL.translate(0.55, -0.22, 0.3);
  const flipR = fin([[0, 0], [0.32, 0], [-0.25, -0.5]], 0.05); flipR.rotateX(0.9); flipR.translate(0.55, -0.22, -0.3);
  const fluke = fin([[0, 0], [-0.3, 0.5], [-0.62, 0.62], [-0.45, 0.1], [-0.45, -0.1], [-0.62, -0.62], [-0.3, -0.5]], 0.05);
  fluke.rotateX(Math.PI / 2); fluke.translate(-1.62, 0, 0);
  return merge([b, dorsal, flipL, flipR, fluke], counter([0.3, 0.37, 0.43], [0.8, 0.82, 0.84], -0.25, 0.15));
}

/** Humpback whale, about 15 units long: knobbly head, long white-edged flippers, broad flukes. */
export function whaleGeometry(): THREE.BufferGeometry {
  const b = body([[0.0, -7.6], [0.35, -7.0], [0.8, -5.6], [1.5, -3.2], [1.95, -0.8], [2.05, 1.2], [1.85, 3.6], [1.5, 5.4], [1.0, 6.8], [0.4, 7.5], [0.0, 7.6]], 18, 0.9);
  const dorsal = fin([[-0.6, 0], [0.5, 0], [-0.3, 0.45]], 0.18); dorsal.translate(-2.8, 1.55, 0);
  const flipper = (s: number) => { const f = fin([[0, 0], [0.9, 0], [0.5, -2.2], [-0.3, -4.6], [-0.6, -4.4], [-0.2, -2.2]], 0.16); f.rotateX(s * 1.15); f.translate(2.6, -0.9, s * 1.5); return f; };
  const fluke = fin([[0, 0], [-0.9, 1.6], [-2.1, 2.6], [-1.6, 0.6], [-1.6, -0.6], [-2.1, -2.6], [-0.9, -1.6]], 0.16);
  fluke.rotateX(Math.PI / 2); fluke.translate(-7.2, 0, 0);
  return merge([b, dorsal, flipper(1), flipper(-1), fluke], (x, y, z) => {
    const base = counter([0.13, 0.15, 0.17], [0.62, 0.64, 0.66], -1.2, 0.2)(x, y);
    return Math.abs(z) > 2.2 && y < -0.5 ? lerp3(base, [0.85, 0.86, 0.87], 0.7) : base;   // pale flippers
  });
}
