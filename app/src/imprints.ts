/** Imprints: what the mind leaves on the islands.
 *
 * Ashore, standing still while one state holds leaves a lasting mark where you stood. The kind follows the decoded
 * state over that time (valence v, arousal a, each -1..1):
 *   bloom       v >= 0, a <  0.15   a flowering tree (calm)
 *   beacon      v >= 0, a >= 0.15   a standing stone with a light on top (bright, engaged)
 *   cairn       v <  0, a <  0      a cairn with glowing moss (low, quiet)
 *   stormglass  v <  0, a >= 0      a dark crystal (stormy); standing calm beside it later clears it
 * Marks persist per world (its seed), so a returning voyager finds them where they were left.
 * Pure logic, no three.js: tested in tests/test_app.mjs. */

export type ImprintKind = "bloom" | "beacon" | "cairn" | "stormglass";
export const IMPRINT_KINDS: ImprintKind[] = ["bloom", "beacon", "cairn", "stormglass"];
export interface Imprint { x: number; z: number; kind: ImprintKind; cleared: boolean; t: number }

/** Seconds a state must hold, standing still, to leave a mark. */
export const IMPRINT_SEC = 6;
/** No two marks closer than this (world units). */
export const IMPRINT_SPACING = 5;
/** Most marks kept per world (oldest dropped first). */
export const IMPRINT_MAX = 300;
/** Calm needed beside a stormglass to clear it (seconds). */
export const CLEAR_SEC = 6;
export const CLEAR_RADIUS = 6;

export function kindFor(v: number, a: number): ImprintKind {
  if (v >= 0) return a < 0.15 ? "bloom" : "beacon";
  return a < 0 ? "cairn" : "stormglass";
}
/** Whether a state counts as calm (clears a stormglass). */
export const isCalm = (v: number, a: number) => kindFor(v, a) === "bloom";

/** Validate stored marks: anything malformed is dropped, the list is capped and finite. */
export function parseImprints(raw: unknown): Imprint[] {
  if (!Array.isArray(raw)) return [];
  const out: Imprint[] = [];
  for (const r of raw) {
    if (!r || typeof r !== "object") continue;
    const o = r as Record<string, unknown>;
    const x = Number(o.x), z = Number(o.z), t = Number(o.t);
    if (!Number.isFinite(x) || !Number.isFinite(z) || Math.abs(x) > 1e6 || Math.abs(z) > 1e6) continue;
    if (!IMPRINT_KINDS.includes(o.kind as ImprintKind)) continue;
    out.push({ x, z, kind: o.kind as ImprintKind, cleared: o.kind === "stormglass" && o.cleared === true, t: Number.isFinite(t) ? t : 0 });
  }
  return out.slice(-IMPRINT_MAX);
}

/** Accumulates a held state while standing still. feed() returns the kind to imprint once IMPRINT_SEC of stillness
 * has passed (the mean state over that time decides it), then starts over; moving resets it. */
export class Dwell {
  private t = 0; private sv = 0; private sa = 0;
  get seconds(): number { return this.t; }
  get progress(): number { return Math.min(1, this.t / IMPRINT_SEC); }
  reset() { this.t = 0; this.sv = 0; this.sa = 0; }
  feed(dt: number, still: boolean, v: number, a: number): ImprintKind | null {
    if (!still || !(dt > 0) || !Number.isFinite(v) || !Number.isFinite(a)) { if (!still) this.reset(); return null; }
    this.t += dt; this.sv += v * dt; this.sa += a * dt;
    if (this.t < IMPRINT_SEC) return null;
    const k = kindFor(this.sv / this.t, this.sa / this.t);
    this.reset();
    return k;
  }
}

/** The marks of one world, with spacing and cap rules. */
export class Isles {
  marks: Imprint[] = [];
  constructor(marks: Imprint[] = []) { this.marks = parseImprints(marks); }
  /** The nearest mark within r of (x, z), or null. */
  near(x: number, z: number, r: number, pred: (m: Imprint) => boolean = () => true): Imprint | null {
    let best: Imprint | null = null, bd = r;
    for (const m of this.marks) {
      if (!pred(m)) continue;
      const d = Math.hypot(m.x - x, m.z - z);
      if (d <= bd) { bd = d; best = m; }
    }
    return best;
  }
  /** Add a mark unless one is closer than IMPRINT_SPACING. Returns it, or null. */
  add(x: number, z: number, kind: ImprintKind, t: number): Imprint | null {
    if (!Number.isFinite(x) || !Number.isFinite(z) || this.near(x, z, IMPRINT_SPACING)) return null;
    const m: Imprint = { x, z, kind, cleared: false, t };
    this.marks.push(m);
    if (this.marks.length > IMPRINT_MAX) this.marks.splice(0, this.marks.length - IMPRINT_MAX);
    return m;
  }
  counts(): Record<ImprintKind | "cleared", number> {
    const c = { bloom: 0, beacon: 0, cairn: 0, stormglass: 0, cleared: 0 };
    for (const m of this.marks) { c[m.kind]++; if (m.cleared) c.cleared++; }
    return c;
  }
}
