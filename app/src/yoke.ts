// Yoked sham: the world replays the brain-driven inputs of an earlier real session (decoded affect, personal state,
// calm probability, focus/relax control), so a sham session has the same pacing, stages, gate openings and helm
// moves as a real one. Only the link to the present brain is cut. A trace is recorded from every real, calibrated
// session; replay loops it from the start.
import type { Command } from "./interact";

export type YokeSample = { v: number; a: number; cmd: Command; lvl: number; st: string | null; live: boolean; calm: number | null };
export type YokeTrace = { kind: "emotif-yoke"; version: 1; hop: number; recorded: string; samples: YokeSample[] };

const COMMANDS: readonly Command[] = ["idle", "focus", "relax"];
const MAX_SAMPLES = 4 * 60 * 30;   // 30 min at 4 windows per second

const fin = (x: unknown): x is number => typeof x === "number" && Number.isFinite(x);
const clamp1 = (x: number) => Math.max(-1, Math.min(1, x));

/** Validates untrusted JSON (an imported file or stored copy) into a trace, or throws with the reason. */
export function parseTrace(raw: unknown): YokeTrace {
  const o = raw as Partial<YokeTrace> | null;
  if (!o || o.kind !== "emotif-yoke" || o.version !== 1) throw new Error("not an Emotif yoke trace");
  if (!fin(o.hop) || o.hop <= 0 || o.hop > 5) throw new Error("bad window hop");
  if (!Array.isArray(o.samples) || o.samples.length < 8) throw new Error("trace too short");
  const samples = o.samples.slice(0, MAX_SAMPLES).map((s, i): YokeSample => {
    const x = s as Partial<YokeSample> | null;
    if (!x || !fin(x.v) || !fin(x.a) || !fin(x.lvl) || !COMMANDS.includes(x.cmd as Command)) throw new Error(`bad sample ${i}`);
    return {
      v: clamp1(x.v), a: clamp1(x.a), cmd: x.cmd as Command, lvl: Math.max(-3, Math.min(3, x.lvl)),
      st: typeof x.st === "string" && x.st.length <= 24 ? x.st : null, live: x.live === true,
      calm: fin(x.calm) ? Math.max(0, Math.min(1, x.calm)) : null,
    };
  });
  return { kind: "emotif-yoke", version: 1, hop: o.hop, recorded: typeof o.recorded === "string" ? o.recorded.slice(0, 40) : "", samples };
}

export class Yoke {
  /** Samples of the real session being recorded now. */
  private rec: YokeSample[] = [];
  /** The trace replayed in yoked mode, and the replay position. */
  trace: YokeTrace | null = null;
  private i = 0;

  constructor(readonly hop = 0.25) {}

  record(s: YokeSample) {
    this.rec.push(s);
    if (this.rec.length > MAX_SAMPLES) this.rec.shift();
  }

  get recorded(): number { return this.rec.length; }

  /** The recording so far as a trace, or null when it is too short to replay. */
  snapshot(): YokeTrace | null {
    if (this.rec.length < 8) return null;
    return { kind: "emotif-yoke", version: 1, hop: this.hop, recorded: new Date().toISOString(), samples: this.rec.slice() };
  }

  clearRecording() { this.rec = []; }

  load(t: YokeTrace) { this.trace = t; this.i = 0; }

  rewind() { this.i = 0; }

  /** Next replayed sample (one per decoded window), looping; null with no trace loaded. */
  next(): YokeSample | null {
    const t = this.trace;
    if (!t) return null;
    const s = t.samples[this.i % t.samples.length];
    this.i = (this.i + 1) % t.samples.length;
    return s;
  }

  /** Seconds of replay in the loaded trace. */
  get seconds(): number { return this.trace ? this.trace.samples.length * this.trace.hop : 0; }
}
