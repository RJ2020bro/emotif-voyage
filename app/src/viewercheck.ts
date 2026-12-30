// Viewer check: does the phone headset press on the temples and add muscle noise to the EEG?
// Muscle (EMG) power dominates EEG above about 20 Hz and is largest at the temporal sites (Goncharova et al. 2003),
// so the check compares 30-45 Hz power at the temporal channels with the viewer off and then on, the wearer
// sitting still both times. Each phase keeps only clean windows and takes the median, so one blink or swallow
// does not decide it.
import type { WindowEvent } from "./engine";

export const GAMMA = 4;                 // index of the 30-45 Hz band in dsp.ts BANDS
export const PHASE_S = 20;
export const LIMIT = 1.5;               // more than 1.5x the viewer-off power counts as added muscle noise (our threshold)
const TEMPORAL = ["T7", "T8", "TP9", "TP10", "T3", "T4", "T5", "T6", "TP7", "TP8", "P7", "P8"];

export type ViewerPhase = "idle" | "off" | "on" | "done";
export type ViewerResult = { channel: string; off: number; on: number; ratio: number; ok: boolean }[];

export function median(a: number[]): number {
  if (!a.length) return NaN;
  const s = [...a].sort((x, y) => x - y), m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

/** The channels the check reads: the temporal ones when the montage has them, otherwise all. */
export function checkChannels(names: string[]): number[] {
  const t = names.map((n, i) => (TEMPORAL.includes(n) ? i : -1)).filter(i => i >= 0);
  return t.length ? t : names.map((_, i) => i);
}

/** Per channel: median 30-45 Hz power with the viewer off and on, their ratio, and whether it stays under LIMIT. */
export function compare(names: string[], off: number[][], on: number[][]): ViewerResult {
  return checkChannels(names).map(c => {
    const a = median(off.map(w => w[c]).filter(Number.isFinite)), b = median(on.map(w => w[c]).filter(Number.isFinite));
    const ratio = b / Math.max(a, 1e-9);
    return { channel: names[c], off: a, on: b, ratio, ok: Number.isFinite(ratio) && ratio <= LIMIT };
  });
}

export class ViewerCheck {
  phase: ViewerPhase = "idle";
  t0 = 0;
  off: number[][] = [];
  on: number[][] = [];
  result: ViewerResult | null = null;
  constructor(private names: () => string[], private cue: (phase: ViewerPhase) => void) {}
  start(now: number) { this.phase = "off"; this.t0 = now; this.off = []; this.on = []; this.result = null; this.cue("off"); }
  cancel() { this.phase = "idle"; }
  /** Feed every engine window; returns true when the phase changed. */
  feed(ev: WindowEvent, now: number): boolean {
    if (this.phase !== "off" && this.phase !== "on") return false;
    if (!ev.reject && ev.bandPower) (this.phase === "off" ? this.off : this.on).push(ev.bandPower.map(b => b[GAMMA]));
    if (now - this.t0 < PHASE_S * 1000) return false;
    if (this.phase === "off") { this.phase = "on"; this.t0 = now; this.cue("on"); return true; }
    this.phase = "done"; this.result = compare(this.names(), this.off, this.on); this.cue("done");
    return true;
  }
  remaining(now: number) { return Math.max(0, Math.ceil(PHASE_S - (now - this.t0) / 1000)); }
  /** One plain line for the panel. */
  summary(): string {
    const R = this.result;
    if (!R || !R.length) return "";
    if (this.off.length < 5 || this.on.length < 5) return "Too few clean windows. Sit still and run the check again.";
    const bad = R.filter(r => !r.ok), list = R.map(r => `${r.channel} ${r.ratio.toFixed(2)}x`).join(", ");
    return bad.length
      ? `The viewer adds muscle noise at ${bad.map(r => r.channel).join(" and ")} (${list}, 30-45 Hz, viewer on vs off). Loosen the strap or move the frame off the temples, then check again.`
      : `No added muscle noise (${list}, 30-45 Hz, viewer on vs off). The viewer is fine for a session.`;
  }
}
