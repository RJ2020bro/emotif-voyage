// Procedural soundscape for the voyage, made with Web Audio and no recordings:
//   sea    brown noise through a low-pass, swelling with the waves; in a stage the swell follows the breathing
//          pace (rising as you breathe in, falling away as you breathe out), so the sound guides the breath too
//   wash   a softer high band of the same noise: foam along the hull, louder with speed and whitecaps
//   wind   band-passed noise whose pitch and loudness follow the wind and the storm
//   creak  a short, low wooden groan now and then, more often in rough water
//   cues   soft bells: a stage begins, the gate opens, a stage is cleared, a lantern is lit
// Every level glides (time constants 0.3-2 s) and the master stays quiet, so nothing is sudden or loud.
// A browser only starts audio after a click: start() must be called from one.

export type AudioState = {
  storm: number;          // 0..1
  wind: number;           // 0..1
  speed: number;          // world units per second
  breath: number | null;  // 0 (out) .. 1 (in) while the breathing pace is shown, else null
  rough: number;          // 0..1 whitecaps
};
export type Cue = "stage" | "gate" | "cleared" | "lantern" | "whale" | "ashore" | "imprint";

const clamp01 = (x: number) => Math.max(0, Math.min(1, Number.isFinite(x) ? x : 0));

export class Ambience {
  private ctx: AudioContext | null = null;
  private master: GainNode | null = null;
  private seaGain!: GainNode; private seaLP!: BiquadFilterNode;
  private washGain!: GainNode;
  private windGain!: GainNode; private windBP!: BiquadFilterNode;
  private nextCreak = 0;
  private t = 0;
  volume = 0.55;
  get running(): boolean { return this.ctx !== null && this.ctx.state !== "closed"; }

  start(): void {
    if (this.ctx) { void this.ctx.resume(); return; }
    const Ctx = window.AudioContext ?? (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!Ctx) throw new Error("This browser has no Web Audio.");
    const ctx = new Ctx();
    this.ctx = ctx;
    const master = ctx.createGain();
    master.gain.value = 0;
    master.gain.setTargetAtTime(this.volume, ctx.currentTime, 1.2);   // fade in
    master.connect(ctx.destination);
    this.master = master;
    // 6 s of brown noise (integrated white noise), looped: the bed for the sea, the wash and the wind
    const len = ctx.sampleRate * 6, buf = ctx.createBuffer(2, len, ctx.sampleRate);
    for (let ch = 0; ch < 2; ch++) {
      const d = buf.getChannelData(ch);
      let last = 0;
      for (let i = 0; i < len; i++) { last = (last + 0.02 * (Math.random() * 2 - 1)) / 1.02; d[i] = last * 3.5; }
      for (let i = 0; i < 2048; i++) { const k = i / 2048; d[i] = d[i] * k + d[len - 2048 + i] * (1 - k); }   // seamless loop
    }
    const src = (rate: number) => { const s = ctx.createBufferSource(); s.buffer = buf; s.loop = true; s.playbackRate.value = rate; s.start(); return s; };
    this.seaLP = ctx.createBiquadFilter(); this.seaLP.type = "lowpass"; this.seaLP.frequency.value = 500;
    this.seaGain = ctx.createGain(); this.seaGain.gain.value = 0.25;
    src(1).connect(this.seaLP).connect(this.seaGain).connect(master);
    const hp = ctx.createBiquadFilter(); hp.type = "bandpass"; hp.frequency.value = 2600; hp.Q.value = 0.6;
    this.washGain = ctx.createGain(); this.washGain.gain.value = 0.05;
    src(1.7).connect(hp).connect(this.washGain).connect(master);
    this.windBP = ctx.createBiquadFilter(); this.windBP.type = "bandpass"; this.windBP.frequency.value = 700; this.windBP.Q.value = 4;
    this.windGain = ctx.createGain(); this.windGain.gain.value = 0;
    src(2.3).connect(this.windBP).connect(this.windGain).connect(master);
    this.nextCreak = ctx.currentTime + 5;
  }

  set muted(on: boolean) {
    if (!this.ctx || !this.master) return;
    this.master.gain.setTargetAtTime(on ? 0 : this.volume, this.ctx.currentTime, 0.4);
  }

  /** Pause while the page is hidden (another tab, a minimised window), resume when it shows again. */
  pause(on: boolean): void {
    const c = this.ctx;
    if (!c || c.state === "closed") return;
    if (on) void c.suspend(); else void c.resume();
  }

  stop(): void {
    const c = this.ctx;
    this.ctx = null; this.master = null;
    if (c) void c.close();
  }

  /** Once per frame with the world's state. */
  update(dt: number, s: AudioState): void {
    const ctx = this.ctx;
    if (!ctx || ctx.state !== "running") return;
    this.t += dt;
    const now = ctx.currentTime, storm = clamp01(s.storm), wind = clamp01(s.wind), rough = clamp01(s.rough);
    // the swell: two slow waves, or the breathing pace when it is shown
    const swell = s.breath !== null ? clamp01(s.breath) : 0.5 + 0.3 * Math.sin(this.t * 0.55) + 0.2 * Math.sin(this.t * 0.23 + 1.3);
    this.seaGain.gain.setTargetAtTime(0.16 + 0.22 * swell + 0.12 * storm, now, 0.3);
    this.seaLP.frequency.setTargetAtTime(320 + 520 * swell + 600 * storm, now, 0.4);
    this.washGain.gain.setTargetAtTime(0.025 + 0.05 * clamp01(s.speed / 8) + 0.06 * rough, now, 0.6);
    const gust = 0.5 + 0.5 * Math.sin(this.t * 0.31) * Math.sin(this.t * 0.13 + 0.7);
    this.windGain.gain.setTargetAtTime((0.015 + 0.06 * wind + 0.1 * storm) * (0.6 + 0.4 * gust), now, 1.5);
    this.windBP.frequency.setTargetAtTime(500 + 500 * wind + 500 * storm + 250 * gust, now, 2);
    if (now > this.nextCreak) {
      this.creak(0.5 + 0.5 * rough);
      this.nextCreak = now + 7 + Math.random() * 9 * (1 - 0.6 * storm);
    }
  }

  /** A short wooden groan: a low sawtooth gliding down through a resonant filter. */
  private creak(level: number) {
    const ctx = this.ctx, m = this.master;
    if (!ctx || !m) return;
    const t0 = ctx.currentTime, o = ctx.createOscillator(), f = ctx.createBiquadFilter(), g = ctx.createGain();
    o.type = "sawtooth";
    const f0 = 70 + Math.random() * 40;
    o.frequency.setValueAtTime(f0, t0); o.frequency.exponentialRampToValueAtTime(f0 * 0.72, t0 + 0.9);
    f.type = "bandpass"; f.frequency.value = 380 + Math.random() * 200; f.Q.value = 7;
    g.gain.setValueAtTime(0, t0); g.gain.linearRampToValueAtTime(0.022 * level, t0 + 0.25); g.gain.exponentialRampToValueAtTime(0.0005, t0 + 1.0);
    o.connect(f).connect(g).connect(m);
    o.start(t0); o.stop(t0 + 1.05);
  }

  /** A distant whale: a low moan gliding up and down with a slow vibrato, far away (quiet, dark). */
  private whale() {
    const ctx = this.ctx!, m = this.master!, t0 = ctx.currentTime;
    const o = ctx.createOscillator(), v = ctx.createOscillator(), vg = ctx.createGain(), f = ctx.createBiquadFilter(), g = ctx.createGain();
    o.type = "triangle";
    o.frequency.setValueAtTime(150, t0); o.frequency.linearRampToValueAtTime(260, t0 + 1.4); o.frequency.exponentialRampToValueAtTime(110, t0 + 3.6);
    v.frequency.value = 5; vg.gain.value = 6; v.connect(vg).connect(o.frequency);
    f.type = "lowpass"; f.frequency.value = 600;
    g.gain.setValueAtTime(0, t0); g.gain.linearRampToValueAtTime(0.035, t0 + 0.8); g.gain.linearRampToValueAtTime(0.03, t0 + 2.6); g.gain.exponentialRampToValueAtTime(0.0005, t0 + 3.8);
    o.connect(f).connect(g).connect(m);
    o.start(t0); v.start(t0); o.stop(t0 + 3.9); v.stop(t0 + 3.9);
  }

  /** A soft bell: a few sine partials with slow decays. */
  cue(kind: Cue): void {
    const ctx = this.ctx, m = this.master;
    if (!ctx || !m || ctx.state !== "running") return;
    if (kind === "whale") { this.whale(); return; }
    const notes: Record<Exclude<Cue, "whale">, [number, number][]> = {   // [frequency Hz, onset s]
      stage: [[196, 0], [233.1, 0.5]],                     // a low minor second: the storm closes in
      gate: [[523.3, 0], [659.3, 0.18], [784, 0.36]],      // a rising major triad: the way is open
      cleared: [[392, 0], [587.3, 0.22], [784, 0.44], [987.8, 0.66]],
      lantern: [[440, 0], [880, 0.02]],
      ashore: [[293.7, 0], [392, 0.28]],                   // a soft rising fourth: feet on land, or back aboard
      imprint: [[523.3, 0], [659.3, 0.14], [784, 0.28], [1046.5, 0.42]],   // a slow open arpeggio: a mark grows
    };
    for (const [fr, on] of notes[kind]) {
      const t0 = ctx.currentTime + on;
      for (const [mul, amp, dec] of [[1, 0.06, 2.6], [2.01, 0.018, 1.4], [3.02, 0.008, 0.8]] as const) {
        const o = ctx.createOscillator(), g = ctx.createGain();
        o.type = "sine"; o.frequency.value = fr * mul;
        g.gain.setValueAtTime(0, t0); g.gain.linearRampToValueAtTime(amp, t0 + 0.02); g.gain.exponentialRampToValueAtTime(0.0001, t0 + dec);
        o.connect(g).connect(m);
        o.start(t0); o.stop(t0 + dec + 0.05);
      }
    }
  }
}
