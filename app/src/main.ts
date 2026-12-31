import { Engine, emotionWord, fitCheck, type WindowEvent, type Normalization, type FitStatus, type Cleaning } from "./engine";
import { World, affectCss } from "./world";
import { ViewerCheck, PHASE_S, type ViewerPhase } from "./viewercheck";
import type { Landmark } from "./terrain";
import { STYLES, STYLE_LABELS, interpretPrompt, validateSpec, type Style, type WorldSpec } from "./worldspec";
import { Director, TARGETS, type DirectorMode, type VA } from "./director";
import { ArmController, INTENT_ACTIONS, INIT, type ArmMode } from "./arm";
import { ServerLink, ServerDeviceSource, type SessionMeta, type ServerState } from "./server";
import { Sonifier, Announcer } from "./sonify";
import { CortexSource } from "./cortex";
import { STATES, STATE_LABEL, calibrateStates, validateStates, type PersonalStates, type StateName, type StateWindow } from "./states";
import { CheckinAccumulator, MIN_DAYS, trends, type CheckinEntry } from "./checkin";
import { AlphaControl, type Command } from "./interact";
import { Yoke, parseTrace, type YokeSample } from "./yoke";
import { Ambience } from "./ambience";
import { Simulator, CsvPlayback, MuseBluetooth, OpenBciSerial, SIM_MONTAGES, simBlockFor, type Source, type SourceSink, type SimMode } from "./sources";
import { IntentDetector, median } from "./intent";
import { ProtocolRunner, PROTOCOLS, samClass, type RunResult, type Protocol } from "./protocol";
import { validateModel, contributions, personalizationCv, fitLogistic, headInput, inputDim, isBrainOnly, modelInput, type ModelFile, type LabeledWindow, type Head } from "./model";
import { REGIONS, REGION_PAIRS, N_FEATURES, coverage, canonical, knownNames, DEVICES } from "./montage";
import { BANDS } from "./dsp";
import { drawCircumplex, drawCompare, drawTopomap, drawTraces, drawTimeline, type TimelineEvent } from "./charts";
import { ICONS } from "./icons";
import builtinMuse from "../../models/muse_mental_logreg.json";
import builtinGameemo from "../../models/gameemo_logreg.json";
import builtinBrain from "../../models/gameemo_brain.json";
import demoStates from "../../models/demo_insight_states.json";
import builtinInsight from "../../models/insight_brain.json";
import artifactModel from "../../models/artifact_detector.json";

// ------------------------------------------------------------------ helpers
type Attrs = Record<string, string | number | boolean | ((e: Event) => void) | undefined>;
/** Where an electrode sits, in words a player understands (10-20 names → head position). */
function sensorPlace(ch: string): string {
  const m: Record<string, string> = { AF3: "Left forehead", AF4: "Right forehead", F3: "Left forehead", F4: "Right forehead", Fp1: "Left brow", Fp2: "Right brow",
    T7: "Left temple", T8: "Right temple", TP9: "Behind left ear", TP10: "Behind right ear", Pz: "Back of head", Oz: "Back of head", O1: "Back left", O2: "Back right",
    C3: "Left top", C4: "Right top", Cz: "Top of head", Fz: "Front top" };
  return m[ch] ?? ch;
}

function h<K extends keyof HTMLElementTagNameMap>(tag: K, attrs: Attrs = {}, ...kids: (Node | string | null | undefined | false)[]): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === undefined || v === false) continue;
    if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2), v as EventListener);
    else if (k === "class") el.className = String(v);
    else if (k === "html") el.innerHTML = String(v);
    else if (v === true) el.setAttribute(k, "");
    else el.setAttribute(k, String(v));
  }
  for (const c of kids) if (c !== null && c !== undefined && c !== false) el.append(c);
  return el;
}
const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const store = {
  get<T>(k: string, d: T): T { try { const v = localStorage.getItem("emotif." + k); return v === null ? d : JSON.parse(v) as T; } catch { return d; } },
  set(k: string, v: unknown) { try { localStorage.setItem("emotif." + k, JSON.stringify(v)); } catch { /* storage unavailable */ } },
};
/** "Steady" raises the focus/relax bar (research/control_threshold: 3.2 -> 2.2 unintended commands/min on 32 Insight recordings). */
const STEADY_THRESHOLD = 0.9;
const steadyControl = () => store.get<boolean>("steady", false) === true;
const fmtSigned = (x: number) => (x >= 0 ? "+" : "−") + Math.abs(x).toFixed(2);
const mmss = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
function seg(id: string, options: [string, string][], value: string, onChange: (v: string) => void): HTMLDivElement {
  const el = h("div", { class: "seg", id, role: "group" });
  for (const [v, label] of options) {
    const b = h("button", { type: "button", "aria-pressed": String(v === value), "data-v": v }, label);
    b.addEventListener("click", () => { el.querySelectorAll("button").forEach(x => x.setAttribute("aria-pressed", String(x === b))); onChange(v); });
    el.append(b);
  }
  return el;
}
function setSeg(id: string, v: string) { $(id)?.querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.v === v))); }
function codeSeedLocal(code: string): number {
  let x = 2166136261;
  for (const ch of code) { x ^= ch.charCodeAt(0); x = Math.imul(x, 16777619); }
  return x >>> 0;
}

/** The immersive Voyage shell is the default in the Emotif Voyage build (set at bundle time), the lab elsewhere. */
declare const __VOYAGE_DEFAULT__: boolean | undefined;
const VOYAGE_DEFAULT = typeof __VOYAGE_DEFAULT__ !== "undefined" ? !!__VOYAGE_DEFAULT__ : false;

function download(name: string, text: string, type = "application/json") {
  const a = h("a", { href: URL.createObjectURL(new Blob([text], { type })), download: name });
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
}

/** The two participant sessions of the approved human study, as run by the guided panel in Study. */
const WIZ_MAIN = {
  1: { pid: "states", label: "Session 1", task: "Personal calibration", minutes: 40,
       what: "Face check, then 18 one-minute mood tasks, each rated 0\u201310.",
       say: "Say: \u201cYou'll do short one-minute tasks. After each one, rate how strongly you felt it. Keep your head and jaw still while a task runs. You can stop at any time.\u201d About 28 minutes.",
       finish: "Ask how they feel. Remove the headset and wipe the sensors with an alcohol wipe. Book Session 2 on a different day. The personal states for this code are saved on this computer." },
  2: { pid: "closedloop", label: "Session 2", task: "Stress and recovery", minutes: 25,
       what: "Face check, then 3 rounds: 1 min arithmetic, 2.5 min in the world, a rating.",
       say: "Say: \u201cThree rounds: a minute of fast mental arithmetic, then a few minutes of watching the world and relaxing. Rate how you feel after each round.\u201d About 13 minutes. Don't say which round is which.",
       finish: "Read the debrief: \u201cIn one of the three landscape rounds, the landscape followed a random path instead of your headband. I didn't tell you which one beforehand so I could compare it fairly with the other two. Your data still helps; if you'd rather I delete it, tell me now or email me. I can't tell you what your recording showed, because the study can't diagnose anything. How are you feeling?\u201d Then remove the headset and wipe the sensors." },
} as const;

type QaResult = { ready: boolean; contact_ok: boolean; unusable_share: Record<string, number>;
  checks: { blink_index?: { best_frontal: number; pass: boolean }; jaw_index?: { best_temporal: number; pass: boolean } } };

/** One line for the guided panel from research/session_qa.py's result. */
function qaText(q: QaResult): string {
  const parts: string[] = [];
  const bad = Object.entries(q.unusable_share ?? {}).filter(([, v]) => v > 0.2).map(([k, v]) => `${k} ${Math.round(v * 100)} %`);
  parts.push(q.contact_ok ? "contact OK" : `poor contact on ${bad.join(", ") || "an electrode"} (re-seat it)`);
  const b = q.checks?.blink_index, j = q.checks?.jaw_index;
  parts.push(b ? `blinks ${b.best_frontal.toFixed(1)}\u00d7 (needs 2) ${b.pass ? "pass" : "fail: blink firmly once a second"}` : "blinks not measured");
  parts.push(j ? `jaw ${j.best_temporal.toFixed(1)}\u00d7 (needs 3) ${j.pass ? "pass" : "fail: clench a little harder"}` : "jaw not measured");
  return `${q.ready ? "Passed" : "Not passed"}: ${parts.join("; ")}.`;
}

const WORLD_LOCKED = "The world is locked during a study session, so every condition shows the same world.";

type ModelEntry = { id: string; name: string; desc: string; model: ModelFile | null; origin: string; file?: string };
type View = "live" | "study" | "arm" | "models" | "sessions" | "method" | "setup";
/** [view, sidebar label, icon, short label for the phone tab bar] */
const VIEWS: [View, string, keyof typeof ICONS, string][] = [
  ["live", "Voyage", "live", "Voyage"], ["setup", "Headset", "setup", "Headset"], ["study", "Research", "study", "Research"],
  ["method", "About", "method", "About"],
  ["sessions", "Recordings", "sessions", "Saved"], ["models", "Mood decoders", "models", "Decode"], ["arm", "Robot arm", "arm", "Arm"],
];
/** Views with their own tab; the others open from inside Research (recordings, decoders) or Headset (robot arm). */
const TABS: View[] = ["live", "setup", "study", "method"];
const PARENT: Partial<Record<View, View>> = { sessions: "study", models: "study", arm: "setup" };
/** A panel title in plain words, with the technical term underneath in small text. */
function title(tag: "h1" | "h2", text: string, term?: string, id?: string): HTMLElement {
  return h(tag, { id }, text, term ? h("small", { class: "term" }, term) : null);
}
/** A collapsible panel, closed by default: secondary detail that most people don't need. */
function fold(text: string, term: string, ...kids: (Node | null)[]): HTMLDetailsElement {
  return h("details", { class: "panel fold" }, h("summary", {}, title("h2", text, term)), ...kids);
}

// ------------------------------------------------------------------ app
class App {
  link = new ServerLink();
  /** Headset viewer (?viewer): another computer decodes the EEG; this page draws the world from the state the
   * server relays (a phone or headset that can't run the EEG connection itself). */
  viewer = new URLSearchParams(location.search).has("viewer");
  private relayVA: { v: number; a: number } | null = null;
  private relayAt = 0;
  private lastBrain: { st: StateName | null; live: boolean; calm: number | null } = { st: null, live: false, calm: null };
  engine = new Engine();
  world = new World();
  director = new Director();
  arm = new ArmController(this.link);
  sim = new Simulator();
  csv = new CsvPlayback();
  muse = new MuseBluetooth();
  checkinAcc: CheckinAccumulator | null = null;
  mind = new AlphaControl(steadyControl() ? STEADY_THRESHOLD : 0.7);
  yoke = new Yoke(0.25);
  ambience = new Ambience();   // yoked sham: records real sessions, replays one in place of the brain
  brainSeeded = false;
  checkinDone: CheckinAccumulator | null = null;
  cyton = new OpenBciSerial();
  sonifier = new Sonifier();
  announcer: Announcer | null = null;
  private spoken = { word: "", since: 0, calibrated: false };
  source: Source | null = null;
  sourceKind = "sim";
  origin: "browser" | "server" = "browser";
  streamLabel = "";
  rawChannels: string[] = [];
  intent: IntentDetector | null = null;
  runner!: ProtocolRunner;
  view: View = "live";
  trail: VA[] = [];
  events: TimelineEvent[] = [];
  blocks: { t0: number; t1: number; label: string }[] = [];
  runs: RunResult[] = [];
  models: ModelEntry[] = [];
  modelId = "markers";
  uiDirector: { mode: DirectorMode; target: string } = { mode: "mirror", target: "calm" };
  protocolActive = false;
  recording: { id: string; seconds: number } | null = null;
  serverState: ServerState | null = null;
  pendingSamples: number[][] = [];
  lastStrata = 0;
  lastTrailLen = -1;
  lastDrawMode = false;
  bandView = 2;
  personal: { model: ModelFile; report: string } | null = null;
  armCal: { running: boolean; text: string } = { running: false, text: "" };
  traceMode: "clean" | "filtered" = "clean";
  demo: { on: boolean; t0: number; prevSource: string; prevMode: SimMode; prevCalib: number; prevModel: string; prevMontage: string; prevSeed: number | null; prevStates: PersonalStates | null } | null = null;
  lastFit: { status: FitStatus; ptp: number; mainsRatio: number }[] = [];
  worldStyle: Style | "auto" = "auto";
  cmpDim: "a" | "v" = "a";
  faceHist: { t: number; eye: number; jaw: number }[] = [];
  figures: Record<string, string> = (window as unknown as { __EMOTIF_FIGS?: Record<string, string> }).__EMOTIF_FIGS ?? {};

  async init() {
    document.documentElement.lang = "en";
    document.documentElement.dataset.theme = store.get<string>("theme", "") || "";
    document.body.classList.toggle("side-open", store.get("sidePanel", false));
    if (!document.documentElement.dataset.theme) delete document.documentElement.dataset.theme;
    const saved = store.get<Partial<Engine["settings"]>>("settings", {});
    this.engine.settings = { ...this.engine.settings, ...saved, cleaning: { ...this.engine.settings.cleaning, ...(saved.cleaning ?? {}) } };
    try { this.engine.setArtifactModel(artifactModel); } catch { this.engine.setArtifactModel(null); }
    this.buildShell();
    try { const t = store.get<unknown>("yokeTrace", null); if (t) this.yoke.load(parseTrace(t)); } catch { /* damaged stored trace: ignore */ }
    this.world.reducedMotion = store.get("reducedMotion", window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false);
    // performance mode before init: the quality tier, the canvas and the ship's materials are chosen from it
    this.world.performanceMode = store.get("perfMode", false);
    if (!this.world.init()) {
      document.querySelectorAll(".viewport").forEach(v => v.append(h("div", { class: "nogl" }, "This browser can't run WebGL, so the 3-D world is off. Decoding, charts and arm control still work.")));
      $("worldStatus").textContent = "The inner world needs WebGL, which this browser doesn't have.";
      ($("worldGo") as HTMLButtonElement).disabled = true;
    } else {
      const saved = store.get<WorldSpec | null>("worldSpec", null);
      if (saved) this.world.setSpec(validateSpec(saved));
      this.world.explore = store.get("explore", true);
      this.world.interactive = store.get("worldMind", true);
      this.world.onInteract = (type, info) => {
        this.marker(`mind_${type}`, info);
        const said: Record<string, string> = { dodge: "Steered clear", hit: "Hit the rocks", calm: "Calmer", lift: "Lantern lit", place: "Beacon lit",
          helm: "Course changed", sail: "Sail shortened", stage: "A storm holds the ship. Calm your mind to leave.", gate: "The way is open", cleared: "Stage cleared",
          ashore: "You step ashore", board: "Back aboard", imprint: "A mark grows where you stood", clearglass: "The stormglass clears" };
        const cue = ({ stage: "stage", gate: "gate", cleared: "cleared", place: "lantern" } as const)[type as "stage" | "gate" | "cleared" | "place"];
        if (cue) this.ambience.cue(cue);
        this.announcer?.say(`mind:${type}`, said[type] ?? "", 2);
        if ((type === "cleared" || type === "imprint" || type === "clearglass") && !$("logbook").hidden) this.renderLogbook();
        if (type === "imprint" || type === "clearglass") {
          const m = this.world.isles.near(info.x, info.z, 0.01);
          const what = type === "clearglass" ? "The stormglass clears: calm held beside it"
            : m ? ({ bloom: "A blossom tree grows where you stood calm", beacon: "A lit stone rises where you stood bright and awake",
              cairn: "A cairn of quiet stones forms where you rested low", stormglass: "Stormglass grows where you stood unsettled. Return calm to clear it" } as const)[m.kind] : "";
          if (what) this.world.showToast(what, 4, "Your isles", "");
        }
      };
      ($("worldExplore") as HTMLInputElement).checked = this.world.explore;
      this.world.breathEl = $("breathDot");
      this.world.onSound = c => this.ambience.cue(c);
      this.world.onPick = L => { if (L) this.showMythCard(L); else this.hideMythCard(); };
      void World.vrSupported().then(ok => { $("vrBtn").hidden = !ok; $("voyVR").hidden = !ok; });
      // phones (touch screen + motion sensor) get phone VR, WebXR or not: iPhone Safari has no WebXR
      $("phoneBtn").hidden = !(matchMedia("(pointer: coarse)").matches && "DeviceOrientationEvent" in window);
      const wantVoyage = new URLSearchParams(location.search).has("voyage") || store.get("voyage", VOYAGE_DEFAULT);
      if (wantVoyage) this.setVoyage(true, true);
      // overlays fade when the pointer rests, so the world is what you see
      const vp = $("liveViewport");
      let idle = 0;
      const wake = () => { document.body.classList.remove("ui-idle"); clearTimeout(idle); idle = window.setTimeout(() => document.body.classList.add("ui-idle"), 3000); };
      for (const ev of ["pointermove", "pointerdown", "keydown", "focusin"]) vp.addEventListener(ev, wake);
      wake();
      this.paintWorldStatus();
    }
    this.runner = new ProtocolRunner(document.body, {
      now: () => this.engine.t,
      event: (type, value) => this.marker(type, value),
      label: va => this.link.send({ type: "label", valence: va ? va.v : "", arousal: va ? va.a : "" }),
      condition: (mode, target) => {
        this.director.mode = mode;
        if (target && TARGETS[target]) this.director.target = { ...TARGETS[target].va };
        this.marker("condition", { mode, target });
      },
      recalibrate: secs => { this.engine.settings.calibSec = secs; this.engine.resetCalibration(); this.world.clearStrata(); },
      immersive: on => { document.body.classList.toggle("immersive", on); if (on) this.go("live"); },
      covered: on => { this.world.paused = on; },
      finish: r => this.onRunFinished(r),
    });
    this.engine.listeners.add(ev => this.onWindow(ev));
    window.setInterval(() => this.paintWizard(), 1000);
    this.loadModels();
    this.loadPersonalStates();
    this.go(store.get<View>("view", "live"));
    const serverUp = await this.link.detect();
    this.onServer(serverUp);
    if (this.viewer) this.startViewer(serverUp);
    else this.useSource("sim");
    this.loop();
    window.addEventListener("keydown", e => {
      if (e.key === "Escape" && this.arm.enabled) this.estop();
      else if (e.key === "Escape" && !$("welcome").hidden) this.showWelcome(false);
      else if (e.key === "Escape" && !$("mythCard").hidden) this.hideMythCard();
      else if (this.view === "live" && !e.ctrlKey && !e.metaKey && !e.altKey
        && !(e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement || e.target instanceof HTMLSelectElement)) {
        const k = e.key.toLowerCase();
        if (k === "v") this.setDeck(this.world.viewMode !== "deck");
        else if (k === "f") this.toggleFullscreen();
        else if (k === "l") this.toggleLogbook();
        else if (k === "m") this.setAmbience(!this.soundOn);
        else if (k === "k" && document.body.classList.contains("voyage")) this.showSeaStory();
        else if (k === "g" && document.body.classList.contains("voyage")) { if (this.world.toggleAshore()) this.hideMythCard(); }
        else if (k === "w" && this.world.ashore) { this.world.walkKey(true); e.preventDefault(); }
        else if (this.world.lookKey(e.code, true)) e.preventDefault();
      }
    });
    window.addEventListener("keyup", e => { this.world.lookKey(e.code, false); if (e.code === "KeyW") this.world.walkKey(false); });
    document.addEventListener("visibilitychange", () => this.ambience.pause(document.hidden));
    document.addEventListener("fullscreenchange", () => { $("fsBtn").textContent = document.fullscreenElement ? "Exit full screen" : "Full screen"; });
  }

  // ---------------------------------------------------------------- shell
  buildShell() {
    const nav = h("nav", { class: "nav", "aria-label": "Sections" });
    const tab = h("nav", { class: "tabbar", "aria-label": "Sections" });
    for (const [v, label, icon, short] of VIEWS) {
      if (!TABS.includes(v)) continue;
      nav.append(h("button", { "data-view": v, onclick: () => this.go(v), "aria-label": label, title: label, html: `${ICONS[icon]}<span>${label}</span>` }));
      tab.append(h("button", { "data-view": v, onclick: () => this.go(v), "aria-label": label, html: `${ICONS[icon]}<span>${short}</span>` }));
    }
    const app = h("div", { class: "app" },
      h("aside", { class: "sidebar" },
        h("div", { class: "brand", html: `${ICONS.logo}<span>emotif</span><small>2.0</small>` }),
        nav,
        h("div", { class: "sidebar-foot" },
          h("div", { id: "serverLine" }, h("span", { class: "dot" }), "Checking for server…"),
          h("div", {}, "Brain data stays on this computer."))),
      h("main", { class: "main", id: "main", tabindex: "-1" },
        h("header", { class: "topbar" },
          h("div", { class: "status", role: "group", "aria-label": "Status" },
            h("span", { class: "pill", id: "stSource" }, "No signal"),
            h("span", { class: "pill", id: "stQuality", title: "Share of clean 2-second windows over the last 10 s" },
              h("span", { class: "qbar", html: "<i></i><i></i><i></i><i></i>" }), h("span", {}, "Signal: —")),
            h("span", { class: "pill warn", id: "stCalib" }, "Waiting for signal"),
            h("span", { class: "pill", id: "stClean", hidden: true, title: "Artifact repair (ASR) and AI artifact detector" }, "Cleanup"),
            h("span", { class: "pill rec", id: "stRec", hidden: true }, "Recording")),
          h("div", { class: "top-actions" },
            h("button", { class: "btn small", id: "welcomeBtn", onclick: () => this.showWelcome(true) }, "Start here"),
            h("button", { class: "btn small primary", id: "voyageBtn", title: "Emotif Voyage: the full-screen neurofeedback voyage (360° and VR)", onclick: () => this.setVoyage(true) }, "Voyage"),
            h("button", { class: "btn small", id: "demoBtn", onclick: () => this.toggleDemo(), title: "Self-running demo for an exhibit booth" }, "Booth demo"),
            h("button", { class: "estop", id: "estopTop", hidden: true, onclick: () => this.estop(), title: "Emergency stop (Esc)" }, "STOP ARM"),
            h("button", { class: "icon-btn", id: "themeBtn", "aria-label": "Switch theme", onclick: () => this.toggleTheme() }))),
        this.viewLive(), this.viewStudy(), this.viewArm(), this.viewModels(), this.viewSessions(), this.viewMethod(), this.viewSetup()),
      tab);
    const live = h("div", { id: "announcer", class: "sr-only", role: "status", "aria-live": "polite" });
    document.body.append(h("a", { class: "skip-link", href: "#main" }, "Skip to content"), app, live);
    this.announcer = new Announcer(live);
    this.paintThemeIcon();
  }

  /** The mood map and controls beside the world; closed by default so the world has the whole stage. */
  setSidePanel(open: boolean) {
    document.body.classList.toggle("side-open", open);
    $("sideBtn")?.setAttribute("aria-pressed", String(open));
    store.set("sidePanel", open);
    requestAnimationFrame(() => window.dispatchEvent(new Event("resize")));
  }

  /** Research's own sections: run a session, recordings, decoders. */
  subNav(cur: View): HTMLElement {
    const items: [View, string][] = [["study", "Run a session"], ["sessions", "Recordings"], ["models", "Mood decoders"]];
    return h("nav", { class: "subnav", "aria-label": "Research sections" }, ...items.map(([v, t]) =>
      h("button", { type: "button", class: "subnav-b", "aria-current": v === cur ? "page" : undefined, onclick: () => this.go(v) }, t)));
  }

  go(v: View) {
    if (!VIEWS.some(x => x[0] === v)) v = "live";
    this.view = v;
    store.set("view", v);
    document.body.dataset.view = v;   // the Voyage view gets a compact sidebar and a bigger world
    document.querySelectorAll<HTMLElement>(".view").forEach(s => { s.hidden = s.dataset.view !== v; });
    document.querySelectorAll<HTMLElement>(".nav button, .tabbar button").forEach(b => {
      if (b.dataset.view === (PARENT[v] ?? v)) b.setAttribute("aria-current", "page"); else b.removeAttribute("aria-current");
    });
    if (this.world.ok) {
      if (v === "arm") { this.world.attach($("armViewport")); this.world.focusArm(true); }
      else { this.world.attach($("liveViewport")); this.world.focusArm(false); }
    }
    if (v === "sessions") this.refreshSessions();
    if (v === "models") this.renderModelDetail();
    if (v === "setup") this.renderMontage();
    if (v === "method") this.renderMethod();
  }

  // ---------------------------------------------------------------- Voyage: the immersive shell
  /** Voyage hides the research app around the world: full-bleed sea, the deck view, a few quiet controls. "Lab"
   * returns to the full app. The choice is remembered in this browser. */
  setSteady(on: boolean) {
    store.set("steady", on);
    this.mind.threshold = on ? STEADY_THRESHOLD : 0.7;
    this.mind.reset();
  }

  setVoyage(on: boolean, first = false) {
    document.body.classList.toggle("voyage", on);
    store.set("voyage", on);
    if (on) {
      this.go("live");
      $("welcome").hidden = true;
      this.setDeck(true);
      if (first || !store.get("voyageBegun", false)) $("voyStart").hidden = false;
      const home = World.homeIsles();
      $("voyHome").hidden = !home;
      if (home) $("voyHomeText").textContent = `Return to your isles (${home.n} ${home.n === 1 ? "mark" : "marks"})`;
    } else {
      $("voyStart").hidden = true;
    }
    window.dispatchEvent(new Event("resize"));
  }
  voyageBegin() {
    $("voyStart").hidden = true;
    store.set("voyageBegun", true);
    this.engine.resetCalibration(); this.world.clearStrata(); this.marker("recalibrate", "voyage");
    if (store.get("sound", true)) this.setAmbience(true);   // this click is the gesture that lets audio start
    $("liveViewport").focus?.();
  }
  private wakeLock: WakeLockSentinel | null = null;
  private lastTap = 0;
  /** In phone VR, a double tap anywhere (most viewers have a tap button, or tap the phone's edge) makes the way you
   * face now straight ahead again, so drift or a slipped mount never leaves the bow behind you. */
  private onPhoneTap = (e: TouchEvent | MouseEvent) => {
    if (this.world.phoneMode === "off") return;
    if ((e.target as HTMLElement | null)?.closest?.("button, input, select, a")) return;
    const now = performance.now();
    if (now - this.lastTap < 350) { this.world.recentrePhone(); this.world.showToast("Facing forward", 1.5, "Phone VR", ""); this.lastTap = 0; }
    else this.lastTap = now;
  };
  /** Headset fit: eye spacing (the lens spacing) and lens correction, kept on this phone. */
  toggleFit(open = $("fitPanel").hidden) {
    const f = this.world.lensFit;
    $("fitPanel").hidden = !open; $("fitBtn").setAttribute("aria-expanded", String(open));
    if (open) { $<HTMLInputElement>("ipdIn").value = String(f.ipd); $<HTMLInputElement>("lensIn").checked = f.correct; }
    f.guide = open; this.applyFit();
  }
  applyFit() {
    const f = this.world.lensFit;
    if (!$("fitPanel").hidden) { f.ipd = +$<HTMLInputElement>("ipdIn").value || 63; f.correct = $<HTMLInputElement>("lensIn").checked; }
    $("ipdOut").textContent = `${f.ipd} mm`;
    // yellow lines at the two lens centres, drawn over the picture on every render path
    const g = $("lensGuide"); g.hidden = !f.guide;
    if (f.guide) {
      const half = f.ipd * World.cssPxPerMm() / 2, [a, b] = Array.from(g.children) as HTMLElement[];
      a.style.left = `calc(50% - ${half}px)`; b.style.left = `calc(50% + ${half}px)`;
    }
    store.set("lensFit", { ipd: f.ipd, correct: f.correct });
  }
  /** Viewer check (viewercheck.ts): 30-45 Hz power at the temporal channels, viewer off vs on. */
  vcheck = new ViewerCheck(() => this.engine.channels, p => this.viewerCue(p));
  private vcTimer = 0;
  runViewerCheck() {
    const say = (t: string) => document.querySelectorAll(".vc-out").forEach(e => (e.textContent = t));
    if (this.vcheck.phase === "off" || this.vcheck.phase === "on") { this.vcheck.cancel(); this.showViewerCheck(); return; }
    if (this.viewer) { say("Run the viewer check on the computer that reads the headset (Lab, Research, Run a session)."); return; }
    if (!this.engine.C) { say("Connect the headset (or the simulated stream) first."); return; }
    this.vcheck.start(performance.now()); this.showViewerCheck();
  }
  showViewerCheck() {
    const v = this.vcheck, now = performance.now();
    const say = (t: string) => document.querySelectorAll(".vc-out").forEach(e => (e.textContent = t));
    const btn = (t: string) => document.querySelectorAll(".vc-btn").forEach(e => (e.textContent = t));
    clearTimeout(this.vcTimer);
    if (v.phase === "off" || v.phase === "on") {
      say(v.phase === "off" ? `Viewer OFF. Sit still, jaw relaxed: ${v.remaining(now)} s` : `Now put the viewer on and sit still: ${v.remaining(now)} s`);
      btn("Stop check");
      this.vcTimer = window.setTimeout(() => this.showViewerCheck(), 500);
      return;
    }
    btn("Viewer check");
    if (v.phase === "done") {
      say(v.summary());
      store.set("viewerCheck", { at: new Date().toISOString(), result: v.result });
    } else say("Check stopped.");
  }
  /** Before a session: the viewer check, when the headset is in use, unless one passed in the last 30 minutes.
   * The check is not recorded with the session. Resolves false (session not started) if it flags muscle noise. */
  async viewerCheckFirst(): Promise<boolean> {
    // only on a real headset: the simulator and file playback have no head for a viewer to press on
    if (!store.get("vcFirst", true) || this.sourceKind === "sim" || this.sourceKind === "csv") return true;
    const last = store.get<{ at: string; result: { ok: boolean }[] | null } | null>("viewerCheck", null);
    if (last?.result?.length && last.result.every(r => r.ok) && Date.now() - Date.parse(last.at) < 30 * 60e3) return true;
    this.showErr("studyErr", "");
    $("studyNote").textContent = "Viewer check first: viewer off for 20 s, then on for 20 s. Follow the tones.";
    this.vcheck.start(performance.now()); this.showViewerCheck();
    const done = await new Promise<boolean>(res => {
      const tick = () => (this.vcheck.phase === "done" ? res(true) : this.vcheck.phase === "idle" ? res(false) : setTimeout(tick, 250));
      tick();
    });
    $("studyNote").textContent = "Uses the participant code and consent box above.";
    if (!done) { this.showErr("studyErr", "Viewer check stopped, so the session didn't start."); return false; }
    const R = this.vcheck.result ?? [];
    if (this.vcheck.off.length < 5 || this.vcheck.on.length < 5 || !R.every(r => r.ok)) {
      this.showErr("studyErr", `${this.vcheck.summary()} The session didn't start; adjust and press Start again.`); return false;
    }
    return true;
  }
  private viewerCue(p: ViewerPhase) {
    try {
      const Ctx = window.AudioContext ?? (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
      if (!Ctx) return;
      const ctx = new Ctx(), f = p === "off" ? [523] : p === "on" ? [659, 784] : [784, 659, 523];
      f.forEach((hz, i) => {
        const o = ctx.createOscillator(), g = ctx.createGain(), t = ctx.currentTime + i * 0.22;
        o.frequency.value = hz; g.gain.setValueAtTime(0.0001, t); g.gain.exponentialRampToValueAtTime(0.15, t + 0.02); g.gain.exponentialRampToValueAtTime(0.0001, t + 0.2);
        o.connect(g).connect(ctx.destination); o.start(t); o.stop(t + 0.22);
      });
      setTimeout(() => void ctx.close(), 1200);
    } catch { /* no audio: the panel text still shows each step */ }
  }
  /** Phone VR: off → move the phone to look around → split screen for a phone viewer → off. */
  async cyclePhoneVR() {
    const next = this.world.phoneMode === "off" ? "look" : this.world.phoneMode === "look" ? "stereo" : "off";
    await this.setPhoneVR(next);
  }
  async setPhoneVR(mode: "off" | "look" | "stereo") {
    const err = await this.world.setPhoneMode(mode);
    if (err) { this.world.showToast(err, 0, "Phone VR", ""); return; }
    document.removeEventListener("touchend", this.onPhoneTap);
    if (mode !== "off") document.addEventListener("touchend", this.onPhoneTap, { passive: true });
    document.body.classList.toggle("phone-stereo", mode === "stereo");
    $("phoneExit").hidden = $("phoneBar").hidden = mode !== "stereo";
    $("phoneBtn").textContent = mode === "off" ? "Phone VR" : mode === "look" ? "Split screen" : "Phone VR";
    $("phoneBtn").setAttribute("aria-pressed", String(mode !== "off"));
    // the screen must not dim or lock while the phone is on your head
    if (mode !== "off" && !this.wakeLock) {
      try { this.wakeLock = await (navigator as Navigator & { wakeLock?: { request: (t: "screen") => Promise<WakeLockSentinel> } }).wakeLock?.request("screen") ?? null; }
      catch { this.wakeLock = null; }
    } else if (mode === "off" && this.wakeLock) { void this.wakeLock.release().catch(() => undefined); this.wakeLock = null; }
    if (mode !== "stereo") this.toggleFit(false);
    else { const f = store.get("lensFit", { ipd: 63, correct: true }); Object.assign(this.world.lensFit, { ipd: Math.min(74, Math.max(54, +f.ipd || 63)), correct: f.correct !== false }); }
    if (mode === "stereo") {   // full screen, landscape, the phone goes in the viewer
      try { await document.documentElement.requestFullscreen?.(); } catch { /* not allowed: the page still splits */ }
      try { await (screen.orientation as unknown as { lock?: (o: string) => Promise<void> }).lock?.("landscape"); } catch { /* not supported */ }
      this.world.showToast("Tap Fit to headset once to set your eye spacing. Then slide the phone in and look straight ahead: that is forward. Double-tap to face forward again.", 7, "Phone VR", "");
      setTimeout(() => this.world.recentrePhone(), 2500);
    } else if (mode === "look") this.world.showToast("Move the phone to look around", 3, "Phone VR", "");
    else if (document.fullscreenElement) void document.exitFullscreen().catch(() => undefined);
    if (mode !== "off") this.setDeck(true);
  }
  setDeck(on: boolean) {
    this.world.setViewMode(on ? "deck" : "chase");
    $("viewBtn").textContent = on ? "Follow view" : "Deck view";
    $("viewBtn").setAttribute("aria-pressed", String(on));
    $("recentreBtn").hidden = on;
  }

  // ---------------------------------------------------------------- the logbook: regulation as data
  toggleLogbook(open = $("logbook").hidden) {
    $("logbook").hidden = !open;
    $("logBtn").setAttribute("aria-expanded", String(open));
    if (open) this.renderLogbook();
  }
  /** Every stage cleared this voyage: seconds to regulate (stage entered → sailed out), level, breathing guide. The
   * chart is the learning curve a judge can see; the CSV is the data. */
  renderLogbook() {
    const S = this.world.stages, list = $("lbList"), chart = $("lbChart");
    list.replaceChildren();
    this.renderVoyageChart();
    if (!S.length) {
      $("lbSummary").textContent = "No storms cleared yet";
      chart.replaceChildren(h("p", { class: "lb-empty" }, "When a storm holds the ship, settle your mind until the gate opens. Each one you clear is logged here."));
      ($("lbCsv") as HTMLButtonElement).disabled = true;
      return;
    }
    ($("lbCsv") as HTMLButtonElement).disabled = false;
    const secs = S.map(s => s.seconds), med = [...secs].sort((a, b) => a - b)[Math.floor(secs.length / 2)];
    const first = secs[0], last = secs[secs.length - 1];
    $("lbSummary").textContent = `${S.length} cleared · median ${med} s${S.length > 1 ? ` · first ${first} s → latest ${last} s` : ""}`;
    // bar chart of seconds per stage, in order; bars where the breathing guide was needed are hatched
    const W = 300, H = 92, pad = 18, max = Math.max(30, ...secs), bw = Math.min(28, (W - pad) / S.length - 4);
    const bars = S.map((s, i) => {
      const bh = Math.max(2, (s.seconds / max) * (H - 22)), x = pad + i * (bw + 4), y = H - 14 - bh;
      return `<rect x="${x}" y="${y}" width="${bw}" height="${bh}" rx="2" fill="${s.breath ? "url(#lbHatch)" : "var(--accent, #2f6fd6)"}"><title>${s.title}: ${s.seconds} s${s.breath ? " (breathing guide)" : ""}</title></rect>`;
    }).join("");
    chart.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="Seconds to regulate, stage by stage">
      <defs><pattern id="lbHatch" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="5" height="5" fill="#8fd0c8"/><line x1="0" y1="0" x2="0" y2="5" stroke="#3f8c84" stroke-width="2"/></pattern></defs>
      <line x1="${pad}" y1="${H - 14}" x2="${W}" y2="${H - 14}" stroke="currentColor" stroke-opacity=".3"/>
      <text x="0" y="10" font-size="9" fill="currentColor" opacity=".7">${max} s</text>${S.some(s => s.breath) ? `<rect x="${W - 92}" y="2" width="9" height="9" fill="url(#lbHatch)"/><text x="${W}" y="10" font-size="9" fill="currentColor" opacity=".7" text-anchor="end">breathing guide</text>` : ""}
      <text x="${pad}" y="${H - 2}" font-size="9" fill="currentColor" opacity=".7">stage 1</text>
      <text x="${W}" y="${H - 2}" font-size="9" fill="currentColor" opacity=".7" text-anchor="end">latest</text>${bars}</svg>`;
    for (const [i, s] of S.entries()) {
      list.append(h("li", {}, h("span", { class: "lb-n" }, String(i + 1)),
        h("span", { class: "lb-t" }, s.title, h("small", {}, `${STATE_LABEL[s.realm as keyof typeof STATE_LABEL] ?? s.realm} · level ${s.level}${s.breath ? " · breathing guide" : ""}`)),
        h("b", {}, `${s.seconds} s`)));
    }
  }
  /** The voyage as a strip of chapters in time order (each lasts until the next begins), with a dot for every
   * stage cleared, and the share of time spent in each state. */
  renderVoyageChart() {
    const ic = this.world.isles.counts(), total = this.world.isles.marks.length, isl = $("lbIsles");
    isl.hidden = total === 0;
    if (total) {
      const part = (n: number, one: string, many: string) => (n ? `${n} ${n === 1 ? one : many}` : "");
      isl.textContent = "Your isles: " + [part(ic.bloom, "blossom tree", "blossom trees"), part(ic.beacon, "lit stone", "lit stones"),
        part(ic.cairn, "cairn", "cairns"), part(ic.stormglass - ic.cleared, "stormglass", "stormglass"), part(ic.cleared, "cleared glass", "cleared glass")].filter(Boolean).join(" · ");
    }
    const box = $("lbVoyage"), C = this.world.chapterLog, now = this.world.clock, S = this.world.stages;
    if (!C.length || now - C[0].t < 1) { box.replaceChildren(); box.hidden = true; return; }
    box.hidden = false;
    const COL: Record<string, string> = { calm: "#5fc7c0", stress: "#8f9cab", anxiety: "#c3c9ce", anger: "#d0643f", low_mood: "#8587a3", drowsy: "#4d5aa8" };
    const t0 = C[0].t, span = Math.max(1, now - t0), W = 300, H = 34, x = (t: number) => ((t - t0) / span) * W;
    const share: Record<string, number> = {};
    const segs = C.map((c, i) => {
      const end = i + 1 < C.length ? C[i + 1].t : now;
      share[c.realm] = (share[c.realm] ?? 0) + (end - c.t);
      return `<rect x="${x(c.t).toFixed(1)}" y="6" width="${Math.max(1, x(end) - x(c.t)).toFixed(1)}" height="14" fill="${COL[c.realm] ?? "#667"}"><title>${c.title} (${STATE_LABEL[c.realm as keyof typeof STATE_LABEL] ?? c.realm})</title></rect>`;
    }).join("");
    const dots = S.filter(s => s.t >= t0).map(s => `<circle cx="${x(s.t).toFixed(1)}" cy="27" r="3" fill="#ffd58a"><title>${s.title}: cleared in ${s.seconds} s</title></circle>`).join("");
    const mins = (s: number) => (s >= 90 ? `${Math.round(s / 60)} min` : `${Math.round(s)} s`);
    const legend = Object.entries(share).sort((a, b) => b[1] - a[1]).map(([r, sec]) =>
      h("li", {}, h("i", { style: `background:${COL[r] ?? "#667"}` }), `${STATE_LABEL[r as keyof typeof STATE_LABEL] ?? r} ${Math.round((100 * sec) / span)} %`, h("small", {}, mins(sec))));
    box.replaceChildren(
      h("div", { class: "lb-sub" }, h("b", {}, "Your voyage"), h("span", {}, `${C.length} ${C.length === 1 ? "chapter" : "chapters"} · ${mins(span)}`)),
      Object.assign(h("div", { class: "lb-strip" }), { innerHTML: `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="Chapters of the voyage in time order; dots mark storms cleared">${segs}${dots}</svg>` }),
      h("ul", { class: "lb-legend" }, ...legend));
  }
  /** Switches the world to the stored trace (or this session's recording); false when there is nothing to replay. */
  startYoke(): boolean {
    if (!this.yoke.trace) this.keepYoke(false);
    const t = this.yoke.trace;
    if (!t) return false;
    this.yoke.rewind();
    this.marker("yoke", { recorded: t.recorded, samples: t.samples.length, hop: t.hop });
    return true;
  }

  /** Keeps what has been recorded from real sessions as the sham trace (stored in this browser). */
  keepYoke(report = true) {
    const t = this.yoke.snapshot();
    if (!t) { if (report) this.showErr("yokeErr", "Sail a real session for at least a few seconds first."); return; }
    this.yoke.load(t);
    store.set("yokeTrace", t);
    if (report) this.showErr("yokeErr", "");
  }

  exportYoke() {
    const t = this.yoke.trace ?? this.yoke.snapshot();
    if (!t) { this.showErr("yokeErr", "Nothing to export yet."); return; }
    download(`emotif-yoke-${t.recorded.slice(0, 16).replace(/[:T]/g, "-")}.json`, JSON.stringify(t), "application/json");
  }

  async importYoke(e: Event) {
    const inp = e.target as HTMLInputElement, f = inp.files?.[0];
    inp.value = "";
    if (!f) return;
    try {
      if (f.size > 8e6) throw new Error("file too large");
      const t = parseTrace(JSON.parse(await f.text()));
      this.yoke.load(t);
      store.set("yokeTrace", t);
      this.showErr("yokeErr", "");
    } catch (err) { this.showErr("yokeErr", `Couldn't load the trace: ${(err as Error).message}`); }
  }

  /** The card for a tapped landmark: what it is, its tradition, a source, and how to light it. */
  showMythCard(L: Landmark) {
    const c = this.world.landmarkCard(L);
    const TRAD: Record<string, string> = { greek: "Greek", polynesian: "Polynesian", celtic: "Celtic", norse: "Norse", egyptian: "Egyptian", japanese: "Japanese",
      chinese: "Chinese", hindu: "Hindu", aztec: "Aztec", mesopotamian: "Mesopotamian", inuit: "Inuit", slavic: "Slavic" };
    $("mythKicker").textContent = `${TRAD[c.culture] ?? c.culture} · ${c.lit ? "lantern lit" : "unlit"}`;
    $("mythTitle").textContent = c.name;
    $("mythText").textContent = c.text;
    $("mythRef").textContent = `Source: ${c.ref}`;
    $("mythHint").textContent = c.lit ? "Its fire burns in your logbook." : "Sail close, then focus to kindle the lantern and relax to send the flame.";
    $("mythCard").hidden = false;
    this.marker("landmark_card", { key: L.key, kind: L.kind });
  }
  hideMythCard() { $("mythCard").hidden = true; }
  /** The story of the sea you are in: tap the sea's name, or K. */
  showSeaStory() {
    const M = this.world.currentMyth;
    if (!M) { this.world.showToast("The open sea has no story yet. Sail on until a sea opens.", 3, "Lore", ""); return; }
    const TRAD: Record<string, string> = { greek: "Greek", polynesian: "Polynesian", celtic: "Celtic", norse: "Norse", egyptian: "Egyptian", japanese: "Japanese",
      chinese: "Chinese", hindu: "Hindu", aztec: "Aztec", mesopotamian: "Mesopotamian", inuit: "Inuit", slavic: "Slavic" };
    $("mythKicker").textContent = `${TRAD[M.culture] ?? M.culture} · the sea you are in`;
    $("mythTitle").textContent = M.title;
    $("mythText").textContent = M.story ?? M.line;
    $("mythRef").textContent = `Source: ${M.ref}`;
    $("mythHint").textContent = "Esc to close";
    $("mythCard").hidden = false;
    this.marker("sea_story", { title: M.title });
  }

  get soundOn(): boolean { return this.ambience.running && store.get("sound", true); }

  /** The voyage soundscape on or off; must run from a click or key press (browsers start audio only then). */
  setAmbience(on: boolean) {
    store.set("sound", on);
    try {
      if (on) { this.ambience.start(); this.ambience.muted = false; }
      else this.ambience.muted = true;
    } catch { /* no Web Audio: the button stays off */ }
    $("soundBtn").setAttribute("aria-pressed", String(this.soundOn));
  }

  exportLogbook() {
    const rows = [["stage", "state", "sea", "tradition", "seconds_to_regulate", "level", "breathing_guide", "session_time_s"]];
    this.world.stages.forEach((s, i) => rows.push([String(i + 1), s.realm, `"${s.title.replace(/"/g, '""')}"`, s.culture, String(s.seconds), String(s.level), s.breath ? "1" : "0", s.t.toFixed(1)]));
    download(`emotif-logbook-${new Date().toISOString().slice(0, 16).replace(/[:T]/g, "-")}.csv`, rows.map(r => r.join(",")).join("\n") + "\n", "text/csv");
  }

  async toggleVR() {
    const err = await this.world.enterVR();
    if (err) this.setSourceStatus(err, "error");
    $("vrBtn").textContent = this.world.inVR ? "Exit VR" : "Enter VR";
    const poll = window.setInterval(() => { if (!this.world.inVR) { $("vrBtn").textContent = "Enter VR"; clearInterval(poll); } }, 1000);
  }

  /** The world (and its HUD) fills the screen; Esc or F leaves. */
  toggleFullscreen() {
    const st = $("liveViewport").parentElement!;
    if (document.fullscreenElement) void document.exitFullscreen();
    else if (st.requestFullscreen) void st.requestFullscreen().catch(() => {});
  }

  setSound(on: boolean) {
    try { if (on) this.sonifier.start(); else this.sonifier.stop(); }
    catch (e) { this.showErr("srcErr", (e as Error).message); ($("sonify") as HTMLInputElement).checked = false; }
  }

  toggleTheme() {
    const r = document.documentElement;
    const dark = r.dataset.theme ? r.dataset.theme === "dark" : window.matchMedia("(prefers-color-scheme: dark)").matches;
    r.dataset.theme = dark ? "light" : "dark";
    store.set("theme", r.dataset.theme);
    this.paintThemeIcon();
  }
  paintThemeIcon() {
    const r = document.documentElement;
    const dark = r.dataset.theme ? r.dataset.theme === "dark" : window.matchMedia("(prefers-color-scheme: dark)").matches;
    $("themeBtn").innerHTML = dark ? ICONS.sun : ICONS.moon;
  }

  // ---------------------------------------------------------------- start-here panel
  /** Show or hide the start panel on Live; closing it is remembered in this browser. */
  showWelcome(on: boolean) {
    const w = $("welcome");
    if (!w) return;
    w.hidden = !on;
    store.set("welcomeDone", !on);
    if (on) { this.go("live"); $("welcomeTitle").focus(); }
  }

  welcomePick(choice: "demo" | "headset" | "study" | "voyage") {
    this.showWelcome(false);
    if (choice === "voyage") this.setVoyage(true);
    else if (choice === "demo") { if (!this.demo) this.toggleDemo(); }
    else this.go(choice === "headset" ? "setup" : "study");
  }

  welcomePanel(): HTMLElement {
    const choice = (k: "demo" | "headset" | "study" | "voyage", icon: keyof typeof ICONS, head: string, line: string) =>
      h("button", { class: "welcome-choice", type: "button", id: `welcome-${k}`, onclick: () => this.welcomePick(k) },
        h("span", { class: "welcome-icon", html: ICONS[icon] }), h("span", { class: "welcome-text" }, h("b", {}, head), h("span", {}, line)));
    return h("div", { class: "welcome", id: "welcome", role: "region", "aria-labelledby": "welcomeTitle", hidden: store.get("welcomeDone", false) },
      h("div", { class: "welcome-head" },
        h("h2", { id: "welcomeTitle", tabindex: "-1" }, "Start here"),
        h("button", { class: "btn small ghost", type: "button", onclick: () => this.showWelcome(false) }, "Close")),
      h("p", {}, "Your brain state shapes the sea. Pick a start."),
      h("div", { class: "welcome-choices" },
        choice("voyage", "live", "Immersive voyage", "Full screen, on the deck. Look around; VR if you have a headset."),
        choice("demo", "live", "Watch the demo", "A generated Insight stream through all six states."),
        choice("headset", "setup", "Connect the Insight", "Pair it and check sensor contact."),
        choice("study", "study", "Run a session", "Guided study: consent, fit, tasks, ratings.")));
  }

  // ---------------------------------------------------------------- live view
  viewLive(): HTMLElement {
    const bands = h("div", { class: "bands" });
    BANDS.forEach(([name], i) => bands.append(h("div", { class: "band" }, h("span", {}, name), h("div", { class: "bar" }, h("i", { id: `bb${i}` })), h("b", { id: `bv${i}` }, "—"))));
    const bandSel = h("select", { id: "topoBand", onchange: e => { this.bandView = Number((e.target as HTMLSelectElement).value); } });
    BANDS.forEach(([name, lo, hi], i) => bandSel.append(h("option", { value: i, selected: i === 2 }, `${name} ${lo}–${hi} Hz`)));
    const target = h("select", { id: "dirTarget", "aria-label": "Target state", onchange: e => {
      this.uiDirector.target = (e.target as HTMLSelectElement).value;
      if (!this.protocolActive) this.director.target = { ...TARGETS[this.uiDirector.target].va };
    } });
    Object.entries(TARGETS).forEach(([k, t]) => target.append(h("option", { value: k }, t.label)));
    return h("section", { class: "view", tabindex: "0", "data-view": "live", "aria-labelledby": "liveTitle" },
      h("h1", { class: "sr-only", id: "liveTitle" }, "Live world"),
      h("div", { class: "live" },
        h("div", { class: "stage" },
          h("div", { class: "viewport", id: "liveViewport" }),
          h("div", { class: "readout" },
            h("span", { class: "eyebrow" }, "Your mood right now"),
            h("span", { class: "word", id: "word" }, "—"),
            h("span", { class: "va", id: "vaText" }, "Pleasant +0.00 · Energy +0.00"),
            h("span", { class: "va", id: "extraText", hidden: true }, ""),
            h("span", { class: "va", id: "statesText", hidden: true }, ""),
            h("canvas", { class: "compass", id: "emoCompass", width: "150", height: "150", hidden: true, role: "img", "aria-label": "Emotion compass" }),
            h("span", { class: "sub", id: "subText" }, "")),
          h("section", { class: "logbook", id: "logbook", hidden: true, "aria-label": "Voyage logbook" },
            h("div", { class: "lb-head" }, h("b", {}, "Logbook"), h("span", { id: "lbSummary" }, ""),
              h("button", { class: "btn small", id: "lbCsv", onclick: () => this.exportLogbook() }, "CSV"),
              h("button", { class: "btn small", "aria-label": "Close logbook", onclick: () => this.toggleLogbook(false) }, "×")),
            h("div", { class: "lb-voyage", id: "lbVoyage", hidden: true }),
            h("p", { class: "lb-isles", id: "lbIsles", hidden: true }),
            h("div", { id: "lbChart" }),
            h("ol", { class: "lb-list", id: "lbList" })),
          h("div", { class: "mind-hud", id: "mindHud", hidden: true, role: "status" },
            h("span", { class: "mind-label", id: "mindLabel" }, "Relax"),
            h("div", { class: "mind-bar", title: "Your focus level. Cross a marker and hold for a second to act." }, h("i", { id: "mindNeg" }), h("i", { id: "mindPos" }), h("b", { class: "tick neg" }), h("b", { class: "tick pos" })),
            h("span", { class: "stage-name", id: "stageName", hidden: true }, ""),
            h("div", { class: "stage-meter", id: "stageMeter", hidden: true, title: "Calm held: the storm lets the ship go when this fills" }, h("i", { id: "stageFill" })),
            h("i", { class: "breath-dot", id: "breathDot", hidden: true, "aria-hidden": "true" }),
            h("span", { class: "mind-hint", id: "mindHint" }, "Focus or relax to sail"),
            h("div", { class: "helm", id: "helm", hidden: true, "aria-label": "Brain helm: focus when your course is highlighted" },
              h("span", { "data-o": "port" }, "◀ Port"), h("span", { "data-o": "ahead" }, "▲ Full sail"), h("span", { "data-o": "starboard" }, "Starboard ▶"))),

          h("div", { class: "voy-brand", "aria-live": "polite" }, h("span", { class: "voy-mark" }, "emotif"), h("button", { class: "voy-sea", id: "voySea", type: "button", title: "The story of this sea (K)", onclick: () => this.showSeaStory() }, "The open sea")),
          h("button", { class: "voy-menu", id: "voyMenu", type: "button", "aria-expanded": "false", "aria-controls": "stageTools", title: "Controls",
            onclick: (e: Event) => { const open = document.body.classList.toggle("tools-open"); (e.currentTarget as HTMLElement).setAttribute("aria-expanded", String(open)); } },
            h("span", { "aria-hidden": "true" }, "≡"), h("span", { class: "sr-only" }, "Controls")),
          h("div", { class: "stage-tools", id: "stageTools" },
            h("button", { class: "btn small", id: "recentreBtn", onclick: () => { this.world.focusArm(false); this.world.resumeAutoRotate(); } }, "Recentre"),
            h("button", { class: "btn small", id: "viewBtn", title: "Stand on the deck and look around, or follow the ship (V)", onclick: () => this.setDeck(this.world.viewMode !== "deck") }, "Deck view"),
            h("button", { class: "btn small", id: "sideBtn", "aria-pressed": "false", onclick: () => this.setSidePanel(!document.body.classList.contains("side-open")) }, "Mood panel"),
            h("button", { class: "btn small", id: "logBtn", "aria-expanded": "false", "aria-controls": "logbook", onclick: () => this.toggleLogbook() }, "Logbook"),
            h("button", { class: "btn small", id: "soundBtn", "aria-pressed": "false", title: "Sea, wind and bells (M)", onclick: () => this.setAmbience(!this.soundOn) }, "Sound"),
            h("button", { class: "btn small", id: "fsBtn", title: "Full screen (F)", hidden: !(document.fullscreenEnabled || (document as unknown as { webkitFullscreenEnabled?: boolean }).webkitFullscreenEnabled), onclick: () => this.toggleFullscreen() }, "Full screen"),
            h("button", { class: "btn small", id: "vrBtn", hidden: true, title: "Stand on the deck in a VR headset (Meta Quest browser)", onclick: () => void this.toggleVR() }, "Enter VR"),
            h("button", { class: "btn small", id: "phoneBtn", hidden: true, title: "Phone VR: move the phone to look around, or split the screen for a slide-in phone viewer", onclick: () => void this.cyclePhoneVR() }, "Phone VR"),
            h("button", { class: "btn small", id: "labBtn", title: "The full research app: headset setup, study, models, results", onclick: () => this.setVoyage(false) }, "Lab")),
          h("div", { class: "phone-exit", id: "phoneBar", hidden: true },
            h("button", { type: "button", id: "phoneExit", hidden: true, onclick: () => void this.setPhoneVR("off") }, "Exit phone VR"),
            h("button", { type: "button", id: "fitBtn", "aria-expanded": "false", onclick: () => this.toggleFit() }, "Fit to headset")),
          h("div", { class: "lens-guide", id: "lensGuide", hidden: true, "aria-hidden": "true" }, h("i", {}), h("i", {}), h("i", { class: "mid" })),
          h("div", { class: "fit-panel", id: "fitPanel", hidden: true, role: "dialog", "aria-label": "Fit to headset" },
            h("p", {}, "Set your eye spacing so each yellow line sits under a lens. Then slide the phone in."),
            h("label", {}, "Eye spacing ", h("input", { type: "range", id: "ipdIn", min: "54", max: "74", step: "0.5", oninput: () => this.applyFit() }), " ", h("b", { id: "ipdOut" }, "")),
            h("label", { class: "fit-check" }, h("input", { type: "checkbox", id: "lensIn", onchange: () => this.applyFit() }), h("span", {}, "Lens correction")),
            h("div", { class: "vc-row" },
              h("button", { class: "btn small vc-btn", type: "button", id: "vcBtn", onclick: () => this.runViewerCheck() }, "Viewer check"),
              h("span", { class: "vc-out", id: "vcOut", role: "status", "aria-live": "polite" }, `Checks that the viewer doesn't add muscle noise: ${PHASE_S} s without it, then ${PHASE_S} s with it, sitting still. A tone marks each step.`)),
            h("button", { class: "btn small", type: "button", onclick: () => this.toggleFit() }, "Done")),
          h("section", { class: "myth-card", id: "mythCard", hidden: true, "aria-live": "polite", "aria-labelledby": "mythTitle" },
            h("div", { class: "myth-kicker", id: "mythKicker" }, ""),
            h("h3", { class: "myth-title", id: "mythTitle" }, ""),
            h("p", { class: "myth-text", id: "mythText" }, ""),
            h("p", { class: "myth-ref", id: "mythRef" }, ""),
            h("p", { class: "myth-hint", id: "mythHint" }, ""),
            h("button", { class: "myth-close", type: "button", "aria-label": "Close", onclick: () => this.hideMythCard() }, "×")),
          h("div", { class: "voy-start", id: "voyStart", hidden: true },
            h("div", { class: "voy-start-inner" },
              h("span", { class: "voy-kicker" }, "A neurofeedback voyage"),
              h("h2", { class: "voy-title" }, "Sail a sea that follows your brain"),
              h("p", { class: "voy-lede" }, "Five EEG sensors. Brain signals only, never your face. Storms hold the ship until you settle; then the way opens."),
              h("div", { class: "voy-actions" },
                h("button", { class: "voy-btn primary", type: "button", id: "voyBegin", onclick: () => this.voyageBegin() }, "Begin the voyage"),
                h("button", { class: "voy-btn", type: "button", onclick: () => { this.setVoyage(false); this.go("setup"); } }, "Connect a headset"),
                h("button", { class: "voy-btn ghost", type: "button", id: "voyScience", onclick: () => { this.setVoyage(false); this.go("method"); } }, "The research"),
                h("button", { class: "voy-btn", type: "button", id: "voyVR", hidden: true, onclick: () => { this.voyageBegin(); void this.toggleVR(); } }, "Begin in VR")),
              h("ul", { class: "voy-keys", "aria-label": "Controls" },
                h("li", {}, h("kbd", {}, "Drag"), h("span", { class: "keys-only" }, " or ", h("kbd", {}, "← →")), " to look around"),
                h("li", {}, h("kbd", {}, "Tap"), " a monument for its story"),
                h("li", { class: "keys-only" }, h("kbd", {}, "V"), " view ", h("kbd", {}, "M"), " sound ", h("kbd", {}, "L"), " logbook"),
                h("li", { class: "keys-only" }, h("kbd", {}, "G"), " go ashore ", h("kbd", {}, "W"), " walk ", h("kbd", {}, "K"), " the sea's story")),
              h("label", { class: "voy-home", title: "Raises the focus/relax bar from 0.7 to 0.9 z. On 32 Insight recordings this cut unintended commands from 3.2 to 2.2 per minute, but answered fewer deliberate ones." },
                h("input", { type: "checkbox", id: "voySteady", checked: steadyControl(), onchange: (e: Event) => this.setSteady((e.target as HTMLInputElement).checked) }),
                h("span", {}, "Steady control (fewer accidental commands)")),
              h("label", { class: "voy-home", id: "voyHome", hidden: true },
                h("input", { type: "checkbox", id: "voyHomeOn", checked: true }), h("span", { id: "voyHomeText" }, "Return to your isles")),
              h("p", { class: "voy-foot" }, "A relaxation game and research tool, not a treatment. Starts with a simulated EEG stream until a headset is connected. ", h("a", { href: "privacy.html" }, "Privacy"), "."),
              h("p", { class: "voy-foot voy-sibling" }, "Emotif Voyage adds a 360° sea and VR to Emotif. The decoder and its research: ", h("a", { href: "https://rj2020bro.github.io/emotif/" }, "Emotif"), "."))),
          h("div", { class: "base-card", id: "baseCard", hidden: true },
            h("div", { class: "base-top" }, h("b", {}, "Resting baseline"), h("span", { class: "num", id: "baseTime" }, "")),
            h("div", { class: "meter" }, h("i", { id: "baseBar" })),
            h("p", { id: "baseText" }, "Sit still, eyes open, jaw relaxed."),
            h("div", { class: "fit-chips", id: "baseFit" }),
            h("p", { class: "err", id: "baseErr", hidden: true })),
          h("div", { class: "demo-caption", id: "demoCaption", hidden: true },
            h("span", { class: "demo-step", id: "demoStep" }, ""), h("p", { id: "demoText" }, ""),
            h("button", { class: "btn small", onclick: () => this.toggleDemo() }, "End demo")),
          this.welcomePanel()),
        h("aside", { class: "live-side", "aria-label": "Mood and world controls" },
          h("section", { class: "panel" }, h("div", { class: "panel-h" }, title("h2", "Mood map", "valence (pleasant) × arousal (energy)"), h("span", { class: "chip", id: "srcChip" }, "markers")),
            h("canvas", { class: "plot", id: "circ", role: "img", "aria-label": "Mood map: left to right is unpleasant to pleasant, bottom to top is low to high energy" }),
            h("p", { class: "note", id: "circNote" }, "Dot: your decoded mood. Diamond: what the world is showing.")),
          h("section", { class: "panel" }, h("div", { class: "panel-h" }, title("h2", "How the world responds", "director mode")),
            seg("dirMode", [["mirror", "Mirror me"], ["guide", "Guide me"], ["sham", "Random"], ["yoked", "Yoked sham"]], "mirror", v => {
              this.showErr("yokeErr", "");
              if (v === "yoked" && !this.startYoke()) {
                setSeg("dirMode", this.uiDirector.mode);
                this.showErr("yokeErr", "No trace yet: sail a real session first (Mirror me or Guide me), or import a trace.");
                return;
              }
              this.uiDirector.mode = v as DirectorMode;
              if (!this.protocolActive) this.director.mode = this.uiDirector.mode;
              this.marker("director_mode", v);
            }),
            h("div", { class: "row" }, h("label", { class: "field" }, "Guide toward", target)),
            h("p", { class: "note", id: "dirNote" }, "Mirror me: the world shows your decoded mood."),
            h("div", { class: "row" },
              h("button", { class: "btn small", type: "button", onclick: () => this.keepYoke() }, "Use this session as the sham"),
              h("button", { class: "btn small", type: "button", onclick: () => this.exportYoke() }, "Export trace"),
              h("label", { class: "btn small", for: "yokeFile" }, "Import trace…"),
              h("input", { type: "file", id: "yokeFile", accept: ".json,application/json", hidden: true, onchange: e => void this.importYoke(e) })),
            h("p", { class: "note", id: "yokeNote" }, ""),
            h("p", { class: "err", id: "yokeErr", hidden: true })),
          this.worldPanel(),
          h("p", { class: "fold-label" }, "Details"),
          fold("Mood over time", "valence and arousal, last 2 minutes",
            h("div", { class: "timeline" },
              h("div", { class: "legend" },
                h("span", {}, h("i", { style: "background:var(--accent)" }), "Pleasant (valence)"),
                h("span", {}, h("i", { style: "background:var(--ink-2)" }), "Energy (arousal)"),
                h("span", { class: "grow" }),
                h("span", { id: "timeText", class: "num" }, "0:00")),
              h("canvas", { class: "plot", id: "timeline" }))),
          fold("Is it reading my brain or my face?", "brain-only vs standard decoder",
            h("div", { id: "cmpPanel", class: "fold-body" },
              seg("cmpDim", [["a", "Energy (arousal)"], ["v", "Pleasant (valence)"]], "a", v => { this.cmpDim = v as "a" | "v"; }),
              h("canvas", { class: "plot cmp-plot", id: "cmpPlot", role: "img", "aria-label": "Brain-only and standard decoder outputs over the last 30 seconds, with eye and jaw activity" }),
              h("div", { class: "cmp-legend" },
                h("span", {}, h("i", { class: "sw solid" }), "Brain only ", h("b", { class: "num", id: "cmpBrain" }, "—")),
                h("span", {}, h("i", { class: "sw dash" }), "Brain + face ", h("b", { class: "num", id: "cmpStd" }, "—"))),
              h("p", { class: "note", id: "cmpNote" }, ""))),
          fold("Why this mood?", "what the decoder weighed", h("ul", { class: "why", id: "why" })),
          fold("Brain map", "band power on the scalp",
            h("label", { class: "field" }, "Brain rhythm", bandSel),
            h("canvas", { class: "plot", id: "topo" }),
            h("p", { class: "note" }, "Each rhythm vs your baseline (red up, blue down). Ring = sensor contact.")),
          fold("Raw brain signals", "EEG traces, cleanup and band power",
            seg("traceMode", [["clean", "Cleaned"], ["filtered", "Before cleaning"]], "clean", v => { this.traceMode = v as "clean" | "filtered"; }),
            h("canvas", { class: "plot", id: "traces" }),
            h("div", { class: "clean-row", id: "cleanRow" }), bands))));
  }

  worldPanel(): HTMLElement {
    this.worldStyle = store.get<Style | "auto">("worldStyle", "auto");
    const style = h("select", { id: "worldStyle", onchange: e => this.setWorldStyle((e.target as HTMLSelectElement).value as Style | "auto") });
    style.append(h("option", { value: "auto", selected: this.worldStyle === "auto" }, "From the theme"));
    for (const st of STYLES) style.append(h("option", { value: st, selected: this.worldStyle === st }, STYLE_LABELS[st]));
    const theme = h("input", { type: "text", id: "worldPrompt", maxlength: 120, autocomplete: "off", placeholder: "optional, e.g. forest with a lake", onkeydown: e => {
      if ((e as KeyboardEvent).key === "Enter") { e.preventDefault(); this.generateWorld(theme.value); }
    } });
    return h("section", { class: "panel" }, title("h2", "Change the scenery"),
      h("p", { class: "note" }, "Your mood sets the light, colour, mist, wind, weather and pace. These only change the landscape."),
      h("label", { class: "field" }, "Art style", style),
      h("div", { class: "row theme-row" }, h("label", { class: "field" }, "Describe a place", theme),
        h("button", { class: "btn", id: "worldGo", onclick: () => this.generateWorld(theme.value) }, "Apply")),
      h("p", { class: "note", id: "worldStatus", role: "status" }, ""),
      h("label", { class: "check" }, h("input", { type: "checkbox", id: "worldExplore", checked: true, onchange: e => {
        this.world.explore = (e.target as HTMLInputElement).checked; store.set("explore", this.world.explore);
      } }), h("span", {}, "Walk around on its own (or click the world and steer with the arrow keys or W A S D)")),
      h("label", { class: "check" }, h("input", { type: "checkbox", id: "worldMind", checked: store.get("worldMind", true), onchange: e => {
        this.world.interactive = (e.target as HTMLInputElement).checked; store.set("worldMind", this.world.interactive);
      } }), h("span", {}, "Brain control: focus steers clear of rocks, relaxing calms the sea (alpha rhythm; face ignored)")),
      h("label", { class: "check" }, h("input", { type: "checkbox", id: "perfMode", checked: store.get("perfMode", false), onchange: e => {
        this.world.performanceMode = (e.target as HTMLInputElement).checked; store.set("perfMode", this.world.performanceMode);
      } }), h("span", {}, "Performance mode: lower resolution and a nearer horizon, for laptops on battery and older graphics")),
      h("details", { class: "more" }, h("summary", {}, "How the world is made"),
        h("p", { class: "note" }, "Each world is seeded from your resting brain signal, so no two are the same.")));
  }

  setWorldStyle(st: Style | "auto") {
    this.worldStyle = st;
    store.set("worldStyle", st);
    if (this.protocolActive) { $("worldStatus").textContent = WORLD_LOCKED + " The new style applies after the session."; return; }
    if (st !== "auto" && this.world.ok && this.world.spec.style !== st) {
      this.world.setSpec({ ...this.world.spec, style: st });
      store.set("worldSpec", this.world.spec);
      this.paintWorldStatus();
    }
  }

  paintWorldStatus() {
    const sp = this.world.spec;
    $("worldStatus").textContent = `${sp.name} · ${STYLE_LABELS[sp.style]}`;
  }

  /** Build the scenery from a short theme, on this computer (no network, no AI service). */
  generateWorld(text: string) {
    if (!this.world.ok) return;
    if (this.protocolActive) { $("worldStatus").textContent = WORLD_LOCKED; return; }
    const theme = text.trim().slice(0, 120);
    const spec = interpretPrompt(theme, this.worldStyle === "auto" ? undefined : this.worldStyle);
    this.world.setSpec(spec);
    store.set("worldSpec", this.world.spec);
    this.paintWorldStatus();
    this.marker("world", { theme, style: spec.style });
  }

  // ---------------------------------------------------------------- study view
  viewStudy(): HTMLElement {
    const list = h("div", { class: "cards", id: "protoList" });
    const sel = store.get("protocol", "quick");
    for (const p of PROTOCOLS) {
      list.append(h("button", { class: "card-opt", "aria-pressed": String(p.id === sel), "data-id": p.id, onclick: e => {
        list.querySelectorAll(".card-opt").forEach(x => x.setAttribute("aria-pressed", String(x === e.currentTarget)));
        store.set("protocol", p.id);
      } }, h("b", {}, p.name), h("span", {}, p.summary), h("span", { class: "meta" }, `about ${p.minutes} min`)));
    }
    const pick = (n: 1 | 2) => h("button", { class: "card-opt", id: `wizS${n}`, "aria-pressed": String(this.wiz.session === n),
      onclick: () => { if (this.protocolActive) return; this.wiz.session = n; store.set("wizSession", n); this.wiz.mainDone = false; this.wiz.mainMsg = ""; this.paintWizard(); } },
      h("b", {}, WIZ_MAIN[n].label), h("span", {}, WIZ_MAIN[n].what), h("span", { class: "meta" }, `about ${WIZ_MAIN[n].minutes} min with setup`));
    return h("section", { class: "view", tabindex: "0", "data-view": "study", hidden: true }, this.subNav("study"),
      h("div", { class: "view-head" }, h("div", {}, h("h1", {}, "Run a participant session"),
        h("p", {}, "Follow the steps in order."))),
      h("div", { class: "cols-2" },
        h("div", { class: "cards" },
          h("section", { class: "panel", id: "wizard" },
            title("h2", "Guided session", "for the approved two-session study"),
            h("div", { class: "cards two" }, pick(1), pick(2)),
            h("ol", { class: "wiz" },
              h("li", { id: "wiz1" }, h("b", {}, "Connect the headset"),
                h("p", { class: "note" }, "EMOTIV Launcher open and signed in, Insight switched on. Then Headset setup \u2192 Emotiv Insight / EPOC X \u2192 Use this source."),
                h("p", { class: "note", id: "wiz1s" }),
                h("div", { class: "row" }, h("button", { class: "btn small", onclick: () => this.go("setup") }, "Open Headset setup"))),
              h("li", { id: "wiz2" }, h("b", {}, "Participant code and consent"),
                h("label", { class: "field" }, "Participant code (no names)", h("input", { type: "text", id: "pcode", value: store.get("pcode", "P01"), maxlength: 32, autocomplete: "off", spellcheck: "false",
                  oninput: () => this.paintWizard(),
                  onchange: () => { store.set("pcode", this.code); this.wiz.check = null; this.wiz.mainDone = false; this.loadPersonalStates(); this.paintWizard(); } })),
                h("label", { class: "check" }, h("input", { type: "checkbox", id: "consent", onchange: () => this.paintWizard() }),
                  h("span", {}, "Signed consent is on file (and parent or guardian permission plus assent if under 18), as approved by the IRB."))),
              h("li", { id: "wiz3" }, h("b", {}, "Fit the headset"),
                h("p", { class: "note" }, "Arms behind the ears, AF3/AF4 on the forehead, press each sensor to the skin. Hair is the usual problem."),
                h("label", { class: "check" }, h("input", { type: "checkbox", id: "fitOk", onchange: () => this.paintWizard() }),
                  h("span", {}, "All 5 sensors are green in the EMOTIV Launcher."))),
              h("li", { id: "wiz4" }, h("b", {}, "Blink and jaw check (2 min)"),
                h("p", { class: "note" }, "Say: \u201cFor two minutes, sit still, then blink and gently clench your jaw when the screen asks.\u201d The app checks the recording as soon as it ends."),
                h("p", { class: "note", id: "wiz4s" }),
                h("div", { class: "row" }, h("button", { class: "btn primary", id: "wizCheck", onclick: () => this.wizardRun("face") }, "Start check"),
                  h("button", { class: "btn small", id: "wizSkip", hidden: true, onclick: () => { this.wiz.override = true; this.paintWizard(); } }, "Continue anyway"))),
              h("li", { id: "wiz5" }, h("b", { id: "wiz5t" }),
                h("p", { class: "note", id: "wiz5n" }),
                h("p", { class: "note", id: "wiz5s" }),
                h("div", { class: "row" }, h("button", { class: "btn primary", id: "wizMain", onclick: () => this.wizardRun(WIZ_MAIN[this.wiz.session].pid) }, "Start"))),
              h("li", { id: "wiz6" }, h("b", {}, "Finish"),
                h("p", { class: "note", id: "wiz6n" }, "Appears when the session is done."),
                h("div", { class: "row" }, h("button", { class: "btn", id: "wizNext", onclick: () => this.wizardReset() }, "Next participant")))),
            h("p", { class: "err", id: "studyErr", hidden: true })),
          h("section", { class: "panel", id: "runSummary" }, h("h2", {}, "Results"), h("p", { class: "note" }, "Finished sessions appear here."))),
        h("div", { class: "cards" },
          h("section", { class: "panel" }, title("h2", "Personal mood profile", "personal state calibration"), h("div", { id: "statesReport" })),
          h("details", { class: "panel fold" }, h("summary", {}, title("h2", "All protocols", "advanced: pick any task sequence")),
            list,
            h("label", { class: "check" }, h("input", { type: "checkbox", id: "recordRun", checked: true }), h("span", { id: "recordLabel" }, "Record EEG, events and ratings to this computer")),
            h("div", { class: "row" },
              h("button", { class: "btn", id: "startRun", onclick: () => this.startProtocol() }, "Start selected protocol"),
              h("button", { class: "btn", id: "recBtn", onclick: () => this.toggleRecording() }, "Record without protocol")),
            h("p", { class: "note", id: "studyNote" }, "Uses the participant code and consent box above.")),
          h("section", { class: "panel" }, title("h2", "Daily check-ins", "resting markers vs mood and sleep"), h("div", { id: "checkinReport" })),
          h("section", { class: "panel" }, h("h2", {}, "Phone viewer check"),
            h("p", { class: "note vc-out", id: "vcOutS", role: "status", "aria-live": "polite" }, `With the headset on, does the phone viewer add muscle noise? ${PHASE_S} s without the viewer, then ${PHASE_S} s with it, sitting still; a tone marks each step. Compares 30-45 Hz power at T7 and T8.`),
            h("label", { class: "check" }, h("input", { type: "checkbox", id: "vcFirst", checked: store.get("vcFirst", true), onchange: (e: Event) => store.set("vcFirst", (e.target as HTMLInputElement).checked) }),
              h("span", {}, "Run this check before every session when the phone headset is in use (real headsets only; skipped if one passed in the last 30 minutes)")),
            h("div", { class: "row" }, h("button", { class: "btn vc-btn", id: "vcBtnS", onclick: () => this.runViewerCheck() }, "Viewer check"))),
          h("section", { class: "panel" }, h("h2", {}, "Tips for the session"),
            h("p", { class: "note" }, "Stay out of view, keep it quiet, never name the condition. Stop any time; data so far is kept.")))));
  }

  // ---------------------------------------------------------------- guided participant session
  wiz: { session: 1 | 2; check: { id: string; ready: boolean; text: string } | null; checking: boolean; override: boolean; mainDone: boolean; mainId: string | null; mainMsg: string; error: string } =
    { session: store.get<number>("wizSession", 1) === 2 ? 2 : 1, check: null, checking: false, override: false, mainDone: false, mainId: null, mainMsg: "", error: "" };
  lastSessionId: string | null = null;
  wizRunning: string | null = null;

  wizardSteps() {
    const code = ($<HTMLInputElement>("pcode")?.value ?? "").trim();
    const s1 = this.sourceKind === "emotiv" && !!this.engine.C;
    const s2 = /^[A-Za-z0-9_-]+$/.test(code) && !!$<HTMLInputElement>("consent")?.checked;
    const s3 = !!$<HTMLInputElement>("fitOk")?.checked;
    const s4 = !!this.wiz.check && (this.wiz.check.ready || this.wiz.override);
    return [s1, s2, s3, s4, this.wiz.mainDone];
  }

  paintWizard() {
    if (!document.getElementById("wizard")) return;
    const done = this.wizardSteps();
    const next = done.indexOf(false);                 // first unfinished step; -1 when all done
    const busy = this.protocolActive || this.wiz.checking;
    for (let i = 0; i < 6; i++) {
      const li = $(`wiz${i + 1}`);
      const state = i < 5 && done[i] ? "done" : (i === (next < 0 ? 5 : next) ? "now" : "todo");
      li.dataset.state = state;
      if (state === "now") li.setAttribute("aria-current", "step"); else li.removeAttribute("aria-current");
    }
    $("wizS1").setAttribute("aria-pressed", String(this.wiz.session === 1));
    $("wizS2").setAttribute("aria-pressed", String(this.wiz.session === 2));
    $("wiz1s").textContent = this.sourceKind === "emotiv"
      ? (this.engine.C ? `Connected: ${this.engine.channels.join(", ")}.` : "Emotiv selected, waiting for data\u2026")
      : (this.sourceKind === "sim" ? "The simulator is running. It is not real data: switch to the Emotiv Insight." : `Source is ${this.sourceKind}, not the Emotiv Insight.`);
    const ready4 = done[0] && done[1] && done[2];
    ($("wizCheck") as HTMLButtonElement).disabled = !ready4 || busy;
    $("wizCheck").textContent = this.wiz.checking ? "Checking\u2026" : (this.wiz.check ? "Repeat check" : "Start check");
    $("wiz4s").textContent = this.wiz.error || (this.wiz.check ? this.wiz.check.text : "");
    $("wiz4s").className = this.wiz.check && !this.wiz.check.ready && !this.wiz.override ? "err" : "note";
    $("wizSkip").hidden = !(this.wiz.check && !this.wiz.check.ready && !this.wiz.override);
    const m = WIZ_MAIN[this.wiz.session];
    $("wiz5t").textContent = `${m.label}: ${m.task}`;
    $("wiz5n").textContent = m.say;
    ($("wizMain") as HTMLButtonElement).disabled = !(ready4 && done[3]) || busy;
    $("wizMain").textContent = this.wiz.mainDone ? "Run again" : `Start ${m.task.toLowerCase()}`;
    $("wiz5s").textContent = this.wiz.mainDone ? `Saved as ${this.wiz.mainId ?? "a new session"}.` : this.wiz.mainMsg;
    $("wiz6n").textContent = this.wiz.mainDone ? m.finish : "Appears when the session is done.";
  }

  async wizardRun(pid: string) {
    const p = PROTOCOLS.find(x => x.id === pid);
    if (!p) return;
    if (!this.link.available) { this.showErr("studyErr", "Start the Emotif server (python -m emotif.server) so the session is recorded."); return; }
    $<HTMLInputElement>("recordRun").checked = true;
    this.wiz.error = "";
    this.wizRunning = pid;
    await this.startProtocol(p);
    if (!this.protocolActive) this.wizRunning = null;   // didn't start (error shown)
    else if (pid !== "face" && this.wiz.check) this.marker("face_check", { session: this.wiz.check.id, ready: this.wiz.check.ready, override: this.wiz.override });
    this.paintWizard();
  }

  async wizardAfterRun(r: RunResult) {
    const pid = this.wizRunning;
    this.wizRunning = null;
    if (!pid || r.protocol !== pid) { this.paintWizard(); return; }
    if (pid === "face") {
      this.wiz.check = null; this.wiz.override = false;
      if (r.aborted || !this.lastSessionId) { this.wiz.error = "The check was stopped before the end. Press Start check again."; this.paintWizard(); return; }
      this.wiz.checking = true; this.paintWizard();
      const id = this.lastSessionId;
      try {
        const q = await this.link.api<QaResult>(`/api/sessions/${encodeURIComponent(id)}/qa`);
        this.wiz.check = { id, ready: !!q.ready, text: qaText(q) };
      } catch (e) {
        this.wiz.error = `Couldn't check the recording: ${(e as Error).message}`;
      }
      this.wiz.checking = false;
    } else if (!r.aborted) {
      this.wiz.mainDone = true; this.wiz.mainId = this.lastSessionId; this.wiz.mainMsg = "";
    } else {
      this.wiz.mainMsg = `Stopped early. The data so far is saved${this.lastSessionId ? ` as ${this.lastSessionId}` : ""}; press Start to run the full session again.`;
    }
    this.paintWizard();
  }

  wizardReset() {
    $<HTMLInputElement>("consent").checked = false;
    $<HTMLInputElement>("fitOk").checked = false;
    const code = $<HTMLInputElement>("pcode");
    const m = /^(.*?)(\d+)$/.exec(code.value.trim());
    if (m) { code.value = m[1] + String(Number(m[2]) + 1).padStart(m[2].length, "0"); store.set("pcode", code.value); }
    this.wiz = { ...this.wiz, check: null, checking: false, override: false, mainDone: false, mainId: null, mainMsg: "", error: "" };
    this.loadPersonalStates();
    this.paintWizard();
  }

  // ---------------------------------------------------------------- arm view
  viewArm(): HTMLElement {
    const lim = this.arm.local.lim;
    const wheel = h("div", { class: "action-wheel", id: "actionWheel" });
    INTENT_ACTIONS.forEach((a, i) => wheel.append(h("span", { "data-i": i }, a)));
    const num = (id: string, label: string, value: number, step: number, on: (v: number) => void) =>
      h("label", { class: "field" }, label, h("input", { type: "number", id, value, step, onchange: e => on(Number((e.target as HTMLInputElement).value)) }));
    const jogBtn = (label: string, dx: number, dy: number, dz: number, dt = 0) => h("button", { class: "btn", type: "button", onclick: () => {
      this.arm.manual = { x: this.arm.manual.x + dx, y: this.arm.manual.y + dy, z: this.arm.manual.z + dz, t: this.arm.manual.t + dt };
    } }, label);
    return h("section", { class: "view", tabindex: "0", "data-view": "arm", hidden: true, "aria-labelledby": "armTitle" },
      h("h1", { class: "sr-only", id: "armTitle" }, "Robot arm"),
      h("div", { class: "armview" },
        h("div", { class: "stage" },
          h("div", { class: "viewport", id: "armViewport" }),
          h("div", { class: "readout" },
            h("span", { class: "eyebrow", id: "armEyebrow" }, "Digital twin · simulated"),
            h("span", { class: "word", id: "armWord" }, "Embody"),
            h("span", { class: "va", id: "armPose" }, ""),
            h("span", { class: "sub", id: "armSub" }, ""))),
        h("aside", { class: "arm-side" },
          h("section", { class: "panel" }, title("h2", "Connect the arm", "RoArm-M2-S"),
            seg("armLink", [["sim", "Simulated"], ["serial", "USB"], ["http", "Wi-Fi"]], store.get<string>("armLink", "sim"), v => { store.set("armLink", v); this.paintArmLink(); }),
            h("label", { class: "field", id: "armAddrWrap" }, h("span", { id: "armAddrLabel" }, "Address"),
              h("input", { type: "text", id: "armAddr", value: store.get("armAddr", ""), spellcheck: "false", onchange: e => store.set("armAddr", (e.target as HTMLInputElement).value) })),
            h("div", { class: "row" }, h("button", { class: "btn", id: "armConnect", onclick: () => this.armConnect() }, "Connect"), h("span", { class: "chip", id: "armState" }, "twin only")),
            h("p", { class: "note", id: "armLinkNote" }),
            h("p", { class: "err", id: "armErr", hidden: true })),
          h("section", { class: "panel" }, h("h2", {}, "Safety"),
            h("label", { class: "check" }, h("input", { type: "checkbox", id: "armClear", onchange: () => this.paintArmButtons() }),
              h("span", {}, "The space around the arm is clear and an adult is supervising.")),
            h("div", { class: "row" },
              h("button", { class: "btn primary", id: "armEnable", onclick: () => this.armEnable(), disabled: true }, "Enable motion"),
              h("button", { class: "btn", onclick: () => this.armHome() }, "Home"),
              h("button", { class: "btn danger", onclick: () => this.estop() }, "Stop (Esc)")),
            h("label", { class: "field" }, h("span", { id: "speedLabel" }, `Speed limit ${lim.speed_mm_s} mm/s`),
              h("input", { type: "range", id: "armSpeed", min: 20, max: 200, step: 10, value: lim.speed_mm_s, oninput: e => this.setArmSpeed(Number((e.target as HTMLInputElement).value)) })),
            h("p", { class: "note" }, "Every command passes a workspace limit, a speed limit and a 1-second watchdog. If the browser stops sending, the arm holds still.")),
          h("section", { class: "panel" }, title("h2", "What the arm does", "control mode"),
            seg("armMode", [["embody", "Embody"], ["draw", "Draw"], ["intent", "Intent"], ["manual", "Manual"]], "embody", v => this.setArmMode(v as ArmMode)),
            h("div", { id: "modeEmbody" }, h("p", { class: "note" }, "Pleasant: arm lifts and opens. Unpleasant: low and closed. Energy: faster sway.")),
            h("div", { id: "modeDraw", hidden: true, class: "cards" },
              h("p", { class: "note" }, "Pen in the gripper: the arm plots the session (energy = distance, pleasant = right)."),
              h("div", { class: "row" },
                num("drawCx", "Centre x (mm)", this.arm.draw.cx, 5, v => { this.arm.draw.cx = v; }),
                num("drawSize", "Square (mm)", this.arm.draw.size, 10, v => { this.arm.draw.size = v; }),
                num("drawZ", "Pen-down height z (mm)", this.arm.draw.penZ, 1, v => { this.arm.draw.penZ = v; })),
              h("div", { class: "row" },
                h("button", { class: "btn", id: "penBtn", onclick: () => { this.arm.draw.lifted = !this.arm.draw.lifted; this.marker("pen", this.arm.draw.lifted ? "up" : "down"); } }, "Pen down"),
                h("button", { class: "btn ghost", onclick: () => { this.arm.trail = []; } }, "Clear drawing"))),
            h("div", { id: "modeIntent", hidden: true, class: "cards" },
              h("p", { class: "note" }, "Double-blink: next action. Clench: run it. Relax: stop."),
              h("div", { class: "big-action", id: "intentAction" }, INTENT_ACTIONS[0]),
              wheel,
              h("div", { class: "field" }, "Jaw activity", h("div", { class: "meter", id: "clenchMeter" }, h("i"))),
              h("div", { class: "field" }, "Eye channel", h("div", { class: "meter", id: "blinkMeter" }, h("i"))),
              h("div", { class: "row" },
                h("button", { class: "btn", id: "calBtn", onclick: () => this.calibrateIntent() }, "Calibrate (40 s)"),
                h("button", { class: "btn ghost", id: "simBlink", onclick: () => this.sim.doubleBlink() }, "Simulate double blink"),
                h("button", { class: "btn ghost", id: "simClench", onclick: () => this.sim.clench(1.5) }, "Simulate clench")),
              h("p", { class: "note", id: "calText" }, ""),
              h("label", { class: "field" }, "Speed while clenching (mm/s)", h("input", { type: "range", min: 10, max: 80, step: 5, value: this.arm.speedMmS, oninput: e => { this.arm.speedMmS = Number((e.target as HTMLInputElement).value); } }))),
            h("div", { id: "modeManual", hidden: true, class: "cards" },
              h("div", { class: "jog" },
                jogBtn("x +10", 10, 0, 0), jogBtn("y +10", 0, 10, 0), jogBtn("z +10", 0, 0, 10),
                jogBtn("x −10", -10, 0, 0), jogBtn("y −10", 0, -10, 0), jogBtn("z −10", 0, 0, -10),
                jogBtn("Open", 0, 0, 0, -0.3), jogBtn("Close", 0, 0, 0, 0.3), h("button", { class: "btn", onclick: () => { this.arm.manual = { ...INIT }; } }, "Init pose")))),
          h("section", { class: "panel" }, title("h2", "Arm position", "readout"),
            h("dl", { class: "kv", id: "armKv" })))));
  }

  // ---------------------------------------------------------------- models view
  viewModels(): HTMLElement {
    return h("section", { class: "view", tabindex: "0", "data-view": "models", hidden: true }, this.subNav("models"),
      h("div", { class: "view-head" }, h("div", {}, title("h1", "Mood decoders", "models"),
        h("p", {}, "A decoder turns brain signals into a mood estimate. All read the same 17 scalp regions, so any headset works."))),
      h("div", { class: "cols-2" },
        h("div", { class: "cards" },
          h("section", { class: "panel" }, title("h2", "Choose a decoder", "the first one is recommended"), h("div", { class: "cards", id: "modelList" }),
            h("div", { class: "row" }, h("label", { class: "btn", for: "modelFile" }, "Load model file…"),
              h("input", { type: "file", id: "modelFile", accept: ".json,application/json", hidden: true, onchange: e => this.uploadModel(e) })),
            h("p", { class: "err", id: "modelErr", hidden: true })),
          h("section", { class: "panel" }, title("h2", "Fit a decoder to one person", "personalize"), h("div", { id: "personal" }))),
        h("section", { class: "panel", id: "modelDetail" })));
  }

  // ---------------------------------------------------------------- sessions view
  viewSessions(): HTMLElement {
    return h("section", { class: "view", tabindex: "0", "data-view": "sessions", hidden: true }, this.subNav("sessions"),
      h("div", { class: "view-head" }, h("div", {}, title("h1", "Recordings", "sessions"),
        h("p", {}, "Sessions saved by the Emotif server. Open a report, replay a recording, or download its files (they load straight into train.py).")),
        h("button", { class: "btn", onclick: () => this.refreshSessions() }, "Refresh")),
      h("section", { class: "panel", "aria-label": "Saved sessions" }, h("div", { id: "sessionList", class: "table-wrap" })),
      h("section", { class: "panel report", id: "report", hidden: true }));
  }

  // ---------------------------------------------------------------- setup view
  viewSetup(): HTMLElement {
    const montageSel = h("select", { id: "simMontage", onchange: e => { this.sim.montage = (e.target as HTMLSelectElement).value; store.set("simMontage", this.sim.montage); if (this.sourceKind === "sim") this.useSource("sim"); } });
    Object.entries(SIM_MONTAGES).forEach(([k, m]) => montageSel.append(h("option", { value: k, selected: k === store.get("simMontage", "emotiv_insight") }, m.label)));
    this.sim.montage = store.get("simMontage", "emotiv_insight");
    const simMode = h("select", { id: "simMode", onchange: e => { this.sim.mode = (e.target as HTMLSelectElement).value as SimMode; } },
      h("option", { value: "tour" }, "Tour: the four mood quadrants"),
      h("option", { value: "manual" }, "Manual: drag on the affect map"),
      h("option", { value: "participant" }, "Virtual participant: responds to the world"),
      h("option", { value: "story" }, "Story: a 3-minute voyage through all six states, lighting beacons on the way"));
    const boardSel = h("select", { id: "boardSel" });
    const card = (kind: string, title: string, body: Node[]) =>
      h("div", { class: "card-opt", "data-kind": kind, "aria-current": "false", role: "group", "aria-label": title }, h("b", {}, title), ...body,
        h("div", { class: "row" }, h("button", { class: "btn small", id: `use-${kind}`, onclick: () => this.useSource(kind) }, "Use this source")));
    const datalist = h("datalist", { id: "electrodeNames" });
    knownNames().filter(n => /^[A-Z]+[0-9Z]+$/.test(n)).sort().forEach(n => datalist.append(h("option", { value: n.replace(/Z$/, "z").replace(/^FP/, "Fp") })));
    return h("section", { class: "view", tabindex: "0", "data-view": "setup", hidden: true },
      h("div", { class: "view-head" }, h("div", {}, title("h1", "Headset setup"), h("p", {}, "Built for the Emotiv Insight: connect, check contact, go.")),
        h("button", { type: "button", class: "btn small", onclick: () => this.go("arm") }, "Robot arm (optional)")),
      h("div", { class: "setup-steps" },
        h("section", { class: "panel step step-wide" }, h("div", { class: "step-h" }, h("span", { class: "step-n", "aria-hidden": "true" }, "1"), title("h2", "Choose where the signal comes from", "Step 1 of 3 · signal source")),
          h("p", { class: "note" }, "Pick a source, then Use this source."),
          h("div", { class: "cards source-grid", id: "sourceCards" },
            card("emotiv", "Emotiv Insight (study headset)", [h("span", {}, "Via the EMOTIV Launcher. Needs a Cortex app ID and a raw-EEG licence."),
              h("div", { class: "row" },
                h("label", { class: "field" }, "Client ID", h("input", { type: "text", id: "cxId", autocomplete: "off", value: store.get("cxId", "") })),
                h("label", { class: "field" }, "Client secret", h("input", { type: "password", id: "cxSecret", autocomplete: "off", value: store.get("cxSecret", "") }))),
              h("label", { class: "field" }, "Headset ID (blank = first Insight, else first headset)", h("input", { type: "text", id: "cxHeadset", placeholder: "INSIGHT-XXXXXXXX", value: store.get("cxHeadset", "") })),
              h("p", { class: "note" }, "The ID and secret are kept in this browser only.")]),
            card("sim", "Practice signal", [h("span", {}, "Generated Insight-style EEG for demos and practice."),
              h("label", { class: "field" }, "Electrode layout", montageSel), h("label", { class: "field" }, "Behaviour", simMode),
              h("p", { class: "note", id: "simStory" })]),
            h("h3", { class: "src-more" }, "Other headsets"),
            card("muse", "Muse 2 / Muse S over Bluetooth", [h("span", {}, "Direct from the browser in Chrome or Edge. No other software needed.")]),
            card("cyton", "OpenBCI Cyton over USB", [h("span", {}, "USB dongle, Chrome or Edge. 8 channels at 250 Hz.")]),
            card("server", "Headset through the Emotif server", [h("span", { id: "serverCardNote" }, "40 boards via BrainFlow: OpenBCI, Muse, Neurosity, g.tec Unicorn, ANT Neuro, Mentalab, BrainBit, FreeEEG and more."),
              h("label", { class: "field" }, "Board", boardSel),
              h("div", { class: "row" },
                h("label", { class: "field" }, "Serial port", h("input", { type: "text", id: "bfSerial", placeholder: "/dev/ttyUSB0 or COM3", value: store.get("bfSerial", "") })),
                h("label", { class: "field" }, "MAC address", h("input", { type: "text", id: "bfMac", placeholder: "optional", value: store.get("bfMac", "") }))),
              h("label", { class: "field" }, "Electrode names, comma separated (optional)", h("input", { type: "text", id: "bfNames", placeholder: "Fp1, Fp2, C3, C4, P7, P8, O1, O2", value: store.get("bfNames", "") }))]),
            card("lsl", "Lab Streaming Layer", [h("span", {}, "Any app that publishes an LSL EEG stream (Emotiv, g.tec, OpenViBE)."),
              h("label", { class: "field" }, "Stream name (blank = first EEG stream)", h("input", { type: "text", id: "lslName", value: store.get("lslName", "") }))]),
            card("csv", "Recording file", [h("span", {}, "Replay EDF, EDF+ or BDF (exported by most headsets) or CSV (a time column plus one column per channel in µV)."),
              h("div", { class: "row" }, h("input", { type: "file", id: "csvFile", accept: ".csv,.edf,.bdf,text/csv", "aria-label": "Recording file", onchange: e => this.loadCsv(e) }),
                h("label", { class: "field", style: "max-width:140px" }, "Hz if no time column", h("input", { type: "number", id: "csvFs", value: 256, min: 100 })))])),
          h("p", { class: "err", id: "srcErr", hidden: true })),
        h("section", { class: "panel step" }, h("div", { class: "step-h" }, h("span", { class: "step-n", "aria-hidden": "true" }, "2"), title("h2", "Check that every sensor touches the skin", "Step 2 of 3 · electrode fit")),
          h("p", { class: "note" }, "Live contact check. Fix anything that isn't green before you record: move hair aside and press the sensor gently onto the skin."),
          h("canvas", { class: "plot topo-lg", id: "fitTopo" }),
          h("ul", { class: "fit-list", id: "fitList" })),
        h("section", { class: "panel step" }, h("div", { class: "step-h" }, h("span", { class: "step-n", "aria-hidden": "true" }, "3"), title("h2", "Tell Emotif where each sensor sits", "Step 3 of 3 · electrode names (10-20 system)")),
          h("p", { class: "note" }, "Usually automatic. If a name shows unknown, type its 10-20 position (e.g. Fp1)."),
          h("div", { id: "montageTable", class: "table-wrap" }), datalist,
          h("canvas", { class: "plot topo-lg", id: "montageTopo" }),
          h("p", { class: "note", id: "montageCov" }))),
      h("h2", { class: "section-title" }, "Settings"),
      h("div", { class: "cols" },
        h("section", { class: "panel" }, title("h2", "Signal cleanup", "processing: the defaults work for most people"),
          h("div", { class: "row" },
            h("label", { class: "field" }, "Resting baseline length (s)", h("input", { type: "number", id: "calibSec", min: 10, max: 300, step: 5, value: this.engine.settings.calibSec, onchange: e => this.setSetting("calibSec", Number((e.target as HTMLInputElement).value)) })),
            h("label", { class: "field" }, "Ignore windows louder than (µV peak to peak)", h("input", { type: "number", id: "rejectUv", min: 0, step: 10, value: this.engine.settings.rejectUv, onchange: e => this.setSetting("rejectUv", Number((e.target as HTMLInputElement).value)) }))),
          h("label", { class: "field" }, "Normalization",
            h("select", { id: "normSel", onchange: e => this.setSetting("normalization", (e.target as HTMLSelectElement).value as Normalization) },
              h("option", { value: "auto", selected: this.engine.settings.normalization === "auto" }, "Automatic (baseline for markers, whole session for models)"),
              h("option", { value: "baseline", selected: this.engine.settings.normalization === "baseline" }, "Resting baseline (frozen)"),
              h("option", { value: "session", selected: this.engine.settings.normalization === "session" }, "Whole session (running)"))),
          h("label", { class: "check" }, h("input", { type: "checkbox", id: "cleanAsr", checked: this.engine.settings.cleaning.asr, onchange: () => this.setCleaning() }),
            h("span", {}, "Repair blinks, muscle and movement bursts (Artifact Subspace Reconstruction, ASR)")),
          h("label", { class: "field" }, "Repair threshold k (lower repairs more; 20 tested best)",
            h("input", { type: "number", id: "cleanK", min: 3, max: 50, step: 1, value: this.engine.settings.cleaning.asrK, onchange: () => this.setCleaning() })),
          h("label", { class: "check" }, h("input", { type: "checkbox", id: "cleanDet", checked: this.engine.settings.cleaning.detector, onchange: () => this.setCleaning() }),
            h("span", {}, "AI artifact detector: leave out channels with eye or muscle activity")),
          h("button", { class: "btn", onclick: () => { this.engine.resetCalibration(); this.world.clearStrata(); this.marker("recalibrate", ""); } }, "Restart the baseline now"),
          h("p", { class: "note" }, "Filter, then ASR repairs blinks and muscle bursts, then the detector flags what is left.")),
        h("section", { class: "panel" }, title("h2", "Display and sound"),
          h("label", { class: "check" }, h("input", { type: "checkbox", id: "reduceMotion", checked: this.world.reducedMotion, onchange: e => { this.world.reducedMotion = (e.target as HTMLInputElement).checked; store.set("reducedMotion", this.world.reducedMotion); } }),
            h("span", {}, "Reduce motion in the 3-D world")),
          h("label", { class: "check" }, h("input", { type: "checkbox", id: "sonify", onchange: e => this.setSound((e.target as HTMLInputElement).checked) }),
            h("span", {}, "Play the mood as sound (pitch and chord follow how pleasant it is, the pulse follows energy)")),
          h("p", { class: "note" }, "Screen readers hear state changes (at most every 10 s). Brightness can't flash (WCAG 2.3.1)."),
          h("p", { class: "note" }, "Theme follows your system; switch it with the button at the top right.")),
        h("section", { class: "panel" }, title("h2", "Privacy and safety"),
          h("p", { class: "note" }, "EEG never leaves this computer. Codes, not names. Research estimates, not diagnoses."),
          h("p", { class: "note" }, "Research with people needs approval from your school's review board (and for ISEF, the SRC/IRB forms) before you collect any data."))));
  }

  // ---------------------------------------------------------------- sources
  sink(origin: "browser" | "server"): SourceSink {
    return {
      onMeta: (fs, channels, label) => this.onMeta(fs, channels, label, origin),
      onRows: rows => this.onRows(rows),
      onBandMeta: (channels, label) => this.onBandMeta(channels, label),
      onBands: frames => { for (const f of frames) this.engine.pushBands(f); },
      onStatus: (text, kind) => this.setSourceStatus(text, kind ?? "ok"),
      onEnd: () => { this.setSourceStatus("Signal ended", "warn"); },
    };
  }

  useSource(kind: string) {
    if (this.protocolActive) { this.showErr("srcErr", "Stop the running session before switching sources."); return; }
    this.source?.stop();
    if (this.origin === "browser" && this.link.available) this.link.send({ type: "stream_end" });
    this.showErr("srcErr", "");
    this.sourceKind = kind;
    store.set("sourceKind", kind);
    document.querySelectorAll<HTMLElement>("#sourceCards .card-opt").forEach(c => c.setAttribute("aria-current", String(c.dataset.kind === kind)));
    let src: Source;
    if (kind === "muse") src = this.muse;
    else if (kind === "cyton") src = this.cyton;
    else if (kind === "emotiv") {
      const cfg = { clientId: $<HTMLInputElement>("cxId").value.trim(), clientSecret: $<HTMLInputElement>("cxSecret").value.trim(),
        headsetId: $<HTMLInputElement>("cxHeadset").value.trim() || undefined };
      store.set("cxId", cfg.clientId); store.set("cxSecret", cfg.clientSecret); store.set("cxHeadset", cfg.headsetId ?? "");
      src = new CortexSource(cfg);
    }
    else if (kind === "csv") src = this.csv;
    else if (kind === "server" || kind === "lsl") {
      if (!this.link.available) { this.showErr("srcErr", "Start the Emotif server on this computer (python -m emotif.server) and open http://localhost:8000."); return; }
      const cfg: Record<string, unknown> = kind === "lsl" ? { kind: "lsl", lsl_name: $<HTMLInputElement>("lslName").value.trim() } : {
        kind: "brainflow", board: $<HTMLSelectElement>("boardSel").value, serial_port: $<HTMLInputElement>("bfSerial").value.trim(),
        mac_address: $<HTMLInputElement>("bfMac").value.trim(),
        channels: $<HTMLInputElement>("bfNames").value.split(",").map(s => s.trim()).filter(Boolean),
      };
      store.set("bfSerial", $<HTMLInputElement>("bfSerial").value.trim());
      store.set("bfMac", $<HTMLInputElement>("bfMac").value.trim());
      store.set("bfNames", $<HTMLInputElement>("bfNames").value.trim());
      store.set("lslName", $<HTMLInputElement>("lslName").value.trim());
      if (!(cfg.channels as string[] | undefined)?.length) delete cfg.channels;
      src = new ServerDeviceSource(this.link, cfg);
    } else src = this.sim;
    this.source = src;
    this.origin = kind === "server" || kind === "lsl" ? "server" : "browser";
    this.setSourceStatus("Starting…", "warn");
    Promise.resolve(src.start(this.sink(this.origin))).catch(e => this.setSourceStatus((e as Error).message, "error"));
  }

  loadCsv(e: Event) {
    const f = (e.target as HTMLInputElement).files?.[0];
    if (!f) return;
    const binary = /\.(edf|bdf)$/i.test(f.name);
    const r = new FileReader();
    r.onload = () => {
      try {
        if (binary) {
          const skipped = this.csv.loadEdf(r.result as ArrayBuffer, f.name);
          this.useSource("csv");
          if (skipped.length) this.setSourceStatus(`Playing ${f.name}; left out ${skipped.join(", ")} (not EEG voltage at the main rate)`, "ok");
        } else { this.csv.load(String(r.result), Number($<HTMLInputElement>("csvFs").value) || 256, f.name); this.useSource("csv"); }
      } catch (err) { this.showErr("srcErr", (err as Error).message); }
    };
    if (binary) r.readAsArrayBuffer(f); else r.readAsText(f);
  }

  montageKey(label: string, channels: string[]) { return `montage:${label.split(" · ")[0]}:${channels.join(",")}`; }

  onMeta(fs: number, channels: string[], label: string, origin: "browser" | "server") {
    this.rawChannels = channels.slice();
    const saved = store.get<string[] | null>(this.montageKey(label, channels), null);
    const names = saved && saved.length === channels.length ? saved : channels;
    try { this.engine.setStream(fs, names); } catch (e) { this.setSourceStatus((e as Error).message, "error"); this.source?.stop(); return; }
    this.streamLabel = label;
    this.sim.calibSec = this.engine.settings.calibSec;
    this.intent = new IntentDetector(fs, names);
    const cal = store.get<IntentDetector["cal"] | null>(`intentCal:${label.split(" · ")[0]}`, null);
    if (cal) this.intent.cal = cal;
    this.intent.listeners.add(ev => this.onIntent(ev.kind));
    this.engine.rowTaps.clear();
    this.engine.rowTaps.add(row => this.intent?.process(row));
    this.trail = []; this.events = []; this.blocks = [];
    this.world.clearStrata();
    this.lastStrata = 0;
    if (origin === "browser" && this.link.available) this.link.send({ type: "stream_meta", fs, channels, label });
    $("stSource").textContent = `Source: ${label}`;
    $("stSource").title = `Source: ${label}`;
    this.renderMontage();
    this.paintArmButtons();
  }

  /** Band-power stream (Emotiv without a raw-EEG licence): the world and the markers run; commands, the fit check
   * and recording need raw EEG and stay off. */
  onBandMeta(channels: string[], label: string) {
    this.rawChannels = channels.slice();
    try { this.engine.setBandStream(channels); } catch (e) { this.setSourceStatus((e as Error).message, "error"); this.source?.stop(); return; }
    this.streamLabel = label;
    this.sim.calibSec = this.engine.settings.calibSec;
    this.intent = null;
    this.engine.rowTaps.clear();
    this.trail = []; this.events = []; this.blocks = [];
    this.world.clearStrata();
    this.lastStrata = 0;
    $("stSource").textContent = `Source: ${label}`;
    $("stSource").title = `Source: ${label}`;
    this.renderMontage();
    this.paintArmButtons();
  }

  onRows(rows: number[][]) {
    this.engine.push(rows);
    if (this.origin === "browser" && this.recording) {
      for (const r of rows) this.pendingSamples.push(r);
      if (this.pendingSamples.length >= 64) { this.link.send({ type: "samples", samples: this.pendingSamples }); this.pendingSamples = []; }
    }
  }

  setSourceStatus(text: string, kind: "ok" | "warn" | "error") {
    const el = $("stSource");
    el.className = `pill ${kind === "error" ? "bad" : kind === "warn" ? "warn" : "ok"}`;
    el.textContent = `Source: ${kind !== "ok" || !this.streamLabel ? text : this.streamLabel}`;
    el.title = el.textContent;
    if (kind === "error") this.showErr("srcErr", text);
  }

  showErr(id: string, msg: string) { const el = $(id); if (!el) return; el.textContent = msg; el.hidden = !msg; }

  setSetting<K extends keyof Engine["settings"]>(k: K, v: Engine["settings"][K]) {
    if (k === "calibSec") v = Math.max(10, Math.min(300, Number(v) || 30)) as Engine["settings"][K];
    if (k === "rejectUv") v = Math.max(0, Number(v) || 0) as Engine["settings"][K];
    this.engine.settings[k] = v;
    this.sim.calibSec = this.engine.settings.calibSec;
    store.set("settings", this.engine.settings);
    if (k !== "rejectUv") this.engine.resetCalibration();
  }

  // ---------------------------------------------------------------- server
  onServer(up: boolean) {
    const line = $("serverLine");
    line.replaceChildren(h("span", { class: `dot ${up ? "ok" : ""}` }), up ? "Server connected: recording on" : "No server: recording off");
    $<HTMLInputElement>("recordRun").disabled = !up;
    $("recordLabel").textContent = up ? "Record EEG, events and ratings to this computer" : "Recording needs the Emotif server (python -m emotif.server)";
    $<HTMLButtonElement>("recBtn").disabled = !up;
    if (!up) $<HTMLInputElement>("recordRun").checked = false;
    $("serverCardNote").textContent = up ? "40 boards via BrainFlow: OpenBCI, Muse, Neurosity, g.tec Unicorn, ANT Neuro, Mentalab, BrainBit, FreeEEG and more." : "Needs the Emotif server: run python -m emotif.server, then open http://localhost:8000.";
    this.paintArmLink();
    if (!up) return;
    this.link.api<{ boards: { id: string; label: string; available: boolean }[] }>("/api/boards").then(r => {
      const sel = $<HTMLSelectElement>("boardSel");
      sel.replaceChildren();
      for (const b of r.boards.filter(x => x.available)) sel.append(h("option", { value: b.id, selected: b.id === store.get("board", "MUSE_2_BOARD") }, b.label));
      sel.onchange = () => store.set("board", sel.value);
    }).catch(() => undefined);
    this.link.api<{ models: { file: string; name: string; heads: string[]; datasets: string[]; model: string }[] }>("/api/models").then(r => {
      for (const m of r.models) {
        if (this.models.some(x => x.id === `server:${m.file}` || x.name === m.name)) continue;   // bundled copy already listed
        this.models.push({ id: `server:${m.file}`, name: m.name, desc: `${m.model} · ${m.heads.join(" + ")} · ${m.datasets.join(", ")}`, model: null, origin: "server", file: m.file });
      }
      this.renderModelList();
    }).catch(() => undefined);
    const poll = () => this.link.api<ServerState>("/api/state").then(s => { this.serverState = s; this.recording = s.recording; this.paintRec(); }).catch(() => undefined);
    poll();
    window.setInterval(poll, 1000);
    this.link.on("close", () => { this.recording = null; this.paintRec(); });
  }

  paintRec() {
    const el = $("stRec");
    el.hidden = !this.recording;
    if (this.recording) el.textContent = `Recording ${mmss(this.recording.seconds)}`;
    $("recBtn").textContent = this.recording ? "Stop recording" : "Record without protocol";
  }

  async toggleRecording() {
    if (this.recording) { await this.stopRecording(); return; }
    await this.startRecording("free");
  }
  async startRecording(protocol: string): Promise<boolean> {
    this.showErr("studyErr", "");
    if (this.engine.bandMode) { this.showErr("studyErr", "Recording needs raw EEG. This headset is streaming band power only (no raw-EEG licence)."); return false; }
    const code = $<HTMLInputElement>("pcode").value.trim();
    store.set("pcode", code);
    try {
      const r = await this.link.api<{ ok: boolean; id: string }>("/api/session/start", {
        participant: code, consent: $<HTMLInputElement>("consent").checked, protocol,
        notes: `model=${this.modelId}; montage=${this.engine.channels.join(" ")}`,
      });
      this.recording = { id: r.id, seconds: 0 };
      this.pendingSamples = [];
      this.paintRec();
      this.marker("model", this.modelId);
      return true;
    } catch (e) { this.showErr("studyErr", (e as Error).message); return false; }
  }
  async stopRecording() {
    if (this.recording) this.lastSessionId = this.recording.id;
    if (this.pendingSamples.length) { this.link.send({ type: "samples", samples: this.pendingSamples }); this.pendingSamples = []; }
    try { await this.link.api("/api/session/stop", {}); } catch { /* server gone */ }
    this.recording = null;
    this.paintRec();
  }

  marker(type: string, value: unknown) {
    this.link.send({ type: "marker", name: type, value });
    // synthetic streams: the virtual participant acts out each protocol block (sources.ts simBlockFor)
    if (type === "block_start" && this.sourceKind === "sim") this.sim.block = simBlockFor(value);
    if (type === "block_end" || type === "protocol_end" || type === "protocol_abort") this.sim.block = null;
    if (type === "block_start" && (value as { block: string }).block === "checkin") this.checkinAcc = new CheckinAccumulator(this.engine.channels.slice());
    if (type === "block_end" && this.checkinAcc && (value as { block: string }).block === "checkin") { this.checkinDone = this.checkinAcc; this.checkinAcc = null; }
    if (["block_start", "baseline_start", "recalibrate", "director_mode", "sam"].includes(type)) this.events.push({ t: this.engine.t, label: type });
    if (type === "block_start") { const v = value as { block: string }; this.blocks.push({ t0: this.engine.t, t1: 0, label: v.block }); }
    if (type === "block_end" && this.blocks.length) this.blocks[this.blocks.length - 1].t1 = this.engine.t;
  }

  // ---------------------------------------------------------------- protocol
  async startProtocol(custom?: Protocol) {
    this.showErr("studyErr", "");
    if (!this.engine.C) { this.showErr("studyErr", "Connect a signal source first (Headset setup)."); return; }
    const pid = store.get("protocol", "quick");
    const p = custom ?? PROTOCOLS.find(x => x.id === pid) ?? PROTOCOLS[0];
    const code = $<HTMLInputElement>("pcode").value.trim() || "P01";
    if (!/^[A-Za-z0-9_-]+$/.test(code)) { this.showErr("studyErr", "Use letters, numbers, - or _ in the participant code."); return; }
    if (!$<HTMLInputElement>("consent").checked) { this.showErr("studyErr", "Confirm consent before starting a session."); return; }
    if (!(await this.viewerCheckFirst())) return;
    if ($<HTMLInputElement>("recordRun").checked && !this.recording) { if (!(await this.startRecording(p.id))) return; }
    this.protocolActive = true;
    if (this.sourceKind === "sim" && (this.sim.mode === "tour" || this.sim.mode === "story")) { this.sim.mode = "participant"; $<HTMLSelectElement>("simMode").value = "participant"; }
    this.director.setSham(Date.now() & 0xffff);
    this.marker("sham_seed", this.director.shamSeed);
    this.runner.start(p, code);
  }

  async onRunFinished(r: RunResult) {
    this.protocolActive = false;
    this.director.mode = this.uiDirector.mode;
    this.director.target = { ...TARGETS[this.uiDirector.target].va };
    this.runs.push(r);
    if (this.recording && $<HTMLInputElement>("recordRun").checked) await this.stopRecording();
    this.renderRunSummary(r);
    this.renderPersonal();
    if (r.protocol === "states" && !r.aborted) await this.calibratePersonalStates(r);
    if (r.protocol === "checkin" && !r.aborted) this.saveCheckin(r);
    this.go("study");
    await this.wizardAfterRun(r);
  }

  // ---------------------------------------------------------------- personal states and daily check-ins
  get code(): string { return ($<HTMLInputElement>("pcode")?.value.trim() || "P01"); }

  /** Windows from the calibration blocks, one per second, skipping each block's first 5 s (the task settling in). */
  stateWindows(r: RunResult): StateWindow[] {
    const out: StateWindow[] = [];
    r.blocks.forEach((b, i) => {
      const k = b.state ? (STATES as readonly string[]).indexOf(b.state) : -1;
      if (k < 0) return;
      let last = -1e9;
      for (const w of this.engine.featureLog) {
        if (w.t < b.t0 + 5 || w.t > b.t1 || w.t - last < 1) continue;
        last = w.t;
        out.push({ x: Float64Array.from(w.x), f: Float64Array.from(w.f), y: k, block: i });
      }
    });
    return out;
  }

  async calibratePersonalStates(r: RunResult) {
    const box = $("statesReport");
    box.replaceChildren(h("p", { class: "note" }, "Checking each state on rounds the model didn't see (199 permutations)…"));
    await new Promise(res => setTimeout(res, 30));
    try {
      const m = calibrateStates(this.stateWindows(r), STATES, { perms: 199, seed: codeSeedLocal(this.code) });
      // manipulation check: the participant's own 0-10 ratings of the target state, per state
      store.set(`states:${this.code}`, m);
      this.engine.personalStates = m;
      this.link.send({ type: "marker", name: "personal_states", value: { checks: m.checks, faceOnly: m.faceOnly, bacc: m.bacc, baccP: m.baccP } });
      this.renderStatesReport(r);
    } catch (e) { box.replaceChildren(h("p", { class: "err" }, (e as Error).message)); }
  }

  loadPersonalStates() {
    const raw = store.get<unknown>(`states:${this.code}`, null);
    try { this.engine.personalStates = raw ? validateStates(raw) : null; } catch { this.engine.personalStates = null; }
    this.renderStatesReport(null);
    this.renderCheckins();
  }

  renderStatesReport(r: RunResult | null) {
    const box = $("statesReport");
    if (!box) return;
    const m = this.engine.personalStates;
    if (!m) { box.replaceChildren(h("p", { class: "note" }, `No calibration for ${this.code} yet. Run "Personal state calibration" (about 28 minutes).`)); return; }
    const rated = (st: string) => {
      const v = (r?.blocks ?? []).filter(b => b.state === st && b.intensity !== undefined).map(b => b.intensity!);
      return v.length ? (v.reduce((a, x) => a + x, 0) / v.length).toFixed(1) : "—";
    };
    const tb = h("tbody");
    for (const st of m.states) {
      const c = m.checks[st];
      tb.append(h("tr", {}, h("td", {}, STATE_LABEL[st as keyof typeof STATE_LABEL] ?? st),
        h("td", { class: "n" }, Number.isFinite(c.auc) ? c.auc.toFixed(2) : "—"), h("td", { class: "n" }, c.p.toFixed(3)),
        h("td", { class: "n" }, rated(st)), h("td", {}, c.on ? "shown" : "not shown")));
    }
    box.replaceChildren(
      h("p", { class: "note" }, `${this.code}: ${m.blocks} blocks, ${m.windows} windows (${m.created.slice(0, 10)}). Held-out accuracy across all states ${(m.bacc * 100).toFixed(0)} % (chance ${(100 / m.states.length).toFixed(0)} %, permutation p = ${m.baccP.toFixed(3)}).`),
      h("div", { class: "table-wrap" }, h("table", { class: "data" },
        h("thead", {}, h("tr", {}, h("th", {}, "State"), h("th", { class: "n" }, "AUC on unseen rounds"), h("th", { class: "n" }, "p"), h("th", { class: "n" }, "Your rating (0-10)"), h("th", {}, "Live"))), tb)),
      h("p", { class: "note" }, `Face check: eye and jaw activity alone separate this person's states at ${(m.faceOnly.bacc * 100).toFixed(0)} % (p = ${m.faceOnly.p.toFixed(3)}). The live decoder removes what the face explains before it learns, so a state is shown only if the brain signal itself separates it.`),
      h("p", { class: "note" }, "Shown only if it beats 199 label shuffles (p ≤ 0.05). Research measures, not diagnoses."));
  }

  saveCheckin(r: RunResult) {
    const blk = r.blocks.find(b => b.id === "checkin");
    const acc = this.checkinDone;
    this.checkinDone = null;
    const sum = acc?.summarize();
    if (!blk?.checkin || !sum || !acc) { $("checkinReport").replaceChildren(h("p", { class: "err" }, "Not enough clean signal in the check-in (needs 20 usable windows). Try again.")); return; }
    const entries = store.get<CheckinEntry[]>(`checkins:${this.code}`, []);
    const date = new Date().toISOString().slice(0, 10);
    const e: CheckinEntry = { date, answers: blk.checkin, markers: sum.markers, windows: sum.windows, channels: acc.channels };
    const kept = entries.filter(x => x.date !== date);     // one check-in per day; a repeat replaces it
    kept.push(e);
    store.set(`checkins:${this.code}`, kept);
    this.link.send({ type: "marker", name: "checkin_summary", value: e });
    this.renderCheckins();
  }

  renderCheckins() {
    const box = $("checkinReport");
    if (!box) return;
    const entries = store.get<CheckinEntry[]>(`checkins:${this.code}`, []);
    if (!entries.length) { box.replaceChildren(h("p", { class: "note" }, `No check-ins for ${this.code} yet.`)); return; }
    const rows = trends(entries);
    const kids: Node[] = [h("p", { class: "note" }, `${entries.length} day${entries.length === 1 ? "" : "s"} recorded (latest ${entries[entries.length - 1].date}).`)];
    if (!rows.length) kids.push(h("p", { class: "note" }, `Trends appear after ${MIN_DAYS} days.`));
    else {
      const tb = h("tbody");
      const lab = { mood: "mood", sleepHours: "hours slept", sleepQuality: "sleep quality" };
      rows.slice().sort((a, b) => a.p - b.p).slice(0, 6).forEach(t => tb.append(h("tr", {}, h("td", {}, t.marker), h("td", {}, lab[t.answer]),
        h("td", { class: "n" }, t.rho.toFixed(2)), h("td", { class: "n" }, t.p.toFixed(3)), h("td", { class: "n" }, t.pHolm.toFixed(3)))));
      kids.push(h("div", { class: "table-wrap" }, h("table", { class: "data" },
        h("thead", {}, h("tr", {}, h("th", {}, "Resting marker"), h("th", {}, "vs"), h("th", { class: "n" }, "Spearman ρ"), h("th", { class: "n" }, "p"), h("th", { class: "n" }, "Holm p"))), tb)),
        h("p", { class: "note" }, `Across ${rows[0].n} days, within this person; the six strongest of ${rows.length} tests. Exploratory: a Holm p above 0.05 means no reliable link yet.`));
    }
    box.replaceChildren(...kids);
  }

  renderRunSummary(r: RunResult) {
    const box = $("runSummary");
    const meanIn = (t0: number, t1: number) => {
      const s = this.engine.history.filter(p => p.t >= t0 + 2 && p.t <= t1);
      if (!s.length) return null;
      return { v: s.reduce((a, p) => a + p.v, 0) / s.length, a: s.reduce((a, p) => a + p.a, 0) / s.length };
    };
    const tbody = h("tbody");
    for (const b of r.blocks.filter(x => x.task !== "rest")) {
      const m = meanIn(b.t0, b.t1);
      tbody.append(h("tr", {},
        h("td", {}, b.id), h("td", {}, b.condition),
        h("td", { class: "n" }, b.sam ? String(b.sam.valence) : "—"), h("td", { class: "n" }, b.sam ? String(b.sam.arousal) : "—"),
        h("td", { class: "n" }, m ? fmtSigned(m.v) : "—"), h("td", { class: "n" }, m ? fmtSigned(m.a) : "—")));
    }
    box.replaceChildren(h("h2", {}, "Results"),
      h("p", { class: "note" }, `${PROTOCOLS.find(p => p.id === r.protocol)?.name ?? r.protocol} · ${r.code}${r.aborted ? " · stopped early" : ""}. Block order: ${r.order.join(", ")}.`),
      h("div", { class: "table-wrap" }, h("table", { class: "data" },
        h("thead", {}, h("tr", {}, h("th", {}, "Block"), h("th", {}, "World"), h("th", { class: "n" }, "SAM val."), h("th", { class: "n" }, "SAM aro."), h("th", { class: "n" }, "Decoded V"), h("th", { class: "n" }, "Decoded A"))),
        tbody)),
      h("p", { class: "note" }, "Ratings 1–9; decoded values −1 to +1, averaged per block."));
  }

  // ---------------------------------------------------------------- per-window updates
  /** Seed the world from the first calibrated window's spectrum (absolute band power per channel) and the clock. */
  seedWorldFromBrain(ev: WindowEvent) {
    if (!ev.bandPower || !this.world.ok) return;
    let h = 2166136261 ^ (Date.now() & 0xffffffff);
    for (const r of ev.bandPower) for (const v of r) { h ^= Math.round(Math.log10(v + 1e-9) * 1000) & 0xffff; h = Math.imul(h, 16777619); }
    const spec = this.world.spec, home = World.homeIsles();
    const back = !!home && document.body.classList.contains("voyage") && !this.runner.running && ($("voyHomeOn") as HTMLInputElement).checked;   // the islands that hold your marks
    this.world.setSpec({ ...spec, seed: back && home ? home.seed : ((spec.seed ^ (h >>> 0)) >>> 0) % 1000000 });
    this.marker("world_seed", { seed: this.world.spec.seed });
    this.paintWorldStatus();
  }

  /** The brain-control line under the world: what the decoder's command does next, the helm, the storm meter.
   * Driven by this computer's decoder, or by the relay on a headset viewer. */
  paintMindHud(st: { level: number; command: Command | null; held: boolean; holdFor?: number }) {
    const hud = $("mindHud");
    hud.hidden = !this.world.interactive;
    if (this.world.interactive) {
      const L = Math.max(-1.5, Math.min(1.5, st.level)) / 1.5;
      $("mindPos").style.width = `${Math.max(0, L) * 50}%`;
      $("mindNeg").style.width = `${Math.max(0, -L) * 50}%`;
      $("mindLabel").textContent = st.held ? "Face activity · holding" : st.command === "focus" ? "Focus" : st.command === "relax" ? "Relax" : "Steady";
      this.world.gameOn = !this.runner.running;   // no game prompts during a study protocol
      const W = this.world, rocks = W.aiming, S = W.stageInfo, lan = W.lantern, helm = W.helm, course = W.helmCourse;
      const R = W.realm, seaText = R.name ? `${R.title} · ${STATE_LABEL[R.name as keyof typeof STATE_LABEL] ?? R.name}` : R.title;
      if ($("voySea").textContent !== seaText) $("voySea").textContent = seaText;
      hud.classList.toggle("task", rocks || !!lan);
      hud.classList.toggle("in-stage", !!S && !rocks);
      const shore = W.shoreAction, dw = W.dwellProgress, cl = W.clearing;
      $("mindHint").textContent = rocks ? "Rocks ahead · focus to steer clear"
        : W.ashore ? (cl !== null ? `Calm is clearing the stormglass · ${Math.round(cl * 100)} %`
          : W.stormglassNear ? "Stormglass · stay calm here to clear it"
          : dw !== null ? `Hold still · your mind is leaving a mark · ${Math.round(dw * 100)} %`
          : W.walking ? "Walking · relax to stop"
          : shore === "board" ? "Focus to walk · into the shallows to board"
          : "Focus to walk where you look · stand still to leave a mark")
        : shore === "land" && !lan ? "Land close by · focus to go ashore"
        : S?.phase === "gate" ? "The way is open"
        : S ? (S.breathe ? "Breathe with the swell" : "Settle to leave")
        : lan?.step === "kindle" ? `${lan.name} · focus to light the lantern`
        : lan?.step === "send" ? `Relax to send the flame to ${lan.name}`
        : W.sailTrim === "full" ? "Full sail" : W.sailTrim === "short" ? "Sail shortened"
        : course && course.turning ? `Your focus is turning the ship to ${course.dir < 0 ? "port" : "starboard"} · let go to hold this course`
        : course ? `Holding your course to ${course.dir < 0 ? "port" : "starboard"}${Math.abs(course.offDeg) > 4 ? ` · ${Math.abs(course.offDeg)}° to go` : ""} · ${Math.ceil(course.left)} s`
        : helm ? "Focus when your course lights up · relax to slow"
        : `Sailing${W.goalName ? ` to ${W.goalName}` : ""}`;
      const hl = $("helm");
      hl.hidden = !helm || !!S;
      if (helm) {
        // the lit course fills as focus builds: half way as the level rises to the bar, full when the command fires
        const thr = this.mind.threshold, lv = st.held ? 0 : st.level;
        const charge = st.command === "focus" ? 1 : lv <= thr ? 0.5 * Math.max(0, lv) / thr : 0.5 + 0.5 * Math.min(1, (st.holdFor ?? 0) / this.mind.dwell);
        hl.querySelectorAll<HTMLElement>("span").forEach(x => {
          const on = x.dataset.o === helm;
          x.classList.toggle("on", on);
          x.style.setProperty("--charge", on ? `${Math.round(charge * 100)}%` : "0%");
        });
      }
      $("stageName").hidden = $("stageMeter").hidden = !S || rocks;
      $("breathDot").hidden = !S || S.phase !== "storm" || rocks;
      if (S) {
        $("stageName").textContent = S.title;
        $("stageName").title = `${STATE_LABEL[S.realm as keyof typeof STATE_LABEL] ?? S.realm} · ${S.ref} · level ${S.level}`;
        $("stageFill").style.width = `${Math.round(S.progress * 100)}%`;
      }
    }
  }

  onWindow(ev: WindowEvent) {
    if (this.viewer) return;
    if (this.vcheck.feed(ev, performance.now())) this.showViewerCheck();
    let y: YokeSample | null = null;
    let ctl: { level: number; command: Command | null; held: boolean } | null = null;
    this.world.setOpenSea(!ev.calibrated);   // open sea during the baseline; the world rises when it ends
    if (!ev.calibrated) this.brainSeeded = false;
    else if (!this.brainSeeded) { this.brainSeeded = true; this.seedWorldFromBrain(ev); }
    if (ev.calibrated) {
      const st0 = this.mind.update(ev.features, ev.reject || !!ev.out?.faceHold, 0.25);
      y = this.director.mode === "yoked" ? this.yoke.next() : null;
      if (y) this.director.yoked = { v: y.v, a: y.a };
      const st = y ? { level: y.lvl, command: y.cmd, held: false } : st0;   // yoked: the replayed control, shown as the participant's own
      this.world.setControl(st.command, st.level);
      ctl = st;
      this.paintMindHud(st);
    }
    if (this.checkinAcc && ev.bandPower && !ev.reject) this.checkinAcc.add(ev.bandPower, ev.masked);
    const sc = $("stCalib");
    if (!ev.calibrated) { sc.textContent = `Calibrating ${Math.round(ev.calibProgress * this.engine.settings.calibSec)}/${this.engine.settings.calibSec} s`; sc.className = "pill warn"; }
    else if (ev.reject) { sc.textContent = "Paused: noisy signal"; sc.className = "pill bad"; }
    else if (ev.out?.faceHold) { sc.textContent = "Paused: face movement"; sc.className = "pill warn"; }
    else { sc.textContent = "Reading mood"; sc.className = "pill ok"; }
    this.paintCleaning(ev);
    const ro = document.querySelector<HTMLElement>("#liveViewport ~ .readout");
    if (ro) ro.hidden = !ev.calibrated;
    const q = $("stQuality"), pct = Math.round(ev.quality * 100);
    q.className = `pill ${ev.quality > 0.8 ? "ok" : ev.quality > 0.5 ? "warn" : "bad"}`;
    q.querySelectorAll(".qbar i").forEach((b, i) => b.classList.toggle("on", ev.quality > i / 4));
    (q.lastElementChild as HTMLElement).textContent = `Signal: ${ev.quality > 0.8 ? "good" : ev.quality > 0.5 ? "fair" : "poor"}`;
    q.title = `${pct}% of 2-second windows were clean over the last 10 s`;
    if (ev.bandPower) {
      const tot = [0, 0, 0, 0, 0];
      ev.bandPower.forEach((r, c) => { if (ev.good[c]) for (let b = 0; b < 5; b++) tot[b] += r[b]; });
      const sum = tot.reduce((a, b) => a + b, 0) || 1;
      tot.forEach((p, b) => { const pctB = 100 * p / sum; $(`bb${b}`).style.width = `${pctB.toFixed(1)}%`; $(`bv${b}`).textContent = `${pctB.toFixed(0)}%`; });
    }
    if (ev.face) {
      let eye = 0, jaw = 0, n = 0;
      ev.face.forEach((r, c) => { if (ev.good[c]) { eye += r[0]; jaw += (r[1] + r[2]) / 2; n++; } });
      if (n) { this.faceHist.push({ t: ev.t, eye: eye / n, jaw: jaw / n }); if (this.faceHist.length > 4 * 120) this.faceHist.shift(); }
    }
    const o = ev.out;
    if (ev.calibrated !== this.spoken.calibrated) {
      this.spoken.calibrated = ev.calibrated;
      if (ev.calibrated) this.announcer?.say("calib", "Baseline done. Decoding.", 0);
    }
    if (o) {
      this.sonifier.update(o.v, o.a);
      const w = emotionWord(o.v, o.a);
      if (w !== this.spoken.word) { this.spoken.word = w; this.spoken.since = ev.t; }
      else if (ev.calibrated && ev.t - this.spoken.since >= 5) this.announcer?.say(`state:${w}`, `State: ${w}`, 10);
      this.trail.push({ v: o.v, a: o.a });
      if (this.trail.length > 80) this.trail.shift();
      $("word").textContent = emotionWord(o.v, o.a);
      $("word").style.color = affectCss(o.v, o.a);
      $("vaText").textContent = `Pleasant ${fmtSigned(o.v)} · Energy ${fmtSigned(o.a)}${o.conf !== null && Number.isFinite(o.conf) ? ` · confidence ${Math.round(o.conf * 100)} %` : ""}`;
      const extras = Object.entries(o.extra ?? {});
      $("extraText").hidden = !extras.length;
      // extra heads report the expected class value (-1..1); shown as 0-100 % toward the head's positive class
      $("extraText").textContent = extras.map(([k, x]) => `${k[0].toUpperCase()}${k.slice(1).replace(/_/g, " ")} ${Math.round((x + 1) * 50)} %`).join(" · ") + (extras.length ? " (experimental)" : "");
      $("subText").textContent = `Decoder: ${o.source === "model" ? this.models.find(m => m.id === this.modelId)?.name ?? "model" : "neuro-markers"} · World: ${{ mirror: "mirrors you", guide: "guides you", sham: "random (control)", yoked: "yoked sham (control)" }[this.director.mode] ?? this.director.mode}`;
      $("srcChip").textContent = o.source === "model" ? "decoder: model" : "decoder: markers";
      if (this.recording) this.link.send({ type: "affect", v: o.v, a: o.a, conf: o.conf, label: emotionWord(o.v, o.a), quality: ev.quality });
      const sts = Object.entries(o.states ?? {});
      $("statesText").hidden = !sts.length;
      $("statesText").textContent = sts.length ? "You: " + sts.sort((a, b) => b[1] - a[1]).map(([k, p]) => `${STATE_LABEL[k as keyof typeof STATE_LABEL] ?? k} ${Math.round(p * 100)} %`).join(" · ") : "";
      const top = sts.length ? sts.reduce((a, b) => (b[1] > a[1] ? b : a)) : null;
      const shown = top && top[1] > 0.35 ? top[0] : null;
      if (y) { this.world.setBrainState(y.st, y.live, y.calm); this.lastBrain = { st: y.st as StateName | null, live: y.live, calm: y.calm }; }
      else {
        this.world.setBrainState(shown, !!top, o.states?.calm ?? null);
        this.lastBrain = { st: shown as StateName | null, live: !!top, calm: o.states?.calm ?? null };
        if (ev.calibrated && (this.director.mode === "mirror" || this.director.mode === "guide"))
          this.yoke.record({ v: o.v, a: o.a, cmd: this.mind.command, lvl: this.mind.level, st: shown, live: !!top, calm: o.states?.calm ?? null });
      }
      this.drawCompass(o.states ?? null);
      if (top) {   // with a personal-state model the headline is the decoded state, and the chapter it has opened
        $("word").textContent = STATE_LABEL[top[0] as keyof typeof STATE_LABEL] ?? top[0];
        $("word").style.color = { calm: "#5fc2b0", stress: "#ef8a5c", anxiety: "#c3c9cf", anger: "#ff6a4a", low_mood: "#8fa6c4", drowsy: "#a9b4ff" }[top[0]] ?? "";
        $("subText").textContent = `${this.world.realm.title} · Decoder: personal states + ${o.source === "model" ? "model" : "neuro-markers"}`;
      }
      if (this.link.available) this.link.send({ type: "state", v: o.v, a: o.a, conf: o.conf, quality: ev.quality, hold: !!o.faceHold, extra: { ...(o.extra ?? {}), ...(o.states ?? {}) } });
      this.renderWhy(ev);
    }
    $("timeText").textContent = mmss(ev.t);
    // headset viewers on the network draw the same world from this: the decoded affect, the control, the state
    if (this.link.available) this.link.send({ type: "relay", calibrated: ev.calibrated, seed: this.world.spec.seed,
      v: o?.v ?? 0, a: o?.a ?? 0, cmd: ctl?.command === "idle" ? null : ctl?.command ?? null, lvl: ctl?.level ?? 0, held: ctl?.held ?? false,
      st: this.lastBrain.st, live: this.lastBrain.live, calm: this.lastBrain.calm });
  }

  /** Viewer mode: no local EEG; the world follows the relay. Says plainly when nothing arrives. */
  startViewer(serverUp: boolean) {
    document.body.classList.add("viewer");
    if (!serverUp) {
      this.world.showToast("Open this page from the Emotif server on the computer that reads the EEG", 0, "Headset viewer",
        "python -m emotif.server --host 0.0.0.0 --https, then https://<that computer>:8000/?voyage&viewer");
      return;
    }
    this.link.on("relay", m => this.onRelay(m as Record<string, unknown>));
    setTimeout(() => { if (!this.relayAt) this.world.showToast("Waiting for the computer that reads the EEG", 6, "Headset viewer", "Start the headset there and open Emotif in its browser"); }, 5000);
  }
  onRelay(m: Record<string, unknown>) {
    const num = (k: string, lo: number, hi: number, d: number) => { const v = Number(m[k]); return Number.isFinite(v) ? Math.max(lo, Math.min(hi, v)) : d; };
    const cal = m.calibrated === true;
    this.relayAt = performance.now();
    this.world.setOpenSea(!cal);
    const seed = Number(m.seed);
    if (Number.isInteger(seed) && seed >= 0 && seed < 1e9 && seed !== this.world.spec.seed) this.world.setSpec({ ...this.world.spec, seed });   // same islands as the decoding computer
    if (!cal) { this.relayVA = null; return; }
    const cmd: Command | null = m.cmd === "focus" || m.cmd === "relax" ? m.cmd : null;
    const st = { level: num("lvl", -3, 3, 0), command: cmd, held: m.held === true };
    this.world.setControl(cmd ?? "idle", st.level);
    this.world.setBrainState((STATES as readonly string[]).includes(m.st as string) ? (m.st as StateName) : null, m.live === true, m.calm === null || m.calm === undefined ? null : num("calm", 0, 1, 0));
    this.relayVA = { v: num("v", -1, 1, 0), a: num("a", -1, 1, 0) };
    this.paintMindHud(st);
  }

  paintCompare() {
    const d = this.cmpDim, o = this.engine.last, cmpOn = !!this.engine.compareModel;
    const hist = this.engine.history.filter(p => p.t >= this.engine.t - 30)
      .map(p => ({ t: p.t, brain: d === "a" ? p.a : p.v, std: cmpOn ? ((d === "a" ? p.ca : p.cv) ?? null) : null }));
    drawCompare($("cmpPlot") as HTMLCanvasElement, hist, this.faceHist, 30, this.engine.t);
    $("cmpBrain").textContent = o ? fmtSigned(d === "a" ? o.a : o.v) : "—";
    $("cmpStd").textContent = o?.cmp ? fmtSigned(d === "a" ? o.cmp.a : o.cmp.v) : "—";
    $("cmpNote").textContent = cmpOn
      ? `Both decoders read the same signal; the brain-only one first removes what eye and jaw activity explain, and holds its value when that activity is beyond its training range${o?.faceHold ? " (holding now)" : ""}. The strip shows eye and jaw activity above your baseline.`
      : "Pick the brain-only decoder to compare. Strip = eye and jaw activity.";
  }

  /** Emotion compass: the six personal states around a hexagon, the decoded mix as a shape, and the realm it opens.
   *  Redrawn only when the mix moves (at most 5 times a second) and never while hidden (phone views, small screens). */
  private compassMix: Record<string, number> = {};
  private compassDrawn: Record<string, number> = {};
  private compassAt = 0;
  drawCompass(states: Record<string, number> | null): void {
    const cv = $("emoCompass") as HTMLCanvasElement | null;
    if (!cv) return;
    const keys = STATES as readonly string[];
    if (!states || !keys.some(k => k in states)) { cv.hidden = true; return; }
    cv.hidden = false;
    for (const k of keys) this.compassMix[k] = (this.compassMix[k] ?? 0) + ((states[k] ?? 0) - (this.compassMix[k] ?? 0)) * 0.25;
    if (!cv.offsetParent) return;   // hidden by CSS: phone views and small screens
    const now = performance.now();
    const moved = keys.some(k => Math.abs((this.compassMix[k] ?? 0) - (this.compassDrawn[k] ?? -1)) > 0.02);
    if (!moved || now - this.compassAt < 200) return;
    this.compassAt = now; this.compassDrawn = { ...this.compassMix };
    const css = 150, dpr = Math.min(3, window.devicePixelRatio || 1);
    if (cv.width !== Math.round(css * dpr)) { cv.width = cv.height = Math.round(css * dpr); }
    const g = cv.getContext("2d"); if (!g) return;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    const c = css / 2, R = css * 0.3;
    const COL: Record<string, string> = { calm: "#5fc2b0", stress: "#ef8a5c", anxiety: "#c3c9cf", anger: "#ff6a4a", low_mood: "#8fa6c4", drowsy: "#a9b4ff" };
    const top = keys.reduce((a, b) => ((this.compassMix[b] ?? 0) > (this.compassMix[a] ?? 0) ? b : a));
    const pt = (i: number, r: number) => { const a = -Math.PI / 2 + (i * Math.PI * 2) / keys.length; return [c + Math.cos(a) * r, c + Math.sin(a) * r]; };
    g.clearRect(0, 0, css, css);
    g.beginPath(); g.arc(c, c, css / 2 - 1, 0, Math.PI * 2); g.fillStyle = "rgba(8,12,16,0.45)"; g.fill();   // backing disc, readable over sky
    g.lineWidth = 1;
    for (const f of [0.33, 0.66, 1]) {
      g.beginPath(); keys.forEach((_, i) => { const [x, y] = pt(i, R * f); i ? g.lineTo(x, y) : g.moveTo(x, y); }); g.closePath();
      g.strokeStyle = "rgba(255,255,255,0.18)"; g.stroke();
    }
    g.beginPath();
    keys.forEach((k, i) => { const [x, y] = pt(i, R * (0.12 + 0.88 * Math.min(1, this.compassMix[k] ?? 0))); i ? g.lineTo(x, y) : g.moveTo(x, y); });
    g.closePath(); g.fillStyle = (COL[top] ?? "#ffffff") + "55"; g.fill(); g.strokeStyle = COL[top] ?? "#fff"; g.lineWidth = 2; g.stroke();
    g.font = "600 10px system-ui, sans-serif"; g.textAlign = "center"; g.textBaseline = "middle";
    keys.forEach((k, i) => {
      const [x, y] = pt(i, R + 15), on = k === top;
      g.fillStyle = on ? (COL[k] ?? "#fff") : "rgba(255,255,255,0.78)";
      g.fillText(STATE_LABEL[k as keyof typeof STATE_LABEL] ?? k, x, y);
      if (on) { const [vx, vy] = pt(i, R); g.beginPath(); g.arc(vx, vy, 4, 0, Math.PI * 2); g.fill(); }
    });
    cv.setAttribute("aria-label", `Emotion compass: ${STATE_LABEL[top as keyof typeof STATE_LABEL] ?? top} leads, sailing ${this.world.realm.title}`);
  }

  renderWhy(ev: WindowEvent) {
    const ul = $("why");
    if (!ev.features) return;
    const x = ev.features;
    const items: { label: string; val: number }[] = [];
    const entry = this.models.find(m => m.id === this.modelId);
    const heads = entry?.model?.heads;
    const model = entry?.model ?? null;
    const lin = heads && model ? (Object.entries(heads) as [string, Head][]).map(([k, hd]) => [k, hd, contributions(hd, headInput(model, hd, x, ev.faceRegion))] as const).filter(([, , c]) => c) : [];
    if (lin.length && model) {
      const nb = inputDim(model);
      for (const [k, hd, c] of lin) {
        const idx = Array.from(c!.keys()).filter(i => i < nb).sort((i, j) => Math.abs(c![j]) - Math.abs(c![i])).slice(0, 3);
        for (const i of idx) items.push({ label: `${k}: ${featureLabel(i)}`, val: c![i] });
        if (hd.face) { let fsum = 0; for (let i = nb; i < c!.length; i++) fsum += c![i]; items.push({ label: `${k}: face removed`, val: fsum }); }
      }
    } else {
      const R = REGIONS.length, off = R * 5, maskOff = off + REGION_PAIRS.length * 5;
      REGION_PAIRS.slice(0, 3).forEach(([l, r], p) => {
        if (x[maskOff + REGIONS.indexOf(l)] && x[maskOff + REGIONS.indexOf(r)]) items.push({ label: `valence: alpha ${r} vs ${l}`, val: -x[off + p * 5 + 2] });
      });
      let ba = 0, n = 0;
      for (let r = 0; r < R; r++) if (x[maskOff + r]) { ba += x[r * 5 + 3] - x[r * 5 + 2]; n++; }
      if (n) items.push({ label: "arousal: beta over alpha", val: ba / n });
    }
    const mx = Math.max(1e-6, ...items.map(i => Math.abs(i.val)));
    ul.replaceChildren(...items.map(i => h("li", {}, h("span", {}, i.label), h("span", { class: "num" }, fmtSigned(i.val)),
      h("span", { class: "barx" }, h("i", { class: i.val < 0 ? "neg" : "", style: `left:${i.val < 0 ? 50 - 50 * Math.abs(i.val) / mx : 50}%;width:${50 * Math.abs(i.val) / mx}%` })))));
    if (!items.length) ul.replaceChildren(h("li", {}, h("span", { class: "note" }, "No left/right electrode pairs in this layout.")));
  }

  onIntent(kind: string) {
    if (kind === "double_blink") { this.arm.nextIntent(); this.marker("intent", "double_blink"); }
    else if (kind === "clench_start") { this.arm.moving = true; this.marker("intent", "clench_start"); }
    else if (kind === "clench_end") { this.arm.moving = false; this.marker("intent", "clench_end"); }
  }

  // ---------------------------------------------------------------- arm
  paintArmLink() {
    const kind = store.get<string>("armLink", "sim");
    $("armAddrWrap").hidden = kind === "sim";
    $("armAddrLabel").textContent = kind === "serial" ? "Serial port" : "Arm IP address";
    $<HTMLInputElement>("armAddr").placeholder = kind === "serial" ? "/dev/ttyUSB0 or COM5" : "192.168.4.1";
    $("armLinkNote").textContent = kind === "sim" ? "The twin moves on its own; nothing physical moves."
      : this.link.available ? (kind === "serial" ? "Plug the arm's USB-C port into this computer." : "Join the arm's Wi-Fi (RoArm-M2, password 12345678) or put both on one network.")
      : "Driving the real arm needs the Emotif server on this computer: python -m emotif.server";
    $<HTMLButtonElement>("armConnect").disabled = kind !== "sim" && !this.link.available;
    this.paintArmButtons();
  }

  async armConnect() {
    const kind = store.get<string>("armLink", "sim");
    this.showErr("armErr", "");
    if (kind === "sim") {
      if (this.arm.useServer && this.link.available) await this.link.api("/api/arm/disconnect", {}).catch(() => undefined);
      this.arm.useServer = false;
      this.arm.local.enabled = false;
      $("armState").textContent = "twin only";
      this.paintArmButtons();
      return;
    }
    const address = $<HTMLInputElement>("armAddr").value.trim();
    store.set("armAddr", address);
    try {
      await this.link.api("/api/arm/connect", { kind, address });
      this.arm.useServer = true;
      $("armState").textContent = kind === "serial" ? `USB ${address}` : `Wi-Fi ${address || "192.168.4.1"}`;
      this.marker("arm_connect", { kind, address });
    } catch (e) { this.showErr("armErr", (e as Error).message); }
    this.paintArmButtons();
  }

  async armEnable() {
    if (this.arm.enabled) {
      if (this.arm.connectedToReal) await this.link.api("/api/arm/disable", {}).catch(e => this.showErr("armErr", (e as Error).message));
      this.arm.local.enabled = false;
      this.paintArmButtons();
      return;
    }
    if (!$<HTMLInputElement>("armClear").checked) return;
    this.arm.syncManual();
    if (this.arm.connectedToReal) {
      try { await this.link.api("/api/arm/enable", {}); } catch (e) { this.showErr("armErr", (e as Error).message); return; }
    }
    this.arm.local.estop = false;
    this.arm.local.enabled = true;
    this.marker("arm", "enable");
    this.paintArmButtons();
  }

  armHome() {
    this.arm.manual = { ...INIT };
    if (this.arm.mode !== "manual" && this.arm.mode !== "intent") this.setArmMode("manual");
    if (this.arm.connectedToReal) this.link.api("/api/arm/home", {}).catch(() => undefined);
  }

  estop() {
    this.arm.local.enabled = false;
    this.arm.local.estop = true;
    if (this.arm.useServer && this.link.available) this.link.api("/api/arm/estop", {}).catch(() => undefined);
    this.marker("arm", "estop");
    this.paintArmButtons();
    window.setTimeout(() => {
      if (this.arm.useServer && this.link.available) this.link.api("/api/arm/clear_estop", {}).catch(() => undefined);
      this.arm.local.estop = false;
      this.paintArmButtons();
    }, 1500);
  }

  setArmSpeed(v: number) {
    this.arm.local.lim.speed_mm_s = v;
    $("speedLabel").textContent = `Speed limit ${v} mm/s`;
    if (this.arm.connectedToReal) this.link.api("/api/arm/limits", { speed_mm_s: v }).catch(() => undefined);
  }

  setArmMode(m: ArmMode) {
    this.arm.mode = m;
    this.arm.syncManual();
    setSeg("armMode", m);
    $("modeEmbody").hidden = m !== "embody"; $("modeDraw").hidden = m !== "draw"; $("modeIntent").hidden = m !== "intent"; $("modeManual").hidden = m !== "manual";
    $("armWord").textContent = { embody: "Embody", draw: "Draw", intent: "Intent", manual: "Manual" }[m];
    this.marker("arm_mode", m);
  }

  paintArmButtons() {
    const en = this.arm.enabled;
    const b = $<HTMLButtonElement>("armEnable");
    if (!b) return;
    b.textContent = en ? "Disable motion" : "Enable motion";
    b.disabled = !en && !$<HTMLInputElement>("armClear").checked;
    b.className = en ? "btn" : "btn primary";
    $("estopTop").hidden = !(en || this.arm.connectedToReal);
    $("armEyebrow").textContent = `Digital twin · ${this.arm.connectedToReal ? "mirroring the real arm" : "simulated"}${en ? " · enabled" : ""}`;
    const simOnly = this.sourceKind !== "sim";
    $("simBlink").hidden = simOnly; $("simClench").hidden = simOnly;
  }

  async calibrateIntent() {
    if (!this.intent || this.armCal.running) return;
    const it = this.intent, sim = this.sourceKind === "sim";
    this.armCal.running = true;
    $<HTMLButtonElement>("calBtn").disabled = true;
    const say = (s: string) => { $("calText").textContent = s; };
    const sleep = (ms: number) => new Promise(r => setTimeout(r, ms));
    const sample = async (ms: number, pick: () => number) => { const out: number[] = []; const t0 = performance.now(); while (performance.now() - t0 < ms) { out.push(pick()); await sleep(30); } return out; };
    try {
      say("Relax your jaw and keep your eyes still… (6 s)");
      const rest = await sample(6000, () => it.levels.clenchRms);
      const clench: number[] = [];
      for (let k = 1; k <= 3; k++) {
        say(`Clench your jaw now (${k} of 3)…`);
        if (sim) this.sim.clench(2);
        await sleep(400);
        clench.push(...await sample(1500, () => it.levels.clenchRms));
        say("Relax…"); await sleep(2500);
      }
      const peaks: number[] = [];
      if (it.canBlink) {
        for (let k = 1; k <= 4; k++) {
          say(`Blink firmly twice now (${k} of 4)…`);
          if (sim) this.sim.doubleBlink();
          const s = await sample(1400, () => it.levels.frontal);
          peaks.push(Math.max(...s));
          say("Wait…"); await sleep(2200);
        }
      }
      it.calibrate(rest, clench, peaks);
      store.set(`intentCal:${this.streamLabel.split(" · ")[0]}`, it.cal);
      say(`Calibrated: blink threshold ${it.cal.blinkUv.toFixed(0)} µV, clench at ${it.cal.clenchRatio.toFixed(1)}× rest (rest ${median(rest).toFixed(1)}). Try it: double-blink, then clench.`);
      this.marker("intent_calibration", it.cal);
    } finally {
      this.armCal.running = false;
      $<HTMLButtonElement>("calBtn").disabled = false;
    }
  }

  // ---------------------------------------------------------------- models
  loadModels() {
    this.models = [
      { id: "markers", name: "Neuro-markers", desc: "No training. Valence from frontal alpha asymmetry, arousal from beta over alpha, both relative to your baseline.", model: null, origin: "built-in" },
    ];
    try {
      const m = validateModel(builtinMuse);
      this.models.push({ id: "builtin:muse_mental", name: m.name, desc: "Arousal from real Muse recordings (relaxed / neutral / concentrating). Valence stays on markers.", model: m, origin: "built-in" });
    } catch { /* bundled model invalid: skip */ }
    try {
      const m = validateModel(builtinBrain);
      this.models.unshift({ id: "builtin:brain", name: m.name, desc: "Recommended. Removes everything blinks and jaw muscle explain, then decodes.", model: m, origin: "built-in" });
    } catch { /* bundled model invalid: skip */ }
    try {
      const m = validateModel(builtinGameemo);
      this.models.push({ id: "builtin:gameemo", name: m.name, desc: "Standard decoder on the same data, without the face removal; shown next to the brain-only decoder for comparison.", model: m, origin: "built-in" });
    } catch { /* bundled model invalid: skip */ }
    this.modelId = "markers";
    try {
      const m = validateModel(builtinInsight);
      this.models.push({ id: "builtin:insight", name: m.name, desc: "Brain-only, plus an experimental stress output (17 Insight users).", model: m, origin: "built-in" });
    } catch { /* bundled model invalid: leave it out */ }
    if (this.models.some(m => m.id === "builtin:brain")) { void this.selectModel("builtin:brain"); return; }
    this.renderModelList();
    this.renderPersonal();
  }

  renderModelList() {
    const list = $("modelList");
    if (!list) return;
    list.replaceChildren(...this.models.map(m => h("button", { class: "card-opt", "aria-pressed": String(m.id === this.modelId), onclick: () => this.selectModel(m.id) },
      h("b", {}, m.name), h("span", {}, m.desc), h("span", { class: "meta" }, m.origin))));
  }

  async selectModel(id: string) {
    const m = this.models.find(x => x.id === id);
    if (!m) return;
    this.showErr("modelErr", "");
    try {
      if (m.origin === "server" && !m.model && m.file) m.model = validateModel(await (await fetch(`/models/${encodeURIComponent(m.file)}`)).json());
      this.engine.setModel(m.model);
      // brain-only model: run the standard decoder trained on the same data alongside it for the comparison panel
      const std = isBrainOnly(m.model) ? this.models.find(x => x.model && !isBrainOnly(x.model) && x.model.datasets.join() === m.model!.datasets.join()) : undefined;
      this.engine.setCompareModel(std?.model ?? null);
      this.modelId = id;
      this.marker("model", id);
    } catch (e) { this.showErr("modelErr", (e as Error).message); }
    this.renderModelList();
    this.renderModelDetail();
    this.renderPersonal();
  }

  uploadModel(e: Event) {
    const input = e.target as HTMLInputElement, f = input.files?.[0];
    if (!f) return;
    const r = new FileReader();
    r.onload = () => {
      try {
        const m = validateModel(JSON.parse(String(r.result)));
        const id = `upload:${f.name}`;
        this.models = this.models.filter(x => x.id !== id);
        this.models.push({ id, name: m.name || f.name, desc: `${m.model} · ${Object.keys(m.heads).join(" + ")} · ${m.datasets.join(", ")}`, model: m, origin: "your file" });
        this.selectModel(id);
      } catch (err) { this.showErr("modelErr", (err as Error).message); }
      input.value = "";
    };
    r.readAsText(f);
  }

  renderModelDetail() {
    const box = $("modelDetail");
    if (!box) return;
    const entry = this.models.find(m => m.id === this.modelId);
    if (!entry) return;
    const m = entry.model;
    if (!m) {
      box.replaceChildren(h("h2", {}, "Neuro-markers"),
        h("p", { class: "note" }, "Uses two well-studied EEG patterns, measured against your own resting baseline:"),
        h("dl", { class: "kv" },
          h("dt", {}, "Valence"), h("dd", {}, "alpha(right) − alpha(left), frontal"),
          h("dt", {}, "Arousal"), h("dd", {}, "beta − alpha, all regions")),
        h("p", { class: "note" }, "More right alpha = more left-frontal activity, linked to positive mood (Davidson). Beta rises with alertness."));
      return;
    }
    const kv = h("dl", { class: "kv" },
      h("dt", {}, "Outputs"), h("dd", {}, Object.keys(m.heads).join(", ")),
      h("dt", {}, "Classifier"), h("dd", {}, m.model),
      h("dt", {}, "Trained on"), h("dd", {}, m.datasets.join(", ")),
      h("dt", {}, "Subjects"), h("dd", {}, String(m.n_subjects ?? "—")),
      h("dt", {}, "Windows"), h("dd", {}, String(m.n_windows ?? "—")),
      h("dt", {}, "Created"), h("dd", {}, m.created ?? "—"));
    const tables: HTMLElement[] = [];
    for (const [target, cv] of Object.entries(m.cv ?? {})) {
      const lays = Array.from(new Set([...Object.keys(cv.within ?? {}), ...Object.keys(cv.loso ?? {})]));
      if (!lays.length) continue;          // trained without cross-validation (results are in docs/RESULTS.md)
      const tb = h("tbody");
      for (const l of lays) {
        tb.append(h("tr", {}, h("td", {}, l === "full" ? "Full layout" : DEVICES[l]?.label ?? l),
          h("td", { class: "n" }, cv.within?.[l] ? cv.within[l].bacc.toFixed(3) : "—"),
          h("td", { class: "n" }, cv.loso?.[l] ? cv.loso[l].bacc.toFixed(3) : "—")));
      }
      tables.push(h("p", { class: "note" }, `${target}: balanced accuracy (1 = perfect; chance = ${(cv.chance_bacc ?? NaN).toFixed(3)}). Same people: tested on new recordings of people it trained on. New person: tested on people it never saw (leave-one-subject-out, LOSO).`),
        h("div", { class: "table-wrap" }, h("table", { class: "data" },
          h("thead", {}, h("tr", {}, h("th", {}, "Electrode layout"), h("th", { class: "n" }, "Same people"), h("th", { class: "n" }, "New person (LOSO)"))), tb)));
    }
    const headSel = h("select", { id: "wHead", "aria-label": "Output shown on the weight map" });
    Object.keys(m.heads).forEach(k => headSel.append(h("option", { value: k }, k)));
    const bandSel = h("select", { id: "wBand", "aria-label": "Band shown on the weight map" });
    BANDS.forEach(([n], i) => bandSel.append(h("option", { value: i, selected: i === 2 }, n)));
    const cv = h("canvas", { class: "plot topo-lg", id: "weightTopo" });
    const paint = () => {
      const head = m.heads[headSel.value as "valence" | "arousal"];
      if (!head) return;
      if (head.layers.length !== 1) { const g = cv.getContext("2d"); if (g) g.clearRect(0, 0, cv.width, cv.height); return; }
      const W = head.layers[0].W, hi = head.classes.length - 1, b = Number(bandSel.value);
      const vals = REGIONS.map((_, r) => W[r * 5 + b][hi] - W[r * 5 + b][0]);
      const mx = Math.max(1e-9, ...vals.map(Math.abs));
      drawTopomap(cv, REGIONS, vals.map(v => v / mx * 2), REGIONS.map(() => "plain"), { range: 2 });
    };
    headSel.onchange = paint; bandSel.onchange = paint;
    box.replaceChildren(h("h2", {}, m.name), kv, ...(m.notes ? [h("p", { class: "note" }, m.notes)] : []), ...tables,
      h("div", { class: "panel-h" }, "What the model looks at", h("span", { class: "row" }, headSel, bandSel)), cv,
      h("p", { class: "note" }, "Weight of each scalp region toward the highest class (red) or lowest (blue). Only single-layer models can be drawn this way."));
    requestAnimationFrame(paint);
  }

  /** Windows from finished protocol blocks, labelled by the participant's SAM ratings. */
  labeledWindows(target: "valence" | "arousal", classes: number[]): LabeledWindow[] {
    const out: LabeledWindow[] = [];
    let block = 0;
    for (const r of this.runs) for (const b of r.blocks) {
      block++;
      if (!b.sam || b.task === "rest") continue;
      const s = target === "valence" ? b.sam.valence : b.sam.arousal;
      const y = classes.length === 2 ? (s > 5 ? classes[1] : classes[0]) : samClass(s);
      if (!classes.includes(y)) continue;
      for (const w of this.engine.featureLog) if (w.t >= b.t0 + 2 && w.t <= b.t1) out.push({ x: Float64Array.from(w.x), f: Float64Array.from(w.f), y, block });
    }
    return out;
  }

  renderPersonal() {
    const box = $("personal");
    if (!box) return;
    const entry = this.models.find(m => m.id === this.modelId);
    const blocks = this.runs.flatMap(r => r.blocks.filter(b => b.sam && b.task !== "rest"));
    const run = h("button", { class: "btn primary", disabled: blocks.length < 2, onclick: () => this.personalize() }, "Fit to my ratings");
    const kids: Node[] = [
      h("p", { class: "note" }, `Fits a logistic model to this session's EEG, labelled by the participant's own ratings, starting from ${entry?.model ? `"${entry.name}"` : "scratch"} and staying close to it unless the data disagree. Accuracy is checked by leaving out one block at a time.`),
      h("p", { class: "note" }, `${blocks.length} rated block${blocks.length === 1 ? "" : "s"} available.${blocks.length < 2 ? " Run a study session first." : ""}`),
      h("div", { class: "row" }, run),
    ];
    if (this.personal) {
      const p = this.personal;
      kids.push(h("p", { class: "note" }, p.report),
        h("div", { class: "row" },
          h("button", { class: "btn", onclick: () => this.usePersonal() }, "Use personal model"),
          this.link.available ? h("button", { class: "btn", onclick: () => this.savePersonal() }, "Save to server") : null,
          window.self === window.top ? h("button", { class: "btn ghost", onclick: () => download(`emotif_personal_${$<HTMLInputElement>("pcode").value || "P"}.json`, JSON.stringify(p.model)) }, "Download") : null));
    }
    box.replaceChildren(...kids);
  }

  personalize() {
    const entry = this.models.find(m => m.id === this.modelId);
    const base = entry?.model ?? null;
    const heads: ModelFile["heads"] = {};
    const lines: string[] = [];
    let windowsUsed = 0;
    for (const target of ["valence", "arousal"] as const) {
      const prior = base?.heads[target];
      const classes = prior ? prior.classes : [-1, 0, 1];
      // the personal head reads what the base head reads (graph features, and the face input on brain-only heads)
      const data = this.labeledWindows(target, classes).map(d => ({ ...d, x: base && prior ? headInput(base, prior, d.x, d.f ?? null) : base ? modelInput(base, d.x) : d.x }));
      const present = Array.from(new Set(data.map(d => d.y))).sort((a, b) => a - b);
      if (present.length < 2) { lines.push(`${target}: ratings all fell in one class, skipped`); continue; }
      const cls = prior ? classes : present;
      const priorLayer = prior && prior.layers.length === 1 ? prior.layers[0] : null;
      const cv = personalizationCv(data, cls, priorLayer);
      heads[target] = { classes: cls, layers: [fitLogistic(data, cls, priorLayer)], ...(prior?.face ? { face: prior.face } : {}) };
      windowsUsed = Math.max(windowsUsed, data.length);
      lines.push(Number.isNaN(cv.personal)
        ? `${target}: fitted on ${data.length} windows; accuracy can't be checked yet (needs at least two rated blocks for each level)`
        : `${target}: ${data.length} windows, leave-one-block-out balanced accuracy ${cv.personal.toFixed(2)}${priorLayer && !Number.isNaN(cv.prior) ? ` (before: ${cv.prior.toFixed(2)})` : ""}, chance ${(1 / cls.length).toFixed(2)}`);
    }
    if (!Object.keys(heads).length) { this.personal = null; this.showErr("modelErr", lines.join(". ")); this.renderPersonal(); return; }
    const model: ModelFile = {
      format: "emotif-model-v2", name: `Personal · ${$<HTMLInputElement>("pcode").value || "participant"}`,
      notes: `Fitted in the app from SAM-rated protocol blocks, starting from ${entry?.name ?? "scratch"}.`,
      created: new Date().toISOString().slice(0, 10),
      feature_space: { kind: "region-v1", regions: REGIONS.slice(), n_features: N_FEATURES },
      transform: base?.transform ?? null,
      face_input: base?.face_input ?? null,
      model: "logreg", datasets: ["this session"],
      heads: { ...(base?.heads ?? {}), ...heads },
      personalized: { from: entry?.id ?? "markers", windows: windowsUsed, date: new Date().toISOString() },
    };
    this.personal = { model: validateModel(model), report: lines.join(". ") + "." };
    this.renderPersonal();
  }

  usePersonal() {
    if (!this.personal) return;
    const id = "personal";
    this.models = this.models.filter(x => x.id !== id);
    this.models.push({ id, name: this.personal.model.name, desc: this.personal.report, model: this.personal.model, origin: "this session" });
    this.selectModel(id);
  }

  async savePersonal() {
    if (!this.personal) return;
    try {
      const r = await this.link.api<{ ok: boolean; file: string }>("/api/models/save", { name: this.personal.model.name, model: this.personal.model });
      this.showErr("modelErr", "");
      this.personal.report += ` Saved as models/${r.file}.`;
      this.renderPersonal();
    } catch (e) { this.showErr("modelErr", (e as Error).message); }
  }

  // ---------------------------------------------------------------- sessions
  async refreshSessions() {
    const box = $("sessionList");
    if (!this.link.available) {
      box.replaceChildren(h("p", { class: "note" }, "Recording needs the Emotif server. On this computer run ", h("code", {}, "python -m emotif.server"), " and open http://localhost:8000."));
      return;
    }
    try {
      const r = await this.link.api<{ sessions: SessionMeta[] }>("/api/sessions");
      if (!r.sessions.length) { box.replaceChildren(h("p", { class: "note" }, "No sessions yet. Record one from Run a study.")); return; }
      const tb = h("tbody");
      for (const s of r.sessions) {
        const link = (f: string) => h("a", { href: `/api/sessions/${encodeURIComponent(s.id)}/${f}` }, f.split(".")[0]);
        tb.append(h("tr", {},
          h("td", { class: "num" }, s.started.replace("T", " ").slice(0, 16)), h("td", {}, s.participant), h("td", {}, s.protocol || "free"),
          h("td", {}, s.device), h("td", { class: "n" }, s.duration_s !== undefined ? mmss(s.duration_s) : "recording"),
          h("td", {}, h("span", { class: "row" }, link("eeg.csv"), link("events.csv"), link("affect.csv"), link("meta.json"))),
          h("td", {}, h("span", { class: "row" },
            h("button", { class: "btn small", onclick: () => this.showReport(s) }, "Report"),
            h("button", { class: "btn small ghost", onclick: () => this.replay(s) }, "Replay")))));
      }
      box.replaceChildren(h("table", { class: "data" },
        h("thead", {}, h("tr", {}, h("th", {}, "Started"), h("th", {}, "Participant"), h("th", {}, "Protocol"), h("th", {}, "Device"), h("th", { class: "n" }, "Length"), h("th", {}, "Files"), h("th", {}))), tb));
    } catch (e) { box.replaceChildren(h("p", { class: "err" }, (e as Error).message)); }
  }

  async replay(s: SessionMeta) {
    try {
      const text = await (await fetch(`/api/sessions/${encodeURIComponent(s.id)}/eeg.csv`)).text();
      this.csv.load(text, s.fs, `${s.id}`);
      this.useSource("csv");
      this.go("live");
    } catch (e) { this.showErr("srcErr", (e as Error).message); this.go("setup"); }
  }

  // ---------------------------------------------------------------- montage
  renderMontage() {
    const tbl = $("montageTable");
    if (!tbl) return;
    if (!this.engine.C) { tbl.replaceChildren(h("p", { class: "note" }, "No signal yet.")); return; }
    const inputs: HTMLInputElement[] = [];
    const tb = h("tbody");
    this.engine.channels.forEach((c, i) => {
      const inp = h("input", { type: "text", value: c, list: "electrodeNames", spellcheck: "false", "aria-label": `Name for channel ${i + 1}` });
      const st = h("span", { class: `chip ${canonical(c) ? "ok" : "warn"}` }, canonical(c) ? "placed" : "unknown");
      inp.addEventListener("input", () => { const ok = !!canonical(inp.value); st.className = `chip ${ok ? "ok" : "warn"}`; st.textContent = ok ? "placed" : "unknown"; this.paintMontageTopo(inputs.map(x => x.value)); });
      inputs.push(inp);
      tb.append(h("tr", {}, h("td", { class: "num" }, String(i + 1)), h("td", { class: "num" }, this.rawChannels[i] ?? ""), h("td", {}, inp), h("td", {}, st)));
    });
    tbl.replaceChildren(h("table", { class: "data montage-table" },
      h("thead", {}, h("tr", {}, h("th", {}, "#"), h("th", {}, "From device"), h("th", {}, "10-20 name"), h("th", {}))), tb),
      h("div", { class: "row", style: "margin-top:8px" },
        h("button", { class: "btn primary small", onclick: () => {
          const names = inputs.map(x => x.value.trim() || "?");
          this.engine.renameChannels(names);
          if (this.intent) { this.intent = new IntentDetector(this.engine.fs, names); this.intent.listeners.add(ev => this.onIntent(ev.kind)); }
          store.set(this.montageKey(this.streamLabel, this.rawChannels), names);
          this.marker("montage", names);
          this.renderMontage();
        } }, "Apply names"),
        h("button", { class: "btn small ghost", onclick: () => { inputs.forEach((x, i) => { x.value = this.rawChannels[i] ?? x.value; }); this.paintMontageTopo(inputs.map(x => x.value)); } }, "Reset to device names")));
    this.paintMontageTopo(this.engine.channels);
  }

  paintMontageTopo(names: string[]) {
    const cv = $<HTMLCanvasElement>("montageTopo");
    if (!cv) return;
    requestAnimationFrame(() => drawTopomap(cv, names, names.map(() => null), names.map(() => "ok"), { showRegions: true }));
    const cov = coverage(names);
    $("montageCov").textContent = `${cov.observed.length} of ${REGIONS.length} scalp regions covered${cov.missing.length ? ` (missing ${cov.missing.join(", ")})` : ""}.${cov.unknown.length ? ` Not placed: ${cov.unknown.join(", ")}.` : ""}`;
  }

  // ---------------------------------------------------------------- cleaning, fit, demo, method, reports
  setCleaning() {
    const k = Math.max(3, Math.min(50, Number($<HTMLInputElement>("cleanK").value) || 10));
    $<HTMLInputElement>("cleanK").value = String(k);
    const cl: Cleaning = { asr: $<HTMLInputElement>("cleanAsr").checked, asrK: k, detector: $<HTMLInputElement>("cleanDet").checked };
    this.engine.settings.cleaning = cl;
    store.set("settings", this.engine.settings);
    this.engine.resetCalibration();
    this.world.clearStrata();
    this.marker("cleaning", cl);
  }

  paintCleaning(ev: WindowEvent) {
    const pill = $("stClean");
    const e = this.engine;
    if (!ev.calibrated) { pill.hidden = true; }
    else {
      pill.hidden = false;
      const parts: string[] = [];
      const bad = ev.masked.filter(Boolean).length;
      if (e.detectorActive && bad) parts.push(`${bad} sensor${bad === 1 ? "" : "s"} off`);
      else if (e.asrActive) parts.push(`${Math.round(ev.repaired * 100)}% repaired`);
      pill.textContent = parts.length ? `Cleanup: ${parts.join(", ")}` : (e.detectorActive ? "Cleanup: all clean" : "Cleanup off");
      pill.title = `${e.asrActive ? "Artifact repair (ASR) on" : "Artifact repair (ASR) off"}; ${e.detectorActive ? (bad ? `AI detector left out ${bad} of ${ev.masked.length} sensors` : "AI detector: all sensors clean") : "AI detector off"}`;
      pill.className = `pill ${bad > ev.masked.length / 2 ? "warn" : "ok"}`;
    }
    const row = $("cleanRow");
    if (!row) return;
    const names = e.channels;
    const chips = names.map((n, c) => {
      const v = ev.verdicts?.[c];
      const off = !ev.good[c];
      const label = off ? "no signal" : v ? { clean: "clean", ocular: "eye", muscle: "muscle" }[v.label] : "—";
      const cls = off ? "bad" : v?.bad ? "warn" : v ? "ok" : "";
      return h("span", { class: `chip ${cls}`, title: v ? `p(clean) ${v.probs[0].toFixed(2)} · p(eye) ${v.probs[1].toFixed(2)} · p(muscle) ${v.probs[2].toFixed(2)}` : "" }, `${n} ${label}`);
    });
    const head = h("span", { class: "note" }, ev.calibrated
      ? `${e.asrActive ? `Artifact repair active, ${Math.round(ev.repaired * 100)}% of the last 10 s repaired` : "Artifact repair off"}${e.detectorActive ? ". AI detector per channel:" : "."}`
      : "Cleaning starts after the baseline.");
    row.replaceChildren(head, ...(e.detectorActive && ev.calibrated ? chips : []));
  }

  fitAdvice(st: FitStatus): string {
    return {
      good: "Good contact.",
      noisy: "Noisy. Press the electrode gently onto the skin and keep still.",
      muscle: "Muscle activity. Relax your forehead, jaw and neck.",
      mains: "Electrical hum. Move away from chargers and power cables, and check the reference electrode.",
      drift: "Slow drift. The electrode is moving or drying out; reseat it.",
      "no contact": "No contact. Reseat the electrode and move hair out of the way.",
    }[st];
  }

  paintFit() {
    const e = this.engine;
    if (!e.C || e.bandMode || e.total < e.fs * 2) return;
    const needBase = !e.calibrated && this.view === "live";
    if (this.view !== "setup" && !needBase) return;
    const fit = fitCheck(e.lastSamples(Math.round(e.fs * 2), "raw"), e.lastSamples(Math.round(e.fs * 2), "filtered"), e.fs);
    this.lastFit = fit;
    const cls = (st: FitStatus) => (st === "good" ? "ok" : st === "no contact" ? "bad" : "warn");
    if (this.view === "setup") {
      const cv = $<HTMLCanvasElement>("fitTopo");
      if (cv) drawTopomap(cv, e.channels, e.channels.map(() => null), fit.map(f => (f.status === "good" ? "ok" : f.status === "no contact" ? "off" : "noisy")));
      const ul = $("fitList");
      if (ul) ul.replaceChildren(...fit.map((f, c) => h("li", {}, h("span", { class: `chip ${cls(f.status)}` }, e.channels[c]), h("span", {}, this.fitAdvice(f.status)))));
    }
    if (needBase) {
      // Plain words, not electrode codes: one chip when every sensor is fine, otherwise only the ones to fix.
      const bad = fit.map((f, c) => ({ f, c })).filter(x => x.f.status !== "good");
      $("baseFit").replaceChildren(...(bad.length === 0
        ? [h("span", { class: "chip ok" }, `All ${fit.length} sensors have good contact`)]
        : bad.map(({ f, c }) => h("span", { class: `chip ${cls(f.status)}`, title: `${e.channels[c]}: ${this.fitAdvice(f.status)}` }, `${sensorPlace(e.channels[c])}: ${f.status}`))));
    }
  }

  paintBaseline() {
    const e = this.engine, card = $("baseCard");
    const show = !!e.C && !e.calibrated && !this.protocolActive && !this.demo && $("welcome").hidden;
    card.hidden = !show;
    if (!show) return;
    const p = e.lastEvent ? e.lastEvent.calibProgress : 0;
    ($("baseBar") as HTMLElement).style.width = `${(p * 100).toFixed(1)}%`;
    $("baseTime").textContent = `${Math.round(p * e.settings.calibSec)} / ${e.settings.calibSec} s`;
    const err = $("baseErr");
    err.textContent = e.calibError;
    err.hidden = !e.calibError;
  }

  toggleDemo() {
    if (this.demo) {
      const d = this.demo;
      this.demo = null;
      $("demoCaption").hidden = true;
      $("demoBtn").textContent = "Booth demo";
      document.body.classList.remove("demo");
      this.sim.mode = d.prevMode;
      $<HTMLSelectElement>("simMode").value = d.prevMode;
      this.sim.montage = d.prevMontage; this.sim.seed = d.prevSeed;
      $<HTMLSelectElement>("simMontage").value = d.prevMontage;
      this.engine.personalStates = d.prevStates;
      if (d.prevSource === "sim") this.useSource("sim");   // restart the simulator with the restored headset layout
      $("statesText").hidden = true; $("statesText").textContent = ""; $("emoCompass").hidden = true;
      this.world.setBrainState(null);
      this.setSetting("calibSec", d.prevCalib);
      if (d.prevSource !== "sim") this.useSource(d.prevSource);
      if (d.prevModel !== this.modelId) void this.selectModel(d.prevModel);
      return;
    }
    if (this.protocolActive) return;
    if (!$("welcome").hidden) this.showWelcome(false);
    this.demo = { on: true, t0: 0, prevSource: this.sourceKind, prevMode: this.sim.mode, prevCalib: this.engine.settings.calibSec, prevModel: this.modelId,
      prevMontage: this.sim.montage, prevSeed: this.sim.seed, prevStates: this.engine.personalStates };
    // the playthrough: a generated Emotiv Insight stream from a virtual participant, decoded exactly as a headset would
    // be (brain-only markers for valence/arousal, and that participant's calibrated six-state model)
    this.sim.montage = "emotiv_insight"; this.sim.seed = 4;
    $<HTMLSelectElement>("simMontage").value = "emotiv_insight";
    try { this.engine.personalStates = validateStates(demoStates); } catch { this.engine.personalStates = null; }
    // the simulator's tour is written in neuro-marker terms, so the tour decodes with the markers
    if (this.modelId !== "markers") void this.selectModel("markers");
    this.go("live");
    this.uiDirector.mode = "mirror"; this.director.mode = "mirror"; setSeg("dirMode", "mirror");
    this.engine.settings.calibSec = 20;
    this.sim.mode = "story";
    $<HTMLSelectElement>("simMode").value = "story";
    this.useSource("sim");
    this.world.clearStrata();
    $("demoCaption").hidden = false;
    $("demoBtn").textContent = "End demo";
    document.body.classList.add("demo");
  }

  updateDemo() {
    const e = this.engine, t = e.t, base = e.settings.calibSec;
    let step = "", text = "";
    if (!e.calibrated) {
      step = "1 · Baseline";
      text = `Measuring a resting baseline (${Math.round(t)} of ${base} s). Emotif learns what this person's signal looks like at rest, then repairs blinks and muscle bursts against it.`;
    } else {
      const r = this.world.realm, st = Object.entries(this.engine.last?.states ?? {}).sort((a, b) => b[1] - a[1])[0];
      step = this.sim.storySegment || r.title;
      text = `${r.name ? `${r.title}. ${r.line}` : "The open sea."} Decoded from the Insight stream: ${st ? `${STATE_LABEL[st[0] as keyof typeof STATE_LABEL] ?? st[0]} ${Math.round(st[1] * 100)} %` : "reading…"}. Beacons lit: ${this.world.placedCount}.`;
    }
    $("demoStep").textContent = step;
    $("demoText").textContent = text;
  }

  viewMethod(): HTMLElement {
    return h("section", { class: "view", tabindex: "0", "data-view": "method", hidden: true },
      h("div", { class: "view-head" }, h("div", {}, h("h1", {}, "About Emotif"),
        h("p", {}, "Can a 5-sensor consumer headset read emotion from the brain, not the face?"))),
      this.findings(),
      h("h2", { class: "sec-h" }, "How it works"),
      h("div", { class: "pipeline", id: "pipeline" }),
      h("h2", { class: "sec-h" }, "Figures"),
      h("div", { class: "cols evidence", id: "evidence" }),
      h("section", { class: "panel" }, h("h2", {}, "Image credits"),
        h("p", { class: "note" }, "Ground photographs (grass, rock, dirt, sand and their normal maps) and the Tropical Sunny Day sky: Babylon.js Assets, CC BY 4.0. Sky photographs Quarry 01, Blouberg Sunrise 2 and Moonless Golf: Poly Haven (Greg Zaal), CC0, as distributed with the three.js examples. Leaves and bark are drawn by Emotif. Details: app/assets/CREDITS.md.")));
  }

  renderMethod() { this.renderPipeline(); this.renderEvidence(); }

  /** Results in plain words, each with its number, what it means, and where it comes from (docs/RESULTS.md). */
  findings(): HTMLElement {
    const F: [string, string, string, string][] = [
      ["The face fools standard decoders", "0.69 = 0.69", "Blinks and jaw muscle alone matched the full EEG (Goncharova 2003).", "Muse, 4 people · 3"],
      ["Brain-only cuts the face", "52 % → 6–9 %", "Face share of the decoder's output, still above chance on 28 new people (same games).", "GAMEEMO · 3b–3c"],
      ["But decoders learn the game, not the emotion", "0.79 → 0.48", "Every model, linear or deep, falls to chance on games it wasn't trained on (Li 2021).", "GAMEEMO, cross-game AUC · 3g"],
      ["It found a known pattern itself", "frontal alpha", "Lower left-frontal alpha for pleasant states, unprompted (Davidson 1992).", "3c"],
      ["Stress on the 5-sensor Insight", "13 of 17", "Higher in horror than calm music, p = 0.002, dz 0.91.", "Insight, 17 people · 3d"],
      ["High published scores are leakage", "0.75 ≈ 0.76", "Random splits score the same with scrambled labels (Saeb 2017).", "3e"],
      ["Rest screens don't hold up", "AUC ≈ 0.5", "Depression, anxiety, sleepiness at chance on new people (Varoquaux 2018).", "31–49 people · 3d"],
      ["The world follows the brain", "67 % → 25 %", "A jaw clench flips the weather far less with brain-only.", "closed loop · 3f"],
      ["Simulated Insight data", "0.94 vs 0.17", "The pipeline finds built-in states and invents none. Not evidence about people.", "synthetic"],
    ];
    const refs = [
      "Alakus TB, Gonen M, Turkoglu I (2020). GAMEEMO: database for an emotion recognition system based on EEG signals and computer games. Biomed Signal Process Control 60.",
      "Bird JJ, Manso LJ, Ribeiro EP, Ekárt A, Faria DR (2018). A study on mental state classification using EEG-based brain-machine interface. IEEE Intelligent Systems.",
      "Davidson RJ (1992). Anterior cerebral asymmetry and the nature of emotion. Brain and Cognition 20.",
      "Goncharova II, McFarland DJ, Vaughan TM, Wolpaw JR (2003). EMG contamination of EEG: spectral and topographical characteristics. Clin Neurophysiol 114.",
      "Mullen TR et al. (2015). Real-time neuroimaging and cognitive monitoring using wearable dry EEG. IEEE Trans Biomed Eng 62.",
      "Saeb S, Lonini L, Jayaraman A, Mohr DC, Kording KP (2017). The need to approximate the use-case in clinical machine learning. GigaScience 6.",
      "Li R, Johansen JS, Ahmed H, Ilyevsky TV, Wilbur RB, Bharadwaj HM, Siskind JM (2021). The perils and pitfalls of block design for EEG classification experiments. IEEE Trans Pattern Anal Mach Intell 43.",
      "Thibault RT, Lifshitz M, Raz A (2016). The self-regulating brain and neurofeedback: experimental science and clinical promise. Cortex 74.",
      "Varoquaux G (2018). Cross-validation failure: small sample sizes lead to large error bars. NeuroImage 180.",
      "Zhang H et al. (2021). EEGdenoiseNet: a benchmark dataset for deep learning solutions of EEG denoising. J Neural Eng 18.",
    ];
    return h("div", { class: "findings" },
      h("h2", { class: "sec-h" }, "What we found"),
      h("ol", { class: "find-list" }, ...F.map(([t, n, d, src]) => h("li", { class: "find" },
        h("div", { class: "find-n" }, n), h("div", {}, h("b", {}, t), h("p", {}, d), h("small", {}, `Source: ${src}`))))),
      h("p", { class: "note" }, "Balanced accuracy on people the model never saw; chance 0.5 unless stated."),
      h("details", { class: "refs" }, h("summary", {}, "References"), h("ol", {}, ...refs.map(r => h("li", {}, r)))));
  }

  private methodStatsAt = 0;
  renderMethodStats() {
    const now = performance.now();
    if (now - this.methodStatsAt < 500) return;
    this.methodStatsAt = now;
    this.renderPipeline();
  }

  renderPipeline() {
    const e = this.engine, ev = e.lastEvent;
    const stage = (n: string, title: string, body: string, stat: string) =>
      h("div", { class: "stage-box" }, h("span", { class: "stage-n" }, n), h("b", {}, title), h("p", {}, body), h("span", { class: "stage-stat num" }, stat));
    const entry = this.models.find(m => m.id === this.modelId);
    const cov = e.C ? coverage(e.channels) : null;
    $("pipeline").replaceChildren(
      stage("1", "Record the brain signal", "Any headset: Muse, OpenBCI, Emotiv, Neurosity, Unicorn, BrainBit, or a lab cap.", e.C ? (e.bandMode ? `${e.C} ch, band power only` : `${e.C} ch at ${+e.fs.toFixed(1)} Hz`) : "no signal"),
      stage("2", "Remove hum and drift", "0.5 Hz high-pass removes drift; notches remove 50/60 Hz mains hum.", "causal, sample by sample"),
      stage("3", "Repair blinks and muscle bursts", "Artifact Subspace Reconstruction finds bursts that don't look like the baseline and rebuilds them from the clean channels.", e.asrActive ? `${Math.round((ev?.repaired ?? 0) * 100)}% of last 10 s repaired` : e.calibrated ? "off" : "calibrating"),
      stage("4", "Flag noisy sensors", "A neural network trained on 13,500 recordings (EEGdenoiseNet) labels each channel clean, eye or muscle, and holds out bad ones.", e.detectorActive && ev ? `${ev.masked.filter(Boolean).length} of ${e.C} held out` : e.calibrated ? "off" : "calibrating"),
      stage("5", "Map onto scalp regions", "Differential entropy in 5 bands, z-scored to the baseline, pooled into 17 fixed scalp regions so any headset fits one model.", cov ? `${cov.observed.length} / 17 regions covered` : "—"),
      stage("6", "Read the mood (brain only)", "Face activity is measured every window and removed before decoding.",
        e.last ? `${isBrainOnly(e.model) ? "face removed · " : ""}${entry?.name ?? "markers"} · V ${fmtSigned(e.last.v)} A ${fmtSigned(e.last.a)}` : "waiting"),
      stage("7", "Change the world", "Each unpleasant state is a stage: the storm holds the ship until calm is sustained, then a gate opens. Focus and relax steer, set sail and carry the lantern.", `world: ${this.director.mode}`));
  }

  renderEvidence() {
    const figs: [string, string, string][] = [
      ["denoise", "Artifact repair against ground truth", "Simulated recordings with real eye and muscle artifacts from EEGdenoiseNet. Lower error is better; the right panel shows clean data is left alone."],
      ["detector", "AI artifact detector", "Held-out test windows (never seen in training) at 256 and 128 Hz."],
      ["confound", "Brain or face?", "Real Muse recordings, new people. Three face numbers per electrode decode the state as well as the EEG; once the face is partialled out, cleaned EEG is not significantly above the permutation null."],
      ["montage", "One model, many headsets", "Leave-one-subject-out accuracy when the test headset has fewer electrodes, with and without montage augmentation."],
      ["brain", "Brain-only decoding", "GAMEEMO, 28 new people. Left: accuracy. Right: how much of each decoder's output the face can explain, measured with the audit's independent face indices."],
      ["brainmap", "What the brain-only decoder reads", "Weight of each scalp region and band after face removal. Dark outline: same sign in at least 95 % of 200 refits on resampled people."],
      ["states", "Stress, depression, anxiety, sleepiness on the Emotiv Insight layout", "A: within-person stress on 17 people recorded with a real Insight (horror video minus relaxing music, new people). B: one-label-per-person screens from 5 min of rest: brain-only is at chance; standard decoders' signal is largely face. C: the same data look 82-84 % decodable when windows of one person land in both training and test."],
    ];
    const ev2 = $("evidence");
    const have = figs.filter(([k]) => this.figures[k]);
    ev2.replaceChildren(...(have.length ? have.map(([k, t, c]) => h("figure", { class: "panel fig" }, h("img", { src: this.figures[k], alt: t }), h("figcaption", {}, h("b", {}, t), " ", c)))
      : [h("p", { class: "note" }, "Result figures are added when the app is built from a project with a results folder.")]));
  }

  async showReport(s: SessionMeta) {
    const box = $("report");
    box.hidden = false;
    box.replaceChildren(h("h2", {}, `Report · ${s.id}`), h("p", { class: "note" }, "Loading…"));
    try {
      const get = async (f: string) => { const r = await fetch(`/api/sessions/${encodeURIComponent(s.id)}/${f}`); if (!r.ok) throw new Error(`${f}: ${r.status}`); return r.text(); };
      const [aff, evs] = await Promise.all([get("affect.csv"), get("events.csv")]);
      const parse = (t: string) => t.trim().split(/\r?\n/).slice(1).map(parseCsvLine);
      const hist = parse(aff).map(r => ({ t: Number(r[0]), v: Number(r[1]), a: Number(r[2]), q: Number(r[5]) })).filter(p => Number.isFinite(p.t) && Number.isFinite(p.v));
      const blocks: { id: string; t0: number; t1: number; cond: string; sam?: { valence: number; arousal: number } }[] = [];
      for (const r of parse(evs)) {
        let v: Record<string, unknown> = {};
        try { v = JSON.parse(r[2] || "{}"); } catch { continue; }
        const t = Number(r[0]);
        if (r[1] === "block_start" && typeof v.block === "string") blocks.push({ id: v.block, t0: t, t1: 0, cond: String(v.condition ?? "") });
        if (r[1] === "block_end" && typeof v.block === "string") { const b = [...blocks].reverse().find(x => x.id === v.block); if (b) b.t1 = t; }
        if (r[1] === "sam" && typeof v.block === "string") { const b = [...blocks].reverse().find(x => x.id === v.block); if (b) b.sam = { valence: Number(v.valence), arousal: Number(v.arousal) }; }
      }
      const cv = h("canvas", { class: "plot report-chart" });
      const end = hist.length ? hist[hist.length - 1].t : 0;
      const tb = h("tbody");
      for (const b of blocks.filter(x => !x.id.startsWith("rest"))) {
        const seg = hist.filter(p => p.t >= b.t0 + 2 && p.t <= (b.t1 || end));
        const mv = seg.length ? seg.reduce((a, p) => a + p.v, 0) / seg.length : NaN, ma = seg.length ? seg.reduce((a, p) => a + p.a, 0) / seg.length : NaN;
        const mq = seg.length ? seg.reduce((a, p) => a + p.q, 0) / seg.length : NaN;
        tb.append(h("tr", {}, h("td", {}, b.id), h("td", {}, b.cond || "—"), h("td", { class: "n" }, b.sam ? String(b.sam.valence) : "—"), h("td", { class: "n" }, b.sam ? String(b.sam.arousal) : "—"),
          h("td", { class: "n" }, Number.isNaN(mv) ? "—" : fmtSigned(mv)), h("td", { class: "n" }, Number.isNaN(ma) ? "—" : fmtSigned(ma)), h("td", { class: "n" }, Number.isNaN(mq) ? "—" : `${Math.round(mq * 100)}%`)));
      }
      const meanQ = hist.length ? hist.reduce((a, p) => a + p.q, 0) / hist.length : 0;
      box.replaceChildren(h("div", { class: "panel-h" }, `Report · ${s.participant} · ${s.started.replace("T", " ").slice(0, 16)}`, h("button", { class: "btn small ghost", onclick: () => { box.hidden = true; } }, "Close")),
        h("dl", { class: "kv report-kv" },
          h("dt", {}, "Protocol"), h("dd", {}, s.protocol || "free recording"),
          h("dt", {}, "Device"), h("dd", {}, `${s.device} · ${s.channels.length} ch · ${s.fs} Hz`),
          h("dt", {}, "Length"), h("dd", {}, s.duration_s !== undefined ? mmss(s.duration_s) : "—"),
          h("dt", {}, "Decoded windows"), h("dd", {}, String(hist.length)),
          h("dt", {}, "Mean signal quality"), h("dd", {}, `${Math.round(meanQ * 100)}%`)),
        cv,
        blocks.length ? h("div", { class: "table-wrap" }, h("table", { class: "data" },
          h("thead", {}, h("tr", {}, h("th", {}, "Block"), h("th", {}, "World"), h("th", { class: "n" }, "SAM val."), h("th", { class: "n" }, "SAM aro."), h("th", { class: "n" }, "Decoded V"), h("th", { class: "n" }, "Decoded A"), h("th", { class: "n" }, "Quality"))), tb))
          : h("p", { class: "note" }, "No protocol blocks in this session."));
      requestAnimationFrame(() => drawTimeline(cv, hist, [], Math.max(10, end), end, blocks.map(b => ({ t0: b.t0, t1: b.t1, label: b.id }))));
      box.scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (e) { box.replaceChildren(h("h2", {}, "Report"), h("p", { class: "err" }, `Couldn't load this session: ${(e as Error).message}`)); }
  }

  // ---------------------------------------------------------------- frame loop
  loop() {
    let last = performance.now(), chartAcc = 0;
    const frame = (t: number) => {
      const dt = Math.max(0, Math.min(0.25, (t - last) / 1000));   // the first rAF stamp can precede performance.now()
      last = t;
      const decoded = this.viewer ? this.relayVA : this.engine.last ? { v: this.engine.last.v, a: this.engine.last.a } : null;
      const env = this.director.update(dt, decoded);
      if (this.ambience.running) this.ambience.update(dt, this.world.audioState);
      this.world.target = env;
      this.sim.envState = env;
      const tgt = this.arm.update(dt, decoded);
      this.world.armPose = this.arm.pose;
      this.world.armTarget = this.arm.enabled ? tgt : null;
      const drawing = this.arm.mode === "draw";
      if (drawing !== this.lastDrawMode || this.arm.trail.length !== this.lastTrailLen || drawing) {
        this.world.setDrawing(drawing, this.arm.draw, this.arm.trail);
        this.lastDrawMode = drawing; this.lastTrailLen = this.arm.trail.length;
      }
      if (decoded && this.engine.t - this.lastStrata >= 1) { this.lastStrata = this.engine.t; this.world.pushStrata(decoded.v, decoded.a); }
      chartAcc += dt;
      if (chartAcc >= 1 / 15) { chartAcc = 0; this.paintCharts(); this.paintBaseline(); if (this.view === "method") this.renderMethodStats(); }
      requestAnimationFrame(frame);
    };
    requestAnimationFrame(frame);
  }

  paintCharts() {
    const ev = this.engine.lastEvent;
    const status = (i: number): "ok" | "noisy" | "off" => {
      if (!ev) return "ok";
      const s = ev.stats[i];
      if (!s || s.std < 0.1 || s.ptp > 500) return "off";
      if (ev.verdicts && ev.verdicts[i]?.bad) return "noisy";
      return this.engine.settings.rejectUv > 0 && s.ptp > this.engine.settings.rejectUv ? "noisy" : "ok";
    };
    this.paintFit();
    if (this.demo) this.updateDemo();
    const story = document.getElementById("simStory");     // story mode: what the simulated mind is doing
    if (story) { const s = this.sourceKind === "sim" && this.sim.storySegment ? `Now: ${this.sim.storySegment}` : ""; if (story.textContent !== s) story.textContent = s; }
    if (this.view === "live" && !document.body.classList.contains("immersive")) {
      drawCircumplex($("circ") as HTMLCanvasElement, this.trail, this.sourceKind === "sim" ? this.sim.cur : null,
        this.director.mode !== "mirror" ? this.director.env : null, this.director.mode === "guide" ? this.director.target : null);
      const dn = { mirror: "Mirror me: the world shows your decoded mood.", guide: "Guide me: the world leans toward the target mood, nudging you there.", sham: "Random: the world follows a random path that ignores the brain (the sham control condition).",
        yoked: `Yoked sham: the world, helm and stages replay a real session (${mmss(this.yoke.seconds)}, looping). This brain has no effect.` }[this.director.mode];
      if ($("dirNote").textContent !== dn) $("dirNote").textContent = dn;
      const yn = `Recorded from real sessions: ${mmss(this.yoke.recorded * this.yoke.hop)}${this.yoke.trace ? ` · sham trace: ${mmss(this.yoke.seconds)}` : " · no sham trace"}`;
      if ($("yokeNote").textContent !== yn) $("yokeNote").textContent = yn;
      if (ev && this.engine.C) {
        const vals = ev.zde ? ev.zde.map(z => (z ? z[this.bandView] : null)) : this.engine.channels.map(() => null);
        drawTopomap($("topo") as HTMLCanvasElement, this.engine.channels, vals, this.engine.channels.map((_, i) => status(i)));
        const n = Math.round(this.engine.fs * 4);
        drawTraces($("traces") as HTMLCanvasElement, this.engine.lastSamples(n, this.traceMode), this.engine.channels, this.engine.channels.map((_, i) => status(i)));
      }
      drawTimeline($("timeline") as HTMLCanvasElement, this.engine.history, this.events, 120, this.engine.t, this.blocks);
      this.paintCompare();
    }
    if (this.view === "arm") {
      const p = this.arm.pose;
      $("armPose").textContent = `x ${p.x.toFixed(0)}  y ${p.y.toFixed(0)}  z ${p.z.toFixed(0)} mm`;
      const it = this.intent;
      if (this.arm.mode === "intent") {
        $("intentAction").textContent = `${this.arm.action}${this.arm.moving ? " ▸" : ""}`;
        $("actionWheel").querySelectorAll("span").forEach((s, i) => s.classList.toggle("on", i === this.arm.intentIndex));
        $("armSub").textContent = `${this.arm.action}${this.arm.moving ? " · moving" : ""}`;
        if (it) {
          const rest = it.cal.restRms || 1;
          const cm = $("clenchMeter");
          (cm.firstElementChild as HTMLElement).style.width = `${Math.min(100, it.levels.clenchRms / (rest * it.cal.clenchRatio * 1.5) * 100)}%`;
          cm.classList.toggle("hot", it.levels.clenching);
          ($("blinkMeter").firstElementChild as HTMLElement).style.width = `${Math.max(0, Math.min(100, it.levels.frontal / (it.cal.blinkUv * 1.5) * 100))}%`;
        }
      } else $("armSub").textContent = this.arm.mode === "draw" ? (this.arm.draw.lifted ? "pen up" : "pen down") : "";
      $("penBtn").textContent = this.arm.draw.lifted ? "Pen down" : "Pen up";
      const s = this.arm.connectedToReal ? this.arm.server : null;
      const rows: [string, string][] = [
        ["Pose", `${p.x.toFixed(1)}, ${p.y.toFixed(1)}, ${p.z.toFixed(1)}`],
        ["Gripper", `${p.t.toFixed(2)} rad`],
        ["Motion", this.arm.enabled ? "enabled" : "held"],
        ["Link", this.arm.connectedToReal ? `${s?.transport ?? ""}` : "twin only"],
      ];
      if (s) rows.push(["Clamped", s.clamped ? "yes" : "no"], ["Watchdog", s.last_cmd_age > 1 ? "holding" : "ok"], ...(s.error ? [["Error", s.error] as [string, string]] : []));
      else rows.push(["Clamped", this.arm.local.clamped ? "yes" : "no"]);
      $("armKv").replaceChildren(...rows.flatMap(([k, v]) => [h("dt", {}, k), h("dd", {}, v)]));
      if (this.arm.connectedToReal && s && !s.enabled && this.arm.local.enabled) { this.arm.local.enabled = false; this.paintArmButtons(); }
    }
  }
}

/** One CSV line (RFC 4180): quoted fields may contain commas and doubled quotes. */
export function parseCsvLine(line: string): string[] {
  const out: string[] = [];
  let cur = "", q = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (q) {
      if (ch === '"') { if (line[i + 1] === '"') { cur += '"'; i++; } else q = false; }
      else cur += ch;
    } else if (ch === '"') q = true;
    else if (ch === ",") { out.push(cur); cur = ""; }
    else cur += ch;
  }
  out.push(cur);
  return out;
}

function featureLabel(i: number): string {
  const R = REGIONS.length;
  if (i < R * 5) return `${BANDS[i % 5][0]} ${REGIONS[Math.floor(i / 5)]}`;
  if (i < R * 5 + REGION_PAIRS.length * 5) { const k = i - R * 5; const [l, r] = REGION_PAIRS[Math.floor(k / 5)]; return `${BANDS[k % 5][0]} ${l}−${r}`; }
  if (i < N_FEATURES) return `has ${REGIONS[i - R * 5 - REGION_PAIRS.length * 5]}`;
  const k = i - N_FEATURES, hop = Math.floor(k / (R * 5)) + 1, j = k % (R * 5);
  return `${BANDS[j % 5][0]} around ${REGIONS[Math.floor(j / 5)]} (graph, ${hop} hop${hop > 1 ? "s" : ""})`;
}

function boot() {
  const app = new App();
  (window as unknown as { emotif: App }).emotif = app;
  app.init().catch(e => {
    console.error(e);
    document.body.append(h("div", { class: "panel", style: "margin:24px" }, h("h2", {}, "Emotif couldn't start"), h("p", { class: "err" }, String((e as Error).message ?? e))));
  });
}
// the script may be placed in <head>; wait for <body>
if (document.body) boot(); else document.addEventListener("DOMContentLoaded", boot, { once: true });
