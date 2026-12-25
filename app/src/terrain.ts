// Procedural ground for the inner world: a seeded height function and a chunk mesher for each art style.
// Pure TypeScript (no three.js), so the same code runs in the page and in the Node tests. Every vertex
// carries a linear-light colour and two extras (material kind, height above its own ground) that the
// world shader uses for wind sway, glow and blooming.
import type { Feature, WorldSpec } from "./worldspec";

export const CHUNK = 24;
export const REGION = 96;   // landmark grid (a multiple of CHUNK)
/** The six seafaring traditions the islands are drawn from, one for each decoded state (see REALMS in world.ts). */
export const CULTURES = ["greek", "polynesian", "celtic", "norse", "egyptian", "japanese", "chinese", "hindu", "aztec", "mesopotamian", "inuit", "slavic"] as const;
export type Culture = typeof CULTURES[number];
export type LandmarkKind = "temple" | "pharos" | "oak" | "colossus" | "tholos" | "sphinx" | "ahu" | "marae" | "circle" | "stoneship" | "runestone" | "obelisk" | "pylon" | "torii" | "pagoda" | "shikhara" | "pyramid"
  | "ziggurat" | "stele" | "inuksuk" | "snowhouse" | "church" | "alatyr";
/** What each landmark is, in a sentence or two, and where that comes from (shown on its card when tapped). */
export const LANDMARK_INFO: Record<LandmarkKind, { text: string; ref: string }> = {
  temple: { text: "A Greek temple was the god's house: a room for the cult statue inside a ring of columns. Sacrifice happened at an altar outside, in front of the entrance.", ref: "W. Burkert, Greek Religion (1985)" },
  tholos: { text: "A round temple. The best known, in Athena Pronaia's sanctuary below Delphi, was built about 380–360 BC.", ref: "Pausanias, Description of Greece 10.8" },
  colossus: { text: "A bronze Helios about 33 m tall, raised at Rhodes around 280 BC. An earthquake brought it down in 226 BC.", ref: "Pliny the Elder, Natural History 34.18" },
  pharos: { text: "The lighthouse of Alexandria stood on the island of Pharos (about 280 BC). It was one of the Seven Wonders, and its name became the word for lighthouse in several languages.", ref: "Strabo, Geography 17.1.6" },
  sphinx: { text: "The people of Naxos set a marble sphinx on a tall Ionic column at Delphi, about 560 BC.", ref: "Delphi Archaeological Museum" },
  oak: { text: "At Dodona, the oracle of Zeus answered through the rustling leaves of a sacred oak.", ref: "Homer, Odyssey 14.327–328" },
  ahu: { text: "On Rapa Nui, moai stand on stone platforms (ahu) with their backs to the sea, facing the villages they watched over.", ref: "UNESCO, Rapa Nui National Park" },
  marae: { text: "A marae is cleared, stone-bounded sacred ground where Polynesian communities met the gods and each other. Taputapuātea on Ra'iātea was the centre of a voyaging network.", ref: "UNESCO, Taputapuātea (2017)" },
  circle: { text: "Stone circles were raised in Britain and Ireland from about 3000 BC, long before the Celts. Many line up with the midsummer or midwinter sun.", ref: "English Heritage" },
  stoneship: { text: "A ship setting: a grave outlined in standing stones in the shape of a ship, as at Lindholm Høje in Denmark.", ref: "National Museum of Denmark" },
  runestone: { text: "Viking-age stones carved with runes, most raised in memory of the dead. Most date from the 11th century, many from Uppland in Sweden.", ref: "Swedish National Heritage Board" },
  obelisk: { text: "A single shaft of granite tipped with a pyramidion. Obelisks were raised in pairs at temple gateways, sacred to the sun god Ra.", ref: "L. Habachi, The Obelisks of Egypt (1977)" },
  pylon: { text: "The great gateway of an Egyptian temple. Its two towers echo the hieroglyph for the horizon, where the sun rises between two hills.", ref: "R. H. Wilkinson, The Complete Temples of Ancient Egypt (2000)" },
  torii: { text: "A torii marks the way into a Shintō shrine's sacred ground. Itsukushima's stands in the sea and seems to float at high tide.", ref: "UNESCO, Itsukushima Shinto Shrine" },
  pagoda: { text: "A tower that keeps relics, descended from the Indian stupa by way of China. It traditionally has an odd number of roofs.", ref: "Encyclopaedia Britannica, \"Pagoda\"" },
  shikhara: { text: "The tower rising over a Hindu temple's sanctum, shaped after Mount Meru, the mountain at the centre of the cosmos.", ref: "G. Michell, The Hindu Temple (1977)" },
  pyramid: { text: "Mesoamerican stepped pyramids carried temples on their summits. The Templo Mayor of Tenochtitlan held twin shrines to Huitzilopochtli and Tlāloc.", ref: "Museo del Templo Mayor" },
  ziggurat: { text: "A stepped temple tower of Mesopotamia. The ziggurat of Ur was built for the moon god Nanna about 2100 BC.", ref: "British Museum" },
  stele: { text: "Basalt steles carried laws and royal deeds. Hammurabi's, about 1754 BC, is the best known.", ref: "Musée du Louvre" },
  inuksuk: { text: "Stone figures built by Inuit across the Arctic, marking routes, food caches and hunting places.", ref: "Inuit Heritage Trust" },
  snowhouse: { text: "The iglu: a dome of snow blocks laid in a rising spiral, built by Inuit of the central Arctic on winter journeys.", ref: "Canadian Museum of History" },
  church: { text: "A white-stone church of medieval Rus', like the Church of the Intercession on the Nerl (1165).", ref: "UNESCO, White Monuments of Vladimir and Suzdal" },
  alatyr: { text: "In Slavic folklore, Alatyr is the white-burning stone at the centre of the world, on the island of Buyan.", ref: "A. Afanasyev, Poetic Views of the Slavs on Nature (1865–69)" },
};
const KINDS: Record<Culture, LandmarkKind[]> = {
  greek: ["temple", "temple", "tholos", "colossus", "pharos", "sphinx", "oak"],
  polynesian: ["ahu", "marae", "marae"],
  celtic: ["circle", "circle"],
  norse: ["stoneship", "runestone"],
  egyptian: ["obelisk", "pylon", "pylon"],
  japanese: ["torii", "pagoda"],
  chinese: ["pagoda"],
  hindu: ["shikhara"],
  aztec: ["pyramid"],
  mesopotamian: ["ziggurat", "ziggurat", "stele"],
  inuit: ["inuksuk", "inuksuk", "snowhouse"],
  slavic: ["church", "alatyr"],
};
// Names are real places and real kinds of monument from each tradition (islands of the Odyssey and the Aegean;
// Polynesian islands and Rapa Nui, the only home of the moai; the Otherworld isles of Celtic and Arthurian legend;
// Norse coasts and the giants' and fire realms; Nile islands; islands of Japanese myth and Shintō shrines).
const ISLES: Record<Culture, string[]> = {
  greek: ["Ithaca", "Ogygia", "Aeaea", "Scheria", "Thrinacia", "Delos", "Naxos", "Lemnos", "Rhodes", "Crete", "Samos", "Thera"],
  polynesian: ["Raiatea", "Tahiti", "Rarotonga", "Savai'i", "Aotearoa", "Hawaiki"],
  celtic: ["Avalon", "Lyonesse", "Hy-Brasil", "Tír na nÓg", "Ynys Môn", "Emain Ablach"],
  norse: ["Hlésey", "Jötunheim", "Muspelheim", "Gotland", "Orkney", "Hrafnsey"],
  egyptian: ["Philae", "Elephantine", "the Ka", "Biga", "Abu"],
  japanese: ["Onogoro", "Itsukushima", "Hōrai", "Ryūgū", "Okinoshima", "Chikubu"],
  chinese: ["Penglai", "Fangzhang", "Yingzhou", "Huaguo Shan", "Huaxu"],
  hindu: ["Lanka", "Dvārakā", "Maṇidvīpa", "Rāmeśvaram"],
  aztec: ["Aztlán", "Mictlān", "Tamoanchan", "Tlālōcān"],
  // Dilmun (Bahrain and Failaka in the Gulf), the cities of Sumer; Nunavut places in Inuktitut; Slavic holy isles
  mesopotamian: ["Dilmun", "Failaka", "Eridu", "Ur", "Uruk"],
  inuit: ["Qikiqtaaluk", "Kinngait", "Iglulik", "Mittimatalik", "Sanirajak"],
  slavic: ["Buyan", "Kitezh", "Rügen", "Valaam", "Solovki"],
};
export type Landmark = { key: string; x: number; z: number; y: number; kind: LandmarkKind; culture: Culture; rot: number; size: number; ruined: boolean;
  name: string; r0: number; r1: number; beacon: [number, number, number] };   // beacon: where its fire burns
const TEMPLE_GODS = ["Poseidon", "Athena", "Apollo", "Hera", "Zeus", "Artemis"];
const THOLOS_GODS = ["Athena Pronaia", "Hestia", "Asclepius"];
const landmarkTitle = (kind: LandmarkKind, ruined: boolean, pick: (list: string[]) => string): string => {
  switch (kind) {
    case "temple": return `${ruined ? "Ruined temple" : "Temple"} of ${pick(TEMPLE_GODS)}`;
    case "pharos": return "Pharos";
    case "oak": return "Sacred oak of Zeus";
    case "colossus": return "Colossus of Helios";
    case "tholos": return `Tholos of ${pick(THOLOS_GODS)}`;
    case "sphinx": return "Sphinx column";
    case "ahu": return "Ahu with moai";
    case "marae": return "Marae";
    case "circle": return "Stone circle";
    case "stoneship": return "Stone ship";
    case "runestone": return "Runestones";
    case "obelisk": return "Obelisk";
    case "pylon": return `Temple of ${pick(["Isis", "Hathor", "Khnum"])}`;
    case "torii": return "Sea torii";
    case "pagoda": return "Pagoda";
    case "shikhara": return `Temple of ${pick(["Shiva", "Vishnu", "Durga"])}`;
    case "pyramid": return `Pyramid of ${pick(["Quetzalcōātl", "Tlāloc", "Tezcatlipoca"])}`;
    case "ziggurat": return `Ziggurat of ${pick(["Enki", "Nanna", "Inanna", "Ninhursag"])}`;
    case "stele": return "Basalt stele";
    case "inuksuk": return "Inuksuit";
    case "snowhouse": return "Snow house (iglu)";
    case "church": return "White-stone church";
    case "alatyr": return "Alatyr stone";
  }
};
export const KIND = { ground: 0, sway: 1, glow: 2, bloom: 3, plain: 4, grass: 5, leaf: 6, bark: 7, stone: 8 } as const;
export const WATER_Y = { voxel: -0.12, field: 0 };

export type ChunkGeometry = {
  position: Float32Array; normal: Float32Array; color: Float32Array; extra: Float32Array; uv: Float32Array;
  index: Uint32Array | Uint16Array; features: number;
  /** Index offset where the leaf cards begin: they are drawn last, with their own cut-out material, so the rest of
   * the chunk's shader has no discard and the GPU can reject hidden pixels before shading them. */
  cutout: number;
  /** Solid features a walker can't pass through: x, z, radius (world units), three numbers each. */
  solids: Float32Array;
};
export type RGB = [number, number, number];

export function hexRgb(h: string): RGB {
  const n = parseInt(h.slice(1, 7), 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}
const toLin = (c: number) => (c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4));
const mix = (a: RGB, b: RGB, t: number): RGB => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
const mul = (a: RGB, k: number): RGB => [a[0] * k, a[1] * k, a[2] * k];
const clamp = (x: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, x));
const smooth = (e0: number, e1: number, x: number) => { const t = clamp((x - e0) / (e1 - e0), 0, 1); return t * t * (3 - 2 * t); };

// ---------------------------------------------------------------- seeded noise
export function ihash(x: number, y: number, s: number): number {
  let h = Math.imul(s ^ 0x5bd1e995, 0x27d4eb2d) ^ Math.imul(x | 0, 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 15), 0x2c1b3c6d) ^ Math.imul(y | 0, 0xc2b2ae35);
  h = Math.imul(h ^ (h >>> 12), 0x297a2d39);
  h ^= h >>> 15;
  return (h >>> 0) / 4294967296;
}
function vnoise(x: number, y: number, s: number): number {
  const xi = Math.floor(x), yi = Math.floor(y), xf = x - xi, yf = y - yi;
  const u = xf * xf * (3 - 2 * xf), w = yf * yf * (3 - 2 * yf);
  const a = ihash(xi, yi, s), b = ihash(xi + 1, yi, s), c = ihash(xi, yi + 1, s), d = ihash(xi + 1, yi + 1, s);
  return (a + (b - a) * u + (c - a) * w + (a - b - c + d) * u * w) * 2 - 1;
}
function fbm(x: number, y: number, s: number, oct: number, gain: number): number {
  let sum = 0, amp = 1, f = 1, norm = 0;
  for (let i = 0; i < oct; i++) { sum += amp * vnoise(x * f, y * f, s + i * 1013); norm += amp; amp *= gain; f *= 2.03; }
  return sum / norm;
}

const SAND: RGB = [0.89, 0.83, 0.62], ROCK: RGB = [0.5, 0.49, 0.47], DIRT: RGB = [0.45, 0.33, 0.22];
const TRUNK: RGB = [0.42, 0.29, 0.18], PALMWOOD: RGB = [0.62, 0.5, 0.33], STONE: RGB = [0.62, 0.61, 0.57];
const WILT: RGB = [0.5, 0.42, 0.27];
const STEM: RGB = [0.92, 0.88, 0.8], DARK: RGB = [0.16, 0.15, 0.15], LIGHT: RGB = [1, 0.84, 0.5], CACTUS: RGB = [0.3, 0.56, 0.3];
/** Collision radius per feature kind at average size (0 = walk through). Trunks get a margin so the eye never
 * ends up inside the bark. */
const SOLID_R: Record<Feature, number> = { trees: 0.55, pines: 0.5, palms: 0.45, crystals: 0.6, ruins: 1.1, mushrooms: 0.35, flowers: 0, lanterns: 0.3, rocks: 0.8, cacti: 0.45 };
const BASE_RATE: Record<Feature, number> = { trees: 0.32, pines: 0.32, palms: 0.18, crystals: 0.1, ruins: 0.04, mushrooms: 0.12, flowers: 0.5, lanterns: 0.05, rocks: 0.12, cacti: 0.1 };
const HIGH_OK: Feature[] = ["rocks", "crystals", "pines"];

// ---------------------------------------------------------------- terrain
export class Terrain {
  readonly spec: WorldSpec;
  readonly voxel: boolean;
  readonly waterY: number;
  private s: number;
  private lo: number;
  private hi: number;
  private pal: { low: RGB; high: RGB; peak: RGB; water: RGB; accent: RGB; foliage: RGB };

  constructor(spec: WorldSpec) {
    this.spec = spec;
    this.voxel = spec.style === "voxel";
    this.waterY = this.voxel ? WATER_Y.voxel : WATER_Y.field;
    this.s = (spec.seed * 7919 + 13) | 0;
    const p = spec.palette;
    this.pal = { low: hexRgb(p.low), high: hexRgb(p.high), peak: hexRgb(p.peak), water: hexRgb(p.water), accent: hexRgb(p.accent), foliage: hexRgb(p.foliage) };
    // sea level and the high end come from this seed's own height distribution, so "water" is the share of sea
    const vals: number[] = [];
    const sc = spec.terrain.scale;
    for (let i = 0; i < 48; i++) for (let j = 0; j < 48; j++) vals.push(this.raw((i - 24) * sc * 0.21 + 3.1, (j - 24) * sc * 0.21 - 1.7));
    vals.sort((a, b) => a - b);
    const q = (f: number) => vals[clamp(Math.round(f * (vals.length - 1)), 0, vals.length - 1)];
    this.lo = q(0.04 + 0.8 * spec.terrain.water);
    this.hi = Math.max(this.lo + 0.05, q(0.985));
  }

  private raw(x: number, z: number): number {
    const t = this.spec.terrain, sc = t.scale, s = this.s;
    let n = fbm(x / sc, z / sc, s, 5, 0.4 + 0.2 * t.roughness);
    const ridge = 1 - Math.abs(fbm(x / (sc * 0.45) + 17.3, z / (sc * 0.45) - 9.1, s + 7, 4, 0.5));
    n += t.roughness * 0.45 * (ridge - 0.6);
    if (t.islands) n = 0.45 * n + 0.8 * fbm(x / (sc * 2.4) - 40.7, z / (sc * 2.4) + 23.9, s + 13, 3, 0.5);
    return n;
  }

  /** Ground height in world units; sea level is 0. Flattened into a terrace under each landmark. */
  height(x: number, z: number): number {
    const h = this.baseHeight(x, z);
    if (this.spec.landmarks <= 0) return h;
    const L = this.landmarkAt(Math.floor(x / REGION), Math.floor(z / REGION));
    if (!L || L.r1 <= 0) return h;
    const d = Math.hypot(x - L.x, z - L.z);
    if (d >= L.r1) return h;
    return h + (L.y - h) * (1 - smooth(L.r0, L.r1, d));
  }

  // ---------------------------------------------------------------- landmarks
  private marks = new Map<number, Landmark | null>();
  /** The landmark of region (rx, rz), or null. At most one per REGION x REGION square, placed on suitable land and
   * seeded by the spec, so the worker and the page agree on every landmark. */
  landmarkAt(rx: number, rz: number): Landmark | null {
    const key = rx * 100003 + rz;
    const got = this.marks.get(key);
    if (got !== undefined) return got;
    const L = this.makeLandmark(rx, rz);
    if (this.marks.size > 50000) this.marks.clear();
    this.marks.set(key, L);
    return L;
  }

  private makeLandmark(rx: number, rz: number): Landmark | null {
    const p = this.spec.landmarks, s = this.s + 4242, H = Math.max(2, this.spec.terrain.height);
    if (p <= 0 || ihash(rx, rz, s) > 0.12 + 0.7 * p) return null;
    let best: { x: number; z: number; y: number; score: number } | null = null;
    for (let j = 0; j < 4; j++) for (let i = 0; i < 4; i++) {
      const x = (rx + 0.22 + 0.56 * (i + ihash(rx * 4 + i, rz * 4 + j, s + 2)) / 4) * REGION;
      const z = (rz + 0.22 + 0.56 * (j + ihash(rx * 4 + i, rz * 4 + j, s + 3)) / 4) * REGION;
      const y = this.baseHeight(x, z);
      if (y < 1.3 || y > 0.8 * H) continue;
      const sl = Math.hypot(this.baseHeight(x + 3, z) - this.baseHeight(x - 3, z), this.baseHeight(x, z + 3) - this.baseHeight(x, z - 3)) / 6;
      if (sl > 0.7) continue;
      const score = y - 6 * sl;
      if (!best || score > best.score) best = { x, z, y, score };
    }
    if (!best) return null;
    const size = 0.85 + 0.45 * ihash(rx, rz, s + 4);
    const y = this.voxel ? Math.round(best.y) : Math.max(1.2, best.y);
    // the ground is levelled the same way whatever stands there, so terrain never depends on the culture
    const L: Landmark = { key: `${rx},${rz}`, x: best.x, z: best.z, y, kind: "temple", culture: "greek", rot: ihash(rx, rz, s + 10) * Math.PI, size,
      ruined: ihash(rx, rz, s + 9) < 0.35, name: "", r0: 11 * size, r1: 17 * size, beacon: [best.x, y, best.z] };
    this.dress(L, rx, rz, this.cultureAt(rx, rz));
    return L;
  }

  /** Give a landmark the monument, name and fire position of a culture. */
  private dress(L: Landmark, rx: number, rz: number, c: Culture) {
    const s = this.s + 4242, size = L.size, list = KINDS[c];
    const kind = list[Math.floor(ihash(rx, rz, s + 1) * list.length)], isles = ISLES[c];
    const isle = kind === "ahu" ? "Rapa Nui" : isles[Math.floor(ihash(rx, rz, s + 5) * isles.length)];
    const up: Record<LandmarkKind, number> = { temple: 1.1 * size, pharos: 0.6 + 15 * size, oak: 2.2, colossus: 20.8 * size, tholos: 0.5 + 1.05 * size,
      sphinx: 1.2 + 11.9 * size, ahu: 1, marae: 1, circle: 2.2, stoneship: 1, runestone: 1, obelisk: 0.6 + 12.7 * size, pylon: 1,
      torii: 2 * size, pagoda: 0.6 + 15.6 * size, shikhara: 1 + 13.6 * size, pyramid: 0.95 + 11.4 * size,
      ziggurat: 0.95 + 9.8 * size, stele: 0.95, inuksuk: 0.95, snowhouse: 0.95, church: 0.95, alatyr: 0.95 + 1.4 * size };
    const off = kind === "temple" ? 10.6 * size : kind === "pylon" ? 7.5 * size : kind === "torii" ? 4.2 * size
      : kind === "stele" || kind === "inuksuk" ? 2.6 * size : kind === "snowhouse" ? 4.4 * size : kind === "church" ? 5.6 * size : 0;
    const side = kind === "torii" ? 5.2 * size : kind === "ahu" ? 5 * size : 0;
    const c0 = Math.cos(L.rot), s0 = Math.sin(L.rot);
    L.kind = kind; L.culture = c;
    // monuments tied to one real place keep it: the Colossus stood at Rhodes, the Sphinx column was a Naxian dedication, the oracle oak grew at Dodona
    const place = kind === "colossus" ? "Rhodes" : kind === "sphinx" ? "Naxos" : kind === "oak" ? "Dodona" : isle;
    L.name = `${landmarkTitle(kind, L.ruined, xs => xs[Math.floor(ihash(rx, rz, s + 8) * xs.length)])}, ${place}`;
    L.beacon = [L.x + off * c0 - side * s0, L.y + up[kind], L.z + off * s0 + side * c0];
  }

  // which tradition each region of sea belongs to: set from the decoded state when the region first comes into view
  private cultures = new Map<number, Culture>();
  cultureAt(rx: number, rz: number): Culture { return this.cultures.get(rx * 100003 + rz) ?? "greek"; }
  hasCulture(rx: number, rz: number): boolean { return this.cultures.has(rx * 100003 + rz); }
  setCulture(rx: number, rz: number, c: Culture) {
    const k = rx * 100003 + rz;
    if (this.cultures.get(k) === c) return;
    this.cultures.set(k, c);
    const L = this.marks.get(k);
    if (L) this.dress(L, rx, rz, c);
  }
  /** Claim every unassigned region within r of (x, z) for culture c. */
  claimRegions(x: number, z: number, r: number, c: Culture) {
    for (let rz = Math.floor((z - r) / REGION); rz <= Math.floor((z + r) / REGION); rz++)
      for (let rx = Math.floor((x - r) / REGION); rx <= Math.floor((x + r) / REGION); rx++)
        if (!this.hasCulture(rx, rz)) this.setCulture(rx, rz, c);
  }

  /** Every landmark whose centre is within r of (x, z). */
  landmarksNear(x: number, z: number, r: number): Landmark[] {
    const out: Landmark[] = [];
    for (let rz = Math.floor((z - r) / REGION); rz <= Math.floor((z + r) / REGION); rz++)
      for (let rx = Math.floor((x - r) / REGION); rx <= Math.floor((x + r) / REGION); rx++) {
        const L = this.landmarkAt(rx, rz);
        if (L && Math.hypot(L.x - x, L.z - z) <= r) out.push(L);
      }
    return out;
  }

  /** Whether (x, z) is on a landmark's ground (no trees or grass there). */
  nearLandmark(x: number, z: number, pad: number): boolean {
    if (this.spec.landmarks <= 0) return false;
    const L = this.landmarkAt(Math.floor(x / REGION), Math.floor(z / REGION));
    return !!L && Math.hypot(x - L.x, z - L.z) < L.r1 + pad;
  }

  /** Nearest open water to (x, z): a spot whose surroundings (12 units) are sea too. For the ship. */
  spawnSea(x = 0, z = 0, clear = 12): { x: number; z: number } | null {
    const wet = (px: number, pz: number) => this.height(px, pz) <= this.waterY - 1.6;   // deep enough for a keel
    for (let r = 0; r <= 300; r += 6) {
      const n = Math.max(1, Math.round(r / 3));
      for (let k = 0; k < n; k++) {
        const a = (k / n) * Math.PI * 2, px = x + Math.cos(a) * r, pz = z + Math.sin(a) * r;
        if (!wet(px, pz)) continue;
        let open = true;
        for (let q = 0; q < 8 && open; q++) open = wet(px + Math.cos(q * 0.785) * clear, pz + Math.sin(q * 0.785) * clear);
        if (open) return { x: px, z: pz };
      }
    }
    return null;
  }

  private baseHeight(x: number, z: number): number {
    const t = this.spec.terrain;
    const e = (this.raw(x, z) - this.lo) / (this.hi - this.lo);
    let h = e > 0 ? t.height * Math.pow(e, 1.3) : Math.max(-8, e * 12);
    if (t.terrace > 0 && h > 0) {
      const step = Math.max(2, t.height / 5), k = h / step, f = Math.floor(k);
      h += ((f + smooth(0.7, 1, k - f)) * step - h) * t.terrace;
    }
    return h;
  }

  /** Top of the voxel column whose block spans [ix, ix+1] x [iz, iz+1]. */
  column(ix: number, iz: number): number { return Math.round(this.height(ix + 0.5, iz + 0.5)); }

  /** Height the explorer and camera stand on (ground or water surface). */
  surface(x: number, z: number): number {
    const g = this.voxel ? this.column(Math.floor(x), Math.floor(z)) : this.height(x, z);
    return Math.max(g, this.waterY);
  }

  /** Nearest dry spot to (x, z), searched in rings out to 240 units. */
  spawn(x = 0, z = 0): { x: number; z: number } {
    for (let r = 0; r <= 240; r += 6) {
      const n = Math.max(1, Math.round(r / 3));
      for (let k = 0; k < n; k++) {
        const a = (k / n) * Math.PI * 2, px = x + Math.cos(a) * r, pz = z + Math.sin(a) * r;
        if (this.surface(px, pz) >= 1.5) return { x: px, z: pz };
      }
    }
    return { x, z };
  }

  groundColor(h: number, slope: number, jitter: number): RGB {
    const p = this.pal, t = this.spec.terrain, style = this.spec.style;
    const u = Math.max(0, h) / Math.max(2, t.height);
    let c: RGB = u < 0.5 ? mix(p.low, p.high, u / 0.5) : mix(p.high, p.peak, smooth(0.62, 0.92, u));
    if (t.water > 0.02) {
      // shoreline in bands, blended rather than cut: seabed, dark wet sand at the waterline, dry sand, then the land
      const sand = mix(p.low, SAND, 0.55);
      const wetSand = mul(mix(sand, p.water, 0.18), 0.72);
      const seabed = mul(mix(p.low, p.water, 0.35), 0.75);
      c = mix(sand, c, smooth(0.75, 1.5, h));
      c = mix(wetSand, c, smooth(-0.05, 0.35, h));
      c = mix(seabed, c, smooth(-0.6, -0.2, h));
    } else if (h < -0.3) c = mul(mix(p.low, p.water, 0.35), 0.75);
    // steep ground shows rock, with faint horizontal layers like a sea cliff
    const steep = smooth(0.9, 1.6, slope);
    const strata = 0.9 + 0.1 * Math.sin(h * 3.3 + jitter * 0.8);
    c = mix(c, mul(mix(p.high, ROCK, 0.6), strata), steep * 0.8);
    c = mul(c, 0.95 + 0.1 * jitter);
    if (style === "dream") c = mix(c, [1, 1, 1], 0.12);
    if (style === "neon") c = mix(mul(c, 0.12), p.accent, 0.05);
    return c;
  }

  colors(mood: ChunkMood = NEUTRAL) {
    const p = this.pal, neon = this.spec.style === "neon";
    const wilt = 0.55 * Math.max(0, -clamp(mood.v, -1, 1)), lush = 0.15 * Math.max(0, clamp(mood.v, -1, 1));
    let foliage = this.spec.style === "dream" ? mix(p.foliage, [1, 1, 1], 0.12) : p.foliage;
    foliage = mix(mix(foliage, WILT, wilt), [0.2, 0.5, 0.16], lush);
    const k = neon ? 0.35 : 1;
    return {
      foliage: mul(foliage, k), pine: mul(mix(foliage, [0.08, 0.22, 0.13], 0.4), k), palmLeaf: mul(mix([0.35, 0.6, 0.25], foliage, 0.2), k),
      crystal: mix(p.accent, [1, 1, 1], 0.2), cap: p.accent, flowers: [p.accent, [1, 0.85, 0.3], [1, 0.6, 0.75], [0.96, 0.96, 0.96]] as RGB[],
    };
  }
}

// ---------------------------------------------------------------- mesh builder
type V3 = [number, number, number];
class MB {
  p: number[] = []; n: number[] = []; c: number[] = []; e: number[] = []; i: number[] = []; u: number[] = [];
  /** Collision circles of solid features (x, z, r). */
  solids: number[] = [];
  private vert(x: number, y: number, z: number, nx: number, ny: number, nz: number, lin: RGB, kind: number, ground: number, u = 0, v = 0) {
    this.p.push(x, y, z); this.n.push(nx, ny, nz); this.c.push(lin[0], lin[1], lin[2]); this.e.push(kind, Math.max(0, y - ground)); this.u.push(u, v);
  }
  /** A textured, double-sided square card (leaf clusters) centred on c, spanned by unit vectors a and b; its normal
   * points away from `from` (the crown centre) so light wraps around the crown. */
  card(c: V3, a: V3, b: V3, half: number, from: V3, col: RGB, kind: number, ground: number) {
    const L: RGB = [toLin(col[0]), toLin(col[1]), toLin(col[2])], base = this.p.length / 3;
    const nx = c[0] - from[0], ny = c[1] - from[1] + 0.35, nz = c[2] - from[2], nl = Math.hypot(nx, ny, nz) || 1;
    const corners: [number, number][] = [[-1, -1], [1, -1], [1, 1], [-1, 1]];
    for (const [s, t] of corners) {
      this.vert(c[0] + (a[0] * s + b[0] * t) * half, c[1] + (a[1] * s + b[1] * t) * half, c[2] + (a[2] * s + b[2] * t) * half,
        nx / nl, ny / nl, nz / nl, L, kind, ground, (s + 1) / 2, (t + 1) / 2);
    }
    this.i.push(base, base + 1, base + 2, base, base + 2, base + 3);
  }
  quad(v: V3[], nrm: V3, col: RGB, kind: number, ground: number) {
    const L: RGB = [toLin(col[0]), toLin(col[1]), toLin(col[2])], b = this.p.length / 3;
    for (const q of v) this.vert(q[0], q[1], q[2], nrm[0], nrm[1], nrm[2], L, kind, ground);
    this.i.push(b, b + 1, b + 2, b, b + 2, b + 3);
  }
  /** A triangle with a normal per vertex, or the face normal (oriented away from `out`) when `nrm` is null. */
  tri(a: V3, b: V3, c: V3, nrm: [V3, V3, V3] | null, col: RGB, kind: number, ground: number, out: V3 | null) {
    const L: RGB = [toLin(col[0]), toLin(col[1]), toLin(col[2])], base = this.p.length / 3;
    let ns = nrm;
    if (!ns) {
      const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2], wx = c[0] - a[0], wy = c[1] - a[1], wz = c[2] - a[2];
      let nx = uy * wz - uz * wy, ny = uz * wx - ux * wz, nz = ux * wy - uy * wx;
      const len = Math.hypot(nx, ny, nz) || 1;
      nx /= len; ny /= len; nz /= len;
      const cx = (a[0] + b[0] + c[0]) / 3, cy = (a[1] + b[1] + c[1]) / 3, cz = (a[2] + b[2] + c[2]) / 3;
      const flip = out ? (cx - out[0]) * nx + (cy - out[1]) * ny + (cz - out[2]) * nz < 0 : ny < 0;
      if (flip) { nx = -nx; ny = -ny; nz = -nz; }
      ns = [[nx, ny, nz], [nx, ny, nz], [nx, ny, nz]];
    }
    [a, b, c].forEach((q, k) => this.vert(q[0], q[1], q[2], ns![k][0], ns![k][1], ns![k][2], L, kind, ground));
    this.i.push(base, base + 1, base + 2);
  }
  box(x0: number, y0: number, z0: number, x1: number, y1: number, z1: number, col: RGB, kind: number, ground: number) {
    this.quad([[x0, y1, z0], [x1, y1, z0], [x1, y1, z1], [x0, y1, z1]], [0, 1, 0], col, kind, ground);
    this.quad([[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]], [1, 0, 0], col, kind, ground);
    this.quad([[x0, y0, z0], [x0, y1, z0], [x0, y1, z1], [x0, y0, z1]], [-1, 0, 0], col, kind, ground);
    this.quad([[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], [0, 0, 1], col, kind, ground);
    this.quad([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0]], [0, 0, -1], col, kind, ground);
  }
  /** Box of half-size (hx, hz), height h, standing on (cx, y0, cz) and turned by rot about the vertical. */
  obox(cx: number, y0: number, cz: number, hx: number, h: number, hz: number, rot: number, col: RGB, kind: number, ground: number) {
    const c = Math.cos(rot), s = Math.sin(rot), y1 = y0 + h;
    const P = (u: number, y: number, w: number): V3 => [cx + u * c - w * s, y, cz + u * s + w * c];
    this.quad([P(-hx, y1, -hz), P(hx, y1, -hz), P(hx, y1, hz), P(-hx, y1, hz)], [0, 1, 0], col, kind, ground);
    this.quad([P(hx, y0, -hz), P(hx, y1, -hz), P(hx, y1, hz), P(hx, y0, hz)], [c, 0, s], col, kind, ground);
    this.quad([P(-hx, y0, -hz), P(-hx, y1, -hz), P(-hx, y1, hz), P(-hx, y0, hz)], [-c, 0, -s], col, kind, ground);
    this.quad([P(-hx, y0, hz), P(hx, y0, hz), P(hx, y1, hz), P(-hx, y1, hz)], [-s, 0, c], col, kind, ground);
    this.quad([P(-hx, y0, -hz), P(hx, y0, -hz), P(hx, y1, -hz), P(-hx, y1, -hz)], [s, 0, -c], col, kind, ground);
  }
  /** Frustum (r1 > 0) or cone (r1 = 0) standing on (x, y, z). */
  cone(x: number, y: number, z: number, r0: number, r1: number, h: number, sides: number, rot: number, col: RGB, kind: number, ground: number, smoothN: boolean) {
    const slope = (r0 - r1) / h;
    const nAt = (a: number): V3 => { const l = Math.hypot(1, slope); return [Math.cos(a) / l, slope / l, Math.sin(a) / l]; };
    for (let k = 0; k < sides; k++) {
      const a0 = rot + (k / sides) * Math.PI * 2, a1 = rot + ((k + 1) / sides) * Math.PI * 2, am = (a0 + a1) / 2;
      const b0: V3 = [x + Math.cos(a0) * r0, y, z + Math.sin(a0) * r0], b1: V3 = [x + Math.cos(a1) * r0, y, z + Math.sin(a1) * r0];
      const n0 = smoothN ? nAt(a0) : nAt(am), n1 = smoothN ? nAt(a1) : nAt(am);
      if (r1 <= 1e-3) {
        this.tri(b0, b1, [x, y + h, z], [n0, n1, smoothN ? [0, 1, 0] : nAt(am)], col, kind, ground, null);
      } else {
        const t0: V3 = [x + Math.cos(a0) * r1, y + h, z + Math.sin(a0) * r1], t1: V3 = [x + Math.cos(a1) * r1, y + h, z + Math.sin(a1) * r1];
        this.tri(b0, b1, t1, [n0, n1, n1], col, kind, ground, null);
        this.tri(b0, t1, t0, [n0, n1, n0], col, kind, ground, null);
        this.tri(t0, t1, [x, y + h, z], [[0, 1, 0], [0, 1, 0], [0, 1, 0]], col, kind, ground, null);
      }
    }
  }
  /** Ellipsoid from a once-subdivided octahedron with a seeded wobble; faceted unless smoothN. */
  blob(x: number, y: number, z: number, rx: number, ry: number, rz: number, col: RGB, kind: number, ground: number, smoothN: boolean, seed: number, fine = false) {
    for (const [a, b, c] of fine ? BLOB2 : BLOB) {
      const P = (d: V3): V3 => {
        const w = 1 + 0.16 * (ihash(Math.round(d[0] * 1000), Math.round(d[1] * 1000) + Math.round(d[2] * 1000) * 7, seed) - 0.5);
        return [x + d[0] * rx * w, y + d[1] * ry * w, z + d[2] * rz * w];
      };
      this.tri(P(a), P(b), P(c), smoothN ? [a, b, c] : null, col, kind, ground, [x, y, z]);
    }
  }
  finish(features: number): ChunkGeometry {
    const nv = this.p.length / 3, I = this.i, solid: number[] = [], leaf: number[] = [];
    for (let k = 0; k < I.length; k += 3) (this.e[I[k] * 2] === 6 ? leaf : solid).push(I[k], I[k + 1], I[k + 2]);
    const order = solid.concat(leaf);
    return {
      position: Float32Array.from(this.p), normal: Float32Array.from(this.n), color: Float32Array.from(this.c), extra: Float32Array.from(this.e),
      uv: Float32Array.from(this.u), index: nv > 65535 ? Uint32Array.from(order) : Uint16Array.from(order), features, cutout: solid.length,
      solids: Float32Array.from(this.solids),
    };
  }
}

const BLOB: [V3, V3, V3][] = (() => {
  const O: V3[] = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
  const F = [[0, 2, 4], [4, 2, 1], [1, 2, 5], [5, 2, 0], [4, 3, 0], [1, 3, 4], [5, 3, 1], [0, 3, 5]];
  const nm = (a: V3, b: V3): V3 => { const m: V3 = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2]; const l = Math.hypot(...m); return [m[0] / l, m[1] / l, m[2] / l]; };
  const out: [V3, V3, V3][] = [];
  for (const [i, j, k] of F) {
    const a = O[i], b = O[j], c = O[k], ab = nm(a, b), bc = nm(b, c), ca = nm(c, a);
    out.push([a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]);
  }
  return out;
})();

const BLOB2: [V3, V3, V3][] = (() => {     // one more subdivision (128 faces) for rounder crowns
  const nm = (a: V3, b: V3): V3 => { const m: V3 = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2]; const l = Math.hypot(...m); return [m[0] / l, m[1] / l, m[2] / l]; };
  const out: [V3, V3, V3][] = [];
  for (const [a, b, c] of BLOB) { const ab = nm(a, b), bc = nm(b, c), ca = nm(c, a); out.push([a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]); }
  return out;
})();

// ---------------------------------------------------------------- chunks
/** Decoded state when a chunk is first generated: valence and arousal in [-1, 1]. The land itself is the same for
 * any state (so chunk borders always meet); what grows on it is not. */
export type ChunkMood = { v: number; a: number; culture?: Culture };
export const NEUTRAL: ChunkMood = { v: 0, a: 0 };

/** How the state at generation time scales each feature's frequency. Pleasant: flowers, trees, lanterns; unpleasant:
 * bare rock and ruins; high arousal: crystals, pines and rock. */
export function moodRates(kind: Feature, m: ChunkMood): number {
  const v = clamp(m.v, -1, 1), a = clamp(m.a, -1, 1), pos = Math.max(0, v), neg = Math.max(0, -v), up = Math.max(0, a);
  switch (kind) {
    case "flowers": return 1 + 1.6 * pos - 0.6 * neg;
    case "trees": case "palms": case "mushrooms": return 1 + 0.5 * v;
    case "pines": return 1 + 0.4 * up;
    case "rocks": return 1 + 1.5 * neg + 0.6 * up;
    case "crystals": return 1 + 0.9 * up;
    case "ruins": return 1 + 0.9 * neg;
    case "lanterns": return 1 + pos;
    default: return 1;
  }
}

/** lod 0: full detail (near the explorer); lod 1 (far chunks): no grass blades, coarser crowns, stones and pine cones,
 * half the leaf cards. The ground mesh and every feature's position are the same at both levels, so neighbouring
 * chunks of different detail still meet exactly. */
export function buildChunk(T: Terrain, cx: number, cz: number, mood: ChunkMood = NEUTRAL, lod = 0): ChunkGeometry {
  const mb = new MB();
  if (T.voxel) voxelGround(mb, T, cx, cz);
  else fieldGround(mb, T, cx, cz, T.spec.style === "lowpoly" ? 2 : 1, T.spec.style !== "dream" && T.spec.style !== "natural");
  let features = placeFeatures(mb, T, cx, cz, mood, lod);
  const rgx = Math.floor(cx * CHUNK / REGION), rgz = Math.floor(cz * CHUNK / REGION);
  if (mood.culture) T.setCulture(rgx, rgz, mood.culture);
  const L = T.spec.landmarks > 0 ? T.landmarkAt(rgx, rgz) : null;
  if (L && Math.floor(L.x / CHUNK) === cx && Math.floor(L.z / CHUNK) === cz) { buildLandmark(mb, T, L); features++; }
  if (T.spec.style === "natural" && lod === 0) features += grass(mb, T, cx, cz, mood);
  return mb.finish(features);
}

const WITHERED: RGB = [0.52, 0.45, 0.3];
/** Grass blades (one tapered triangle each) on gentle, dry, not-too-high ground. Denser and greener in calm or
 * pleasant states, sparse and straw-coloured in unpleasant ones. Returns the number of tufts (25 blades each). */
function grass(mb: MB, T: Terrain, cx: number, cz: number, m: ChunkMood): number {
  const s = T.spec.seed + 77, H = Math.max(2, T.spec.terrain.height), v = clamp(m.v, -1, 1), a = clamp(m.a, -1, 1);
  const per = 2.4 * (0.6 + 0.4 * (v + 1) / 2);                       // blades per square unit
  const n = Math.round(CHUNK * CHUNK * per), x0 = cx * CHUNK, z0 = cz * CHUNK;
  const leaf = T.colors().foliage;
  const green = mix(leaf, [0.36, 0.55, 0.2], 0.45), dry = mix(green, WITHERED, clamp(0.25 + 0.6 * Math.max(0, -v), 0, 0.85));
  const tall = 0.55 + 0.35 * (1 - Math.abs(a));
  let made = 0;
  for (let k = 0; k < n; k++) {
    const gx = x0 + ihash(cx * 7919 + k, cz, s) * CHUNK, gz = z0 + ihash(cx, cz * 7919 + k, s + 1) * CHUNK;
    const y = T.height(gx, gz);
    if (y < 0.9 || y / H > 0.62 || T.nearLandmark(gx, gz, -2)) continue;
    const e = 0.5, sl = Math.hypot(T.height(gx + e, gz) - T.height(gx - e, gz), T.height(gx, gz + e) - T.height(gx, gz - e)) / (2 * e);
    if (sl > 0.75) continue;
    const r = ihash(k, cx - cz, s + 2), th = r * Math.PI, h = tall * (0.55 + 0.8 * ihash(k, cz + cx, s + 3)), w = 0.07 + 0.05 * r;
    const lean = (ihash(k, cx, s + 4) - 0.5) * 0.5 * h, dx = Math.cos(th) * w, dz = Math.sin(th) * w;
    const col = mix(green, dry, ihash(k, cz, s + 5) * 0.8);
    mb.tri([gx - dx, y - 0.05, gz - dz], [gx + dx, y - 0.05, gz + dz], [gx + lean * Math.sin(th), y + h, gz - lean * Math.cos(th)],
      [[0, 1, 0], [0, 1, 0], [0, 1, 0]], col, KIND.grass, y - 0.05, null);
    made++;
  }
  return Math.round(made / 25);
}

function voxelGround(mb: MB, T: Terrain, cx: number, cz: number) {
  const W = CHUNK + 2, x0 = cx * CHUNK, z0 = cz * CHUNK, s = T.spec.seed;
  const H = new Int32Array(W * W);
  for (let j = 0; j < W; j++) for (let i = 0; i < W; i++) H[j * W + i] = T.column(x0 + i - 1, z0 + j - 1);
  for (let j = 1; j <= CHUNK; j++) for (let i = 1; i <= CHUNK; i++) {
    const h = H[j * W + i], x = x0 + i - 1, z = z0 + j - 1;
    const nb: [number, V3][] = [[H[j * W + i + 1], [1, 0, 0]], [H[j * W + i - 1], [-1, 0, 0]], [H[(j + 1) * W + i], [0, 0, 1]], [H[(j - 1) * W + i], [0, 0, -1]]];
    let slope = 0;
    for (const [hn] of nb) slope = Math.max(slope, Math.abs(h - hn));
    const top = T.groundColor(h, slope / 2, ihash(x, z, s));
    mb.quad([[x, h, z], [x + 1, h, z], [x + 1, h, z + 1], [x, h, z + 1]], [0, 1, 0], top, KIND.ground, h);
    const sandy = h < 1 || h / Math.max(2, T.spec.terrain.height) > 0.8;
    for (const [hn, d] of nb) {
      for (let y = hn; y < h; y++) {
        const depth = h - 1 - y;
        const col = sandy ? mul(top, 0.92) : depth === 0 ? mix(top, DIRT, 0.45) : depth < 4 ? mix(DIRT, top, 0.1) : mix(ROCK, top, 0.15);
        const xa = d[0] === 1 ? x + 1 : x, za = d[2] === 1 ? z + 1 : z;
        const v: V3[] = d[0] !== 0
          ? [[xa, y, z], [xa, y + 1, z], [xa, y + 1, z + 1], [xa, y, z + 1]]
          : [[x, y, za], [x + 1, y, za], [x + 1, y + 1, za], [x, y + 1, za]];
        mb.quad(v, d, col, KIND.ground, h);
      }
    }
  }
}

function fieldGround(mb: MB, T: Terrain, cx: number, cz: number, step: number, flat: boolean) {
  const n = CHUNK / step, x0 = cx * CHUNK, z0 = cz * CHUNK, s = T.spec.seed, lowpoly = step > 1;
  const P: V3[] = [];
  for (let j = 0; j <= n; j++) for (let i = 0; i <= n; i++) {
    const gx = x0 / step + i, gz = z0 / step + j;     // global vertex index: jitter agrees across chunk borders
    const jx = lowpoly ? (ihash(gx, gz, s + 5) - 0.5) * 0.7 * step : 0, jz = lowpoly ? (ihash(gx, gz, s + 6) - 0.5) * 0.7 * step : 0;
    const x = gx * step + jx, z = gz * step + jz;
    P.push([x, Math.max(-8, T.height(x, z)), z]);
  }
  const at = (i: number, j: number) => P[j * (n + 1) + i];
  if (!flat) {
    const base = mb.p.length / 3;
    for (const q of P) {
      const e = 0.5, hx = T.height(q[0] + e, q[2]) - T.height(q[0] - e, q[2]), hz = T.height(q[0], q[2] + e) - T.height(q[0], q[2] - e);
      const l = Math.hypot(hx, 1, hz);
      const col = T.groundColor(q[1], Math.hypot(hx, hz), ihash(Math.round(q[0]), Math.round(q[2]), s));
      const L: RGB = [toLin(col[0]), toLin(col[1]), toLin(col[2])];
      mb.p.push(q[0], q[1], q[2]); mb.n.push(-hx / l, 1 / l, -hz / l); mb.c.push(L[0], L[1], L[2]); mb.e.push(KIND.ground, 0); mb.u.push(0, 0);
    }
    // the natural sea is opaque: sea floor that lies wholly under it is never seen, so it isn't built (in a sea
    // world that is most of the ground; its triangles were shaded every frame and then hidden by the water)
    const floor = T.spec.style === "natural" ? T.waterY - 0.6 : -Infinity;
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
      const a = base + j * (n + 1) + i, b = a + 1, d = a + n + 1, c = d + 1;
      if (Math.max(P[a - base][1], P[b - base][1], P[c - base][1], P[d - base][1]) < floor) continue;
      mb.i.push(a, d, c, a, c, b);
    }
    return;
  }
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    const a = at(i, j), b = at(i + 1, j), c = at(i + 1, j + 1), d = at(i, j + 1);
    const flipDiag = ihash(x0 + i, z0 + j, s + 9) < 0.5;
    const tris: [V3, V3, V3][] = flipDiag ? [[a, d, c], [a, c, b]] : [[a, d, b], [b, d, c]];
    tris.forEach(([p, q, r], k) => {
      const ux = q[0] - p[0], uy = q[1] - p[1], uz = q[2] - p[2], wx = r[0] - p[0], wy = r[1] - p[1], wz = r[2] - p[2];
      const ny = Math.abs(uz * wx - ux * wz), len = Math.hypot(uy * wz - uz * wy, ny, ux * wy - uy * wx) || 1;
      const slope = Math.sqrt(Math.max(0, 1 - (ny / len) ** 2)) / Math.max(0.05, ny / len);
      const col = T.groundColor((p[1] + q[1] + r[1]) / 3, slope, ihash(x0 + i * 2 + k, z0 + j, s + 3));
      mb.tri(p, q, r, null, col, KIND.ground, Math.min(p[1], q[1], r[1]), null);
    });
  }
}

const G = 3;   // feature cell size; CHUNK is a multiple of it
function placeFeatures(mb: MB, T: Terrain, cx: number, cz: number, mood: ChunkMood, lod = 0): number {
  const spec = T.spec, s = spec.seed, feats = spec.features.filter(f => f.density > 0);
  if (!feats.length) return 0;
  const rates = feats.map(f => BASE_RATE[f.kind] * f.density * Math.max(0, moodRates(f.kind, mood)));
  const total = rates.reduce((x, y) => x + y, 0), k = total > 0.85 ? 0.85 / total : 1;
  const C = T.colors(mood), n = CHUNK / G;
  let count = 0;
  for (let gj = 0; gj < n; gj++) for (let gi = 0; gi < n; gi++) {
    const gx = cx * n + gi, gz = cz * n + gj;
    let r = ihash(gx, gz, s + 101);
    let kind: Feature | null = null;
    for (let f = 0; f < feats.length; f++) { const w = rates[f] * k; if (r < w) { kind = feats[f].kind; break; } r -= w; }
    if (!kind) continue;
    const u1 = ihash(gx, gz, s + 202), u2 = ihash(gx, gz, s + 303), size = ihash(gx, gz, s + 404), r2 = ihash(gx, gz, s + 505);
    let x: number, z: number, y: number;
    if (T.voxel) { x = gx * G + Math.floor(u1 * G); z = gz * G + Math.floor(u2 * G); y = T.column(x, z); }
    else { x = gx * G + u1 * G; z = gz * G + u2 * G; y = T.height(x, z); }
    if (y < (T.voxel ? 1 : 0.6) || T.nearLandmark(x, z, 1.5)) continue;
    const u = y / Math.max(2, spec.terrain.height);
    if (u > 0.8 && !HIGH_OK.includes(kind)) continue;
    if (kind === "palms" && y > 4 + 0.15 * spec.terrain.height) continue;
    if (!T.voxel) {
      const e = 0.6, sl = Math.hypot(T.height(x + e, z) - T.height(x - e, z), T.height(x, z + e) - T.height(x, z - e)) / (2 * e);
      if (sl > 1.1 && kind !== "rocks" && kind !== "crystals") continue;
    }
    const cr = SOLID_R[kind];   // what a walker bumps into: trunks, stones, ruins (not flowers, grass or lanterns)
    if (cr) mb.solids.push(T.voxel ? x + 0.5 : x, T.voxel ? z + 0.5 : z, cr * (0.8 + 0.5 * size));
    if (T.voxel) voxelFeature(mb, kind, x, y, z, size, r2, C, s + gx * 31 + gz);
    else if (spec.style === "natural") naturalFeature(mb, kind, x, y, z, size, r2, C, s + gx * 31 + gz, lod);
    else smoothFeature(mb, kind, x, y, z, size, r2, C, spec.style === "dream", s + gx * 31 + gz);
    count++;
  }
  return count;
}

type Cols = ReturnType<Terrain["colors"]>;
function voxelFeature(mb: MB, kind: Feature, x: number, y: number, z: number, s: number, r2: number, C: Cols, seed: number) {
  const K = KIND;
  switch (kind) {
    case "trees": {
      const th = 3 + Math.floor(s * 3);
      mb.box(x, y, z, x + 1, y + th, z + 1, TRUNK, K.ground, y);
      mb.box(x - 1, y + th - 1, z - 1, x + 2, y + th + 2, z + 2, C.foliage, K.sway, y);
      mb.box(x, y + th + 2, z, x + 1, y + th + 3, z + 1, C.foliage, K.sway, y);
      break;
    }
    case "pines": {
      const th = 2 + Math.floor(s * 2);
      mb.box(x, y, z, x + 1, y + th, z + 1, TRUNK, K.ground, y);
      mb.box(x - 1, y + th, z - 1, x + 2, y + th + 2, z + 2, C.pine, K.sway, y);
      mb.box(x, y + th + 2, z, x + 1, y + th + 4, z + 1, C.pine, K.sway, y);
      break;
    }
    case "palms": {
      const th = 4 + Math.floor(s * 2);
      mb.box(x, y, z, x + 1, y + th, z + 1, PALMWOOD, K.ground, y);
      mb.box(x - 2, y + th, z, x + 3, y + th + 0.5, z + 1, C.palmLeaf, K.sway, y);
      mb.box(x, y + th + 0.02, z - 2, x + 1, y + th + 0.52, z + 3, C.palmLeaf, K.sway, y);
      break;
    }
    case "crystals":
      mb.box(x + 0.2, y, z + 0.2, x + 0.8, y + 2 + 3 * s, z + 0.8, C.crystal, K.glow, y);
      mb.box(x - 0.3, y, z + 0.5, x + 0.1, y + 1.2 + s, z + 0.9, C.crystal, K.glow, y);
      break;
    case "ruins":
      if (r2 > 0.5) {
        mb.box(x, y - 3, z, x + 1, y + 3, z + 1, STONE, K.ground, y);
        mb.box(x + 3, y - 3, z, x + 4, y + 3, z + 1, STONE, K.ground, y);
        mb.box(x, y + 3, z, x + 4, y + 4, z + 1, STONE, K.ground, y);
      } else mb.box(x, y - 1, z, x + 1, y + 2 + Math.floor(s * 3), z + 1, STONE, K.ground, y);
      break;
    case "mushrooms": {
      const sh = 1 + s;
      mb.box(x + 0.35, y, z + 0.35, x + 0.65, y + sh, z + 0.65, STEM, K.plain, y);
      mb.box(x - 0.4, y + sh, z - 0.4, x + 1.4, y + sh + 0.6, z + 1.4, r2 > 0.5 ? C.cap : [0.85, 0.2, 0.2], K.bloom, y);
      break;
    }
    case "flowers":
      for (let k = 0; k < 3; k++) {
        const fx = x + 0.15 + ihash(seed, k, 1) * 0.6, fz = z + 0.15 + ihash(seed, k, 2) * 0.6, col = C.flowers[Math.floor(ihash(seed, k, 3) * 4)];
        mb.box(fx - 0.04, y, fz - 0.04, fx + 0.04, y + 0.45, fz + 0.04, [0.3, 0.55, 0.25], K.bloom, y);
        mb.box(fx - 0.13, y + 0.45, fz - 0.13, fx + 0.13, y + 0.71, fz + 0.13, col, K.bloom, y);
      }
      break;
    case "lanterns":
      mb.box(x + 0.42, y, z + 0.42, x + 0.58, y + 2.2, z + 0.58, DARK, K.plain, y);
      mb.box(x + 0.25, y + 2.2, z + 0.25, x + 0.75, y + 2.8, z + 0.75, LIGHT, K.glow, y);
      mb.box(x + 0.2, y + 2.8, z + 0.2, x + 0.8, y + 2.9, z + 0.8, DARK, K.plain, y);
      break;
    case "rocks":
      mb.box(x, y, z, x + 1, y + 1, z + 1, STONE, K.ground, y);
      if (r2 > 0.6) mb.box(x + 1, y - 1, z, x + 2, y + 1, z + 1, STONE, K.ground, y);
      break;
    case "cacti": {
      const th = 3 + Math.floor(s * 2);
      mb.box(x, y, z, x + 1, y + th, z + 1, CACTUS, K.ground, y);
      if (r2 > 0.4) {
        mb.box(x + 1, y + 1.5, z + 0.25, x + 1.6, y + 2, z + 0.75, CACTUS, K.plain, y);
        mb.box(x + 1.1, y + 2, z + 0.25, x + 1.6, y + 3.2, z + 0.75, CACTUS, K.plain, y);
      }
      break;
    }
  }
}

function smoothFeature(mb: MB, kind: Feature, x: number, y: number, z: number, s: number, r2: number, C: Cols, sm: boolean, seed: number) {
  const K = KIND, sc = 0.8 + 0.5 * s, rot = r2 * Math.PI * 2;
  switch (kind) {
    case "trees":
      mb.cone(x, y - 0.5, z, 0.28 * sc, 0.2 * sc, 3.1 * sc, 6, rot, TRUNK, K.plain, y, sm);
      mb.blob(x, y + 3 * sc, z, 1.5 * sc, 1.3 * sc, 1.5 * sc, C.foliage, K.sway, y, sm, seed);
      break;
    case "pines":
      mb.cone(x, y - 0.5, z, 0.22 * sc, 0.18 * sc, 1.5 * sc, 5, rot, TRUNK, K.plain, y, sm);
      for (let k = 0; k < 3; k++) mb.cone(x, y + (0.8 + 1.1 * k) * sc, z, (1.6 - 0.4 * k) * sc, 0, 1.8 * sc, 7, rot + k, C.pine, K.sway, y, sm);
      break;
    case "palms":
      mb.cone(x, y - 0.5, z, 0.25 * sc, 0.17 * sc, 5 * sc, 6, rot, PALMWOOD, K.plain, y, sm);
      mb.cone(x, y + 4.3 * sc, z, 2.4 * sc, 0, 0.7 * sc, 7, rot, C.palmLeaf, K.sway, y, sm);
      break;
    case "crystals":
      for (let k = 0; k < 3; k++) {
        const a = rot + k * 2.1, d = k === 0 ? 0 : 0.45 * sc;
        mb.cone(x + Math.cos(a) * d, y - 0.4, z + Math.sin(a) * d, (0.38 - 0.08 * k) * sc, 0, (2.6 - 0.6 * k) * sc, 5, a, C.crystal, K.glow, y, false);
      }
      break;
    case "ruins":
      if (r2 > 0.5) {
        mb.box(x - 0.5, y - 3, z - 0.5, x + 0.5, y + 3, z + 0.5, STONE, K.plain, y);
        mb.box(x + 2.5, y - 3, z - 0.5, x + 3.5, y + 3, z + 0.5, STONE, K.plain, y);
        mb.box(x - 0.6, y + 3, z - 0.6, x + 3.6, y + 3.8, z + 0.6, STONE, K.plain, y);
      } else mb.box(x - 0.5, y - 1.5, z - 0.5, x + 0.5, y + 1.5 + 2.5 * s, z + 0.5, STONE, K.plain, y);
      break;
    case "mushrooms":
      mb.cone(x, y - 0.3, z, 0.22 * sc, 0.18 * sc, 1.6 * sc, 6, rot, STEM, K.plain, y, sm);
      mb.blob(x, y + 1.3 * sc, z, 0.9 * sc, 0.45 * sc, 0.9 * sc, r2 > 0.5 ? C.cap : [0.85, 0.2, 0.2], K.bloom, y, sm, seed);
      break;
    case "flowers":
      for (let k = 0; k < 3; k++) {
        const fx = x + (ihash(seed, k, 1) - 0.5) * 1.6, fz = z + (ihash(seed, k, 2) - 0.5) * 1.6, col = C.flowers[Math.floor(ihash(seed, k, 3) * 4)];
        mb.box(fx - 0.04, y - 0.3, fz - 0.04, fx + 0.04, y + 0.5, fz + 0.04, [0.3, 0.55, 0.25], K.bloom, y);
        mb.blob(fx, y + 0.58, fz, 0.17, 0.12, 0.17, col, K.bloom, y, sm, seed + k);
      }
      break;
    case "lanterns":
      mb.box(x - 0.08, y - 0.4, z - 0.08, x + 0.08, y + 2.2, z + 0.08, DARK, K.plain, y);
      mb.blob(x, y + 2.45, z, 0.32, 0.38, 0.32, LIGHT, K.glow, y, sm, seed);
      break;
    case "rocks":
      mb.blob(x, y + 0.1, z, 0.9 * sc, 0.6 * sc, 0.75 * sc, STONE, K.plain, y, sm, seed);
      break;
    case "cacti":
      mb.cone(x, y - 0.4, z, 0.32, 0.28, 2.8 * sc, 7, rot, CACTUS, K.plain, y, sm);
      if (r2 > 0.4) {
        mb.box(x + 0.2, y + 1.3, z - 0.15, x + 0.8, y + 1.6, z + 0.15, CACTUS, K.plain, y);
        mb.box(x + 0.55, y + 1.3, z - 0.15, x + 0.85, y + 2.4, z + 0.15, CACTUS, K.plain, y);
      }
      break;
  }
}

/** Natural style: bark-textured trunks, crowns of leaf cards around a dark inner volume, textured stones. */
function naturalFeature(mb: MB, kind: Feature, x: number, y: number, z: number, s: number, r2: number, C: Cols, seed: number, lod = 0) {
  const K = KIND, sc = 0.85 + 0.6 * s, rot = r2 * Math.PI * 2, fine = lod === 0;
  const vary = (c: RGB, k: number): RGB => mul(c, 0.82 + 0.3 * ihash(seed, k, 9));
  const crown = (cx: number, cy: number, cz: number, r: number, col: RGB, n: number, k0: number) => {
    mb.blob(cx, cy, cz, r * 0.72, r * 0.6, r * 0.72, mul(col, 0.7), K.sway, y, true, seed + k0, fine);
    const cards = fine ? n : Math.ceil(n / 2);
    for (let k = 0; k < cards; k++) {
      const u = ihash(seed, k0 * 31 + k, 11) * 2 - 1, ph = ihash(seed, k0 * 31 + k, 12) * Math.PI * 2, q = Math.sqrt(1 - u * u);
      const dir: V3 = [q * Math.cos(ph), u * 0.8, q * Math.sin(ph)];
      const at: V3 = [cx + dir[0] * r * 0.62, cy + dir[1] * r * 0.62, cz + dir[2] * r * 0.62];
      const t = ihash(seed, k0 * 31 + k, 13) * Math.PI;
      const a: V3 = [Math.cos(t), 0.25 * Math.sin(t * 2), Math.sin(t)];
      const al = Math.hypot(...a);
      const A: V3 = [a[0] / al, a[1] / al, a[2] / al];
      const B0: V3 = [dir[1] * A[2] - dir[2] * A[1], dir[2] * A[0] - dir[0] * A[2], dir[0] * A[1] - dir[1] * A[0]];
      const bl = Math.hypot(...B0) || 1;
      mb.card(at, A, [B0[0] / bl, B0[1] / bl, B0[2] / bl], r * (0.55 + 0.25 * ihash(seed, k, 14)), [cx, cy, cz], vary(col, k), K.leaf, y);
    }
  };
  switch (kind) {
    case "trees": {
      const th = 3.4 * sc;
      mb.cone(x, y - 0.6, z, 0.34 * sc, 0.14 * sc, th + 0.6, 9, rot, vary(TRUNK, 0), K.bark, y, true);
      for (let k = 0; k < 4; k++) {
        const a = rot + k * 2.4, d = k === 0 ? 0 : (0.75 + 0.45 * ihash(seed, k, 1)) * sc, hy = th + (k === 0 ? 1.0 : 0.25 + 0.8 * ihash(seed, k, 2)) * sc;
        crown(x + Math.cos(a) * d, y + hy, z + Math.sin(a) * d, (k === 0 ? 1.9 : 1.3 + 0.4 * ihash(seed, k, 3)) * sc, vary(C.foliage, k + 1), k === 0 ? 16 : 10, k);
      }
      break;
    }
    case "pines": {
      mb.cone(x, y - 0.6, z, 0.26 * sc, 0.1 * sc, 2.4 * sc, 8, rot, vary(TRUNK, 0), K.bark, y, true);
      for (let k = 0; k < 6; k++) mb.cone(x, y + (0.9 + 0.85 * k) * sc, z, (2.0 - 0.3 * k) * sc, 0, 1.6 * sc, fine ? 12 : 7, rot + k * 0.7, vary(C.pine, k), K.sway, y, true);
      break;
    }
    case "palms": {
      // a leaning trunk in segments, then drooping fronds made of leaf cards
      let px = x, pz = z, py = y - 0.5;
      const lean = 0.18 + 0.12 * r2, seg = 5, len = 5.2 * sc / seg;
      for (let k = 0; k < seg; k++) {
        mb.cone(px, py, pz, (0.26 - 0.02 * k) * sc, (0.24 - 0.02 * k) * sc, len + 0.05, 8, rot + k, vary(PALMWOOD, k), K.bark, y, true);
        px += Math.cos(rot) * lean * len * (k / seg); pz += Math.sin(rot) * lean * len * (k / seg); py += len;
      }
      const top: V3 = [px, py, pz];
      for (let f = 0; f < 9; f++) {
        const a = rot + f * (2 * Math.PI / 9) + 0.2 * ihash(seed, f, 21);
        for (let k = 1; k <= 3; k++) {
          const d = k * 0.75 * sc, drop = 0.12 * k * k * sc;
          const at: V3 = [px + Math.cos(a) * d, py - drop + 0.2, pz + Math.sin(a) * d];
          const A: V3 = [Math.cos(a), -0.35 * k / 3, Math.sin(a)], al = Math.hypot(...A);
          mb.card(at, [A[0] / al, A[1] / al, A[2] / al], [-Math.sin(a), 0, Math.cos(a)], 0.62 * sc, top, vary(C.palmLeaf, f), K.leaf, y);
        }
      }
      break;
    }
    case "rocks":
      mb.blob(x, y - 0.1, z, 1.1 * sc, 0.7 * sc, 0.9 * sc, vary(STONE, 0), K.stone, y, true, seed, fine);
      if (r2 > 0.45) mb.blob(x + 0.9 * sc, y - 0.2, z + 0.4 * sc, 0.6 * sc, 0.45 * sc, 0.55 * sc, vary(STONE, 1), K.stone, y, true, seed + 1, fine);
      break;
    default:
      smoothFeature(mb, kind, x, y, z, s, r2, C, true, seed);
  }
}

// ---------------------------------------------------------------- landmarks
const MARBLE: RGB = [0.86, 0.84, 0.78], MARBLE_D: RGB = [0.7, 0.67, 0.6], TERRA: RGB = [0.72, 0.36, 0.24], BRONZE: RGB = [0.36, 0.52, 0.45];
const FLAME: RGB = [1, 0.78, 0.42], MEGALITH: RGB = [0.52, 0.5, 0.46], GOLD: RGB = [1, 0.84, 0.45];

/** Temples, lighthouses, stone circles, sea arches, guardian colossi, round shrines and obelisks, built from boxes,
 * columns and blobs. Each keeps a lit flame or crystal (glow) so it reads from afar and at night. */
function buildLandmark(mb: MB, T: Terrain, L: Landmark) {
  const K = KIND, S = L.size, { x, z, y, rot } = L, sd = T.spec.seed + Math.round(L.x * 7 + L.z * 13);
  const r = (k: number) => ihash(sd, k, 77);
  const at = (u: number, w: number): [number, number] => [x + u * Math.cos(rot) - w * Math.sin(rot), z + u * Math.sin(rot) + w * Math.cos(rot)];
  const column = (u: number, w: number, y0: number, h: number, rad: number, col: RGB) => {
    const [px, pz] = at(u, w);
    mb.obox(px, y0, pz, rad * 1.25, rad * 0.5, rad * 1.25, rot, col, K.plain, y);
    mb.cone(px, y0 + rad * 0.5, pz, rad, rad * 0.82, h - rad, 10, 0, col, K.plain, y, true);
    mb.obox(px, y0 + h - rad * 0.1, pz, rad * 1.3, rad * 0.45, rad * 1.3, rot, col, K.plain, y);
  };
  const fallen = (u: number, w: number, len: number, rad: number, a: number) => {
    const [px, pz] = at(u, w);
    mb.obox(px, y - 0.1, pz, len / 2, rad * 1.6, rad, rot + a, MARBLE_D, K.plain, y);
  };
  const flame = (px: number, py: number, pz: number, k: number) => {
    mb.cone(px, py, pz, 0.55 * k, 0.75 * k, 0.6 * k, 8, 0, [0.25, 0.22, 0.2], K.plain, y, false);
    mb.blob(px, py + 0.95 * k, pz, 0.45 * k, 0.7 * k, 0.45 * k, FLAME, K.glow, y, true, sd);
  };
  switch (L.kind) {
    case "temple": {
      const hx = 9.6 * S, hz = 6.4 * S;
      mb.obox(x, y - 2.5, z, hx, 2.7, hz, rot, MARBLE_D, K.plain, y);
      mb.obox(x, y + 0.2, z, hx - 0.5, 0.4, hz - 0.5, rot, MARBLE, K.plain, y);
      mb.obox(x, y + 0.6, z, hx - 1, 0.4, hz - 1, rot, MARBLE, K.plain, y);
      const fl = y + 1, H = 7 * S, rad = 0.55 * S, cols: [number, number][] = [];
      for (let i = 0; i < 6; i++) for (const w of [-1, 1]) cols.push([(-7.5 + 3 * i) * S, w * 4.5 * S]);
      for (const u of [-1, 1]) for (const w of [-1.5, 1.5]) cols.push([u * 7.5 * S, w * S]);
      let k = 0;
      for (const [u, w] of cols) {
        const q = r(k++);
        if (!L.ruined) column(u, w, fl, H, rad, MARBLE);
        else if (q < 0.25) fallen(u + 1.5 * S, w * 1.25, H * 0.6, rad, 0.4 + q * 4);
        else column(u, w, fl, q < 0.6 ? H * (0.25 + q) : H, rad, MARBLE);
      }
      mb.obox(x, fl, z, 4.4 * S, H * 0.92, 2.7 * S, rot, MARBLE_D, K.plain, y);          // the cella
      if (!L.ruined) {
        const top = fl + H + 0.3 * S;
        mb.obox(x, top, z, 8.4 * S, 1.1 * S, 5.4 * S, rot, MARBLE, K.plain, y);
        mb.obox(x, top + 1.1 * S, z, 8.7 * S, 0.35 * S, 5.7 * S, rot, MARBLE_D, K.plain, y);
        const ry = top + 1.45 * S, ph = 2.3 * S, inC: V3 = [x, ry - 1, z];
        const P = (u: number, yy: number, w: number): V3 => { const [px, pz] = at(u, w); return [px, yy, pz]; };
        const U = 8.7 * S, W = 5.7 * S;
        for (const su of [-1, 1]) mb.tri(P(su * U, ry, -W), P(su * U, ry, W), P(su * U, ry + ph, 0), null, MARBLE, K.plain, y, inC);
        for (const sw of [-1, 1]) {
          mb.tri(P(-U, ry, sw * W), P(U, ry, sw * W), P(U, ry + ph, 0), null, TERRA, K.plain, y, inC);
          mb.tri(P(-U, ry, sw * W), P(U, ry + ph, 0), P(-U, ry + ph, 0), null, TERRA, K.plain, y, inC);
        }
      } else {
        for (let i = 0; i < 3; i++) fallen((-6 + 5 * i) * S, (i % 2 ? 7.5 : -7.8) * S, 2.6 * S, 0.5 * S, 1.1 * i);
      }
      const [fx, fz] = at(10.6 * S, 0);
      flame(fx, T.height(fx, fz) - 0.2, fz, 1.2 * S);
      break;
    }
    case "pharos": {
      mb.blob(x, y - 1.2, z, 4.6 * S, 2.6 * S, 4.6 * S, MEGALITH, K.plain, y, true, sd, true);
      let yy = y + 0.6, rad = 2.6 * S;
      for (let k = 0; k < 4; k++) {
        const h = 3.4 * S, r1 = rad - 0.22 * S;
        mb.cone(x, yy, z, rad, r1, h, 12, rot, k % 2 ? TERRA : MARBLE, K.plain, y, true);
        yy += h; rad = r1;
      }
      mb.cone(x, yy, z, rad + 0.7 * S, rad + 0.7 * S, 0.45 * S, 12, rot, MARBLE_D, K.plain, y, false);
      mb.blob(x, yy + 1.4 * S, z, 1.25 * S, 1.2 * S, 1.25 * S, FLAME, K.glow, y, true, sd);
      mb.cone(x, yy + 2.5 * S, z, 1.7 * S, 0, 1.8 * S, 10, rot, [0.25, 0.27, 0.3], K.plain, y, false);
      break;
    }
    case "oak": {   // sanctuary of Zeus at Dodona: the sacred oak, a low enclosure wall, bronze tripod-cauldrons, an altar
      const n = 26;
      for (let k = 0; k < n; k++) {
        if (k === 0 || k === 1) continue;                                   // the gateway
        if (L.ruined && r(k) < 0.25) continue;
        const a = rot + (k / n) * Math.PI * 2, px = x + Math.cos(a) * 8 * S, pz = z + Math.sin(a) * 8 * S;
        mb.obox(px, y - 0.6, pz, 0.45, 1.5, 1.05 * S, a, MARBLE_D, K.plain, y);
      }
      const ox = x - Math.cos(rot) * 2.6 * S, oz = z - Math.sin(rot) * 2.6 * S, OAK: RGB = [0.27, 0.42, 0.2], BARK: RGB = [0.32, 0.25, 0.18];
      mb.cone(ox, y - 0.3, oz, 0.95 * S, 0.6 * S, 6.5 * S, 9, 0, BARK, K.bark, y, true);
      for (let k = 0; k < 6; k++) {
        const a = k * 1.05 + r(20 + k), d = (k ? 2.6 : 0) * S, rr = (k ? 2.6 : 3.4) * S;
        mb.blob(ox + Math.cos(a) * d, y + (6.2 + (k ? r(30 + k) * 1.6 : 1.4)) * S, oz + Math.sin(a) * d, rr, rr * 0.72, rr, OAK, K.plain, y, true, sd + k);
      }
      for (let k = 0; k < 4; k++) {                                           // tripods with cauldrons
        const a = rot + 0.6 + k * (Math.PI / 2), px = x + Math.cos(a) * 5.6 * S, pz = z + Math.sin(a) * 5.6 * S;
        for (let l = 0; l < 3; l++) {
          const b = l * 2.094, lx = px + Math.cos(b) * 0.35, lz = pz + Math.sin(b) * 0.35;
          mb.obox(lx, y, lz, 0.06, 1.4, 0.06, b, BRONZE, K.plain, y);
        }
        mb.blob(px, y + 1.55, pz, 0.55, 0.32, 0.55, BRONZE, K.plain, y, true, sd + 40 + k, false);
      }
      mb.obox(x, y - 0.4, z, 1.3 * S, 1.6, 0.9 * S, rot, MARBLE, K.plain, y);   // the altar, with its fire
      flame(x, y + 1.2, z, 1);
      break;
    }
    case "colossus": {
      mb.obox(x, y - 1.5, z, 3.4 * S, 4 * S + 1.5, 3.4 * S, rot, MARBLE_D, K.plain, y);
      const b = y + 4 * S, P = (u: number, w: number) => at(u, w);
      for (const w of [-1, 1]) { const [px, pz] = P(0, w * 1.1 * S); mb.obox(px, b, pz, 0.8 * S, 6 * S, 0.75 * S, rot, BRONZE, K.plain, y); }
      const [tx, tz] = P(0, 0);
      mb.obox(tx, b + 6 * S, tz, 1.5 * S, 5.5 * S, 2.3 * S, rot, BRONZE, K.plain, y);
      mb.blob(tx, b + 12.6 * S, tz, 1.05 * S, 1.3 * S, 1.05 * S, BRONZE, K.plain, y, true, sd, true);
      const [lx, lz] = P(0, -2.9 * S);
      mb.obox(lx, b + 6.6 * S, lz, 0.55 * S, 4.6 * S, 0.55 * S, rot, BRONZE, K.plain, y);           // arm at the side
      const [ax, az] = P(0, 2.9 * S);
      mb.obox(ax, b + 9.5 * S, az, 0.55 * S, 6.5 * S, 0.55 * S, rot, BRONZE, K.plain, y);           // arm raised
      mb.blob(ax, b + 16.8 * S, az, 0.9 * S, 1.3 * S, 0.9 * S, FLAME, K.glow, y, true, sd + 1);   // the torch
      break;
    }
    case "tholos": {
      mb.cone(x, y - 1.2, z, 5.2 * S, 5.2 * S, 1.7, 18, rot, MARBLE_D, K.plain, y, true);
      const n = 8, fl = y + 0.5, H = 4.6 * S;
      for (let k = 0; k < n; k++) {
        if (L.ruined && r(k) < 0.3) continue;
        const a = rot + (k / n) * Math.PI * 2;
        const px = x + Math.cos(a) * 3.9 * S, pz = z + Math.sin(a) * 3.9 * S;
        mb.cone(px, fl, pz, 0.38 * S, 0.32 * S, H, 10, 0, MARBLE, K.plain, y, true);
      }
      if (!L.ruined) {
        mb.cone(x, fl + H, z, 4.5 * S, 4.5 * S, 0.6 * S, 18, rot, MARBLE, K.plain, y, true);
        mb.blob(x, fl + H + 0.6 * S, z, 4.3 * S, 2.6 * S, 4.3 * S, TERRA, K.plain, y, true, sd, true);
      }
      flame(x, fl, z, 1.1 * S);
      break;
    }
    case "ahu": {   // Rapa Nui: a stone platform with moai facing inland, a few wearing red scoria pukao
      const TUFF: RGB = [0.42, 0.4, 0.37], SCORIA: RGB = [0.62, 0.28, 0.2], n = 3 + Math.floor(r(1) * 5);
      mb.obox(x, y - 1, z, (1.9 * n + 1) * S / 2 + 0.6, 2.2, 1.9 * S, rot, MEGALITH, K.plain, y);
      for (let k = 0; k < n; k++) {
        const u = (k - (n - 1) / 2) * 1.9 * S, [px, pz] = at(u, 0), hh = (0.9 + 0.2 * r(10 + k)) * S;
        mb.obox(px, y + 1.2, pz, 0.62 * S, 3.4 * hh, 0.5 * S, rot, TUFF, K.plain, y);                        // body
        mb.obox(px, y + 1.2 + 3.4 * hh, pz, 0.5 * S, 2.3 * hh, 0.48 * S, rot, TUFF, K.plain, y);              // long head
        const [nx, nz] = at(u, 0.5 * S);
        mb.obox(nx, y + 1.2 + 3.9 * hh, nz, 0.14 * S, 1.1 * hh, 0.12 * S, rot, TUFF, K.plain, y);              // nose
        if (r(20 + k) < 0.45) mb.cone(px, y + 1.2 + 5.7 * hh, pz, 0.48 * S, 0.44 * S, 0.65 * S, 10, 0, SCORIA, K.plain, y, true);
      }
      const [fx, fz] = at(0, 5 * S);
      flame(fx, y, fz, 1);
      break;
    }
    case "marae": {   // a paved sacred courtyard with an ahu step at one end and upright backrest stones
      for (const sw of [-1, 1]) {
        const [px, pz] = at(0, sw * 5.5 * S);
        mb.obox(px, y - 0.4, pz, 7.5 * S, 0.9, 0.35, rot, MEGALITH, K.plain, y);
        const [qx, qz] = at(sw * 7.5 * S, 0);
        mb.obox(qx, y - 0.4, qz, 0.35, 0.9, 5.5 * S, rot, MEGALITH, K.plain, y);
      }
      const [ax, az] = at(-6 * S, 0);
      mb.obox(ax, y - 0.5, az, 1.2 * S, 1.8, 4.6 * S, rot, MEGALITH, K.plain, y);
      mb.obox(ax, y + 1.3, az, 0.9 * S, 0.8, 3.6 * S, rot, MEGALITH, K.plain, y);
      for (let k = 0; k < 5; k++) {
        const [px, pz] = at(-2 + (k % 2) * 3 * S, (k - 2) * 2.2 * S);
        mb.obox(px, y - 0.2, pz, 0.35, (1.4 + r(k)) * S, 0.25, rot + 0.1 * (r(k + 5) - 0.5), MEGALITH, K.plain, y);
      }
      flame(x, y, z, 1);
      break;
    }
    case "circle": {   // a ring of standing stones, as on the Otherworld isles of Celtic and Arthurian legend
      const n = 13;
      for (let k = 0; k < n; k++) {
        const a = rot + (k / n) * Math.PI * 2, px = x + Math.cos(a) * 7 * S, pz = z + Math.sin(a) * 7 * S, q = r(k);
        if (L.ruined && q < 0.25) { mb.obox(px, y - 0.2, pz, 2.1 * S, 0.9 * S, 0.7 * S, a + 0.5, MEGALITH, K.plain, y); continue; }
        mb.obox(px, y - 1, pz, 0.55 * S, (3.6 + 1.8 * q) * S, 0.95 * S, a, MEGALITH, K.plain, y);
      }
      mb.obox(x, y - 0.5, z, 1.4 * S, 1.6, 0.9 * S, rot, MEGALITH, K.plain, y);
      flame(x, y + 1.2, z, 1);
      break;
    }
    case "stoneship": {   // Norse ship setting: stones in the outline of a ship, tallest at stem and stern
      const n = 20;
      for (let k = 0; k < n; k++) {
        const a = (k / n) * Math.PI * 2, u = Math.cos(a) * 9 * S, w = Math.sin(a) * 3 * S;
        const end = Math.abs(Math.cos(a)), [px, pz] = at(u, w);
        mb.obox(px, y - 0.6, pz, 0.4 * S, (1.2 + 2.6 * Math.pow(end, 6)) * S + 0.4, 0.55 * S, rot + a, MEGALITH, K.plain, y);
      }
      flame(x, y, z, 1);
      break;
    }
    case "runestone": {   // carved standing stones with painted bands, round a fire
      for (let k = 0; k < 3; k++) {
        const a = rot + k * 2.09, px = x + Math.cos(a) * 3.2 * S, pz = z + Math.sin(a) * 3.2 * S, hh = (3.6 + r(k) * 1.4) * S;
        mb.obox(px, y - 0.5, pz, 0.9 * S, hh + 0.5, 0.3 * S, a + Math.PI / 2, MEGALITH, K.plain, y);
        mb.obox(px, y + hh * 0.55, pz, 0.92 * S, 0.22 * S, 0.32 * S, a + Math.PI / 2, [0.62, 0.16, 0.12], K.plain, y);
      }
      flame(x, y, z, 1);
      break;
    }
    case "obelisk": {   // granite obelisk with a gilded pyramidion
      const GRANITE: RGB = [0.62, 0.42, 0.36];
      mb.obox(x, y - 1, z, 2 * S, 1.6, 2 * S, rot, MARBLE_D, K.plain, y);
      mb.cone(x, y + 0.6, z, 1.05 * S, 0.66 * S, 12 * S, 4, rot + Math.PI / 4, GRANITE, K.plain, y, false);
      mb.cone(x, y + 0.6 + 12 * S, z, 0.66 * S, 0, 1.3 * S, 4, rot + Math.PI / 4, GOLD, K.glow, y, false);
      break;
    }
    case "pylon": {   // Egyptian temple gateway: two sloping towers, a gate, and a pair of small obelisks before it
      const SAND: RGB = [0.83, 0.72, 0.52];
      for (const sw of [-1, 1]) {
        const [px, pz] = at(0, sw * 4.2 * S);
        mb.cone(px, y - 1, pz, 4.4 * S, 3.2 * S, 11 * S, 4, rot + Math.PI / 4, SAND, K.plain, y, false);
        const [ox, oz] = at(5 * S, sw * 2.4 * S);
        mb.cone(ox, y, oz, 0.45 * S, 0.3 * S, 5 * S, 4, rot + Math.PI / 4, [0.62, 0.42, 0.36], K.plain, y, false);
        mb.cone(ox, y + 5 * S, oz, 0.3 * S, 0, 0.6 * S, 4, rot + Math.PI / 4, GOLD, K.glow, y, false);
      }
      mb.obox(x, y + 6.5 * S, z, 1.4 * S, 1.6 * S, 1.6 * S, rot, SAND, K.plain, y);
      mb.obox(x, y - 0.5, z, 1.2 * S, 1, 4 * S, rot, MARBLE_D, K.plain, y);
      const [fx, fz] = at(7.5 * S, 0);
      flame(fx, y, fz, 1);
      break;
    }
    case "torii": {   // a vermilion shrine gate (as at Itsukushima) with two stone lanterns
      const VER: RGB = [0.82, 0.2, 0.12], BLK: RGB = [0.12, 0.11, 0.1];
      for (const sw of [-1, 1]) {
        const [px, pz] = at(0, sw * 3.6 * S);
        mb.cone(px, y - 0.5, pz, 0.42 * S, 0.36 * S, 9 * S + 0.5, 10, 0, VER, K.plain, y, true);
      }
      mb.obox(x, y + 6.6 * S, z, 0.3 * S, 0.45 * S, 4.6 * S, rot, VER, K.plain, y);           // nuki
      mb.obox(x, y + 8.4 * S, z, 0.42 * S, 0.6 * S, 5.2 * S, rot, VER, K.plain, y);           // shimaki
      mb.obox(x, y + 9 * S, z, 0.55 * S, 0.45 * S, 6.2 * S, rot, BLK, K.plain, y);            // kasagi
      for (const sw of [-1, 1]) {                                                              // upturned ends
        const [ex, ez] = at(0, sw * 6.3 * S);
        mb.obox(ex, y + 9.2 * S, ez, 0.55 * S, 0.45 * S, 0.5 * S, rot, BLK, K.plain, y);
        const [lx, lz] = at(4.2 * S, sw * 5.2 * S);                                            // tōrō lanterns
        mb.obox(lx, y - 0.3, lz, 0.5 * S, 1.6 * S + 0.3, 0.5 * S, rot, MARBLE_D, K.plain, y);
        mb.obox(lx, y + 1.6 * S, lz, 0.45 * S, 0.8 * S, 0.45 * S, rot, FLAME, K.glow, y);
        mb.cone(lx, y + 2.4 * S, lz, 0.95 * S, 0, 0.55 * S, 4, rot + Math.PI / 4, MARBLE_D, K.plain, y, false);
      }
      break;
    }
    case "pagoda": {   // a five-storey pagoda with deep eaves and a bronze finial
      const WOOD: RGB = [0.55, 0.2, 0.14], ROOF: RGB = [0.2, 0.22, 0.24];
      mb.obox(x, y - 1, z, 3.4 * S, 1.6, 3.4 * S, rot, MARBLE_D, K.plain, y);
      let yy = y + 0.6;
      for (let k = 0; k < 5; k++) {
        const w = (2.5 - 0.25 * k) * S, h = 2.1 * S;
        mb.obox(x, yy, z, w, h, w, rot, WOOD, K.plain, y);
        mb.cone(x, yy + h, z, (4.4 - 0.35 * k) * S, w * 0.8, 0.7 * S, 4, rot + Math.PI / 4, ROOF, K.plain, y, false);
        yy += h + 0.7 * S;
      }
      mb.cone(x, yy, z, 0.18 * S, 0.08 * S, 3.2 * S, 8, 0, GOLD, K.glow, y, false);
      break;
    }
    case "shikhara": {   // a Nagara temple: a curving tower of stacked courses over the sanctum, an amalaka and kalasha on top
      const ST: RGB = [0.78, 0.62, 0.46];
      mb.obox(x, y - 1, z, 5 * S, 2, 4 * S, rot, MARBLE_D, K.plain, y);
      const [mx, mz] = at(4 * S, 0);
      mb.obox(mx, y + 1, mz, 2.2 * S, 3.2 * S, 2.4 * S, rot, ST, K.plain, y);                     // mandapa (hall)
      mb.cone(mx, y + 1 + 3.2 * S, mz, 2.6 * S, 0.6 * S, 1.6 * S, 4, rot + Math.PI / 4, ST, K.plain, y, false);
      let yy = y + 1;
      for (let k = 0; k < 8; k++) {
        const w = (3 - 2.1 * Math.pow(k / 8, 1.6)) * S;
        mb.obox(x, yy, z, w, 1.6 * S, w, rot, ST, K.plain, y);
        yy += 1.6 * S;
      }
      mb.blob(x, yy + 0.2 * S, z, 1.1 * S, 0.35 * S, 1.1 * S, ST, K.plain, y, true, sd, false);      // amalaka
      mb.blob(x, yy + 0.6 * S, z, 0.35 * S, 0.5 * S, 0.35 * S, GOLD, K.glow, y, true, sd + 1);      // kalasha
      break;
    }
    case "pyramid": {   // Mesoamerican stepped pyramid with a stair and a temple on top
      const LIME: RGB = [0.78, 0.74, 0.64], RED: RGB = [0.62, 0.22, 0.16];
      for (let k = 0; k < 5; k++) {
        const w = (9 - k * 1.25) * S, y0 = y - 1 + k * 1.8 * S + (k ? 1 : 0);
        mb.obox(x, y0, z, w, 1.8 * S + (k ? 0 : 1), w, rot, LIME, K.plain, y);
      }
      for (let k = 0; k < 5; k++) {                                                            // the stair, one flight per tier
        const w = (9 - k * 1.25) * S, [sx, sz] = at(w + 0.5 * S, 0);
        mb.obox(sx, y - 1, sz, 0.6 * S, (k + 1) * 1.8 * S + 1, 1.5 * S, rot, [0.7, 0.66, 0.57], K.plain, y);
      }
      mb.obox(x, y + 9 * S, z, 2.4 * S, 2.4 * S, 2.2 * S, rot, RED, K.plain, y);
      flame(x, y + 11.4 * S, z, 1);
      break;
    }
    case "ziggurat": {   // Sumerian temple tower of mud brick (as at Ur): three terraces, a front stair, a glazed shrine on top
      const BRICK: RGB = [0.6, 0.47, 0.34], BAND: RGB = [0.46, 0.35, 0.25], GLAZE: RGB = [0.16, 0.34, 0.6];
      const tiers: [number, number][] = [[8, 3], [5.6, 2.6], [3.6, 2.2]];
      let yy = y - 1;
      tiers.forEach(([w, h], k) => {
        const hh = h * S + (k ? 0 : 1);
        mb.obox(x, yy, z, w * S, hh, w * 0.82 * S, rot, BRICK, K.plain, y);
        mb.obox(x, yy + hh - 0.35 * S, z, w * S + 0.05, 0.35 * S, w * 0.82 * S + 0.05, rot, BAND, K.plain, y);   // bitumen band
        yy += hh;
      });
      for (let k = 0; k < 6; k++) {                                                            // the great stair to the first terrace
        const [sx, sz] = at((8 + 5.5 - k) * S, 0);
        mb.obox(sx, y - 1, sz, 0.55 * S, (k + 1) * 0.5 * S + 1, 1.3 * S, rot, BAND, K.plain, y);
      }
      mb.obox(x, yy, z, 1.7 * S, 2 * S, 1.5 * S, rot, GLAZE, K.plain, y);                       // the shrine
      flame(x, yy + 2 * S, z, 1);
      break;
    }
    case "stele": {   // a basalt law stele with a rounded top, as Babylonian kings set up in temple courts
      const BASALT: RGB = [0.2, 0.21, 0.23];
      mb.obox(x, y - 0.8, z, 1.6 * S, 0.9, 1.1 * S, rot, MEGALITH, K.plain, y);
      mb.obox(x, y, z, 0.45 * S, 4.2 * S, 1.05 * S, rot, BASALT, K.plain, y);
      mb.blob(x, y + 4.2 * S, z, 0.5 * S, 0.7 * S, 1.05 * S, BASALT, K.plain, y, true, sd);
      const [fx, fz] = at(2.6 * S, 0);
      flame(fx, y, fz, 1);
      break;
    }
    case "inuksuk": {   // stone figures that mark routes and places on the land (Inuktitut: inuksuk, plural inuksuit)
      const ROCK: RGB = [0.5, 0.51, 0.53], ROCK2: RGB = [0.42, 0.43, 0.45];
      for (let n = 0; n < 3; n++) {
        const [cx, cz] = at(-2 * S + n * 0.4 * S, (n - 1) * 5 * S), k = (n === 1 ? 1.25 : 0.95) * S, q = r(n + 30);
        for (const sw of [-1, 1]) {                                                            // legs: two stacked piles
          const [lx, lz] = [cx - Math.sin(rot) * sw * 0.55 * k, cz + Math.cos(rot) * sw * 0.55 * k];
          mb.obox(lx, y - 0.4, lz, 0.32 * k, 1.5 * k + 0.4, 0.28 * k, rot + q * 0.3, ROCK, K.plain, y);
        }
        mb.obox(cx, y + 1.5 * k, cz, 0.36 * k, 0.32 * k, 1.05 * k, rot, ROCK2, K.plain, y);     // hips slab
        mb.obox(cx, y + 1.82 * k, cz, 0.3 * k, 0.9 * k, 0.5 * k, rot + 0.1, ROCK, K.plain, y);  // body
        mb.obox(cx, y + 2.72 * k, cz, 0.24 * k, 0.26 * k, 1.5 * k, rot, ROCK2, K.plain, y);    // arms
        mb.obox(cx, y + 2.98 * k, cz, 0.26 * k, 0.5 * k, 0.3 * k, rot + 0.2, ROCK, K.plain, y); // head
      }
      const [fx, fz] = at(2.6 * S, 0);
      flame(fx, y, fz, 0.8);                                                                   // a qulliq, the seal-oil lamp
      break;
    }
    case "snowhouse": {   // a domed snow house with an entrance tunnel and a lit lamp inside
      const SNOW: RGB = [0.9, 0.94, 0.97], ICE: RGB = [0.72, 0.86, 0.95];
      mb.blob(x, y - 0.4, z, 3.2 * S, 2.7 * S, 3.2 * S, SNOW, K.plain, y, true, sd, true);
      const [tx, tz] = at(3.4 * S, 0);
      mb.blob(tx, y - 0.4, tz, 1.4 * S, 1.3 * S, 1.2 * S, SNOW, K.plain, y, true, sd + 1);
      const [wx, wz] = at(1.2 * S, 2.6 * S);
      mb.blob(wx, y + 1.3 * S, wz, 0.45 * S, 0.4 * S, 0.45 * S, ICE, K.glow, y, true, sd + 2);   // ice window, lamplit
      const [fx, fz] = at(4.4 * S, 0);
      flame(fx, y, fz, 0.8);
      break;
    }
    case "church": {   // a white-stone church with gilded onion domes, as in the legend of Kitezh on Lake Svetloyar
      const WALL: RGB = [0.92, 0.9, 0.85], ROOF: RGB = [0.34, 0.42, 0.36];
      mb.obox(x, y - 1, z, 3.2 * S, 5 * S + 1, 2.8 * S, rot, WALL, K.plain, y);
      mb.cone(x, y + 5 * S, z, 3.6 * S, 0.6 * S, 1.6 * S, 4, rot + Math.PI / 4, ROOF, K.plain, y, false);
      const dome = (dx: number, dw: number, k: number) => {
        const [px, pz] = at(dx, dw), base = y + 5 * S + (k > 1 ? 1.2 * S : 0.4 * S);
        mb.cone(px, base, pz, 0.85 * k * S, 0.85 * k * S, 1.6 * k * S, 12, 0, WALL, K.plain, y, true);   // drum
        mb.blob(px, base + 2.1 * k * S, pz, 1.05 * k * S, 1.0 * k * S, 1.05 * k * S, GOLD, K.glow, y, true, sd);
        mb.cone(px, base + 2.9 * k * S, pz, 0.5 * k * S, 0, 1.1 * k * S, 10, 0, GOLD, K.glow, y, true);   // onion tip
        mb.obox(px, base + 3.9 * k * S, pz, 0.05 * S, 0.9 * k * S, 0.05 * S, rot, GOLD, K.glow, y);     // cross
        mb.obox(px, base + 4.4 * k * S, pz, 0.05 * S, 0.06 * S, 0.32 * k * S, rot, GOLD, K.glow, y);
      };
      dome(0, 0, 1.8);
      for (const [u, w] of [[-2, -1.8], [-2, 1.8], [2, -1.8], [2, 1.8]]) dome(u * S, w * S, 0.85);
      const [fx, fz] = at(5.6 * S, 0);
      flame(fx, y, fz, 0.8);
      break;
    }
    case "alatyr": {   // the Alatyr stone of East Slavic charms, under an old oak on the isle of Buyan
      const WHITE: RGB = [0.9, 0.89, 0.84], BARK: RGB = [0.36, 0.27, 0.2], OAK: RGB = [0.3, 0.42, 0.22];
      mb.blob(x, y + 0.1 * S, z, 3.2 * S, 1.3 * S, 2.4 * S, WHITE, K.stone, y, true, sd, true);
      const [ox, oz] = at(-5 * S, 3 * S);
      mb.cone(ox, y - 0.5, oz, 1 * S, 0.55 * S, 7 * S, 9, 0, BARK, K.bark, y, true);
      for (let k = 0; k < 5; k++) {
        const a = k * 1.26 + r(k + 40), d = (k ? 2.6 : 0) * S;
        mb.blob(ox + Math.cos(a) * d, y + (7 + (k ? 0 : 1.6)) * S, oz + Math.sin(a) * d, 3 * S, 2.2 * S, 3 * S, OAK, K.sway, y, true, sd + k, true);
      }
      flame(x, y + 1.4 * S, z, 1);
      break;
    }
    case "sphinx": {   // a votive column crowned by a sphinx, as the Naxians dedicated at Delphi
      mb.obox(x, y - 1, z, 2.1 * S, 1.6, 2.1 * S, rot, MARBLE_D, K.plain, y);
      mb.obox(x, y + 0.6, z, 1.5 * S, 0.6, 1.5 * S, rot, MARBLE_D, K.plain, y);
      mb.cone(x, y + 1.2, z, 0.72 * S, 0.6 * S, 10 * S, 14, rot, MARBLE, K.plain, y, true);
      mb.obox(x, y + 1.2 + 10 * S, z, 1.25 * S, 0.45 * S, 0.8 * S, rot, MARBLE, K.plain, y);   // Ionic capital
      const top = y + 1.2 + 10.45 * S, fx = Math.cos(rot), fz = Math.sin(rot);
      mb.blob(x - fx * 0.2 * S, top + 0.55 * S, z - fz * 0.2 * S, 0.95 * S, 0.55 * S, 0.45 * S, GOLD, K.glow, y, true, sd);   // body
      mb.blob(x + fx * 0.65 * S, top + 1.15 * S, z + fz * 0.65 * S, 0.32 * S, 0.42 * S, 0.3 * S, GOLD, K.glow, y, true, sd + 1);   // head
      mb.tri([x - fx * 0.1 * S, top + 0.9 * S, z - fz * 0.1 * S], [x - fx * 0.9 * S, top + 0.7 * S, z - fz * 0.9 * S], [x - fx * 0.6 * S, top + 1.8 * S, z - fz * 0.6 * S], null, GOLD, K.glow, y, [x + fz, top, z - fx]);   // wing
      break;
    }
  }
  // people: a few figures in the dress colours of the tradition gather near each monument (to scale: ~1.8 units)
  const DRESS: Record<Culture, RGB[]> = {
    greek: [[0.92, 0.9, 0.84], [0.28, 0.4, 0.62], [0.7, 0.32, 0.24]], polynesian: [[0.6, 0.38, 0.22], [0.82, 0.74, 0.55], [0.55, 0.16, 0.12]],
    celtic: [[0.26, 0.42, 0.28], [0.5, 0.48, 0.44], [0.62, 0.52, 0.32]], norse: [[0.42, 0.3, 0.2], [0.55, 0.2, 0.16], [0.36, 0.4, 0.46]],
    egyptian: [[0.94, 0.92, 0.86], [0.92, 0.9, 0.82], [0.2, 0.45, 0.62]], japanese: [[0.85, 0.2, 0.15], [0.94, 0.93, 0.9], [0.2, 0.24, 0.36]],
    chinese: [[0.2, 0.32, 0.55], [0.7, 0.18, 0.16], [0.86, 0.76, 0.5]], hindu: [[0.92, 0.58, 0.18], [0.82, 0.2, 0.3], [0.94, 0.92, 0.86]],
    aztec: [[0.94, 0.92, 0.86], [0.18, 0.55, 0.55], [0.75, 0.25, 0.18]],
    mesopotamian: [[0.86, 0.8, 0.66], [0.55, 0.3, 0.2], [0.3, 0.4, 0.6]], inuit: [[0.62, 0.5, 0.36], [0.8, 0.72, 0.58], [0.38, 0.3, 0.22]],
    slavic: [[0.94, 0.92, 0.86], [0.7, 0.16, 0.14], [0.3, 0.42, 0.6]],
  };
  const SKIN: RGB[] = [[0.55, 0.38, 0.28], [0.74, 0.55, 0.42], [0.42, 0.29, 0.21], [0.82, 0.64, 0.5]];
  const n = 3 + Math.floor(r(90) * 3);
  for (let k = 0; k < n; k++) {
    const a = L.rot + 0.4 + k * (Math.PI * 2 / n) + (r(91 + k) - 0.5) * 0.5, d = L.r0 * (0.72 + 0.2 * r(97 + k));
    const px = L.x + Math.cos(a) * d, pz = L.z + Math.sin(a) * d, py = T.height(px, pz), h = 1.65 + 0.25 * r(103 + k);
    if (py < T.waterY + 0.5) continue;
    const robe = DRESS[L.culture][k % 3], skin = SKIN[Math.floor(r(109 + k) * SKIN.length)];
    mb.cone(px, py - 0.05, pz, 0.34, 0.16, h * 0.78, 8, a, robe, K.plain, y, true);                    // robe
    mb.blob(px, py + h * 0.86, pz, 0.15, 0.18, 0.15, skin, K.plain, y, true, sd + k, false);            // head
    if (r(117 + k) < 0.4) mb.obox(px + 0.32 * Math.cos(a + 1.3), py, pz + 0.32 * Math.sin(a + 1.3), 0.035, h * 1.05, 0.035, a, [0.4, 0.3, 0.2], K.plain, y);   // staff
  }
}
