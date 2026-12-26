// Builds web/index.html (one self-contained file: app + three.js + muse-js + CSS) and, with
// --test-bundles, CommonJS bundles of the pure modules for the Python/Node parity tests.
import { build } from "esbuild";
import { readFileSync, writeFileSync, mkdirSync, readdirSync, existsSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const out = join(here, "..", "web", "index.html");

const js = await build({
  entryPoints: [join(here, "src", "main.ts")], bundle: true, write: false, format: "iife", target: "es2020",
  minify: true, legalComments: "none", define: { "process.env.NODE_ENV": '"production"', __VOYAGE_DEFAULT__: process.env.EMOTIF_VOYAGE === "0" ? "false" : "true" }, logLevel: "warning",
});
const code = js.outputFiles[0].text.replace(/<\/script/gi, "<\\/script");
// terrain chunk builder for the Web Worker (chunkworker.ts), embedded as source text and started from a Blob URL
const wjs = await build({
  entryPoints: [join(here, "src", "chunkworker.ts")], bundle: true, write: false, format: "iife", target: "es2020",
  minify: true, legalComments: "none", logLevel: "warning",
});
const workerSrc = JSON.stringify(wjs.outputFiles[0].text).replace(/<\/script/gi, "<\\/script");
const css = readFileSync(join(here, "src", "styles.css"), "utf8");
// result figures shown in the Method view, embedded as data URIs (skipped if not generated yet)
const figFiles = {
  denoise: "results/denoise/fig_denoise.png",
  detector: "results/artifact_detector/fig_confusion.png",
  confound: "results/audit/fig_audit.png",
  montage: "results/muse_mental/fig_montage_arousal_logreg.png",
  brain: "results/brain_gameemo_v2/fig_brain_decoder.png",
  brainmap: "results/brain_gameemo_v2/fig_brain_map.png",
  states: "results/states/fig_states.png",
  leaderboard: "results/leaderboard/fig_leaderboard.png",
  closedloop: "results/closed_loop/fig_closed_loop.png",
};
const figs = {};
// a lossless .webp next to a figure (scripts/webp_assets.py) has the same pixels at about a third of the size
const dataUri = (path, mime) => `data:${mime};base64,` + readFileSync(path).toString("base64");
for (const [k, rel] of Object.entries(figFiles)) {
  const png = join(here, "..", rel), webp = png.replace(/\.png$/, ".webp");
  try { figs[k] = existsSync(webp) ? dataUri(webp, "image/webp") : dataUri(png, "image/png"); } catch { /* not generated */ }
}
// image library for the Natural world (scripts/build_assets.py; credits in app/assets/CREDITS.md)
const assets = {};
const assetFiles = readdirSync(join(here, "assets"));
for (const f of assetFiles) {
  const m = f.match(/^([a-z0-9_]+)\.(jpg|png)$/);
  if (!m) continue;
  const webp = join(here, "assets", m[1] + ".webp");
  assets[m[1]] = existsSync(webp) ? dataUri(webp, "image/webp")
    : dataUri(join(here, "assets", f), m[2] === "jpg" ? "image/jpeg" : "image/png");
}
const tpl = readFileSync(join(here, "src", "index.html"), "utf8");
const figJs = `window.__EMOTIF_FIGS=${JSON.stringify(figs)};window.__EMOTIF_ASSETS=${JSON.stringify(assets)};window.__EMOTIF_CHUNK_WORKER=${workerSrc};`;
const html = tpl.replace("/*CSS*/", () => css).replace("/*JS*/", () => figJs + "\n" + code);
mkdirSync(dirname(out), { recursive: true });
writeFileSync(out, html);
console.log(`web/index.html ${(html.length / 1024).toFixed(0)} KB`);

if (process.argv.includes("--test-bundles")) {
  const dir = join(here, "dist-test");
  mkdirSync(dir, { recursive: true });
  for (const m of ["dsp", "montage", "model", "intent", "arm", "director", "engine", "asr", "artifact", "edf", "sources", "safety", "worldspec", "terrain", "face", "cortex", "states", "checkin", "interact", "wake", "yoke", "creatures", "imprints", "graphics"]) {
    await build({ entryPoints: [join(here, "src", `${m}.ts`)], bundle: true, format: "cjs", platform: "node", outfile: join(dir, `${m}.cjs`), logLevel: "warning" });
  }
  console.log("test bundles in app/dist-test/");
}
