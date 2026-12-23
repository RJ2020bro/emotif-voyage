"""Write WebP copies of the figures and image assets that app/build.mjs embeds in web/index.html.

Figures (charts with text) are saved lossless, so every pixel is the same as the PNG; photos and the leaf sprite are
saved at quality 90. The build uses a .webp file when one sits next to the original, so rerun this after a figure
or asset changes:  python scripts/webp_assets.py
"""
import os
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGS = ["results/denoise/fig_denoise.png", "results/artifact_detector/fig_confusion.png", "results/audit/fig_audit.png",
        "results/muse_mental/fig_montage_arousal_logreg.png", "results/brain_gameemo_v2/fig_brain_decoder.png",
        "results/brain_gameemo_v2/fig_brain_map.png", "results/states/fig_states.png",
        "results/leaderboard/fig_leaderboard.png", "results/closed_loop/fig_closed_loop.png"]
before = after = 0
for rel in FIGS:
    p = os.path.join(ROOT, rel)
    if not os.path.exists(p):
        continue
    out = p[:-4] + ".webp"
    Image.open(p).save(out, "WEBP", lossless=True, method=6)
    before += os.path.getsize(p); after += os.path.getsize(out)
adir = os.path.join(ROOT, "app", "assets")
for f in sorted(os.listdir(adir)):
    name, ext = os.path.splitext(f)
    if ext not in (".jpg", ".png"):
        continue
    p = os.path.join(adir, f)
    out = os.path.join(adir, name + ".webp")
    im = Image.open(p)
    im.save(out, "WEBP", quality=90, method=6)
    if os.path.getsize(out) >= os.path.getsize(p):   # keep the original when WebP is not smaller
        os.remove(out); continue
    before += os.path.getsize(p); after += os.path.getsize(out)
print(f"{before // 1024} KB -> {after // 1024} KB")
