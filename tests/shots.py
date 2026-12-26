"""Screenshots of the voyage for design review: deck view, an island up close, the ship from outside, and phone VR.

python3 tests/shots.py OUT_DIR   (needs Playwright's Chromium; CI uploads OUT_DIR as an artifact)
"""
import functools
import http.server
import os
import sys
import threading
import time

from playwright.sync_api import sync_playwright

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "shots")
os.makedirs(OUT, exist_ok=True)


def wait(page, expr, timeout=60, what=""):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if page.evaluate(expr):
            return
        time.sleep(0.25)
    raise AssertionError(f"timeout: {what or expr}")


def settle(page, s=2.5):
    time.sleep(s)


def shot(page, name):
    page.screenshot(path=os.path.join(OUT, f"{name}.jpg"), type="jpeg", quality=80, timeout=120000)
    print("  shot", name)


def open_voyage(browser, port, viewport, **kw):
    page = browser.new_page(viewport=viewport, **kw)
    page.add_init_script("try { localStorage.setItem('emotif.voyage', 'true') } catch (e) {}")
    page.route("**/fonts.googleapis.com/**", lambda r: r.abort())
    page.route("**/fonts.gstatic.com/**", lambda r: r.abort())
    page.on("pageerror", lambda e: print("  pageerror:", e))
    # quality=high: the runner renders in software, which would otherwise pick the low tier (no reflection, bloom or grade)
    page.goto(f"http://127.0.0.1:{port}/index.html?voyage&quality=high")
    wait(page, "window.emotif && document.body.classList.contains('voyage')", 30, "voyage shell")
    page.click("#voyBegin")
    page.evaluate("(() => { const e = window.emotif; e.engine.settings.calibSec = 6; e.engine.resetCalibration(); })()")
    wait(page, "window.emotif.engine.calibrated && window.emotif.world.landRisen", 120, "land")
    page.evaluate("(() => { const w = window.emotif.world; w.nextHazardAt = 1e9; })()")
    return page


NEAR_ISLAND = """((dist) => { const w = window.emotif.world;
  const L = w.terrain.landmarksNear(w.pos.x, w.pos.z, 2000)[0]; if (!L) return null;
  let p = null; for (const d of [dist, dist * 0.8, dist * 1.3, dist * 0.6, dist * 1.7]) { p = w.terrain.spawnSea(L.x, L.z, d); if (p) break; }
  if (!p) return null; w.pos.x = p.x; w.pos.z = p.z;
  w.heading = Math.atan2(L.z - p.z, L.x - p.x); w.lookYaw = 0; w.lookPitch = -0.05; return L.name; })"""


def helm_shot(page, name):
    """The helm lit and charging (focus building) far from land, and the size of each course button."""
    page.evaluate("window.emotif.mind.update = () => ({ level: 0, command: null, holdFor: 0, held: false })")
    page.evaluate("(() => { const w = window.emotif.world; w.lit.has = () => true; w.landingOffers = false; w.carried = null; w.flight = null; })()")
    page.evaluate(NEAR_ISLAND + "(400)")
    settle(page, 1)
    page.evaluate("window.emotif.world.helmT = 0.5")
    page.evaluate("window.emotif.mind.update = () => ({ level: 0.9, command: null, holdFor: 0.4, held: false })")
    settle(page, 1.5)
    shot(page, name)
    info = page.evaluate("""(() => { const W = innerWidth, H = innerHeight, hud = document.getElementById('mindHud').getBoundingClientRect();
      const spans = [...document.querySelectorAll('#helm span')].map(s => { const r = s.getBoundingClientRect();
        return { t: s.textContent, x: Math.round(r.left), r: Math.round(r.right), w: Math.round(r.width), h: Math.round(r.height) }; });
      return { W, H, helmHidden: document.getElementById('helm').hidden, hud: [Math.round(hud.left), Math.round(hud.right), Math.round(hud.top), Math.round(hud.bottom)], spans }; })()""")
    print("  helm", name, info)
    if not info["helmHidden"]:
        for sp in info["spans"]:
            assert sp["x"] >= 0 and sp["r"] <= info["W"], f"{name}: {sp['t']} runs off screen: {info}"


def main():
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=os.path.join(ROOT, "web"))
    http.server.SimpleHTTPRequestHandler.log_message = lambda *a: None
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    port = httpd.server_address[1]
    with sync_playwright() as p:
        b = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
        page = open_voyage(b, port, {"width": 1280, "height": 800})
        settle(page); shot(page, "01_deck_forward")
        print("  island:", page.evaluate(NEAR_ISLAND + "(40)"))
        settle(page, 4); shot(page, "02_deck_island_40m")
        page.evaluate(NEAR_ISLAND + "(110)")
        settle(page, 4); shot(page, "03_deck_island_110m")
        page.evaluate("window.emotif.world.setViewMode('chase')")
        settle(page, 4); shot(page, "04_chase_ship")
        page.evaluate("""(() => { const w = window.emotif.world, c = w.camera, h = w.heading;
          w.controls.enabled = false; c.position.set(w.pos.x + Math.cos(h + 2.2) * 9, w.pos.y + 4, w.pos.z + Math.sin(h + 2.2) * 9);
          c.lookAt(w.pos.x, w.terrain.waterY + 2.5, w.pos.z); })()""")
        time.sleep(0.3); shot(page, "05_ship_close")
        page.evaluate("window.emotif.world.setViewMode('deck')")
        # the course arrow: take port and keep focusing
        page.evaluate("window.emotif.mind.update = () => ({ level: 0, command: null, holdFor: 0, held: false })")
        page.evaluate("(() => { const w = window.emotif.world; w.lit.has = () => true; w.landingOffers = false; w.carried = null; w.flight = null; })()")
        page.evaluate(NEAR_ISLAND + "(400)")
        settle(page, 1)
        page.evaluate("window.emotif.world.helmT = 0.5")
        settle(page, 1)
        page.evaluate("window.emotif.mind.update = () => ({ level: 1.2, command: 'focus', holdFor: 2, held: false })")
        settle(page, 2); shot(page, "06_focus_steering")
        page.close()
        ph = open_voyage(b, port, {"width": 844, "height": 390})
        ph.evaluate("window.emotif.setPhoneVR('stereo')")
        settle(ph, 3); shot(ph, "07_phone_stereo")
        ph.close()
        # phones, portrait and landscape: the brain-control line with the helm's three courses must fit the screen
        for name, vp in (("08_phone_portrait_helm", {"width": 390, "height": 844}), ("09_phone_landscape_helm", {"width": 844, "height": 390}),
                         ("10_phone_small_helm", {"width": 375, "height": 667})):
            ph = open_voyage(b, port, vp, is_mobile=True, has_touch=True, device_scale_factor=2)
            helm_shot(ph, name)
            ph.close()
        b.close()
    httpd.shutdown()


if __name__ == "__main__":
    main()
