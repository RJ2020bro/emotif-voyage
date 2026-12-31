"""Full app in headless Chromium against the real backend:
simulator decoding, headset switching, built-in model, a recorded protocol with SAM ratings,
personalization, sessions/replay, the arm twin (embody, draw, brain-intent control) and the
server-governed arm, plus a browser-only run with no server (as when published as an artifact).

  python tests/test_browser.py [screenshot_dir]
"""
import functools
import http.server
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

from playwright.sync_api import sync_playwright

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from emotif import datasets  # noqa: E402

SHOTS = sys.argv[1] if len(sys.argv) > 1 else None


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


# Slow machines (CI runners render WebGL in software, so the game runs at a few frames per second) set
# EMOTIF_TIME_SCALE to stretch every gameplay wait; the checks themselves are unchanged.
TIME_SCALE = float(os.environ.get("EMOTIF_TIME_SCALE", "1"))


def wait(page, expr, timeout=30, what=""):
    timeout *= TIME_SCALE
    t0 = time.time()
    while time.time() - t0 < timeout:
        if page.evaluate(expr):
            return
        time.sleep(0.2)
    raise AssertionError(f"timeout: {what or expr}")


def shot(page, name):
    if SHOTS:
        page.screenshot(path=os.path.join(SHOTS, f"{name}.png"), timeout=120000)


# Headless Chromium renders WebGL in software, which can starve the main thread; protocol buttons are
# therefore clicked with dispatch_event (same handlers, no pointer-actionability wait).
def new_page(browser, errors, **kw):
    page = browser.new_page(**kw)
    page.add_init_script("try { localStorage.setItem('emotif.sidePanel', 'true'); if (!localStorage.getItem('emotif.simMontage')) localStorage.setItem('emotif.simMontage', '\"lab8\"'); if (!localStorage.getItem('emotif.voyage')) localStorage.setItem('emotif.voyage', 'false') } catch (e) {}")   # tests use the side panel and the 8-channel practice layout
    page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.route("**/fonts.googleapis.com/**", lambda r: r.abort())
    page.route("**/fonts.gstatic.com/**", lambda r: r.abort())
    page.on("framenavigated", lambda f: print("  navigated:", f.url) if os.environ.get("EMOTIF_DEBUG") else None)
    return page


def get_json(port, path):
    return json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}{path}").read())


def run_with_server(browser, errors):
    port = free_port()
    sessions = tempfile.mkdtemp()
    srv = subprocess.Popen([sys.executable, "-m", "emotif.server", "--port", str(port), "--sessions", sessions],
                           cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        for _ in range(50):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=0.5)
                break
            except OSError:
                time.sleep(0.2)
        page = new_page(browser, errors, viewport={"width": 1280, "height": 800})
        page.goto(f"http://127.0.0.1:{port}/")
        wait(page, "window.emotif && window.emotif.link.available", 10, "server detected")
        assert page.evaluate("window.emotif.world.ok"), "3-D world failed"

        # ---- simulator: decoder recovers the steered state
        page.locator("nav.nav button[data-view=setup]").dispatch_event("click")
        page.fill("#calibSec", "25"); page.press("#calibSec", "Tab")
        page.select_option("#simMode", "manual")
        assert page.evaluate("window.emotif.modelId") == "builtin:brain", "brain-only decoder is the default"
        page.evaluate("window.emotif.selectModel('markers')")   # the simulator's states are written in marker terms
        page.evaluate("window.emotif.useSource('sim')")
        wait(page, "window.emotif.engine.calibrated", 60, "calibration")
        page.locator("nav.nav button[data-view=live]").dispatch_event("click")
        hits = 0
        for v, a in [(0.8, 0.7), (0.8, -0.7), (-0.8, -0.7), (-0.8, 0.7)]:
            page.evaluate(f"window.emotif.sim.target={{v:{v},a:{a}}}")
            time.sleep(13)
            acc = []
            for _ in range(4):
                time.sleep(1.5)
                acc.append(page.evaluate("[window.emotif.engine.last.v, window.emotif.engine.last.a]"))
            mv = sum(x[0] for x in acc) / 4
            ma = sum(x[1] for x in acc) / 4
            ok = mv * v > 0.1 and ma * a > 0.1
            hits += ok
            print(f"  steer ({v:+.1f},{a:+.1f}) -> ({mv:+.2f},{ma:+.2f}) {page.inner_text('#word')} {'ok' if ok else 'MISS'}")
            if v > 0 and a > 0:
                shot(page, "live_happy")
        assert hits == 4, f"{hits}/4 quadrants"
        assert page.evaluate("window.emotif.engine.asrActive && window.emotif.engine.detectorActive"), "cleaning should be active after the baseline"
        assert page.evaluate("document.querySelectorAll('#cleanRow .chip').length") == 8, "per-channel detector chips"
        print("cleaning live: ASR + detector active;", page.inner_text("#stClean"))
        page.evaluate("document.documentElement.dataset.theme='dark'")
        time.sleep(1.5)
        shot(page, "live_dark")
        page.evaluate("document.documentElement.dataset.theme='light'")

        # ---- switch to a Muse layout and the built-in model trained on real Muse data
        page.locator("nav.nav button[data-view=setup]").dispatch_event("click")
        page.select_option("#simMontage", "muse")
        wait(page, "window.emotif.engine.C === 4", 5, "muse layout")
        shot(page, "setup")
        page.evaluate("document.getElementById('fitTopo').scrollIntoView()")
        wait(page, "document.querySelectorAll('#fitList li').length === 4", 10, "fit list for Muse layout")
        shot(page, "setup_fit")

        # ---- method view: live pipeline numbers and embedded evidence figures
        page.locator("nav.nav button[data-view=method]").dispatch_event("click")
        wait(page, "document.querySelectorAll('#pipeline .stage-box').length === 7", 5, "pipeline")
        assert page.evaluate("document.querySelectorAll('#evidence img').length") == 7, "7 result figures embedded"
        time.sleep(1)
        shot(page, "method")
        page.evaluate("window.emotif.go('models')")
        page.locator("#modelList .card-opt:nth-child(1)").dispatch_event("click")
        wait(page, "window.emotif.modelId === 'builtin:brain' && window.emotif.engine.model !== null", 5, "brain-only model loaded")
        wait(page, "window.emotif.engine.last && window.emotif.engine.last.source === 'model' && window.emotif.engine.last.cmp", 60, "model decoding with comparison")
        assert page.locator("#modelDetail table.data").count() >= 1
        time.sleep(0.5)
        shot(page, "models")
        check_brain_vs_face(page)
        page.evaluate("window.emotif.selectModel('markers')")

        # ---- a short recorded protocol with SAM ratings
        page.locator("nav.nav button[data-view=study]").dispatch_event("click")
        page.fill("#pcode", "T01")
        page.evaluate("document.getElementById('consent').checked = true")
        page.evaluate("""window.emotif.startProtocol({id:'test', name:'Test', minutes:1, summary:'', build: () => ({order:['a','b'], steps:[
          {kind:'instruction', title:'Ready', body:'Test run'},
          {kind:'baseline', seconds:12},
          {kind:'task', id:'calm1', title:'Slow breathing', seconds:8, task:'breathing', design:{v:1,a:-1}, condition:'mirror'},
          {kind:'sam', block:'calm1'},
          {kind:'task', id:'stress1', title:'Count backward', seconds:8, task:'arithmetic', design:{v:-1,a:1}, condition:'mirror'},
          {kind:'sam', block:'stress1'},
          {kind:'task', id:'watch1', title:'Watch', seconds:6, task:'watch', design:{v:1,a:-1}, condition:'guide', target:'calm'},
          {kind:'sam', block:'watch1'}]})})""")
        wait(page, "!!window.emotif.recording", 5, "recording started")
        page.locator(".runner button.btn.primary").dispatch_event("click")
        wait(page, "document.querySelector('.runner h2')?.textContent === 'Slow breathing'", 20, "breathing step")
        page.evaluate("window.emotif.sim.target={v:0.7,a:-0.7}")
        shot(page, "study_breathing")
        ratings = {"calm1": (8, 2), "stress1": (2, 8), "watch1": (7, 3)}
        for blk, (sv, sa) in ratings.items():
            wait(page, "document.querySelector('.runner h2')?.textContent === 'How did you feel?'", 25, f"SAM {blk}")
            page.locator(f".sam:nth-of-type(1) .sam-pt:nth-child({sv})").dispatch_event("click")
            page.locator(f".sam:nth-of-type(2) .sam-pt:nth-child({sa})").dispatch_event("click")
            if blk == "calm1":
                shot(page, "study_sam")
            page.locator(".runner .btn.primary.large").dispatch_event("click")
            if blk == "calm1":
                page.evaluate("window.emotif.sim.target={v:-0.7,a:0.7}")
            if blk == "stress1":
                page.evaluate("window.emotif.sim.target={v:0.7,a:-0.7}")
                wait(page, "document.body.classList.contains('immersive')", 10, "immersive watch")
                assert page.evaluate("window.emotif.director.mode") == "guide"
                time.sleep(2)
                shot(page, "study_immersive")
        wait(page, "!window.emotif.protocolActive", 10, "protocol end")
        wait(page, "!window.emotif.recording", 10, "recording stopped")
        assert page.locator("#runSummary tbody tr").count() == 3
        sess = get_json(port, "/api/sessions")["sessions"]
        assert sess and sess[0]["participant"] == "T01", sess
        sid = sess[0]["id"]
        ev = urllib.request.urlopen(f"http://127.0.0.1:{port}/api/sessions/{sid}/events.csv").read().decode()
        for k in ("protocol_start", "block_start", "sam", "condition", "protocol_end"):
            assert k in ev, k
        assert json.load(open(os.path.join(sessions, sid, "meta.json")))["synthetic"] is True, "a simulator recording is marked synthetic"
        trials = datasets.load_sessions(os.path.join(sessions, sid), synthetic=True)
        labels = {t.trial_id.split(":")[-1]: t.labels for t in trials}
        assert labels == {"calm1": {"valence": 1, "arousal": -1}, "stress1": {"valence": -1, "arousal": 1},
                          "watch1": {"valence": 1, "arousal": -1}}, labels   # SAM 3 -> low (1-3 low, 4-6 mid, 7-9 high)
        print(f"protocol: 3 rated blocks recorded to {sid}, reloaded for training with SAM labels")
        check_guided_session(page, port, sessions)

        # ---- personalization from the ratings
        page.evaluate("window.emotif.go('models')")
        page.locator("#personal .btn.primary").dispatch_event("click")
        wait(page, "!!window.emotif.personal", 30, "personal model")
        page.locator("#personal .btn:has-text('Use personal model')").dispatch_event("click")
        wait(page, "window.emotif.modelId === 'personal'", 5)
        page.locator("#personal .btn:has-text('Save to server')").dispatch_event("click")
        wait(page, "document.querySelector('#personal').textContent.includes('Saved as models/')", 10, "saved")
        rep = page.evaluate("window.emotif.personal.report")
        assert "two rated blocks" in rep, rep        # 3 blocks can't support leave-one-block-out per class
        print("personalization:", rep[:160])
        for f in os.listdir(os.path.join(ROOT, "models")):
            if f.startswith("personal_"):
                os.remove(os.path.join(ROOT, "models", f))

        # ---- sessions list and replay
        page.evaluate("window.emotif.go('sessions')")
        wait(page, "document.querySelectorAll('#sessionList tbody tr').length >= 1", 10, "sessions table")
        page.locator("#sessionList tbody tr:first-child button:has-text('Report')").dispatch_event("click")
        wait(page, "document.querySelectorAll('#report tbody tr').length === 3", 10, "session report with 3 blocks")
        time.sleep(1)
        shot(page, "sessions")
        page.locator("#sessionList tbody tr:first-child button:has-text('Replay')").dispatch_event("click")
        wait(page, "window.emotif.sourceKind === 'csv' && window.emotif.engine.C === 4", 10, "replay")

        # ---- arm: local twin with simulated brain intent
        page.evaluate("window.emotif.useSource('sim')")
        page.evaluate("window.emotif.go('arm')")
        page.evaluate("const c = document.getElementById('armClear'); c.checked = true; c.dispatchEvent(new Event('change'))")
        page.locator("#armEnable").dispatch_event("click")
        assert page.evaluate("window.emotif.arm.enabled")
        page.locator("#armMode button[data-v=intent]").dispatch_event("click")
        wait(page, "!!window.emotif.intent && window.emotif.engine.total > 512", 8)
        i0 = page.evaluate("window.emotif.arm.intentIndex")
        # the simulated double blink is occasionally read as one blink before the detector settles: allow two tries
        for attempt in range(3):
            page.locator("#simBlink").dispatch_event("click")
            try:
                wait(page, f"window.emotif.arm.intentIndex !== {i0}", 6, "double blink advances the action")
                break
            except AssertionError:
                if attempt == 2: raise
        assert page.evaluate("window.emotif.arm.intentIndex") == (i0 + 1) % 8, "one double blink advances exactly one action"
        p0 = page.evaluate("[window.emotif.arm.pose.x, window.emotif.arm.pose.y, window.emotif.arm.pose.z]")
        page.locator("#simClench").dispatch_event("click")
        wait(page, "window.emotif.arm.moving", 4, "clench starts motion")
        time.sleep(1.2)
        p1 = page.evaluate("[window.emotif.arm.pose.x, window.emotif.arm.pose.y, window.emotif.arm.pose.z]")
        moved = sum((a - b) ** 2 for a, b in zip(p0, p1)) ** 0.5
        assert moved > 10, (p0, p1)
        wait(page, "!window.emotif.arm.moving", 6, "clench release stops motion")
        print(f"intent control: double blink -> '{page.evaluate('window.emotif.arm.action')}', clench moved the arm {moved:.0f} mm")
        shot(page, "arm_intent")
        page.locator("#armMode button[data-v=draw]").dispatch_event("click")
        page.locator("#penBtn").dispatch_event("click")
        time.sleep(4)
        assert page.evaluate("window.emotif.arm.trail.length") > 5
        shot(page, "arm_draw")

        # ---- arm through the server governor (simulated hardware transport)
        page.evaluate("window.emotif.link.api('/api/arm/connect', {kind:'sim'}).then(() => { window.emotif.arm.useServer = true; })")
        wait(page, "window.emotif.arm.connectedToReal", 5, "server arm")
        page.locator("#armMode button[data-v=embody]").dispatch_event("click")
        if page.evaluate("window.emotif.arm.enabled"):
            page.locator("#armEnable").dispatch_event("click")
        page.locator("#armEnable").dispatch_event("click")
        wait(page, "window.emotif.arm.server && window.emotif.arm.server.enabled", 5, "server arm enabled")
        s0 = page.evaluate("[window.emotif.arm.server.x, window.emotif.arm.server.z]")
        time.sleep(3)
        s1 = page.evaluate("[window.emotif.arm.server.x, window.emotif.arm.server.z]")
        assert s0 != s1, "server arm should follow the embody targets"
        page.keyboard.press("Escape")
        wait(page, "!window.emotif.arm.server.enabled", 3, "Esc stops the arm")
        print("server arm: follows targets; Esc emergency stop disables it")

        # ---- phone layout
        mob = new_page(browser, errors, viewport={"width": 390, "height": 844}, device_scale_factor=2)
        mob.goto(f"http://127.0.0.1:{port}/")
        wait(mob, "window.emotif && window.emotif.engine.windows > 10", 20)
        mob.locator(".tabbar button[data-view=live]").dispatch_event("click")
        time.sleep(1)
        assert mob.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), "no horizontal scroll"
        shot(mob, "phone_live")
        mob.close()
        page.close()
    finally:
        srv.terminate()
        try:
            srv.wait(10)
        except subprocess.TimeoutExpired:
            srv.kill()


def check_guided_session(page, port, sessions):
    """Study's guided panel: steps unlock in order; the blink and jaw check records a session, the server checks it
    and the result shows in step 4; then the main task unlocks (directly on a pass, via Continue anyway on a fail)."""
    page.evaluate("window.emotif.go('study')")
    page.dispatch_event("#wizS1", "click")
    assert page.get_attribute("#wiz1", "data-state") == "now", "simulator is not the Insight"
    assert page.is_disabled("#wizCheck") and page.is_disabled("#wizMain")
    page.evaluate("window.emotif.sourceKind = 'emotiv'; window.emotif.paintWizard()")      # sim data stands in for the Insight
    assert page.get_attribute("#wiz1", "data-state") == "done"
    page.fill("#pcode", "G07")
    page.dispatch_event("#pcode", "change")
    page.evaluate("document.getElementById('consent').checked = false; window.emotif.paintWizard()")
    assert page.get_attribute("#wiz2", "data-state") == "now"
    page.dispatch_event("#consent", "click")
    assert page.get_attribute("#wiz3", "data-state") == "now" and page.is_disabled("#wizCheck")
    page.dispatch_event("#fitOk", "click")
    assert page.get_attribute("#wiz4", "data-state") == "now" and not page.is_disabled("#wizCheck") and page.is_disabled("#wizMain")
    page.dispatch_event("#wizCheck", "click")
    wait(page, "window.emotif.protocolActive && !!window.emotif.recording", 10, "check recording")
    page.locator(".runner button.btn.primary").dispatch_event("click")
    page.evaluate("""window.__wizDrive = setInterval(() => { const t = document.querySelector('.runner h2')?.textContent;
      if (t === 'Blink') window.emotif.sim.doubleBlink(); if (t === 'Clench') window.emotif.sim.clench(1.5); }, 500)""")
    wait(page, "!window.emotif.protocolActive", 150, "check finished")
    page.evaluate("clearInterval(window.__wizDrive)")
    wait(page, "/passed/i.test(document.getElementById('wiz4s').textContent)", 60, "check result")
    res = page.inner_text("#wiz4s")
    assert "blinks" in res and "jaw" in res, res
    if res.startswith("Not passed"):
        assert page.is_disabled("#wizMain") and page.is_visible("#wizSkip")
        page.dispatch_event("#wizSkip", "click")
    assert page.get_attribute("#wiz5", "data-state") == "now" and not page.is_disabled("#wizMain"), res
    assert "Personal calibration" in page.inner_text("#wiz5t")
    page.dispatch_event("#wizS2", "click")
    assert "Stress and recovery" in page.inner_text("#wiz5t")
    sess = get_json(port, "/api/sessions")["sessions"]
    assert sess[0]["participant"] == "G07" and sess[0]["protocol"] == "face", sess[0]
    page.dispatch_event("#wizNext", "click")
    assert page.input_value("#pcode") == "G08" and not page.is_checked("#consent") and page.get_attribute("#wiz2", "data-state") == "now"
    page.dispatch_event("#wizS1", "click")
    page.evaluate("window.emotif.sourceKind = 'sim'; window.emotif.paintWizard(); window.emotif.arm.intentIndex = 0")  # the test's blinks were double blinks
    print(f"guided session OK: steps unlock in order, check recorded and scored by the server ({res})")


def check_brain_vs_face(page):
    """Brain vs face panel: both decoders report, and a simulated jaw clench shows up in the face strip.
    (Whether the brain-only decoder moves less is tested on real data and known-answer data, not here: the simulator's
    clench is largely removed by ASR and the detector before it reaches either decoder.)"""
    page.locator("nav.nav button[data-view=live]").dispatch_event("click")
    time.sleep(3)
    assert page.evaluate("(() => { const o = window.emotif.engine.last; return !!o && !!o.cmp && typeof o.faceHold === 'boolean'; })()")
    page.evaluate("window.emotif.sim.clench(5)")
    wait(page, "window.emotif.faceHist.slice(-12).some(p => p.jaw > 1.0)", 10, "jaw activity in the face strip")
    assert page.inner_text("#cmpBrain") != "—" and page.inner_text("#cmpStd") != "—"
    shot(page, "brain_vs_face")
    print(f"brain vs face panel OK: both decoders live, clench raised the jaw index to "
          f"{page.evaluate('Math.max(...window.emotif.faceHist.slice(-12).map(p => p.jaw))'):.1f} (log units over baseline)")


AXE = os.path.join(ROOT, "app", "node_modules", "axe-core", "axe.min.js")


def check_accessibility(page):
    """axe-core (WCAG 2.1 A/AA rules) on every view in light and dark themes: no serious or critical violations.
    Then keyboard: the first Tab lands on the skip link."""
    page.add_script_tag(path=AXE)
    found = []
    for theme in ("light", "dark"):
        page.evaluate(f"document.documentElement.dataset.theme='{theme}'")
        for view in ("live", "study", "arm", "models", "sessions", "method", "setup"):
            page.evaluate(f"window.emotif.go('{view}')")
            time.sleep(0.4)
            res = page.evaluate("""async () => { const r = await axe.run(document, {runOnly: {type: 'tag', values: ['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa']}});
                return r.violations.filter(v => v.impact === 'serious' || v.impact === 'critical')
                  .map(v => ({id: v.id, n: v.nodes.length, ex: v.nodes.slice(0, 3).map(n => n.target.join(' ') + ' :: ' + (n.failureSummary || '').slice(0, 160))})); }""")
            found += [dict(r, view=view, theme=theme) for r in res]
    assert not found, json.dumps(found, indent=1)
    page.evaluate("document.activeElement && document.activeElement.blur(); window.scrollTo(0,0)")
    page.keyboard.press("Tab")
    assert page.evaluate("document.activeElement.classList.contains('skip-link')"), "first Tab should reach the skip link"
    page.evaluate("delete document.documentElement.dataset.theme; window.emotif.go('live')")
    print("accessibility OK: axe-core WCAG 2.1 AA, 7 views x 2 themes, no serious or critical violations; skip link first in tab order")


def check_edf_playback(page):
    """An EDF exported by any headset plays through the full pipeline."""
    import numpy as np
    from emotif import edf
    rng = np.random.default_rng(3)
    fs = 256
    t = np.arange(fs * 70) / fs
    x = np.stack([20 * np.sin(2 * np.pi * 10 * t + k) + rng.normal(0, 8, t.size) for k in range(4)])
    path = os.path.join(tempfile.mkdtemp(), "muse_export.edf")
    edf.write_edf(path, x, fs, ["TP9", "AF7", "AF8", "TP10"], extra=[("Accel X", "g", rng.normal(0, 1, 70 * 52), 52)])
    page.evaluate("window.emotif.engine.settings.calibSec = 20")
    page.set_input_files("#csvFile", path)
    wait(page, "window.emotif.sourceKind === 'csv' && window.emotif.engine.calibrated && window.emotif.engine.windows > 90", 60, "EDF playback decoded")
    assert page.evaluate("window.emotif.engine.channels.join()") == "TP9,AF7,AF8,TP10"
    wait(page, "/^(State: |Baseline done)/.test(document.getElementById('announcer').textContent)", 30, "screen-reader announcement")
    page.evaluate("window.emotif.go('setup')")
    page.locator("#sonify").dispatch_event("click")
    wait(page, "window.emotif.sonifier.running", 5, "sound display starts")
    page.locator("#sonify").dispatch_event("click")
    wait(page, "!window.emotif.sonifier.running", 5, "sound display stops")
    page.evaluate("window.emotif.go('live')")
    print("EDF playback OK: 4-channel EDF with an accelerometer channel decoded end to end; "
          f"announced '{page.evaluate('document.getElementById(\"announcer\").textContent')}'; sound display toggles")


def check_personal_states(page):
    """Calibration protocol listed; a calibrated personal model (made by the app's own states module on synthetic
    windows, two states marked as passing) loads for the participant and only those states appear live."""
    import subprocess
    code = ("const S=require(process.argv[1]);const {N_FEATURES:NF}=require(process.argv[2]);let a=5;"
            "const r=()=>{a=(a*1103515245+12345)%2147483648;return a/2147483648;};const d=[];let b=0;"
            "for(let rep=0;rep<3;rep++)for(let k=0;k<6;k++){b++;for(let w=0;w<12;w++){const x=new Float64Array(NF),f=new Float64Array(51);"
            "for(let i=0;i<50;i++)x[i*2]=r()+(i%6===k?1.5:0);for(let i=0;i<51;i++)f[i]=r()-0.5;d.push({x,f,y:k,block:b});}}"
            "const m=S.calibrateStates(d,S.STATES,{perms:19});S.STATES.forEach((n,i)=>{m.checks[n].on=i===1||i===3;});console.log(JSON.stringify(m));")
    dist = os.path.join(ROOT, "app", "dist-test")
    model = subprocess.run(["node", "-e", code, os.path.join(dist, "states.cjs"), os.path.join(dist, "montage.cjs")],
                           capture_output=True, text=True, check=True).stdout
    page.evaluate("window.emotif.go('study')")
    names = page.text_content("#protoList")
    assert all(n in names for n in ("Personal state calibration", "Daily check-in", "Headset check", "Blink and jaw check")), names
    page.fill("#pcode", "T99")
    page.dispatch_event("#pcode", "change")
    assert "No calibration for T99" in page.inner_text("#statesReport")
    page.evaluate(f"localStorage.setItem('emotif.states:T99', {json.dumps(model)}); window.emotif.loadPersonalStates()")
    rep = page.inner_text("#statesReport")
    assert "Stress" in rep and "shown" in rep and "Face check" in rep, rep
    page.evaluate("window.emotif.go('live')")
    wait(page, "!document.getElementById('statesText').hidden && /Stress/.test(document.getElementById('statesText').textContent)", 30, "personal states live")
    txt = page.inner_text("#statesText")
    assert "Anger" in txt and "Calm" not in txt, txt
    print(f"personal states OK: calibration protocol listed, model loads per participant, live shows only passing states ({txt})")


def check_mind_control(page):
    """Sea world: rocks appear on the course and a focus command steers clear; in an unpleasant realm a relax
    command calms the sea (the decoder's command is stubbed so the test doesn't depend on simulated alpha)."""
    page.evaluate("window.emotif.go('live')")
    page.select_option("#worldStyle", "natural")
    page.evaluate("window.emotif.world.interactive = true; window.emotif.world.explore = true; window.emotif.world.gameOn = true")
    page.evaluate("window.emotif.mind.update = () => ({ level: 0, command: null, holdFor: 0, held: false })")
    # a tense state: the pilot won't see the rocks in time by itself (a calm one would steer round them)
    page.evaluate("(() => { const w = window.emotif.world; w.setMoodHold = setInterval(() => { w.target = { v: -0.5, a: 0.5 }; w.cur = { v: -0.5, a: 0.5 }; }, 50); })()")
    wait(page, "window.emotif.engine.calibrated && window.emotif.world.landRisen", 120, "land risen after the baseline")
    # open water all round first, so shallows can't steer the ship for it
    page.evaluate("(() => { const w = window.emotif.world, q = w.terrain.spawnSea(w.pos.x, w.pos.z, 45); if (q) { w.pos.x = q.x; w.pos.z = q.z; } })()")
    wait(page, "window.emotif.world.sailing && (window.emotif.world.aiming || window.emotif.world.spawnHazard(40))", 60, "rocks placed on the course")
    wait(page, "window.emotif.world.aiming", 30, "rocks ahead")
    wait(page, "document.getElementById('mindHint').textContent.includes('steer clear')", 10, "prompt to steer clear")
    page.evaluate("window.emotif.mind.update = () => ({ level: 1.2, command: 'focus', holdFor: 2, held: false })")
    wait(page, "window.emotif.world.dodges >= 1", 20, "focus steers clear of the rocks")
    assert page.inner_text("#mindLabel") == "Focus"
    # a regulation stage: the stress sea holds the ship until calm is sustained, then a gate opens and it sails out
    # (no personal-state model here: the realm and the calm evidence come from the held affect)
    page.evaluate("""(() => { const w = window.emotif.world; w.updateRealm = () => {}; w.realmName = 'stress'; w.myth = null; w.realmW = 1;
      w.setBrainState = () => {}; w.statesLive = false;
      w.nextHazardAt = 1e9; for (const h of w.hazards) w.scene.remove(h.g); w.hazards = []; })()""")
    wait(page, "window.emotif.world.stageInfo !== null && window.emotif.world.calmProgress !== null", 10, "a stage starts in the stress realm")
    wait(page, "!document.getElementById('stageName').hidden && document.getElementById('stageName').textContent.includes('Scylla') && document.getElementById('stageName').title.includes('Odyssey')", 5, "stage named in the bar with its source")
    page.evaluate("window.emotif.mind.update = () => ({ level: -1.2, command: 'relax', holdFor: 2, held: false })")
    wait(page, "window.emotif.world.calmProgress >= 0.1", 20, "relaxing calms the sea")
    page.evaluate("(() => { const w = window.emotif.world; clearInterval(w.setMoodHold); w.setMoodHold = setInterval(() => { w.target = { v: 0.6, a: -0.3 }; w.cur = { v: 0.6, a: -0.3 }; }, 50); })()")
    try:
        # with no open water for the gate the stage clears at once, so a cleared stage also counts
        wait(page, "(window.emotif.world.stageInfo && window.emotif.world.stageInfo.phase === 'gate') || window.emotif.world.stages.length >= 1", 60, "sustained calm opens the sea gate")
    except AssertionError:
        print("stage state:", page.evaluate("""(() => { const w = window.emotif.world, e = window.emotif.engine; return JSON.stringify({ stage: w.stageInfo, meter: w.calmMeter, bar: w.calmBar,
          cur: w.cur, live: w.statesLive, calmP: w.calmP, land: w.landRisen, cal: e.calibrated, game: w.gameOn, ship: w.shipMode, inter: w.interactive, realm: w.realmName }); })()"""))
        raise
    time.sleep(1.5)
    shot(page, "world_stage_gate")
    wait(page, "window.emotif.world.stages.length >= 1", 60, "the ship sails through the gate")
    st = page.evaluate("window.emotif.world.stages[0]")
    assert st["title"] == "The Strait of Scylla" and st["seconds"] > 5, st
    assert page.evaluate("window.emotif.world.realm.name") == "calm", "a calm haven follows the stage"
    page.click("#logBtn")
    wait(page, "document.querySelectorAll('#lbList li').length === 1 && document.getElementById('lbSummary').textContent.includes('1 cleared')", 5, "logbook lists the cleared stage")
    assert "Scylla" in page.text_content("#lbList")
    page.click("#logBtn")
    # brain-only lantern: focus near an unlit monument kindles it, relaxing sends the flame
    page.evaluate("window.emotif.mind.update = () => ({ level: 0, command: null, holdFor: 0, held: false })")
    page.evaluate("""(() => { const w = window.emotif.world; w.nextHazardAt = 1e9;
      const L = w.terrain.landmarksNear(w.pos.x, w.pos.z, 900).filter(L => !w.lit.has(L.key))[0];
      const p = w.terrain.spawnSea(L.x, L.z, 12); w.pos.x = p.x; w.pos.z = p.z; w.lanternTarget = L.key; })()""")
    wait(page, "window.emotif.world.lantern && window.emotif.world.lantern.step === 'kindle'", 45, "an unlit monument in reach")
    wait(page, "document.getElementById('mindHint').textContent.includes('light the lantern')", 5, "prompt to light the lantern")
    lit0 = page.evaluate("window.emotif.world.placedCount")
    page.evaluate("window.emotif.mind.update = () => ({ level: 1.2, command: 'focus', holdFor: 2, held: false })")
    wait(page, "window.emotif.world.lantern && window.emotif.world.lantern.step === 'send'", 45, "focus kindles the lantern")
    page.evaluate("window.emotif.mind.update = () => ({ level: -1.2, command: 'relax', holdFor: 2, held: false })")
    wait(page, f"window.emotif.world.placedCount > {lit0}", 45, "relaxing sends the flame to the beacon")
    # brain helm: focus takes the highlighted course
    page.evaluate("window.emotif.mind.update = () => ({ level: 0, command: null, holdFor: 0, held: false })")
    page.evaluate("(() => { const w = window.emotif.world; w.lit.has = () => true; w.landingOffers = false; })()")   # no landing offer: the helm is the focus target
    wait(page, "window.emotif.world.helm !== null && !document.getElementById('helm').hidden", 15, "helm shown on the HUD")
    # focus builds first (level up, no command yet), as with the real decoder's dwell: the highlighted course holds
    page.evaluate("window.emotif.mind.update = () => ({ level: 1.2, command: null, holdFor: 0.5, held: false })")
    wait(page, "window.emotif.world.control.level > 1 && window.emotif.world.control.command === 'idle'", 20, "focus is building (level up, no command yet)")
    diag = """(() => { const w = window.emotif.world; return { helm: w.helm, t: w.helmT, cmd: w.control.command,
      level: w.control.level, stage: w.stage && w.stage.phase, land: !!w.landAt, live: w.helmLive }; })()"""
    a = page.evaluate(diag)
    page.wait_for_timeout(1500)   # longer than one 2.2 s helm slot at EMOTIF_TIME_SCALE=3
    b = page.evaluate(diag)
    # while focus is building the selector's clock stands still (a gate or landing taking over the helm is a
    # different state and is reported, not hidden)
    assert b["helm"] == a["helm"] and b["t"] == a["t"], f"the highlighted course holds while focus builds: {a} -> {b}"
    # put the held selector on port, then the command fires
    page.evaluate("""(() => { const e = window.emotif, w = e.world; w.helmT = 0.5; w.testH0 = w.heading;
      e.mind.update = () => ({ level: 1.2, command: 'focus', holdFor: 2, held: false }); })()""")
    wait(page, "window.emotif.world.testH0 !== undefined && window.emotif.world.helmUntil > window.emotif.world.time", 20, "focus takes the course")
    # the commanded course swings 0.8 rad to port (the pilot may still hold off near shallows, which is the safe choice)
    assert page.evaluate("window.emotif.world.helmHeading < window.emotif.world.testH0 - 0.6"), "focus sets a course to port"
    page.evaluate("(() => { const w = window.emotif.world; delete w.lit.has; })()")
    page.evaluate("(() => { const w = window.emotif.world; clearInterval(w.setMoodHold); delete w.updateRealm; delete w.setBrainState; delete window.emotif.mind.update; })()")
    page.select_option("#worldStyle", "auto")
    print("mind control OK: rocks dodged on focus, stage held until calm then gate cleared, lantern lit by focus/relax, helm turned by focus")


def check_inner_world(page):
    """Prompt -> world in every art style, explorer movement, arm scene switch, and persistence across reloads."""
    import io
    import numpy as np
    from PIL import Image

    def viewport_spread():
        box = page.locator("#liveViewport").bounding_box()
        img = np.asarray(Image.open(io.BytesIO(page.screenshot(clip=box, timeout=120000))).convert("RGB"), dtype=float)
        return float(img.std())

    page.evaluate("window.emotif.go('live')")
    page.evaluate("window.emotif.world.radius = 2")   # software WebGL in CI: draw a 5 x 5 chunk world
    page.fill("#worldPrompt", "Minecraft forest with a lake")
    page.locator("#worldGo").dispatch_event("click")
    wait(page, "window.emotif.world.spec.name === 'Minecraft forest with a lake'", 10, "world from theme")
    assert page.evaluate("window.emotif.world.spec.style") == "voxel"
    for style in ("natural", "voxel", "lowpoly", "dream", "neon"):
        page.select_option("#worldStyle", style)
        assert page.evaluate("window.emotif.world.spec.style") == style
        page.evaluate("window.emotif.world.buildAll()")
        n, f = page.evaluate("[window.emotif.world.chunkCount, window.emotif.world.featureCount]")
        r = page.evaluate("window.emotif.world.viewRadius")
        assert (2 * r + 1) ** 2 <= n <= (2 * r + 3) ** 2 and f > 0, (style, r, n, f)
        time.sleep(0.6)
        spread = viewport_spread()
        assert spread > 8, f"{style}: the world looks blank (pixel std {spread:.1f})"
        shot(page, f"world_{style}")
    page.select_option("#worldStyle", "auto")
    x0 = page.evaluate("[window.emotif.world.pos.x, window.emotif.world.pos.z]")
    wait(page, f"Math.hypot(window.emotif.world.pos.x - {x0[0]}, window.emotif.world.pos.z - {x0[1]}) > 0.5", 30, "explorer wanders")
    page.locator("#worldExplore").dispatch_event("click")
    assert page.evaluate("window.emotif.world.explore") is False
    page.locator("#worldExplore").dispatch_event("click")
    page.fill("#worldPrompt", "neon synthwave mountains")
    page.press("#worldPrompt", "Enter")
    wait(page, "window.emotif.world.spec.style === 'neon'", 10, "theme on Enter")
    page.evaluate("window.emotif.go('arm')")
    assert page.evaluate("window.emotif.world.mode") == "arm"
    shot(page, "arm_scene")
    page.evaluate("window.emotif.go('live')")
    assert page.evaluate("window.emotif.world.mode") == "world"
    name = page.evaluate("window.emotif.world.spec.name")
    page.reload()
    wait(page, "window.emotif && window.emotif.world.ok", 20, "reload")
    assert page.evaluate("window.emotif.world.spec.name") == name, "world should persist across reloads"
    print(f"inner world OK: theme -> world on device, 5 art styles (natural, voxel, low-poly, dream, neon) render streamed chunks with features, explorer wanders, arm scene separate, '{name}' persists")


def check_voyage(browser, errors, port):
    """The immersive shell: start screen over the sea, no app chrome, deck view you can look around in, back to the lab."""
    page = new_page(browser, errors, viewport={"width": 1280, "height": 800})
    page.goto(f"http://127.0.0.1:{port}/index.html?voyage")
    wait(page, "window.emotif && document.body.classList.contains('voyage')", 20, "voyage shell")
    assert page.is_visible("#voyStart") and page.is_visible("#voyBegin")
    assert not page.is_visible(".sidebar") and not page.is_visible(".topbar")
    page.click("#voyBegin")
    wait(page, "document.getElementById('voyStart').hidden && window.emotif.world.viewMode === 'deck'", 5, "begin: deck view")
    # the Begin click starts the soundscape; M mutes it
    wait(page, "window.emotif.ambience.running && document.getElementById('soundBtn').getAttribute('aria-pressed') === 'true'", 5, "sound starts with the voyage")
    page.evaluate("window.emotif.ambience.cue('gate')")
    page.keyboard.press("m")
    wait(page, "document.getElementById('soundBtn').getAttribute('aria-pressed') === 'false'", 3, "M mutes the sound")
    page.keyboard.press("m")
    wait(page, "document.getElementById('soundBtn').getAttribute('aria-pressed') === 'true'", 3, "M unmutes")
    assert page.get_attribute("#viewBtn", "aria-pressed") == "true"
    page.evaluate("(() => { const e = window.emotif; e.engine.settings.calibSec = 8; e.engine.resetCalibration(); })()")
    wait(page, "window.emotif.engine.calibrated && window.emotif.world.landRisen", 90, "voyage baseline then land")
    yaw0 = page.evaluate("window.emotif.world.lookYaw")
    box = page.locator("#liveViewport").bounding_box()
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    page.mouse.down(); page.mouse.move(box["x"] + box["width"] / 2 - 300, box["y"] + box["height"] / 2, steps=6); page.mouse.up()
    assert page.evaluate("window.emotif.world.lookYaw") < yaw0 - 0.3, "dragging turns the view"
    wait(page, "document.getElementById('voySea').textContent.length > 3", 5, "sea name shown")
    # arrow keys turn the head on deck
    yaw1 = page.evaluate("window.emotif.world.lookYaw")
    page.keyboard.down("ArrowLeft"); time.sleep(0.6); page.keyboard.up("ArrowLeft")
    assert page.evaluate("window.emotif.world.lookYaw") < yaw1 - 0.2, "ArrowLeft turns the view on deck"
    # tapping a landmark opens its card (picked through the same screen projection a click uses)
    card = page.evaluate("""(() => { const w = window.emotif.world, V = w.camera.position.constructor, r = w.renderer.domElement.getBoundingClientRect();
      for (const L of w.terrain.landmarksNear(w.pos.x, w.pos.z, 260)) {
        const v = new V(L.beacon[0], L.beacon[1] - 1.5, L.beacon[2]).project(w.camera);
        if (Math.abs(v.x) > 0.95 || Math.abs(v.y) > 0.95 || v.z > 1) continue;
        const hit = w.pickLandmark(r.left + (v.x + 1) / 2 * r.width, r.top + (1 - v.y) / 2 * r.height);
        if (hit) { w.onPick(hit); return hit.name; }
      }
      const L = w.terrain.landmarksNear(w.pos.x, w.pos.z, 400)[0]; if (L) { w.onPick(L); return L.name; } return null; })()""")
    if card:
        wait(page, f"!document.getElementById('mythCard').hidden && document.getElementById('mythTitle').textContent === {card!r} && document.getElementById('mythRef').textContent.startsWith('Source: ')", 3, "landmark card with its source")
        page.keyboard.press("Escape")
        wait(page, "document.getElementById('mythCard').hidden", 3, "Esc closes the card")
    # the logbook charts the voyage: chapters in time order, the share of time in each state, cleared storms
    page.evaluate("""(() => { const w = window.emotif.world, t = w.clock;
      w.chapters.push({ realm: 'stress', title: 'The Strait of Scylla', t: t - 90 }, { realm: 'calm', title: 'Hawaiki', t: t - 30 }); })()""")
    page.keyboard.press("l")
    wait(page, "!document.getElementById('lbVoyage').hidden && document.querySelectorAll('#lbVoyage rect').length >= 2 && document.getElementById('lbVoyage').textContent.includes('Stress')", 8, "voyage chart in the logbook")
    page.keyboard.press("l")
    # ashore: G steps onto the nearest island; W walks; holding a state while still leaves a mark that is saved;
    # calm held beside a stormglass clears it; G boards again
    page.evaluate("""(() => { const w = window.emotif.world; localStorage.removeItem('emotif.isles.v1.' + w.spec.seed);
      w.loadIsles(); w._setControl = w.setControl; w.setControl = () => {}; w.control = { command: 'idle', level: 0 }; })()""")
    page.keyboard.press("g")
    wait(page, "window.emotif.world.ashore", 3, "G goes ashore")
    wait(page, """(() => { const w = window.emotif.world, c = w.camera.getWorldPosition(w.camera.position.clone()), p = w.walker;
      return Math.hypot(c.x - p.x, c.z - p.z) < 0.5 && Math.abs(c.y - p.y - 1.6) < 0.6; })()""", 5, "first person at eye height ashore")
    p0 = page.evaluate("window.emotif.world.walker")
    page.keyboard.down("w"); time.sleep(2); page.keyboard.up("w")
    p1 = page.evaluate("window.emotif.world.walker")
    assert ((p1["x"] - p0["x"]) ** 2 + (p1["z"] - p0["z"]) ** 2) ** 0.5 > 0.3, "W walks ashore"
    hold = lambda v, a: page.evaluate(f"(() => {{ const w = window.emotif.world; clearInterval(w.isleHold); w.isleHold = setInterval(() => {{ w.target = {{ v: {v}, a: {a} }}; w.cur = {{ v: {v}, a: {a} }}; }}, 50); }})()")
    def mark(kind, n):
        for _ in range(4):
            t0 = time.time()
            while time.time() - t0 < 20 * TIME_SCALE:
                if page.evaluate(f"window.emotif.world.isles.counts().{kind} >= {n}"):
                    return
                time.sleep(0.25)
            page.evaluate("window.emotif.world.lookYaw += 1.3")   # that spot was water, or too near a mark (trees can stop the walk): face another way and walk on
            page.keyboard.down("w"); time.sleep(2); page.keyboard.up("w")
        raise AssertionError(f"timeout: a {kind} mark forms while standing still")
    hold(0.6, -0.4)
    mark("bloom", 1)
    wait(page, "document.getElementById('mindHint').textContent.length > 5", 2, "ashore hint")
    page.keyboard.down("w"); time.sleep(3.5); page.keyboard.up("w")
    hold(-0.5, 0.5)
    mark("stormglass", 1)
    hold(0.6, -0.4)
    wait(page, "window.emotif.world.isles.counts().cleared === 1", 12, "calm beside the stormglass clears it")
    saved = page.evaluate("JSON.parse(localStorage.getItem('emotif.isles.v1.' + window.emotif.world.spec.seed)).length")
    assert saved >= 2, "marks are saved for this world"
    page.evaluate("window.emotif.world.loadIsles()")
    assert page.evaluate("(() => { const c = window.emotif.world.isles.counts(); return c.bloom >= 1 && c.stormglass >= 1 && c.cleared === 1; })()"), "marks reload"
    assert page.evaluate("window.emotif.world.constructor.homeIsles().seed === window.emotif.world.spec.seed"), "this world is remembered as home"
    page.keyboard.press("l")
    wait(page, "!document.getElementById('lbIsles').hidden && document.getElementById('lbIsles').textContent.includes('blossom')", 3, "isles in the logbook")
    page.keyboard.press("l")
    page.evaluate("(() => { const w = window.emotif.world; clearInterval(w.isleHold); w.setControl = w._setControl; })()")
    page.keyboard.press("g")
    wait(page, "!window.emotif.world.ashore", 3, "G boards again")
    page.keyboard.press("v")
    wait(page, "window.emotif.world.viewMode === 'chase'", 3, "V switches to the follow view")
    page.click("#labBtn")
    wait(page, "!document.body.classList.contains('voyage')", 3, "Lab leaves the voyage shell")
    assert page.is_visible(".sidebar")
    page.click("#voyageBtn")
    wait(page, "document.body.classList.contains('voyage')", 3, "the lab's Voyage button opens the voyage")
    page.click("#labBtn")
    wait(page, "!document.body.classList.contains('voyage')", 3, "and Lab returns again")
    # yoked sham: real sessions are recorded; a replayed trace then drives the helm, the personal state and the world
    assert page.evaluate("window.emotif.yoke.recorded") > 8, "the real session was recorded for yoking"
    page.evaluate("""(() => { const s = { v: -0.6, a: 0.7, cmd: 'focus', lvl: 1.2, st: 'stress', live: true, calm: 0.1 };
      window.emotif.yoke.load({ kind: 'emotif-yoke', version: 1, hop: 0.25, recorded: 'test', samples: Array(40).fill(s) }); })()""")
    page.click("#dirMode button[data-v='yoked']")
    wait(page, "window.emotif.director.mode === 'yoked'", 3, "yoked sham selected")
    wait(page, """(() => { const e = window.emotif, w = e.world;
      return w.control.command === 'focus' && w.brainState === 'stress' && w.calmP === 0.1 && Math.abs(e.director.env.v + 0.6) < 0.15; })()""",
         15, "yoked: the replayed control, state and affect drive the world")
    page.set_input_files("#yokeFile", files=[{"name": "bad.json", "mimeType": "application/json", "buffer": b'{"kind": "other"}'}])
    wait(page, "!document.getElementById('yokeErr').hidden && document.getElementById('yokeErr').textContent.includes('not an Emotif')", 3, "bad trace refused")
    page.click("#dirMode button[data-v='mirror']")
    wait(page, "window.emotif.director.mode === 'mirror' && document.getElementById('yokeErr').hidden", 3, "back to mirror")
    page.close()
    print("voyage OK: start screen, sound, deck view looks around (drag and arrows), landmark card, ashore (walk, marks saved, stormglass cleared, board), V toggles view, Lab returns, yoked sham replays a trace")


def check_devices(browser, errors, port):
    """Headset viewer (relay messages drive the world), the sea's story, phone VR (motion look, split screen) and steady control."""
    page = new_page(browser, errors, viewport={"width": 1280, "height": 800})
    page.goto(f"http://127.0.0.1:{port}/index.html?voyage&viewer")
    wait(page, "window.emotif && document.body.classList.contains('viewer')", 20, "viewer mode")
    page.evaluate("""window.emotif.onRelay({ calibrated: true, seed: 12345, v: -0.5, a: 0.6, cmd: 'focus', lvl: 1.4, held: false,
      st: 'stress', live: true, calm: 0.2 })""")
    wait(page, """(() => { const e = window.emotif, w = e.world;
      return w.spec.seed === 12345 && w.control.command === 'focus' && w.brainState === 'stress' && e.relayVA.v === -0.5 && e.relayVA.a === 0.6; })()""",
         5, "a relay message drives the viewer's world")
    page.evaluate("window.emotif.onRelay({ calibrated: true, seed: 'x', v: 'NaN', a: 9, cmd: 'jump', st: 'evil', lvl: 'no' })")
    wait(page, """(() => { const e = window.emotif, w = e.world;
      return w.spec.seed === 12345 && w.control.command === 'idle' && w.brainState === null && e.relayVA.v === 0 && e.relayVA.a === 1; })()""",
         5, "a malformed relay message is clipped or ignored")
    page.close()

    page = new_page(browser, errors, viewport={"width": 1280, "height": 800})
    page.goto(f"http://127.0.0.1:{port}/index.html?voyage")
    wait(page, "window.emotif && document.body.classList.contains('voyage')", 20, "voyage shell")
    page.click("#voySteady")
    assert page.evaluate("window.emotif.mind.threshold") == 0.9, "steady control raises the bar"
    page.click("#voyBegin")
    wait(page, "document.getElementById('voyStart').hidden", 5, "begin")
    page.evaluate("(() => { const w = window.emotif.world; w.realmName = 'calm'; w.myth = null; })()")
    page.keyboard.press("k")
    wait(page, "!document.getElementById('mythCard').hidden && document.getElementById('mythText').textContent.length > 120 && document.getElementById('mythRef').textContent.startsWith('Source:')", 3, "the sea's story card")
    page.keyboard.press("Escape")
    wait(page, "document.getElementById('mythCard').hidden", 2, "Esc closes the story")
    page.evaluate("setTimeout(() => window.dispatchEvent(new DeviceOrientationEvent('deviceorientation', { alpha: 0, beta: 90, gamma: 0 })), 300)")
    page.evaluate("window.emotif.setPhoneVR('look')")
    wait(page, "window.emotif.world.phoneMode === 'look'", 3, "phone look mode")
    q0 = page.evaluate("window.emotif.world.camera.quaternion.toArray()")
    page.evaluate("window.dispatchEvent(new DeviceOrientationEvent('deviceorientation', { alpha: 40, beta: 70, gamma: 10 }))")
    page.wait_for_timeout(400)
    page.evaluate("window.dispatchEvent(new DeviceOrientationEvent('deviceorientation', { alpha: 120, beta: 95, gamma: -20 }))")
    wait(page, f"(() => {{ const q = window.emotif.world.camera.quaternion.toArray(), r = {q0}; return q.some((v, i) => Math.abs(v - r[i]) > 0.05); }})()", 3, "moving the phone turns the view")
    page.evaluate("window.emotif.setPhoneVR('stereo')")
    wait(page, "window.emotif.world.phoneMode === 'stereo' && document.body.classList.contains('phone-stereo') && !document.getElementById('phoneExit').hidden", 5, "split screen for a phone viewer")
    t0 = page.evaluate("window.emotif.world.clock")
    page.wait_for_timeout(800)
    assert page.evaluate("window.emotif.world.clock") > t0, "the split-screen view keeps rendering"
    page.click("#fitBtn")
    wait(page, "!document.getElementById('fitPanel').hidden && !document.getElementById('lensGuide').hidden", 3, "fit panel with lens lines")
    # viewer check on synthetic windows (any montage): 30-45 Hz power tripled with the viewer on is flagged on every
    # checked channel; unchanged power passes
    run_vc = """(k) => { const v = window.emotif.vcheck, n = window.emotif.engine.channels.length, P = (x) => Array.from({ length: n }, () => { const b = new Float64Array(5); b[4] = x; return b; });
      v.start(0); for (let i = 0; i <= 20; i++) v.feed({ reject: false, bandPower: P(1) }, i * 1000);
      for (let i = 0; i <= 21; i++) v.feed({ reject: false, bandPower: P(k) }, 20000 + i * 1000);
      return { phase: v.phase, r: v.result, s: v.summary() }; }"""
    vc = page.evaluate(run_vc, 3)
    assert vc["phase"] == "done" and vc["r"] and all(not r["ok"] and abs(r["ratio"] - 3) < 1e-9 for r in vc["r"]), vc
    assert "Loosen" in vc["s"], vc["s"]
    vc = page.evaluate(run_vc, 1)
    assert all(r["ok"] for r in vc["r"]) and vc["s"].startswith("No added muscle noise"), vc
    # before a session: skipped on the simulator; on a real headset, skipped after a recent pass (the check just run)
    assert page.evaluate("window.emotif.viewerCheckFirst()") is True, "no viewer check on the simulator"
    assert page.evaluate("""(async () => { const a = window.emotif, k = a.sourceKind; a.sourceKind = 'emotiv';
      a.showViewerCheck(); const r = await a.viewerCheckFirst(); a.sourceKind = k; return r && a.vcheck.phase === 'done'; })()"""), "a recent passing check is reused"
    page.click("#fitBtn")
    page.click("#phoneExit")
    wait(page, "window.emotif.world.phoneMode === 'off' && !document.body.classList.contains('phone-stereo')", 5, "exit phone VR")
    page.reload()
    wait(page, "window.emotif && document.getElementById('voySteady').checked && window.emotif.mind.threshold === 0.9", 20, "steady control is remembered")
    page.click("#voySteady")
    assert page.evaluate("window.emotif.mind.threshold") == 0.7
    page.close()
    print("devices OK: headset viewer follows relay messages (malformed ones clipped), sea story card, phone motion look and split screen, steady control")


def check_graphics_medium(browser, errors, port):
    """The HDR path on a pinned medium tier (CI renders in software, which would otherwise pick the low tier):
    no page errors, the post pass on, and a frame that is neither black nor blank."""
    import io
    import numpy as np
    from PIL import Image
    page = new_page(browser, errors, viewport={"width": 1280, "height": 800})
    page.goto(f"http://127.0.0.1:{port}/index.html?voyage&quality=medium")
    wait(page, "window.emotif && window.emotif.world.ok && document.body.classList.contains('voyage')", 30, "voyage shell (medium tier)")
    page.click("#voyBegin")
    wait(page, "document.getElementById('voyStart').hidden", 5, "begin")
    g = page.evaluate("window.emotif.world.graphics")
    assert g and g["tier"] == "medium" and g["pinned"] and g["post"] and g["pbr"], f"medium tier with the post pass: {g}"
    page.wait_for_timeout(1500)
    box = page.locator("canvas.world-canvas").first.bounding_box()
    clip = {"x": box["x"] + box["width"] * 0.3, "y": box["y"] + box["height"] * 0.3, "width": box["width"] * 0.4, "height": box["height"] * 0.35}
    img = np.asarray(Image.open(io.BytesIO(page.screenshot(clip=clip, timeout=120000))).convert("RGB"), dtype=float)
    assert img.mean() > 10 and img.std() > 3, f"medium tier frame looks black or blank (mean {img.mean():.1f}, std {img.std():.1f})"
    assert page.evaluate("window.emotif.world.graphics.post"), "the post pass stays on (pinned tier)"
    page.close()
    print(f"graphics OK: ?quality=medium draws through the HDR post pass (mean {img.mean():.0f}, std {img.std():.0f}), no page errors")


def run_without_server(browser, errors):
    """As a published artifact: one static file, no backend."""
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=os.path.join(ROOT, "web"))
    http.server.SimpleHTTPRequestHandler.log_message = lambda *a: None
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    page = new_page(browser, errors, viewport={"width": 1280, "height": 800})
    page.goto(f"http://127.0.0.1:{httpd.server_address[1]}/index.html")
    wait(page, "window.emotif && window.emotif.engine.windows > 10", 20, "standalone decoding")
    assert not page.evaluate("window.emotif.link.available")
    assert page.is_disabled("#recBtn")
    check_accessibility(page)
    check_edf_playback(page)
    page.evaluate("window.emotif.useSource('sim')")
    page.evaluate("window.emotif.go('sessions')")
    assert "server" in page.inner_text("#sessionList")
    # booth demo: self-running tour with captions, then restores the previous state
    page.evaluate("window.emotif.toggleDemo()")
    wait(page, "!document.getElementById('demoCaption').hidden && document.getElementById('demoText').textContent.length > 20", 10, "demo caption")
    wait(page, "window.emotif.engine.calibrated", 60, "demo baseline")
    wait(page, "document.getElementById('demoStep').textContent === 'Calm seas'", 20, "demo story starts")
    wait(page, "Object.keys((window.emotif.engine.last || {}).states || {}).length === 6", 20, "six states decoded from the generated Insight stream")
    wait(page, "window.emotif.world.realm.name === 'calm'", 60, "calm realm from the decoded state")
    page.evaluate("window.emotif.toggleDemo()")
    assert page.evaluate("document.getElementById('demoCaption').hidden && window.emotif.demo === null")
    check_personal_states(page)
    check_mind_control(page)
    check_inner_world(page)
    page.close()
    check_voyage(browser, errors, httpd.server_address[1])
    check_devices(browser, errors, httpd.server_address[1])
    check_graphics_medium(browser, errors, httpd.server_address[1])
    httpd.shutdown()
    print("browser-only mode OK (no server), booth demo OK")


def main():
    errors = []
    with sync_playwright() as p:
        b = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
        run_without_server(b, errors)
        run_with_server(b, errors)
        b.close()
    bad = [e for e in errors if "net::ERR" not in e]
    assert not bad, bad
    print("browser e2e OK, no console errors")


if __name__ == "__main__":
    main()
