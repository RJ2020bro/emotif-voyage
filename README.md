# Emotif Voyage

[![CI](https://github.com/RJ2020bro/emotif-voyage/actions/workflows/ci.yml/badge.svg)](https://github.com/RJ2020bro/emotif-voyage/actions/workflows/ci.yml) ![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)

The player stands on the deck of a ship. The sea around them is built from their brain state, two seconds at a time.

Emotif Voyage reads EEG from a consumer headset (Emotiv Insight by default), decodes emotional state with facial muscle removed, and turns it into a procedural, mythic sea viewed in 360°, on screen or in a VR headset. Seas of stress, anxiety, anger or low mood are *stages*: the only way out is to calm down. Focus and relaxation steer the ship and light lanterns. Every cleared stage is logged, so the session becomes a measured record of how fast the player regulates.

**Live:** https://rj2020bro.github.io/emotif-voyage/ (no headset needed: a simulated mind sails until one is connected)

## The loop
```
EEG ─▶ filter ─▶ face indices (blink, jaw) ─▶ artifact repair ─▶ band features ─▶ brain-only decoder ─▶ state
                                                                                                        │
       ┌────────────────────────────────────────────────────────────────────────────────────────────────┘
       ▼
 sea, sky, weather, sail ── negative state? ─▶ stage: headwind, gate closed, breathing pace in the swell
       ▲                                         calm meter fills only while the player is calmer than their bar
       │                                         gate opens ─▶ haven ─▶ logbook: seconds, level, breath guide
       └── focus / relax ─▶ helm (port · ahead · starboard), full sail, lantern
```

## What it does
- **360° from the deck.** The player stands on the foredeck at eye height, bow and rails ahead, sail behind. Drag to look anywhere; `V` switches to the follow camera. The same rig drives WebXR, so a Quest or Vision Pro sees the identical view.
- **Regulation stages.** A negative state that holds for 2 s turns the current sea into a stage. Headwind slows the ship to 35 % until a calm meter fills, which only moves while the decoded calm is above a personal bar. The bar adapts (0.25–0.55), so the stage stays hard. A 6-breaths-per-minute pace runs through the swell, the ship's bob and the lantern.
- **Brain-only control.** A selector sweeps port, ahead and starboard; sustained focus takes the highlighted move. Relaxing shortens sail. Near a dark landmark, focus kindles the lantern and relaxing sends the flame to light it. Control freezes whenever the face is active, so blinking or clenching does nothing.
- **A ship that reflects the player.** Sail colour follows the state, the sail reefs with the calm meter and billows with speed, and a gold band is added for every stage cleared. The hull takes on the build of the sea it enters: Norse prow, Polynesian outrigger, junk battens, Greek oculus, papyrus stern, skin hull.
- **Twelve traditions, 27 myths, 23 kinds of monument.** Greek, Polynesian, Celtic, Norse, Egyptian, Japanese, Chinese, Hindu, Aztec, Mesopotamian, Inuit and Slavic seas. Tap any monument for a card on what it is, with its source; press `K` or tap the sea's name for the story behind the current sea.
- **A sea with sound.** Procedural sound with no recordings: the swell (which follows the breathing pace during a stage), foam along the hull, wind that rises with the storm, the hull's creak, soft bells when a stage begins, the gate opens or a lantern is lit, and a distant whale. `M` mutes.
- **A living sea.** Foam wake and bow wave, spray at the stem, rigging and a pennant streaming in the wind, a caged masthead lantern that lights the deck at night, dolphins alongside in calm states, and a humpback that sometimes surfaces, blows and dives. Each state regrades the sky: drowsy seas are true night with a moon, its path on the water, shooting stars and a glowing wake; storm seas go grey and take the sun off the water.
- **Ashore: islands that remember.** At an anchorage the ship heaves to and focus puts the player ashore. On foot, sustained focus walks them where they look. Standing still while one state holds for 6 s leaves a lasting mark there: a blossom tree (calm), a lit standing stone (bright, engaged), a cairn (low, quiet) or stormglass (unsettled), which clears only after a return visit with calm held beside it. Marks are saved per world, and the start screen offers a return to the same isles. Walk into the shallows at the landing to board. Trees, rocks and ruins block the way on foot, and VR adds a comfort vignette while walking.
- **Logbook.** Seconds per stage (the learning curve), difficulty level and breathing-guide use, exported as CSV, and a chart of the voyage: each chapter in time order, the share of time in each state and every storm cleared.
- **Yoked sham control.** Every real session is recorded window by window; a sham session replays one, so it has real pacing, stages and helm moves while the link to the present brain is cut. Traces can be exported and imported (Lab → How the world responds).

## Why the decoder is different
Consumer headsets sit where blinks and jaw muscle are many times larger than brain signals, and both change with emotion. Emotif measures that facial activity in every window and removes what it explains before decoding. Three findings shape the design (full numbers in `docs/RESULTS.md`):

| Test | Result |
|---|---|
| Face-only vs EEG, real Muse data | 0.693 vs 0.689 (chance 0.333): the face alone matches the EEG |
| Brain-only decoder, 28 new people | face share of the output 52 % → 6–9 %, for 2–5 points of accuracy |
| **Cross-stimulus test**, GAMEEMO | valence AUC 0.63–0.79 within games → 0.47–0.50 on unseen games (every upper 95 % bound ≤ 0.55), for linear, MLP and tree models |
| Jaw clench in the closed loop | changes the world in 67 % of windows (standard) → 25 % (brain-only); p = 1.5e-8, 28/28 people |

The cross-stimulus result is why the world adapts to *each person*: a short calibration learns each person's own calm and stress, is tested on blocks it never saw against label shuffles, and a state drives the world only if it passes.

## Run it
```bash
pip install -r requirements.txt
python -m emotif.server            # http://localhost:8000
```
Or open `web/index.html` directly: the simulator, replay and the whole world run with no server.

- **Emotiv Insight / EPOC X:** EMOTIV Launcher signed in → Lab → Setup → *Emotiv Insight / EPOC X* → the Cortex client ID and secret. Without a raw-EEG licence it falls back to Emotiv's band-power stream (the world and markers run; personal models need raw EEG).
- **Muse, OpenBCI, 40 BrainFlow boards, LSL, EDF/CSV replay:** Lab → Setup. See `docs/HARDWARE.md`.
- **VR:** open the live page in the headset's browser and press *VR*.
- **Headset or phone as a viewer:** run `python -m emotif.server --host 0.0.0.0 --https` on the computer that reads the EEG and open Emotif there with the headset connected. On a Quest, or a phone, open `https://<that computer>:8000/?voyage&viewer` and accept the self-signed certificate once (WebXR needs HTTPS). The viewer receives the decoded state, brain control and world seed every window; no EEG leaves the computer.
- **Phone VR:** on a phone, *Phone VR* turns the view as the phone moves; tap again for a split screen to slide into a Cardboard-style viewer. On Android, Chrome's own *VR* button also works with Cardboard viewers.
- **Steady control:** a start-screen option that raises the focus/relax bar from 0.7 to 0.9 z. On 32 Insight recordings it cut unintended commands from 3.2 to 2.2 per minute in a simplified replay, at the cost of answering fewer deliberate ones (`docs/RESULTS.md` §3j).
- **More data (Dec 2026):** two new public Emotiv sets (118 people) tested in `research/more_data.py` (`docs/RESULTS.md` §3k). The focus command fired as often during rest as during a puzzle, and emotion decoders trained on GAMEEMO scored at chance on 88 new people watching other stimuli. The world is driven by the player's own trained alpha control and the shipped decoders, not by a claim to read emotions.
- **Older laptops:** Lab → World → *Performance mode* (lower resolution, nearer horizon). The renderer also adapts its resolution to hold 50–60 fps.

| Key | |
|---|---|
| drag or arrow keys | look around (deck view) |
| tap / click | open a monument's card |
| `V` | deck / follow camera |
| `M` | sound on / off |
| `L` | logbook |
| `F` | full screen |
| `G` | go ashore / board |
| `W` (ashore) | walk in the gaze direction |
| `K` | the story of the current sea |

## Build and test
```bash
cd app && npm install && npm run build     # -> web/index.html (EMOTIF_VOYAGE=0 builds the lab-first layout)
./run_tests.sh                             # parity, cleaning, training, server, app, replay, full browser run incl. VR rig and voyage
```

## Layout
```
app/src/     TypeScript app: engine, cleaning, decoder, sources (Cortex, Muse, OpenBCI, LSL), world, terrain (worker), main
emotif/      Python twin of the pipeline, server, recorder, audit
research/    decoders, cross-stimulus test, face audit, closed-loop audit, figures
results/     every number in docs/RESULTS.md, with the script that made it
docs/        RESULTS · METHODOLOGY · RESEARCH_PLAN · LITERATURE · HARDWARE · DATASETS
```

## Limits
- Emotion from EEG is noisy and person-specific. This is a regulation and research tool, not a diagnosis or treatment.
- Public-data decoders don't transfer across stimuli (above); the personal calibration is what makes live states meaningful.
- Focus/relax control reads posterior alpha and needs a few seconds per action.

Data: GAMEEMO (Alakus et al. 2020), Bird et al. (2018), EEGdenoiseNet (Zhang et al. 2021). Image credits: `docs/IMAGE_CREDITS.md`.

## Page weight (Dec 2026)

The figures and textures embedded in `web/index.html` are now stored as WebP: figures lossless (identical pixels), photos and the leaf sprite at quality 90. `python scripts/webp_assets.py` regenerates them; `app/build.mjs` uses a `.webp` file whenever one sits next to the original and falls back to the PNG or JPEG otherwise.

| | Before | After |
|---|---|---|
| `web/index.html` | 4,720 KB | 3,176 KB |
| Load on a 10 Mbit/s link, 60 ms latency (3 runs, headless Chromium) | 4.76 to 4.84 s | 3.38 to 3.54 s |
| Start button visible | 5.16 to 5.36 s | 3.78 to 3.95 s |

Frame rate is unchanged (the renderer is GPU-bound and already scales its resolution to hold frame time).

## Privacy

EEG is decoded in the browser and never uploaded. The full policy is in [`web/privacy.html`](web/privacy.html), published next to the app. Emotif Voyage is a relaxation game and research tool; it does not diagnose or treat any condition.
