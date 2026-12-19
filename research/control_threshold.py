"""Focus/relax control: fixed vs self-adapting threshold, on the Emotiv Insight stress recordings.

The app's AlphaControl (app/src/interact.ts) issues "focus" when the smoothed posterior-alpha drop stays above a
threshold for 1 s. This replays each recording's Pz alpha z-score through that rule and counts:

* unintended commands per minute on the recordings as recorded (nobody was trying to command anything), and
* hit rate when a 6 s alpha drop of `delta` z is added every 40 s (a stand-in for a deliberate focus attempt):
  a hit is a focus command within 6 s of the drop's start.

Variants: the fixed threshold at several heights, and an adaptive one that centres the level on its own running
mean and sets the bar to k x its running mean-absolute-deviation (90 s time constant, updated only while idle).

Result (Dec 18 2026, 16 people, 32 recordings): the adaptive rule is not better. At equal unintended-command
rates it answers fewer deliberate drops than a fixed bar; it only narrows the spread between people. The app
keeps the fixed bar and offers "Steady control" (0.9 instead of 0.7). Exploratory; the intent epochs are simulated.

    python research/control_threshold.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
from scipy.signal import welch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from emotif import datasets as D, features as F  # noqa: E402

HOP = 0.25
EP, GAP, LAT = 6.0, 40.0, 6.0


def alpha_z(t, gate=200.0):
    """Pz alpha/total (log) per 0.25 s hop, z-scored to the first 60 s; windows whose Pz peak-to-peak > gate µV are NaN."""
    fs, N = t.fs, F.window_len(t.fs)
    pz = t.channels.index("Pz")
    x = t.x if t.filtered else F.filter_signal(t.x, fs)
    starts = list(range(0, x.shape[1] - N + 1, int(HOP * fs)))
    seg = np.stack([x[pz, s:s + N] for s in starts])
    ok = np.ptp(seg, axis=1) <= gate
    f, p = welch(seg, fs, nperseg=N, axis=-1)
    r = np.log(p[:, (f >= 8) & (f <= 13)].sum(1) / p[:, (f >= 1) & (f <= 45)].sum(1))
    base = ok & (np.arange(len(r)) * HOP < 60)
    if base.sum() < 40:
        base = ok
    if base.sum() < 40:
        return None
    z = (r - r[base].mean()) / (r[base].std() + 1e-9)
    z[~ok] = np.nan
    return z


def run_control(z, dt=HOP, mode="fixed", T0=0.7, k=2.5, tau=1.5, dwell=1.0, tau_stat=90.0, tmin=0.5, tmax=2.0):
    """AlphaControl over one recording; returns 0 idle / 1 focus / 2 relax per window."""
    a1, a2 = 1 - np.exp(-dt / tau), 1 - np.exp(-dt / tau_stat)
    level, cmd, pend, since, m, d = 0.0, 0, 0, 0.0, 0.0, T0 / (1.2533 * k)
    out = np.zeros(len(z), int)
    for i, zi in enumerate(z):
        held = not np.isfinite(zi)
        if not held:
            level += a1 * (-zi - level)
        if mode == "adaptive":
            if cmd == 0 and not held:
                m += a2 * (level - m)
                d += a2 * (abs(level - m) - d)
            T, c = min(tmax, max(tmin, k * 1.2533 * d)), level - m
        else:
            T, c = T0, level
        want = cmd if held else (1 if c > T else 2 if c < -T else 0)
        if want != pend:
            pend, since = want, 0.0
        else:
            since += dt
        if cmd != 0 and not held and ((cmd == 1 and c < T / 2) or (cmd == 2 and c > -T / 2)):
            cmd = 0
        if cmd == 0 and want != 0 and since >= dwell:
            cmd = want
        out[i] = cmd
    return out


def evaluate(Z, cfg, delta):
    fa, hit = [], []
    for zs in Z.values():
        n_fa, mins, h, ne = 0, 0.0, 0, 0
        for z in zs:
            zz, w = z.copy(), len(z)
            ep = np.zeros(w, bool)
            starts = np.arange(int(70 / HOP), w - int((EP + LAT) / HOP), int(GAP / HOP))
            for s in starts:
                zz[s:s + int(EP / HOP)] -= delta
                ep[s:s + int((EP + 2) / HOP)] = True
            c = run_control(zz, **cfg)
            on = np.flatnonzero((c[1:] != 0) & (c[:-1] == 0)) + 1
            n_fa += len(on[~ep[on]] if delta > 0 else on)
            mins += ((~ep).sum() if delta > 0 else w) * HOP / 60
            for s in starts:
                ne += 1
                h += bool(np.any(c[s:s + int(LAT / HOP)] == 1))
        fa.append(n_fa / mins)
        hit.append(h / max(ne, 1))
    return np.array(fa), np.array(hit)


def main():
    trials = D.LOADERS["stress_insight"](os.path.join(ROOT, "data", "external", "stress_insight"))
    Z: dict = {}
    for t in trials:
        z = alpha_z(t)
        if z is not None:
            Z.setdefault(t.subject, []).append(z)
    print(f"{len(Z)} people, {sum(len(v) for v in Z.values())} recordings")
    print(f"{'rule':<16}{'unintended/min':>16}{'worst person':>14}{'hit (1 z drop)':>16}")
    for name, cfg in [(f"fixed {T}", dict(mode="fixed", T0=T)) for T in (0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.4)] + \
                     [(f"adaptive k={k}", dict(mode="adaptive", k=k)) for k in (1.5, 2.0, 2.5, 3.0)]:
        fa, _ = evaluate(Z, cfg, 0.0)
        _, hi = evaluate(Z, cfg, 1.0)
        print(f"{name:<16}{fa.mean():>16.2f}{fa.max():>14.2f}{hi.mean():>16.3f}")


if __name__ == "__main__":
    main()
