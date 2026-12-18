#!/usr/bin/env python3
"""The fitted synthetic-EEG generator (emotif/synth.py): finite output of the right shape, reproducible from a seed,
spectra that follow the fitted parameters, blinks where the person blinks, and the spectral fit recovering a known
spectrum. Needs no dataset: uses the bundled population parameters (emotif/data/synth_fitted_insight.json)."""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from emotif import synth  # noqa: E402


def main():
    P = json.load(open(os.path.join(ROOT, "emotif", "data", "synth_fitted_insight.json")))
    assert P["synthetic_generator"] is True and P["channels"] == ["AF3", "T7", "Pz", "T8", "AF4"]
    fs = P["fs"]

    # reproducible, finite, right shape
    a = synth.Participant(P, np.random.default_rng(3)).generate(30)
    b = synth.Participant(P, np.random.default_rng(3)).generate(30)
    assert a.shape == (5, int(30 * fs)) and np.all(np.isfinite(a)) and np.array_equal(a, b)

    # without transients and blinks, the spectrum follows the person's fitted model (within 0.3 log10 units, 2-30 Hz)
    from scipy.signal import welch
    rng = np.random.default_rng(1)
    p = synth.Participant(P, rng, typical=1.0)
    x = p.generate(600, blinks=False, artifacts=False)
    f, S = welch(x, fs, nperseg=int(2 * fs), axis=1)
    m = (f >= 2) & (f <= 30)
    for c in range(5):
        err = np.abs(np.log10(S[c, m]) - synth._model(f[m], p.spec[c]))
        assert np.median(err) < 0.3, (c, float(np.median(err)))

    # eyes closed: doubling alpha power raises 8-12 Hz power at Pz
    x2 = synth.Participant(P, np.random.default_rng(1), typical=1.0).generate(600, blinks=False, artifacts=False, alpha_gain=np.full(5, 2.0))
    _, S2 = welch(x2, fs, nperseg=int(2 * fs), axis=1)
    band = (f >= 8) & (f <= 12)
    assert S2[2, band].sum() > 1.3 * S[2, band].sum()

    # blinks: frontal slow peaks at about the person's rate
    from emotif import audit
    q = synth.Participant(P, np.random.default_rng(5), typical=1.0)
    y = q.generate(300, artifacts=False)
    rate, _, _ = synth._blinks(audit.slow_component(y, fs), fs, [0, 4])
    assert 0.4 * q.blink_rate < rate < 1.8 * q.blink_rate, (rate, q.blink_rate)

    # the spectral fit recovers a known spectrum
    ff = np.linspace(0.5, 64, 128)
    true = np.array([1.2, 1.4, -1.0, 0.8, 10.2, 1.3, 0.2, 21.0, 4.0])
    got, rmse = synth.fit_spectrum(ff, synth._model(ff, true))
    assert rmse < 0.02 and abs(got[4] - 10.2) < 0.3 and abs(got[1] - 1.4) < 0.2, (got, rmse)
    print("synth OK: reproducible, spectra follow the fit, alpha gain, blink rate, spectral fit recovers a known model")


if __name__ == "__main__":
    main()
