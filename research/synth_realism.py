#!/usr/bin/env python3
"""How realistic is synthetic Insight EEG? A two-sample test: can a classifier tell real 2 s windows from synthetic
ones? AUC 0.5 = indistinguishable, 1.0 = trivially different.

Real: the 34 Emotiv Insight recordings of the stress dataset (17 people). Synthetic:
  hand-set    the app's simulator (scripts/synth_insight.py, resting drive, spontaneous blinks)
  fitted      emotif/synth.py, fitted to real recordings
The fitted generator is fitted on half of the people and tested against the other half (and swapped), so it is
never judged against the recordings it learned from. Same durations as the held-out real recordings, same causal
filter and 200 µV gate. Classifier: gradient-boosted trees, 5-fold split by recording, window-level AUC.

  python research/synth_realism.py --out results/synth_realism
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from emotif import audit  # noqa: E402
from emotif import datasets as D  # noqa: E402
from emotif import features as F  # noqa: E402
from emotif import synth  # noqa: E402

BANDS = ((1, 4), (4, 8), (8, 13), (13, 30), (30, 45))


def window_features(x, fs, channels):
    """Per gated window: log band power per electrode, inter-electrode correlations, log frontal slow peak-to-peak."""
    from scipy.signal import welch
    xf = F.filter_signal(x, fs)
    slow = audit.slow_component(xf, fs)
    N = F.window_len(fs)
    C = xf.shape[0]
    iu = np.triu_indices(C, 1)
    fr = [i for i, c in enumerate(channels) if c.upper().startswith("AF")]
    rows, n_all = [], 0
    for s in F.sliding_windows(xf, fs, 1.0):
        n_all += 1
        w = xf[:, s:s + N]
        if np.ptp(w, axis=1).max() > synth.GATE_UV:
            continue
        f, p = welch(w, fs, nperseg=int(fs), axis=1)
        bp = np.column_stack([np.log10(p[:, (f >= lo) & (f < hi)].sum(axis=1) + 1e-12) for lo, hi in BANDS]).reshape(-1)
        r = np.corrcoef(w)[iu]
        rows.append(np.concatenate([bp, r, [np.log10(np.ptp(slow[fr, s:s + N], axis=1).mean() + 1e-6)]]))
    return np.array(rows).reshape(len(rows), len(BANDS) * C + len(iu[0]) + 1), (len(rows) / max(n_all, 1))


def names(channels):
    C = len(channels)
    iu = np.triu_indices(C, 1)
    return ([f"{c} {lo}-{hi} Hz" for c in channels for lo, hi in BANDS] + [f"r {channels[i]}-{channels[j]}" for i, j in zip(*iu)]
            + ["frontal slow p2p"])


def two_sample(Xr, gr, Xs, gs):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    X = np.vstack([Xr, Xs])
    y = np.r_[np.zeros(len(Xr)), np.ones(len(Xs))]
    g = np.r_[gr, gs]
    s = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, g):
        m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=0).fit(X[tr], y[tr])
        s[te] = m.predict_proba(X[te])[:, 1]
    return float(roc_auc_score(y, s))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/synth_realism")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    import synth_insight as SI   # the app's hand-set simulator
    trials = D.LOADERS["stress_insight"]("data/external/stress_insight")
    ch, fs = trials[0].channels, trials[0].fs
    people = sorted({t.subject for t in trials})
    rng = np.random.default_rng(a.seed)
    halves = [people[0::2], people[1::2]]
    res = {"folds": [], "feature_names": names(ch)}
    for k in (0, 1):
        fit_on, test_on = halves[k], halves[1 - k]
        P = synth.fit([t for t in trials if t.subject in fit_on])
        real = [t for t in trials if t.subject in test_on]
        R, gR, pr = [], [], []
        for i, t in enumerate(real):
            X, kept = window_features(t.x, fs, ch); R.append(X); gR += [f"real{i}"] * len(X); pr.append(kept)
        fold = {"fit_people": len(fit_on), "test_people": len(test_on), "spectral_fit_rmse_log10": P["spectral_fit_rmse_log10"],
                "real_kept": float(np.mean(pr))}
        for kind in ("hand-set", "fitted"):
            S, gS, ps = [], [], []
            for i, t in enumerate(real):
                sec = t.x.shape[1] / fs
                if kind == "fitted":
                    x = synth.Participant(P, rng).generate(sec)
                else:
                    x, _, _ = SI.synthesize([SI.seg(sec, SI.drive())], SI.Person(rng), rng, fs)
                X, kept = window_features(x, fs, ch); S.append(X); gS += [f"{kind}{i}"] * len(X); ps.append(kept)
            Xr, Xs = np.vstack(R), np.vstack(S)
            auc = two_sample(Xr, np.array(gR), Xs, np.array(gS))
            smd = (Xs.mean(0) - Xr.mean(0)) / (Xr.std(0) + 1e-9)
            top = np.argsort(-np.abs(smd))[:5]
            fold[kind] = {"auc_real_vs_synthetic": auc, "kept_after_gate": float(np.mean(ps)),
                          "median_abs_smd": float(np.median(np.abs(smd))),
                          "largest_differences": [[res["feature_names"][j], float(smd[j])] for j in top]}
            print(f"fold {k} {kind:9s} AUC {auc:.3f}  median |SMD| {np.median(np.abs(smd)):.2f}  kept {np.mean(ps):.2f} (real {np.mean(pr):.2f})")
        res["folds"].append(fold)
    for kind in ("hand-set", "fitted"):
        res[kind] = {"auc_mean": float(np.mean([f[kind]["auc_real_vs_synthetic"] for f in res["folds"]])),
                     "median_abs_smd_mean": float(np.mean([f[kind]["median_abs_smd"] for f in res["folds"]]))}
    full = synth.fit(trials)
    os.makedirs(os.path.join(ROOT, "emotif", "data"), exist_ok=True)
    with open(os.path.join(ROOT, "emotif", "data", "synth_fitted_insight.json"), "w") as f:
        json.dump(full, f)
    with open(os.path.join(a.out, "synth_realism.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(f"hand-set AUC {res['hand-set']['auc_mean']:.3f} | fitted AUC {res['fitted']['auc_mean']:.3f}")


if __name__ == "__main__":
    main()
