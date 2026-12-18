#!/usr/bin/env python3
"""Permutation test for the one cross-game transfer that research/riemann_align.py found: arousal from re-centred
covariance (brain-only: what the face indices predict removed). Same evaluation as section 3g's permutation test:
each permutation shuffles labels among each person's own windows, then reruns the cross-game evaluation (train on one
pair of games in 27 people, test on the other pair in the 28th, both directions). Observed and null use the same
pipeline and hop.

  python research/riemann_perm.py --perms 100 --hop 2 --out results/riemann_align
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from emotif import datasets as D  # noqa: E402
from riemann_align import SPLITS, VARIANTS, auc, build, face_design, features, fit_eval  # noqa: E402


def cross_auc(X, A, y, d, fh, target):
    per = []
    for s in np.unique(d["subject"]):
        te = d["subject"] == s
        a = []
        for trg, teg in SPLITS[target]:
            tr_m, te_m = ~te & np.isin(d["game"], trg), te & np.isin(d["game"], teg)
            a.append(auc(y[te_m], fit_eval(X, A, y, tr_m, te_m, fh)))
        per.append(np.nanmean(a) if np.any(np.isfinite(a)) else np.nan)
    return float(np.nanmean(per))   # a person whose test windows hold one class under a shuffle has no AUC


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--perms", type=int, default=100)
    ap.add_argument("--hop", type=float, default=2.0)
    ap.add_argument("--variant", default="recentred_brain_only")
    ap.add_argument("--target", default="arousal")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/riemann_align")
    a = ap.parse_args(argv)
    t0 = time.time()
    d = build(D.LOADERS["gameemo_raw"]("data/external/gameemo"), lambda t: 0, a.hop)
    ref, bands, fh = VARIANTS[a.variant]
    A = face_design(d["face"])
    X = A if fh == "only" else features(d, "recentred", bands=bands)
    y = (np.array([D.GAMEEMO_VA[g + 1][0 if a.target == "valence" else 1] for g in d["game"]]) > 0).astype(int)
    obs = cross_auc(X, A, y, d, fh, a.target)
    print(f"observed cross-game AUC {obs:.3f}", flush=True)
    rng = np.random.default_rng(a.seed)
    null = []
    for k in range(a.perms):
        yp = y.copy()
        for s in np.unique(d["subject"]):
            idx = np.where(d["subject"] == s)[0]
            yp[idx] = y[rng.permutation(idx)]
        null.append(cross_auc(X, A, yp, d, fh, a.target))
        if (k + 1) % 10 == 0:
            print(f"  {k + 1} perms, null mean {np.nanmean(null):.3f}", flush=True)
    null = np.array(null)
    assert np.all(np.isfinite(null)), "every permutation must give a finite AUC"
    p = (1 + np.sum(np.abs(null - 0.5) >= abs(obs - 0.5))) / (1 + len(null))
    res = {"variant": a.variant, "target": a.target, "hop_s": a.hop, "observed_auc": obs, "perms": a.perms,
           "null_mean": float(null.mean()), "null_95": [float(np.percentile(null, 2.5)), float(np.percentile(null, 97.5))],
           "p_two_sided": float(p), "seconds": round(time.time() - t0, 1)}
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f"riemann_perm_{a.target}_{a.variant}.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
