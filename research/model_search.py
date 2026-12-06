#!/usr/bin/env python3
"""Model search for the brain-only decoder: which classifier, and does label-free per-person alignment help?

Same windows, features and leave-one-person-out (LOSO) test as research/brain_decoder.py (GAMEEMO, 28 people,
2 s hop, cached in results/brain_gameemo_v2/cache.npz). Input is always the deployed brain-only features
(brain_live: cleaned region features minus their ridge prediction from the live face indices), so every model is
held to the same face-leakage measure.

Alignment (no labels, usable live):
  none      features as the app computes them (z-scored to the person's resting baseline)
  causal    subtract the running mean of the person's own windows so far in the recording (expanding window),
            i.e. re-centre each person on themselves as the session goes; the app can do this live
  session   subtract the mean of the whole recording (needs the future: an upper bound, not deployable live)

Classifiers: logistic regression (the deployed one), shrinkage LDA, gradient-boosted trees, a small MLP, and a
soft-voting ensemble of the three best single models.

Reports per target: balanced accuracy (chance 0.5), face R^2 of the decoder's continuous output (lower = less face),
and, for the winner and the deployed baseline, a recording-level permutation p-value.

  python research/model_search.py --out results/model_search --perms 50
"""
import argparse
import json
import os
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from emotif import audit  # noqa: E402
from brain_decoder import face_leakage, std  # noqa: E402

CACHE = "results/brain_gameemo_v2/cache.npz"


def brain_features(d, tr, te):
    """The deployed brain-only design (brain_decoder 'brain_live')."""
    E = d["eeg_cleaned"]
    return audit._residualize(E[tr], E[te], d["face_live"][tr], d["face_live"][te])


def align(X, groups, mode):
    if mode == "none":
        return X
    out = np.empty_like(X)
    for g in np.unique(groups):
        ix = np.flatnonzero(groups == g)          # windows of one recording, in time order
        Xi = X[ix]
        if mode == "session":
            out[ix] = Xi - Xi.mean(0)
        else:                                      # causal: running mean of this recording's windows up to now
            c = np.cumsum(Xi, axis=0) / np.arange(1, len(ix) + 1)[:, None]
            out[ix] = Xi - c
    return out


def make(name):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    if name == "lr":
        return LogisticRegression(C=0.3, max_iter=3000)
    if name == "lda":
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    if name == "hgb":
        return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=0)
    if name == "mlp":
        return MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-2, early_stopping=True, max_iter=300, random_state=0)
    raise ValueError(name)


def loso(d, y, models, mode, Xcache=None):
    """LOSO with one or several models (several = soft-voting ensemble). Returns predictions and the continuous
    output (expected class value) the app would show."""
    pred = np.full(len(y), np.nan)
    dec = np.zeros(len(y))
    ok = ~np.isnan(y)
    for s in np.unique(d["subject"]):
        te = (d["subject"] == s) & ok
        tr = (d["subject"] != s) & ok
        if not te.any():
            continue
        key = (s, mode)
        if Xcache is not None and key in Xcache:
            Xtr, Xte = Xcache[key]
        else:
            Xtr, Xte = brain_features(d, tr, te)
            Xtr, Xte = align(Xtr, d["group"][tr], mode), align(Xte, d["group"][te], mode)
            Xtr, Xte = std(Xtr, Xte)
            if Xcache is not None:
                Xcache[key] = (Xtr, Xte)
        P = None
        for m in models:
            clf = make(m).fit(Xtr, y[tr])
            p = clf.predict_proba(Xte)
            P = p if P is None else P + p
            classes = clf.classes_
        P /= len(models)
        pred[te] = classes[P.argmax(1)]
        dec[te] = P @ classes.astype(float)
    return pred, dec


def main(argv=None):
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/model_search")
    ap.add_argument("--perms", type=int, default=0)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    d = dict(np.load(CACHE, allow_pickle=False))
    print(f"{len(d['subject'])} windows, {len(np.unique(d['subject']))} people")
    res, rng = {}, np.random.default_rng(0)
    for t in ["valence", "arousal"]:
        y = d["y_" + t]
        ok = ~np.isnan(y)
        classes = np.unique(y[ok])
        res[t] = {}
        Xc = {}
        for mode in ["none", "causal", "session"]:
            for m in ["lr", "lda", "hgb", "mlp"]:
                t0 = time.time()
                pred, dec = loso(d, y, [m], mode, Xc)
                r = {"bacc": audit.balanced_accuracy(y[ok], pred[ok], classes), "face_r2": face_leakage(d, dec, ok)}
                res[t][f"{m}|{mode}"] = r
                print(f"{t:8s} {m:4s} align={mode:8s} bacc {r['bacc']:.3f}  face R^2 {r['face_r2']:+.3f}  ({time.time() - t0:.0f} s)", flush=True)
        # ensemble of the three best single models among the deployable alignments (none, causal)
        live = {k: v for k, v in res[t].items() if not k.endswith("|session")}
        best_mode = max(["none", "causal"], key=lambda md: max(v["bacc"] for k, v in live.items() if k.endswith("|" + md)))
        top = sorted([k for k in live if k.endswith("|" + best_mode)], key=lambda k: -live[k]["bacc"])[:3]
        mods = [k.split("|")[0] for k in top]
        pred, dec = loso(d, y, mods, best_mode, Xc)
        r = {"bacc": audit.balanced_accuracy(y[ok], pred[ok], classes), "face_r2": face_leakage(d, dec, ok), "members": mods}
        res[t][f"ensemble|{best_mode}"] = r
        print(f"{t:8s} ensemble({'+'.join(mods)}) align={best_mode} bacc {r['bacc']:.3f}  face R^2 {r['face_r2']:+.3f}", flush=True)
        # the winner among deployable single models, by accuracy, among those that keep face R^2 below 0.10
        cands = {k: v for k, v in res[t].items() if not k.endswith("|session") and not k.startswith("ensemble") and v["face_r2"] < 0.10}
        win = max(cands, key=lambda k: cands[k]["bacc"])
        res[t]["winner"] = win
        if a.perms:
            for key in dict.fromkeys(["lr|none", win]):
                mods = res[t][key].get("members") or [key.split("|")[0]]
                mode = key.split("|")[1]
                dd = dict(d, y=np.where(ok, y, 0))
                nulls = []
                for _ in range(a.perms):
                    yp = audit.permute_recordings(dd, rng)
                    pp, _ = loso(d, np.where(ok, yp, np.nan), mods, mode, Xc)
                    nulls.append(audit.balanced_accuracy(yp[ok], pp[ok], classes))
                nv = np.array(nulls)
                res[t][key]["p_perm"] = float((1 + np.sum(nv >= res[t][key]["bacc"])) / (1 + len(nv)))
                res[t][key]["null_95"] = float(np.percentile(nv, 95))
                print(f"{t:8s} {key}: permutation p = {res[t][key]['p_perm']:.3f} (null 95th pct {res[t][key]['null_95']:.3f})", flush=True)
    with open(os.path.join(a.out, "model_search.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("winners:", {t: res[t]["winner"] for t in res})


if __name__ == "__main__":
    main()
