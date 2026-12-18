#!/usr/bin/env python3
"""Does per-person re-centring of the EEG covariance help decoders transfer to new people, and to new stimuli?

Spatial covariance in the theta, alpha and beta bands, mapped to the tangent space of the SPD manifold (Barachant et
al. 2012). "Global": every window is referred to one mean covariance fitted on the training people. "Re-centred":
each person's windows are referred to that person's own mean covariance (Zanini et al. 2018; Euclidean-alignment
family, He & Wu 2019). The person's mean uses no labels; in the app it comes from the resting baseline.

Evaluated exactly as section 3g (research/cross_game.py), leave-one-person-out, logistic regression:
  GAMEEMO   same games, new people  |  other games, new people (the cross-stimulus test)
            |  own games -> own other games (a personal model asked to transfer across stimuli)
  Insight stress (17 people, horror vs music)  new people
Per-person AUC, bootstrap 95 % CI over people. Face share: R^2 of the held-out decoder output explained by the
window's eye and jaw indices (audit.face_indices, mean over electrodes).

  python research/riemann_align.py --out results/riemann_align [--fast]
"""
import argparse
import json
import os
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from emotif import audit  # noqa: E402
from emotif import datasets as D  # noqa: E402
from emotif import features as F  # noqa: E402

BANDS = ((4.0, 8.0), (8.0, 13.0), (13.0, 30.0))
GATE_UV = 200.0           # the app's amplitude gate (peak-to-peak after filtering)
SHRINK = 0.05
SPLITS = {"valence": [((0, 1), (2, 3)), ((2, 3), (0, 1))], "arousal": [((0, 2), (1, 3)), ((1, 3), (0, 2))]}


def _sym_fn(C, fn):
    w, V = np.linalg.eigh(C)
    return (V * fn(np.maximum(w, 1e-12))[..., None, :]) @ np.swapaxes(V, -1, -2)


def logm(C): return _sym_fn(C, np.log)
def expm(C): return _sym_fn(C, np.exp)
def isqrtm(C): return _sym_fn(C, lambda w: 1.0 / np.sqrt(w))


def mean_cov(Cs):
    """Log-Euclidean mean of (n, c, c) SPD matrices."""
    return expm(logm(Cs).mean(axis=0))


def tangent(Cs, R):
    """(n, c, c) -> (n, c(c+1)/2): log of R^-1/2 C R^-1/2, upper triangle, off-diagonals x sqrt 2."""
    P = isqrtm(R)
    L = logm(P @ Cs @ P)
    c = Cs.shape[-1]
    iu = np.triu_indices(c)
    wgt = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
    return L[:, iu[0], iu[1]] * wgt


def windows(trial, hop=1.0):
    """Covariances (n, bands, c, c) and face indices (n, 3) of the 2 s windows that pass the amplitude gate."""
    from scipy.signal import butter, sosfilt
    x = trial.x if trial.filtered else F.filter_signal(trial.x, trial.fs)
    fs = trial.fs
    slow = audit.slow_component(x, fs)
    xb = [sosfilt(butter(4, b, "bandpass", fs=fs, output="sos"), x, axis=1) for b in BANDS]   # causal, as live
    N, c = F.window_len(fs), x.shape[0]
    covs, face = [], []
    for s in F.sliding_windows(x, fs, hop):
        w = x[:, s:s + N]
        if np.ptp(w, axis=1).max() > GATE_UV:
            continue
        cb = []
        for b in xb:
            seg = b[:, s:s + N]
            seg = seg - seg.mean(axis=1, keepdims=True)
            C = seg @ seg.T / N
            cb.append((1 - SHRINK) * C + SHRINK * np.trace(C) / c * np.eye(c))
        covs.append(cb)
        face.append(audit.face_indices(slow[:, s:s + N], w, fs))           # (C, 3) per electrode
    return np.array(covs), np.array(face)


def build(trials, label_of, hop):
    rows = {"cov": [], "face": [], "y": [], "subject": [], "game": []}
    for t in trials:
        C, fc = windows(t, hop)
        if not len(C):
            continue
        rows["cov"].append(C); rows["face"].append(fc)
        rows["y"] += [label_of(t)] * len(C); rows["subject"] += [t.subject] * len(C)
        rows["game"] += [int(t.trial_id[-1]) - 1 if t.dataset == "gameemo" else 0] * len(C)
    return {"cov": np.concatenate(rows["cov"]), "face": np.concatenate(rows["face"]), "y": np.array(rows["y"]),
            "subject": np.array(rows["subject"]), "game": np.array(rows["game"])}


def face_design(fc):
    """Per-window face covariates: every electrode's eye and jaw indices and their squares (as in brain_live)."""
    f = fc.reshape(len(fc), -1)
    return np.hstack([f, f ** 2])


def residualize(Xtr, Xte, Atr, Ate, alpha=1.0):
    """Remove what the face covariates predict (ridge fitted on training rows only)."""
    from sklearn.linear_model import Ridge
    ma, sa = Atr.mean(0), Atr.std(0) + 1e-9
    r = Ridge(alpha=alpha).fit((Atr - ma) / sa, Xtr)
    return Xtr - r.predict((Atr - ma) / sa), Xte - r.predict((Ate - ma) / sa)


def features(d, mode, ref_mask=None, bands=None):
    """Tangent features for every window. mode 'global': one reference per band from the windows in ref_mask
    (the training people); 'recentred': each person's own mean (all of that person's windows; no labels)."""
    blocks = []
    for b in (bands if bands is not None else range(d["cov"].shape[1])):
        Cb = d["cov"][:, b]
        T = np.zeros((len(Cb), Cb.shape[-1] * (Cb.shape[-1] + 1) // 2))
        if mode == "global":
            T[:] = tangent(Cb, mean_cov(Cb[ref_mask]))
        else:
            for s in np.unique(d["subject"]):
                m = d["subject"] == s
                T[m] = tangent(Cb[m], mean_cov(Cb[m]))
        blocks.append(T)
    return np.hstack(blocks)


def fit_predict(Xtr, ytr, Xte, C=0.05):
    from sklearn.linear_model import LogisticRegression
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    m = LogisticRegression(C=C, max_iter=3000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit((Xtr - mu) / sd, ytr)
    return m.decision_function((Xte - mu) / sd)


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


def summarize(per, n_boot=10000, seed=0):
    from scipy import stats
    v = np.array([x for x in per.values() if np.isfinite(x)])
    rng = np.random.default_rng(seed)
    boots = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(1)
    return {"n": int(len(v)), "mean": float(v.mean()), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "p_vs_chance": float(stats.ttest_1samp(v, 0.5).pvalue)}


def face_r2(scores, face):
    A = np.column_stack([face_design(face), np.ones(len(face))])
    beta, *_ = np.linalg.lstsq(A, scores, rcond=None)
    r = scores - A @ beta
    return float(1 - r.var() / max(scores.var(), 1e-12))


VARIANTS = {   # name: (reference, bands, face handling)
    "global": ("global", None, None), "recentred": ("recentred", None, None),
    "recentred_theta_alpha": ("recentred", (0, 1), None),            # no beta: where jaw muscle leaks in
    "recentred_brain_only": ("recentred", None, "resid"),            # face-predicted part removed
    "face_only": (None, None, "only"),                               # the face indices alone (control)
}


def fit_eval(X, A, y, tr, te, resid):
    if resid == "resid":
        Xtr, Xte = residualize(X[tr], X[te], A[tr], A[te])
        return fit_predict(Xtr, y[tr], Xte)
    return fit_predict(X[tr], y[tr], X[te])


def run_gameemo(d, log, variants):
    res = {}
    subj = np.unique(d["subject"])
    A = face_design(d["face"])
    for target, splits in SPLITS.items():
        y = (np.array([D.GAMEEMO_VA[g + 1][0 if target == "valence" else 1] for g in d["game"]]) > 0).astype(int)
        for mode in variants:
            ref, bands, fh = VARIANTS[mode]
            Xr = A if fh == "only" else (features(d, "recentred", bands=bands) if ref == "recentred" else None)
            within, cross, personal = {}, {}, {}
            scores_w = np.full(len(y), np.nan)
            for s in subj:
                te = d["subject"] == s
                X = Xr if Xr is not None else features(d, "global", ref_mask=~te, bands=bands)
                scores_w[te] = fit_eval(X, A, y, ~te, te, fh)
                within[s] = auc(y[te], scores_w[te])
                a_c, a_p = [], []
                for trg, teg in splits:
                    tr_m = ~te & np.isin(d["game"], trg)
                    te_m = te & np.isin(d["game"], teg)
                    a_c.append(auc(y[te_m], fit_eval(X, A, y, tr_m, te_m, fh)))
                    own_tr = te & np.isin(d["game"], trg)
                    a_p.append(auc(y[te_m], fit_eval(X, A, y, own_tr, te_m, fh)))
                cross[s], personal[s] = float(np.mean(a_c)), float(np.mean(a_p))
            r = {"same_games_new_people": summarize(within), "other_games_new_people": summarize(cross),
                 "own_games_to_own_other_games": summarize(personal), "face_r2_same_games": face_r2(scores_w, d["face"])}
            res[f"{target}|{mode}"] = r
            log(f"  {target:8s} {mode:22s}  same {r['same_games_new_people']['mean']:.3f}  other {r['other_games_new_people']['mean']:.3f}"
                f"  personal-cross {r['own_games_to_own_other_games']['mean']:.3f}  face R2 {r['face_r2_same_games']:.2f}")
    return res


def run_stress(d, log, variants):
    res = {}
    y = d["y"]
    A = face_design(d["face"])
    for mode in variants:
        ref, bands, fh = VARIANTS[mode]
        Xr = A if fh == "only" else (features(d, "recentred", bands=bands) if ref == "recentred" else None)
        per, scores = {}, np.full(len(y), np.nan)
        for s in np.unique(d["subject"]):
            te = d["subject"] == s
            X = Xr if Xr is not None else features(d, "global", ref_mask=~te, bands=bands)
            scores[te] = fit_eval(X, A, y, ~te, te, fh)
            per[s] = auc(y[te], scores[te])
        r = {"new_people": summarize(per), "face_r2": face_r2(scores, d["face"])}
        res[mode] = r
        log(f"  stress   {mode:22s}  new people {r['new_people']['mean']:.3f} {r['new_people']['ci95']}  face R2 {r['face_r2']:.2f}")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/riemann_align")
    ap.add_argument("--fast", action="store_true", help="hop 2 s instead of 1 s")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    hop = 2.0 if a.fast else 1.0
    t0 = time.time()
    out = {"bands_hz": BANDS, "gate_uv": GATE_UV, "shrinkage": SHRINK, "hop_s": hop, "classifier": "logistic regression C=0.05"}
    print("GAMEEMO (raw, 14 ch)")
    g = build(D.LOADERS["gameemo_raw"]("data/external/gameemo"), lambda t: 0, hop)
    variants = a.variants.split(",")
    out["gameemo"] = run_gameemo(g, print, variants)
    out["gameemo_windows"] = int(len(g["subject"]))
    print("Insight stress (5 ch)")
    st = D.LOADERS["stress_insight"]("data/external/stress_insight")
    s = build(st, lambda t: int(t.labels["stress"] > 0), hop)
    out["stress"] = run_stress(s, print, variants)
    out["stress_windows"] = int(len(s["subject"]))
    out["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(a.out, "riemann_align.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"done in {out['seconds']} s")


if __name__ == "__main__":
    main()
