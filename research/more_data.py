#!/usr/bin/env python3
"""New public data, December 2026: does anything we decode hold on new people, new days, new labs, new stimuli?

Fusion relaxation & concentration (30 people, Emotiv EPOC+, 4 sessions over 2 days):
  1. control   the app's focus/relax rule (AlphaControl) on real concentration: focus commands per minute while
               relaxing with eyes open vs while solving a picture puzzle; relax commands with eyes closed.
               Posterior alpha = P7, P8, O1, O2 (flat channels dropped), z-scored to the session's first 30 s.
  2. decoders  research/brain_decoder.py on concentrate vs eyes-open relax (new people), and a personal model trained
               on day 1 and tested on day 2.
EEGEmotions-27 (88 people, Emotiv EPOC X, one clip per emotion; 13 emotions placed in valence/arousal quadrants):
  3. region    region band-power decoders (standard cleaned, brain-only, face indices alone): GAMEEMO -> EE27 (new lab,
               people and stimuli; the 4 emotions named like GAMEEMO's games, and all 13), and EE27 new people.
  4. recentred re-centred covariance decoders (research/riemann_align.py), same tests plus new people on new clips:
               clips split into two halves with every quadrant in both; train on one half, test on the other.
  5. insight  arousal decoders on the four electrodes the Insight shares with EPOC, trained on EE27 / GAMEEMO / both,
               scored on the real Insight stress recordings (horror vs relaxing music).
Scores: per-person AUC (people with both classes), bootstrap 95 % CI over people, t-test against 0.5.

  python research/more_data.py --out results/more_data
"""
import argparse
import json
import os
import re
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from emotif import audit  # noqa: E402
from emotif import datasets as D  # noqa: E402
from emotif import features as F  # noqa: E402

HOP = 0.25
POST = ["P7", "P8", "O1", "O2"]
HALF_A = {4, 16, 10, 22, 5, 6, 13, 9}      # amusement, excitement | calmness, relief | anger, anxiety, disgust | boredom
HALF_B = {20, 25, 17, 18, 24}              # joy | satisfaction | fear, horror | sadness
KEYS = ["eeg_filtered", "eeg_cleaned", "face", "face_region", "face_live"]


# ---------- scoring ----------
def person_auc(y, dec, subj):
    from sklearn.metrics import roc_auc_score
    return {s: float(roc_auc_score(y[subj == s], dec[subj == s])) for s in np.unique(subj) if len(np.unique(y[subj == s])) == 2}


def summary(per, n_boot=5000, seed=0):
    from scipy import stats
    v = np.array(list(per.values()))
    b = np.random.default_rng(seed).choice(v, (n_boot, len(v))).mean(1)
    return {"person_auc": float(v.mean()), "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
            "p_vs_0_5": float(stats.ttest_1samp(v, 0.5).pvalue), "people": int(len(v))}


# ---------- 1. control rule on Fusion ----------
def live_channels(xf, chans, want):
    return [c for c in want if np.std(xf[chans.index(c)]) > 2.0]


def session_alpha_z(trs, gate=200.0, base_end=30.0):
    from scipy.signal import welch
    x = np.concatenate([t.x for t in trs], axis=1)
    fs, N = trs[0].fs, F.window_len(trs[0].fs)
    xf = F.filter_signal(x, fs)
    use = live_channels(xf, trs[0].channels, POST)
    if not use:
        return None
    rows = [trs[0].channels.index(c) for c in use]
    starts = np.arange(0, xf.shape[1] - N + 1, int(HOP * fs))
    seg = np.stack([xf[rows, s:s + N] for s in starts])
    ok = np.ptp(seg, axis=2).max(1) <= gate
    f, p = welch(seg, fs, nperseg=N, axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.log(p[..., (f >= 8) & (f <= 13)].sum(-1) / p[..., (f >= 1) & (f <= 45)].sum(-1)).mean(1)
    t = (starts + N) / fs
    base = ok & (t <= base_end)
    if base.sum() < 40:
        return None
    z = (r - r[base].mean()) / (r[base].std() + 1e-9)
    z[~ok] = np.nan
    return t, z


def fusion_sessions(trials):
    sess = {}
    for t in trials:
        sess.setdefault((t.subject, t.labels["session"]), []).append(t)
    order = ["relax", "concentrate", "eyes_closed"]
    return {k: sorted(v, key=lambda t: order.index(t.trial_id.split("_", 2)[-1])) for k, v in sess.items() if len(v) == 3}


def control_replay(trials, thresholds=(0.5, 0.7, 0.9, 1.2)):
    from control_threshold import run_control
    Z = {k: r for k, trs in fusion_sessions(trials).items() for r in [session_alpha_z(trs)] if r is not None}
    out = []
    for T in thresholds:
        fr, cr, hit, rr_open, rr_closed, closed = [], [], [], [], [], []
        for t, z in Z.values():
            c = run_control(z, mode="fixed", T0=T)
            on = np.flatnonzero((c[1:] != 0) & (c[:-1] == 0)) + 1
            tf, tr_ = t[on[c[on] == 1]], t[on[c[on] == 2]]
            fr.append(((tf > 30) & (tf <= 60)).sum() * 2.0)
            cr.append(((tf > 60) & (tf <= 120)).sum())
            hit.append(bool(np.any((tf > 60) & (tf <= 120))))
            rr_open.append(((tr_ > 30) & (tr_ <= 60)).sum() * 2.0)
            rr_closed.append(((tr_ > 120) & (tr_ <= 180)).sum())
            closed.append(bool(np.any((tr_ > 120) & (tr_ <= 180))))
        out.append({"threshold": T, "focus_per_min_relaxing": float(np.mean(fr)), "focus_per_min_concentrating": float(np.mean(cr)),
                    "sessions_with_focus_cmd_while_concentrating": float(np.mean(hit)),
                    "relax_per_min_eyes_open": float(np.mean(rr_open)), "relax_per_min_eyes_closed": float(np.mean(rr_closed)),
                    "sessions_with_relax_cmd_eyes_closed": float(np.mean(closed))})
    return {"sessions": len(Z), "by_threshold": out}


# ---------- 2. Fusion decoders ----------
def fusion_decoders(trials, out):
    import brain_decoder as BD
    from sklearn.linear_model import LogisticRegression
    cache = os.path.join(out, "fusion_cache.npz")
    if os.path.exists(cache):
        d = dict(np.load(cache, allow_pickle=False))
    else:
        d = BD.assemble_all(trials, 2.0, ["focus", "session"])
        np.savez_compressed(cache, **d)
    y, ok = d["y_focus"], ~np.isnan(d["y_focus"])
    day = np.where(d["y_session"] <= 2, 1, 2)
    res = {"new_people": {}, "day1_to_day2_same_person": {}}
    for cond in ["eeg_filtered", "eeg_cleaned", "brain_live", "face_only"]:
        dd = dict(d, eeg_cleaned=d["face_live"]) if cond == "face_only" else d
        pred, dec = BD.loso(dd, "eeg_cleaned" if cond == "face_only" else cond, y)
        res["new_people"][cond] = summary(person_auc(y[ok], dec[ok], d["subject"][ok]))
        res["new_people"][cond]["bacc"] = float(audit.balanced_accuracy(y[ok], pred[ok], np.array([-1.0, 1.0])))
        per = {}
        for s in np.unique(d["subject"]):
            tr = (d["subject"] == s) & ok & (day == 1)
            te = (d["subject"] == s) & ok & (day == 2)
            if tr.sum() < 20 or te.sum() < 20 or len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
                continue
            Xtr, Xte = (d["face_live"][tr], d["face_live"][te]) if cond == "face_only" else BD.design(cond, d, tr, te)
            Xtr, Xte = BD.std(Xtr, Xte)
            dec2 = LogisticRegression(C=0.3, max_iter=3000).fit(Xtr, y[tr]).decision_function(Xte)
            per.update(person_auc(y[te], dec2, d["subject"][te]))
        res["day1_to_day2_same_person"][cond] = summary(per)
    return res


# ---------- 3. region decoders: GAMEEMO -> EE27, EE27 new people ----------
def fit_predict(cond, A, B, yA, C=0.3):
    import brain_decoder as BD
    from sklearn.linear_model import LogisticRegression
    dd = {k: np.concatenate([A[k], B[k]]) for k in KEYS}
    tr = np.arange(len(dd["face"])) < len(A["face"])
    if cond == "face_only":
        Xtr, Xte = dd["face_live"][tr], dd["face_live"][~tr]
    else:
        Xtr, Xte = BD.design(cond, dd, tr, ~tr)
    Xtr, Xte = BD.std(Xtr, Xte)
    return LogisticRegression(C=C, max_iter=3000).fit(Xtr, yA).decision_function(Xte)


def region_tests(g, e):
    from sklearn.model_selection import GroupKFold
    twins = np.isin(e["y_emotion"], list(D.EE27_GAMEEMO_TWINS))
    sub = lambda dd, m: {k: dd[k][m] for k in KEYS + ["subject"]}     # noqa: E731
    res = {}
    for target in ["valence", "arousal"]:
        for cond in ["eeg_cleaned", "brain_live", "face_only"]:
            dec = fit_predict(cond, g, e, g["y_" + target])
            for name, m in [("gameemo_to_ee27_4_twins", twins), ("gameemo_to_ee27_13_emotions", np.ones(len(dec), bool))]:
                res[f"{name}/{target}/{cond}"] = summary(person_auc(e["y_" + target][m], dec[m], e["subject"][m]))
            decs = np.zeros(len(e["subject"]))
            for tr_i, _ in GroupKFold(n_splits=5).split(e["subject"], groups=e["subject"]):
                trm = np.zeros(len(decs), bool)
                trm[tr_i] = True
                decs[~trm] = fit_predict(cond, sub(e, trm), sub(e, ~trm), e["y_" + target][trm])
            res[f"ee27_new_people_same_clips/{target}/{cond}"] = summary(person_auc(e["y_" + target], decs, e["subject"]))
    return res


# ---------- 4. re-centred covariance decoders ----------
def ee27_covariances(root):
    import riemann_align as RA
    pat = re.compile(r"^(\d+)_(\d+)\.0\.txt$")
    rows = {"cov": [], "face": [], "subject": [], "emotion": []}
    raw = os.path.join(root, "eeg_raw") if os.path.isdir(os.path.join(root, "eeg_raw")) else root
    for f in sorted(os.listdir(raw)):
        m = pat.match(f)
        if not m or int(m.group(2)) not in D.EE27_VA:
            continue
        x = np.loadtxt(os.path.join(raw, f), ndmin=2)
        if x.shape[1] != 14 or x.shape[0] < 2560:
            continue
        t = D.Trial(f"ee27_{int(m.group(1)):03d}", f, x.T.copy(), 256.0, list(D.EMOTIV_CHANNELS), {}, dataset="eegemotions27")
        C, fc = RA.windows(t, hop=2.0)
        if len(C):
            rows["cov"].append(C); rows["face"].append(fc)
            rows["subject"] += [t.subject] * len(C); rows["emotion"] += [int(m.group(2))] * len(C)
    return {"cov": np.concatenate(rows["cov"]), "face": np.concatenate(rows["face"]),
            "subject": np.array(rows["subject"]), "emotion": np.array(rows["emotion"])}


def gameemo_covariances(root):
    import riemann_align as RA
    rows = {"cov": [], "face": [], "subject": [], "game": []}
    for t in D.load_gameemo_raw(root):
        C, fc = RA.windows(t, hop=2.0)
        if len(C):
            rows["cov"].append(C); rows["face"].append(fc)
            rows["subject"] += [t.subject] * len(C); rows["game"] += [int(t.trial_id[-1])] * len(C)
    return {"cov": np.concatenate(rows["cov"]), "face": np.concatenate(rows["face"]),
            "subject": np.array(rows["subject"]), "game": np.array(rows["game"])}


def recentred_tests(gc, ec):
    import riemann_align as RA
    from sklearn.model_selection import GroupKFold
    ev = np.array([D.EE27_VA[k] for k in ec["emotion"]], float)
    gv = np.array([D.GAMEEMO_VA[k] for k in gc["game"]], float)
    ey, gy = {"valence": ev[:, 0], "arousal": ev[:, 1]}, {"valence": gv[:, 0], "arousal": gv[:, 1]}
    Xe, Xg = RA.features(ec, "recentred"), RA.features(gc, "recentred")
    Ae, Ag = RA.face_design(ec["face"]), RA.face_design(gc["face"])
    twins = np.isin(ec["emotion"], list(D.EE27_GAMEEMO_TWINS))
    half = np.where(np.isin(ec["emotion"], list(HALF_A)), 0, 1)

    def run(kind, trX, trA, trY, teX, teA):
        if kind == "face_only":
            return RA.fit_predict(trA, trY, teA)
        if kind == "recentred_brain_only":
            a, b = RA.residualize(trX, teX, trA, teA)
            return RA.fit_predict(a, trY, b)
        return RA.fit_predict(trX, trY, teX)

    res = {}
    for target in ["valence", "arousal"]:
        for kind in ["recentred", "recentred_brain_only", "face_only"]:
            dec = run(kind, Xg, Ag, gy[target], Xe, Ae)
            for name, m in [("gameemo_to_ee27_4_twins", twins), ("gameemo_to_ee27_13_emotions", np.ones(len(dec), bool))]:
                res[f"{name}/{target}/{kind}"] = summary(person_auc(ey[target][m], dec[m], ec["subject"][m]))
            same, new = np.zeros(len(Xe)), np.zeros(len(Xe))
            for tr_i, _ in GroupKFold(n_splits=5).split(ec["subject"], groups=ec["subject"]):
                trm = np.zeros(len(Xe), bool)
                trm[tr_i] = True
                for h in (0, 1):
                    a = trm & (half == h)
                    for hm, store in ((h, same), (1 - h, new)):
                        b = ~trm & (half == hm)
                        store[b] = run(kind, Xe[a], Ae[a], ey[target][a], Xe[b], Ae[b])
            res[f"ee27_new_people_same_clips/{target}/{kind}"] = summary(person_auc(ey[target], same, ec["subject"]))
            res[f"ee27_new_people_new_clips/{target}/{kind}"] = summary(person_auc(ey[target], new, ec["subject"]))
    return res


def insight_transfer(gc, ec, stress_root):
    """Arousal decoders on AF3, AF4, T7, T8 (the electrodes the Insight shares with EPOC) trained on EE27, GAMEEMO or
    both, scored on the real Insight stress recordings (horror +1 vs relaxing music -1, per person)."""
    import riemann_align as RA
    sh = ["AF3", "AF4", "T7", "T8"]
    ix = [D.EMOTIV_CHANNELS.index(c) for c in sh]
    sub = lambda dd: dict(dd, cov=dd["cov"][:, :, ix][:, :, :, ix], face=dd["face"][:, ix])     # noqa: E731
    e4, g4 = sub(ec), sub(gc)
    rows = {"cov": [], "face": [], "subject": [], "y": []}
    for t in D.load_stress_insight(stress_root):
        t4 = D.Trial(t.subject, t.trial_id, t.x[[t.channels.index(c) for c in sh]], t.fs, sh, t.labels, dataset=t.dataset)
        C, fc = RA.windows(t4, hop=2.0)
        if len(C):
            rows["cov"].append(C); rows["face"].append(fc)
            rows["subject"] += [t.subject] * len(C); rows["y"] += [t.labels["stress"]] * len(C)
    sc = {"cov": np.concatenate(rows["cov"]), "face": np.concatenate(rows["face"]), "subject": np.array(rows["subject"]),
          "y": np.array(rows["y"], float)}
    ya = np.array([D.EE27_VA[k][1] for k in ec["emotion"]], float)
    yg = np.array([D.GAMEEMO_VA[k][1] for k in gc["game"]], float)
    Xe, Xg, Xs = RA.features(e4, "recentred"), RA.features(g4, "recentred"), RA.features(sc, "recentred")
    Ae, Ag, As = RA.face_design(e4["face"]), RA.face_design(g4["face"]), RA.face_design(sc["face"])
    res = {}
    for src, X, A, y in [("ee27", Xe, Ae, ya), ("gameemo", Xg, Ag, yg), ("both", np.vstack([Xe, Xg]), np.vstack([Ae, Ag]), np.concatenate([ya, yg]))]:
        for kind in ["recentred", "recentred_brain_only", "face_only"]:
            if kind == "face_only":
                dec = RA.fit_predict(A, y, As)
            elif kind == "recentred_brain_only":
                a, b = RA.residualize(X, Xs, A, As)
                dec = RA.fit_predict(a, y, b)
            else:
                dec = RA.fit_predict(X, y, Xs)
            res[f"{src}/{kind}"] = summary(person_auc(sc["y"], dec, sc["subject"]))
    return res


def main(argv=None):
    warnings.filterwarnings("ignore")
    import brain_decoder as BD
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fusion", default=os.path.join(ROOT, "data", "external", "fusion_relax"))
    p.add_argument("--ee27", default=os.path.join(ROOT, "data", "external", "eegemotions27"))
    p.add_argument("--gameemo", default=os.path.join(ROOT, "data", "external", "gameemo"))
    p.add_argument("--stress", default=os.path.join(ROOT, "data", "external", "stress_insight"))
    p.add_argument("--out", default=os.path.join(ROOT, "results", "more_data"))
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    res = {}
    fu = D.load_fusion_relax(a.fusion)
    res["fusion_control"] = control_replay(fu)
    res["fusion_decoders"] = fusion_decoders(fu, a.out)
    del fu
    gpath, epath = os.path.join(a.out, "gameemo_cache.npz"), os.path.join(a.out, "ee27_cache.npz")
    if not os.path.exists(gpath):
        np.savez_compressed(gpath, **BD.assemble_all(D.load_gameemo_raw(a.gameemo), 2.0, ["valence", "arousal"]))
    if not os.path.exists(epath):
        np.savez_compressed(epath, **BD.assemble_all(D.load_eegemotions27(a.ee27), 2.0, ["valence", "arousal", "emotion"]))
    res["region"] = region_tests(dict(np.load(gpath)), dict(np.load(epath)))
    gc_path, ec_path = os.path.join(a.out, "gameemo_cov.npz"), os.path.join(a.out, "ee27_cov.npz")
    if not os.path.exists(gc_path):
        np.savez_compressed(gc_path, **gameemo_covariances(a.gameemo))
    if not os.path.exists(ec_path):
        np.savez_compressed(ec_path, **ee27_covariances(a.ee27))
    res["recentred"] = recentred_tests(dict(np.load(gc_path)), dict(np.load(ec_path)))
    res["arousal_to_insight_stress"] = insight_transfer(dict(np.load(gc_path)), dict(np.load(ec_path)), a.stress)
    with open(os.path.join(a.out, "results.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    main()
