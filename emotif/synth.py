"""SYNTHETIC EEG fitted to real recordings: a data-driven generator for the Emotiv Insight.

Nothing this module produces is a measurement of a brain. It learns, from real resting/task recordings, the parts of
the signal that are not the question being studied (each electrode's 1/f background and high-frequency floor, the
alpha and beta peaks, how bursty alpha is, how the electrodes co-vary, how often people blink and how a blink spreads
over the head) and draws new participants from the spread of those parameters across real people.

Uses: testing and stress-testing the pipeline, pretraining parts with a known ground truth (artifact detection,
face removal: blinks and jaw activity are injected at known times), power and calibration-length simulations.
Not for: training or reporting emotion decoders as if the synthetic labels were emotions. Everything generated here
is marked synthetic by whoever writes it to disk (see scripts/synth_insight.py, research/synth_realism.py).

  fit(trials)            -> dict of population parameters (JSON-serialisable)
  Participant(P, rng)    -> one synthetic person drawn from the population
  person.generate(sec)   -> (C, N) µV at P["fs"], channels P["channels"]
"""
import numpy as np

from . import audit
from . import features as F

FIT_LO, FIT_HI = 1.0, 45.0
GATE_UV = 200.0
PER_CH = ["b", "chi", "floor", "a_amp", "a_cf", "a_w", "b_amp", "b_cf", "b_w"]


def _model(f, p):
    b, chi, floor, aa, acf, aw, ba, bcf, bw = p
    ap = np.log10(10 ** (b - chi * np.log10(f)) + 10 ** floor)
    return ap + aa * np.exp(-(f - acf) ** 2 / (2 * aw ** 2)) + ba * np.exp(-(f - bcf) ** 2 / (2 * bw ** 2))


def fit_spectrum(f, logp):
    """Aperiodic (offset, exponent, high-frequency floor) + an alpha and a beta Gaussian peak, in log10 power."""
    from scipy.optimize import least_squares
    m = (f >= FIT_LO) & (f <= FIT_HI)
    f, y = f[m], logp[m]
    hi = y[f > 35].mean()
    x0 = [y[0] + 1.0, 1.5, hi - 0.2, 0.3, 10.0, 1.5, 0.1, 20.0, 4.0]
    lo = [y.min() - 3, 0.0, y.min() - 3, 0.0, 7.0, 0.6, 0.0, 14.0, 1.5]
    up = [y.max() + 4, 4.0, y.max() + 1, 2.5, 13.5, 4.0, 1.5, 30.0, 8.0]
    x0 = np.clip(x0, np.array(lo) + 1e-6, np.array(up) - 1e-6)
    r = least_squares(lambda p: _model(f, p) - y, x0, bounds=(lo, up))
    return r.x, float(np.sqrt(np.mean(r.fun ** 2)))


def _clean_windows(x, fs):
    N = F.window_len(fs)
    return [s for s in F.sliding_windows(x, fs, 1.0) if np.ptp(x[:, s:s + N], axis=1).max() <= GATE_UV]


def _blinks(slow, fs, frontal):
    """Peaks of the frontal 0.5-3 Hz signal: rate (per min), median size (µV) and how each electrode follows."""
    from scipy.signal import find_peaks
    fr = slow[frontal].mean(axis=0)
    mad = np.median(np.abs(fr - np.median(fr))) + 1e-9
    thr = max(40.0, 6 * 1.4826 * mad)
    pk, _ = find_peaks(fr, height=thr, distance=int(0.4 * fs))
    pk = pk[fr[pk] < 400]
    rate = len(pk) / (slow.shape[1] / fs / 60)
    if len(pk) < 3:
        return rate, thr, np.where(np.isin(np.arange(slow.shape[0]), frontal), 1.0, 0.1)
    amp = float(np.median(fr[pk]))
    spread = np.median(slow[:, pk] / fr[pk][None, :], axis=1)
    return rate, amp, np.clip(spread, -0.5, 1.5)


def _alpha_envelope(x, fs, ch, cf):
    """Log-amplitude envelope of the alpha rhythm: standard deviation and time constant (bursts wax and wane)."""
    from scipy.signal import butter, hilbert, sosfiltfilt
    a = sosfiltfilt(butter(4, (cf - 2, cf + 2), "bandpass", fs=fs, output="sos"), x[ch])
    le = np.log(np.abs(hilbert(a)) + 1e-6)
    le = le[int(fs):-int(fs)] if len(le) > 4 * fs else le
    le = le - le.mean()
    sd = float(le.std())
    ac = np.correlate(le[:int(20 * fs)], le[:int(20 * fs)], "full")[int(20 * fs) - 1:]
    ac /= ac[0] + 1e-12
    k = np.argmax(ac < np.exp(-1)) if np.any(ac < np.exp(-1)) else len(ac) - 1
    return sd, float(max(k, 1) / fs)


def fit_recording(t):
    from scipy.signal import welch
    x = t.x if t.filtered else F.filter_signal(t.x, t.fs)
    fs, C = t.fs, x.shape[0]
    N = F.window_len(fs)
    keep = _clean_windows(x, fs)
    n_all = len(F.sliding_windows(x, fs, 1.0))
    if len(keep) < 10:
        return None
    segs = np.stack([x[:, s:s + N] for s in keep])              # (n, C, N)
    f, p = welch(segs, fs, nperseg=N, axis=-1)
    logp = np.log10(p.mean(axis=0) + 1e-12)
    spec, err = zip(*[fit_spectrum(f, logp[c]) for c in range(C)])
    clean = np.concatenate([s - s.mean(axis=1, keepdims=True) for s in segs], axis=1)
    R = np.corrcoef(clean)
    frontal = [i for i, c in enumerate(t.channels) if c.upper().startswith(("AF", "FP", "F"))] or [0]
    rate, amp, spread = _blinks(audit.slow_component(x, fs), fs, frontal)
    post = [i for i, c in enumerate(t.channels) if c.upper().startswith(("P", "O"))] or [C - 1]
    esd, etau = _alpha_envelope(x, fs, post[0], float(np.clip(spec[post[0]][4], 8, 12)))
    return {"spec": np.array(spec), "fit_rmse": float(np.mean(err)), "corr": R, "blink_rate": rate, "blink_uv": amp,
            "blink_spread": spread, "env_sd": esd, "env_tau": etau, "rejected": 1 - len(keep) / max(n_all, 1)}


def fit(trials):
    """Population parameters from real recordings: per person (recordings averaged), then the mean and covariance of
    the person-level vector (correlations in Fisher z), so new people vary as real people do."""
    per = {}
    for t in trials:
        r = fit_recording(t)
        if r is not None:
            per.setdefault(t.subject, []).append(r)
    C = len(trials[0].channels)
    iu = np.triu_indices(C, 1)
    vecs, rmse = [], []
    for rs in per.values():
        spec = np.mean([r["spec"] for r in rs], axis=0)
        z = np.arctanh(np.clip(np.mean([r["corr"][iu] for r in rs], axis=0), -0.97, 0.97))
        rest = [np.log(max(np.mean([r["blink_rate"] for r in rs]), 0.5)), np.log(np.mean([r["blink_uv"] for r in rs])),
                np.mean([r["env_sd"] for r in rs]), np.log(np.mean([r["env_tau"] for r in rs])),
                np.log(-np.log(1 - min(np.mean([r["rejected"] for r in rs]), 0.95) + 1e-9) + 1e-3)]
        spread = np.mean([r["blink_spread"] for r in rs], axis=0)
        vecs.append(np.concatenate([spec.reshape(-1), z, rest, spread]))
        rmse += [r["fit_rmse"] for r in rs]
    V = np.array(vecs)
    return {"synthetic_generator": True, "channels": list(trials[0].channels), "fs": float(trials[0].fs),
            "n_people": int(len(V)), "n_recordings": int(sum(len(r) for r in per.values())), "spectral_fit_rmse_log10": float(np.mean(rmse)),
            "layout": {"per_channel": PER_CH, "n_channels": C, "rest": ["log_blink_rate_per_min", "log_blink_uv", "alpha_env_sd", "log_alpha_env_tau_s", "log_artifact_load"]},
            "mean": V.mean(axis=0).tolist(), "cov": np.cov(V.T).tolist()}


class Participant:
    """One synthetic person drawn from the fitted population (shrunk toward the mean by `typical`, 0..1)."""

    def __init__(self, P, rng, typical=0.0):
        self.P, self.rng = P, rng
        C = P["layout"]["n_channels"]
        mu, cov = np.array(P["mean"]), np.array(P["cov"])
        w, V = np.linalg.eigh(cov)
        v = mu + (1 - typical) * (V * np.sqrt(np.maximum(w, 0))) @ rng.normal(0, 1, len(mu))
        k = len(PER_CH) * C
        self.spec = v[:k].reshape(C, len(PER_CH))
        lo = np.array([-np.inf, 0.0, -np.inf, 0.0, 7.0, 0.6, 0.0, 14.0, 1.5])
        hi = np.array([np.inf, 4.0, np.inf, 2.5, 13.5, 4.0, 1.5, 30.0, 8.0])
        self.spec = np.clip(self.spec, lo, hi)
        nz = C * (C - 1) // 2
        R = np.eye(C)
        R[np.triu_indices(C, 1)] = np.tanh(v[k:k + nz])
        R = R + np.triu(R, 1).T
        w, V = np.linalg.eigh(R)                        # nearest positive-definite correlation
        R = (V * np.maximum(w, 1e-3)) @ V.T
        d = np.sqrt(np.diag(R))
        self.corr = R / np.outer(d, d)
        lr, lu, esd, ltau, lart = v[k + nz:k + nz + 5]
        self.blink_rate = float(np.clip(np.exp(lr), 1.0, 60.0))
        self.blink_uv = float(np.clip(np.exp(lu), 30.0, 300.0))
        self.env_sd = float(np.clip(esd, 0.1, 1.2))
        self.env_tau = float(np.clip(np.exp(ltau), 0.05, 3.0))
        # large non-brain transients (movement, cable sway, electrode pops): -log(1 - share of windows over the gate)
        self.artifact_load = float(np.clip(np.exp(lart) - 1e-3, 0.0, 3.0))
        self.blink_spread = np.clip(v[k + nz + 5:k + nz + 5 + C], -0.5, 1.5)

    def _shaped(self, Z, S, fs):
        """Rows of white noise Z (C, N) shaped to one-sided PSDs S (C, nf) in µV²/Hz."""
        H = np.sqrt(np.maximum(S, 0.0) * fs / 2.0)
        H[:, 0] = 0.0
        return np.fft.irfft(np.fft.rfft(Z, axis=1) * H, n=Z.shape[1], axis=1)

    def generate(self, seconds, alpha_gain=None, blinks=True, jaw=None, artifacts=True):
        """(C, N) µV. alpha_gain: optional (C,) multiplier on alpha power (e.g. eyes closed); jaw: optional (N,) bool
        mask of jaw-clench samples (EMG added on temporal electrodes); blinks at the person's own rate."""
        P, rng = self.P, self.rng
        fs, C = P["fs"], self.spec.shape[0]
        N = int(round(seconds * fs))
        f = np.fft.rfftfreq(N, 1 / fs)
        fe = np.maximum(f, 0.5)
        L = np.linalg.cholesky(self.corr)
        sp = self.spec
        ap = 10 ** (sp[:, [0]] - sp[:, [1]] * np.log10(fe)[None, :]) + 10 ** sp[:, [2]]
        logap = np.log10(ap)
        alpha = 10 ** (logap + sp[:, [3]] * np.exp(-(fe - sp[:, [4]]) ** 2 / (2 * sp[:, [5]] ** 2))) - ap
        beta = 10 ** (logap + sp[:, [6]] * np.exp(-(fe - sp[:, [7]]) ** 2 / (2 * sp[:, [8]] ** 2))) - ap
        if alpha_gain is not None:
            alpha = alpha * np.asarray(alpha_gain)[:, None]
        x = self._shaped(L @ rng.normal(0, 1, (C, N)), ap, fs) + self._shaped(L @ rng.normal(0, 1, (C, N)), beta, fs)
        # alpha in bursts: a shared log-normal envelope (AR(1) in log amplitude), power kept on average
        a = np.exp(-1.0 / (fs * self.env_tau))
        w = np.fft.rfftfreq(N) * 2 * np.pi
        Hn = np.sqrt(1 - a * a) / (1 - a * np.exp(-1j * w))
        le = self.env_sd * np.fft.irfft(np.fft.rfft(rng.normal(0, 1, N)) * Hn, n=N)
        env = np.exp(le - self.env_sd ** 2)                          # E[env^2] = 1 for a log-normal envelope
        x += self._shaped(L @ rng.normal(0, 1, (C, N)), alpha, fs) * env[None, :]
        if blinks:
            t = 0.0
            imp = np.zeros(N)
            while True:
                t += rng.exponential(60.0 / self.blink_rate)
                if t >= seconds:
                    break
                imp[int(t * fs)] = self.blink_uv * rng.lognormal(0, 0.25)
            d = np.arange(-int(0.5 * fs), int(0.5 * fs) + 1) / fs
            kern = np.exp(-d ** 2 / (2 * 0.09 ** 2)) - 0.18 * np.exp(-(d - 0.22) ** 2 / (2 * 0.12 ** 2))   # rise, small undershoot
            # blink_uv was measured on the 0.5-3 Hz signal: scale the template so its filtered peak matches
            pad = np.zeros(int(8 * fs)); mid = len(pad) // 2
            pad[mid - len(d) // 2: mid - len(d) // 2 + len(d)] = kern
            kern = kern / max(np.max(audit.slow_component(pad[None, :], fs)[0]), 1e-6)
            bl = np.convolve(imp, kern, mode="same")
            x += self.blink_spread[:, None] * bl[None, :]
        if artifacts and self.artifact_load > 0:
            # each transient spoils the windows it touches (its length + one 2 s window), so a Poisson rate of
            # load / (mean length + 2 s) reproduces the person's share of windows over the gate
            mean_len = 1.5
            t = rng.exponential((mean_len + 2.0) / self.artifact_load)
            while t < seconds:
                ln = rng.uniform(0.5, 2.5)
                i0, i1 = int(t * fs), min(N, int((t + ln) * fs))
                if i1 > i0:
                    tt = np.arange(i1 - i0) / fs
                    shape = np.sin(np.pi * tt / ln) * np.sin(2 * np.pi * rng.uniform(0.3, 2.0) * tt + rng.uniform(0, 2 * np.pi))
                    gain = rng.uniform(0.3, 1.0, C) * (rng.random(C) < 0.7)
                    x[:, i0:i1] += rng.uniform(150, 600) * gain[:, None] * shape[None, :]
                t += ln + rng.exponential((mean_len + 2.0) / self.artifact_load)
        if jaw is not None:
            from scipy.signal import butter, sosfilt
            temporal = [i for i, c in enumerate(P["channels"]) if c.upper().startswith(("T", "FT", "TP"))]
            e = sosfilt(butter(4, 25.0, "highpass", fs=fs, output="sos"), rng.normal(0, 1, (len(temporal), N)), axis=1)
            x[temporal] += 18.0 * e * np.asarray(jaw, float)[None, :]
        return x
