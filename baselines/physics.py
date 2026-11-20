"""Physics baseline (no learning): invert the series-spring model per pin.

Per pin, during closing and before the pin bottoms out,

    F_i = k_eff,i * (d - h_i),      k_eff,i = k_s * k_f,i / (k_s + k_f,i)

The baseline only sees the recorded signals (sensor readings + finger travel),
so neither h_i nor each pin's zero level is taken from the ground truth. The
readings are noisy (one sample is about as noisy as a soft fruit's whole
signal), carry an unknown per-pin offset and are sampled slowly, so every pin
is fitted as a whole rather than thresholded sample by sample:

  1. Ramp fit: reading = b + a * max(d - h, 0) is least-squares fitted for a
     grid of candidate contact travels h, and the best h is kept. The pin
     counts as touching only if that ramp is `detect_sigma` noise sigmas strong.
  2. Refinement: b = mean reading before h, and a straight line through the
     samples after h gives the slope a and the exact crossing h_i. With drift
     fitting, slope and drift rate are then re-solved together at that h_i.

The slope a is F_i / (d - h_i), i.e. the effective stiffness. Then

    k_f,i = k_s * k_eff,i / (k_s - k_eff,i)                 (series formula inverted)
    k_f   = sum_i (d - h_i) * k_f,i / sum_i (d - h_i)       (travel-weighted mean)

Sensor drift: with `fit_drift` each pin is also given a straight line in time.
Without it a drifting pin that never touched looks like a soft pin that did,
which is what wrecks soft-spot detection. Drift and a ramp can only be told
apart by the untouched samples before contact and the flat hold at the end, so
this needs a few seconds of recording before contact.

Ripeness = two thresholds on k_f, fitted on the train split.
Soft spot = a pin whose slope is clearly below the rest of the same fruit:
more than `z_min` standard errors below, and below `ratio` x, the
precision-weighted mean of the fruit's pins. Both are picked on the train split
(best F1). The comparison is against the whole fruit rather than only the
neighbouring pins, and on the slope rather than on k_f, because single pins are
far too noisy for anything less pooled.

Only data up to a chosen "fraction of travel after both-finger contact" is
used, so the same code answers "how early in the grasp can we tell?". At 100%
the hold is included as well.

Not modelled by the baseline: pins that bottom out (never happens at the
configured squeeze depth).
"""
from __future__ import annotations

import numpy as np

from sim.contact import invert_series


# --------------------------------------------------------------------------- #
# Per-pin estimation
# --------------------------------------------------------------------------- #
def travel_cut_indices(data: dict, fraction: float) -> np.ndarray:
    """Last time index to use for a given fraction of the post-both-contact travel.

    Below 1.0 this is the sample at which that travel is reached. At 1.0 the whole
    recording is used, including the hold after closing stops.
    """
    if fraction >= 1.0:
        return (data["lengths"] - 1).astype(np.int64)
    d = data["X"][:, :, -1]
    both, hold = data["both_contact_idx"], data["hold_start_idx"]
    cut = np.empty(len(d), dtype=np.int64)
    for i in range(len(d)):
        target = d[i, both[i]] + fraction * (d[i, hold[i]] - d[i, both[i]])
        cut[i] = both[i] + np.searchsorted(d[i, both[i]:hold[i] + 1], target - 1e-6, side="left")
    return np.minimum(cut, hold)


def peak_force_at(data: dict, cut: np.ndarray) -> np.ndarray:
    """Largest true force on the fruit from the start of each grasp up to its cut index [N]."""
    running_max = np.maximum.accumulate(data["fruit_force"], axis=1)
    return running_max[np.arange(len(cut)), cut]


def _bounded(rate, limit: float = 1.0):
    """Drift rate [N per sample] with non-finite values zeroed and absurd ones clipped."""
    return np.clip(np.nan_to_num(rate, nan=0.0, posinf=0.0, neginf=0.0), -limit, limit)


def estimate_pin_stiffness(X: np.ndarray, cut_idx: np.ndarray, k_s: float, noise_sigma: float,
                           bcfg: dict, chunk: int = 128):
    """Ramp-fit every pin of every grasp using samples up to cut_idx. Returns (k_f, travel)."""
    est = estimate_pins(X, cut_idx, k_s, noise_sigma, bcfg, chunk)
    return est["k_f"], est["travel"]


def estimate_pins(X: np.ndarray, cut_idx: np.ndarray, k_s: float, noise_sigma: float,
                  bcfg: dict, chunk: int = 128) -> dict:
    """Ramp-fit every pin of every grasp using samples up to cut_idx.

    Returns a dict of [N, P] arrays (NaN = no contact detected / not enough data):
        k_f       estimated flesh stiffness
        travel    estimated travel past contact at the cut, d_cut - h_i
        k_eff     fitted slope (effective stiffness) before the series inversion
        k_eff_se  standard error of that slope from the sensor noise alone
    """
    n, t_max, n_ch = X.shape
    n_pins = n_ch - 1
    n_cand = int(bcfg["n_candidates"])
    k_eff_cap = k_s * bcfg["k_f_cap_rel"] / (1.0 + bcfg["k_f_cap_rel"])
    frac = np.linspace(0.0, 1.0, n_cand, endpoint=False)

    k_f = np.full((n, n_pins), np.nan)
    travel = np.full((n, n_pins), np.nan)
    k_eff = np.full((n, n_pins), np.nan)
    k_eff_se = np.full((n, n_pins), np.nan)
    time_idx = np.arange(t_max)
    for s in range(0, n, chunk):
        sl = slice(s, min(s + chunk, n))
        force = X[sl, :, :-1].astype(np.float64)                       # [n, T, P]
        d = X[sl, :, -1].astype(np.float64)                            # [n, T]
        cut = cut_idx[sl]
        rows = np.arange(len(cut))
        w = (time_idx[None, :] <= cut[:, None]).astype(np.float64)     # samples in use
        n_w = w.sum(axis=1)
        d_cut = d[rows, cut]
        span = d_cut - d[:, 0]

        # ---- 1. ramp fit over a grid of candidate contact travels -------------
        h_grid = d[:, :1] + span[:, None] * frac[None, :]              # [n, H]
        basis = np.clip(d[:, None, :] - h_grid[:, :, None], 0.0, None) * w[:, None, :]    # [n, H, T]
        b_mean = basis.sum(axis=2) / n_w[:, None]
        s_bb = (basis * basis).sum(axis=2) - n_w[:, None] * b_mean ** 2                   # [n, H]
        dh = (span / n_cand)[:, None]
        dd = d[:, :, None]
        fw = force * w[:, :, None]
        f_mean = fw.sum(axis=1) / n_w[:, None]
        s_bf = basis @ fw - n_w[:, None, None] * b_mean[:, :, None] * f_mean[:, None, :]      # [n, H, P]
        fit_drift = bool(bcfg.get("fit_drift", False))
        if fit_drift:
            # Also allow each pin a straight line in time (sensor drift): otherwise a drifting
            # pin looks like one that touched. Done by removing the time trend from both the
            # ramps and the readings. A ramp then only counts for what a straight line cannot
            # explain: its kink at contact and its flat part during the hold.
            tw = (time_idx[None, :] - (w * time_idx).sum(axis=1, keepdims=True) / n_w[:, None]) * w   # [n, T]
            t_ss = (tw * tw).sum(axis=1)
            b_t = (basis * tw[:, None, :]).sum(axis=2)                 # [n, H]
            f_t = np.einsum("ntp,nt->np", fw, tw)                      # [n, P]
            s_bf = s_bf - b_t[:, :, None] * f_t[:, None, :] / t_ss[:, None, None]
            s_bb = s_bb - b_t ** 2 / t_ss[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            score = np.where(s_bf > 0, s_bf ** 2 / s_bb[:, :, None], 0.0)      # drop in squared error
        score = np.nan_to_num(score)
        best = score.argmax(axis=1)                                    # [n, P]
        best_score = np.take_along_axis(score, best[:, None, :], axis=1)[:, 0, :]
        strength = np.sqrt(best_score) / max(noise_sigma, 1e-12)
        h0 = np.take_along_axis(h_grid, best, axis=1)                  # [n, P]
        s_bb_best = np.take_along_axis(s_bb, best, axis=1)             # [n, P]
        rate = np.zeros_like(h0)
        if fit_drift:
            with np.errstate(divide="ignore", invalid="ignore"):
                a_joint = np.take_along_axis(s_bf, best[:, None, :], axis=1)[:, 0, :] / s_bb_best
                rate = _bounded((f_t - a_joint * np.take_along_axis(b_t, best, axis=1)) / t_ss[:, None])
            t_rel = time_idx[None, :] - (w * time_idx).sum(axis=1, keepdims=True) / n_w[:, None]
        before = w[:, :, None] * (dd < (h0 - dh)[:, None, :])
        after = w[:, :, None] * (dd > (h0 + dh)[:, None, :])
        dc = d - d_cut[:, None]                                        # 0 at the cut
        n_before = before.sum(axis=1)
        s0 = after.sum(axis=1)
        sd = np.einsum("ntp,nt->np", after, dc)
        sdd = np.einsum("ntp,nt->np", after, dc * dc)
        den = s0 * sdd - sd * sd

        # ---- 2. refinement ------------------------------------------------------
        # Zero level = mean reading before contact; a straight line through the samples
        # after contact gives the slope and the exact contact travel. With drift fitting,
        # the drift rate and slope are then re-solved together at that exact contact
        # travel (the grid above is too coarse for this), and the step is repeated once.
        for _ in range(2 if fit_drift else 1):
            f_use = force - rate[:, None, :] * t_rel[:, :, None] if fit_drift else force
            af = after * f_use
            sf = af.sum(axis=1)
            sdf = np.einsum("ntp,nt->np", af, dc)
            with np.errstate(divide="ignore", invalid="ignore"):
                zero = (before * f_use).sum(axis=1) / n_before
                slope = (s0 * sdf - sd * sf) / den
                trav = (sf / s0 - zero) / slope - sd / s0              # = d_cut - h_i
                se = noise_sigma * np.sqrt(s0 / den)
            if fit_drift:
                h_i = np.nan_to_num(d_cut[:, None] - trav, nan=np.inf, posinf=np.inf, neginf=np.inf)
                ramp = np.clip(dd - h_i[:, None, :], 0.0, None) * w[:, :, None]           # [n, T, P]
                r_mean = ramp.sum(axis=1) / n_w[:, None]
                r_t = np.einsum("ntp,nt->np", ramp, tw)
                with np.errstate(divide="ignore", invalid="ignore"):
                    s_rr = (ramp * ramp).sum(axis=1) - n_w[:, None] * r_mean ** 2 - r_t ** 2 / t_ss[:, None]
                    s_rf = (ramp * fw).sum(axis=1) - n_w[:, None] * r_mean * f_mean - r_t * f_t / t_ss[:, None]
                    slope = s_rf / s_rr
                    rate = _bounded((f_t - slope * r_t) / t_ss[:, None])
                    se = noise_sigma / np.sqrt(s_rr)
        with np.errstate(divide="ignore", invalid="ignore"):
            ok = ((strength >= bcfg["detect_sigma"]) & (n_before >= 3) & (s0 >= bcfg["min_samples"])
                  & (den > 0) & (slope > 0) & (trav >= bcfg["min_travel_mm"]))
            kf = invert_series(k_s, np.minimum(slope, k_eff_cap))
        k_f[sl] = np.where(ok, kf, np.nan)
        travel[sl] = np.where(ok, trav, np.nan)
        k_eff[sl] = np.where(ok, slope, np.nan)
        k_eff_se[sl] = np.where(ok, se, np.nan)
    return {"k_f": k_f, "travel": travel, "k_eff": k_eff, "k_eff_se": k_eff_se}


def fruit_stiffness(k_f: np.ndarray, travel: np.ndarray) -> np.ndarray:
    """Travel-weighted mean of the per-pin stiffness. NaN if no pin is usable."""
    w = np.nan_to_num(travel)
    with np.errstate(invalid="ignore"):
        return (w * np.nan_to_num(k_f)).sum(axis=1) / np.where(w.sum(axis=1) > 0, w.sum(axis=1), np.nan)


# --------------------------------------------------------------------------- #
# Ripeness thresholds
# --------------------------------------------------------------------------- #
def stiffness_order(cfg: dict) -> np.ndarray:
    """Class ids sorted from softest to stiffest (the config lists them stiffest first)."""
    return np.arange(len(cfg["fruit"]["class_names"]))[::-1]


def fit_thresholds(k: np.ndarray, y: np.ndarray, order: np.ndarray, max_candidates: int = 512) -> np.ndarray:
    """Thresholds between consecutive stiffness-ordered classes that maximise train accuracy.

    Exact search for 3 classes (2 thresholds); candidates are midpoints between
    sorted train values.
    """
    if len(order) != 3:
        raise NotImplementedError("threshold fit is written for 3 classes")
    ok = np.isfinite(k)
    k, rank = k[ok], np.argsort(order)[y[ok]]        # rank 0 = softest class
    ks = np.sort(k)
    cand = 0.5 * (ks[1:] + ks[:-1])
    if len(cand) > max_candidates:
        cand = cand[np.linspace(0, len(cand) - 1, max_candidates).astype(int)]
    below = k[None, :] < cand[:, None]                                  # [C, n]
    a = (below & (rank == 0)).sum(axis=1)             # softest correctly below t1
    r = (below & (rank == 1)).sum(axis=1)             # middle class below t
    c = (~below & (rank == 2)).sum(axis=1)            # stiffest correctly above t2
    correct = (a - r)[:, None] + (r + c)[None, :]     # [t1, t2]
    correct = np.where(np.arange(len(cand))[:, None] <= np.arange(len(cand))[None, :], correct, -1)
    i, j = np.unravel_index(np.argmax(correct), correct.shape)
    return np.array([cand[i], cand[j]])


def classify(k: np.ndarray, thresholds: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Class id per grasp. Grasps without an estimate get the softest class.

    No estimate means no pin produced a detectable ramp, which is what a very
    soft fruit looks like.
    """
    rank = (np.nan_to_num(k, nan=-np.inf)[:, None] >= thresholds[None, :]).sum(axis=1)
    return order[rank]


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """Rows = true class, columns = predicted class."""
    cm = np.zeros((n_classes, n_classes), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


# --------------------------------------------------------------------------- #
# Soft spots
# --------------------------------------------------------------------------- #
def fruit_reference(k_eff: np.ndarray, se: np.ndarray, exclude: np.ndarray | None = None):
    """Precision-weighted mean slope over a fruit's pins, and its standard error. Shapes [N, 1]."""
    w = np.nan_to_num(1.0 / se ** 2)
    if exclude is not None:
        w = np.where(exclude, 0.0, w)
    total = np.where(w.sum(axis=1) > 0, w.sum(axis=1), np.nan)
    ref = (w * np.nan_to_num(k_eff)).sum(axis=1) / total
    return ref[:, None], (1.0 / np.sqrt(total))[:, None]


def detect_soft_spots(k_eff: np.ndarray, se: np.ndarray, z_min: float, ratio: float) -> np.ndarray:
    """Flag pins whose slope is clearly below the rest of the fruit.

    A pin is flagged when its slope is (a) more than z_min standard errors below
    the fruit reference and (b) below ratio x the reference. The reference is
    recomputed without the flagged pins so that soft spots do not drag it down.
    Pins without an estimate are never flagged.
    """
    ref, ref_se = fruit_reference(k_eff, se)
    flag = np.zeros(k_eff.shape, dtype=bool)
    for _ in range(2):
        with np.errstate(invalid="ignore"):
            z = (ref - k_eff) / np.sqrt(se ** 2 + ref_se ** 2)
            flag = (z > z_min) & (k_eff < ratio * ref)
        ref, ref_se = fruit_reference(k_eff, se, exclude=flag)
    return flag


def precision_recall(pred: np.ndarray, truth: np.ndarray):
    pred, truth = pred.astype(bool), truth.astype(bool)
    tp = int((pred & truth).sum())
    precision = tp / max(int(pred.sum()), 1)
    recall = tp / max(int(truth.sum()), 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return precision, recall, f1


def fit_soft_rule(k_eff: np.ndarray, se: np.ndarray, truth: np.ndarray, bcfg: dict):
    """(z_min, ratio) with the best F1 on the given (train) grasps."""
    best = (-1.0, (float(bcfg["soft_z_grid"][0]), float(bcfg["soft_ratio_grid"][0])))
    for z_min in bcfg["soft_z_grid"]:
        for ratio in bcfg["soft_ratio_grid"]:
            f1 = precision_recall(detect_soft_spots(k_eff, se, z_min, ratio), truth)[2]
            if f1 > best[0]:
                best = (f1, (float(z_min), float(ratio)))
    return best[1]


# --------------------------------------------------------------------------- #
# Full evaluation
# --------------------------------------------------------------------------- #
def run_at_fraction(data: dict, cfg: dict, fraction: float) -> dict:
    """Estimate, fit on train, evaluate on val and test using `fraction` of the post-contact travel."""
    bcfg = cfg["baseline"]
    n_classes = len(cfg["fruit"]["class_names"])
    order = stiffness_order(cfg)

    cut = travel_cut_indices(data, fraction)
    est = estimate_pins(data["X"], cut, float(data["k_s"]), float(data["noise_sigma"]), bcfg)
    k_pin, travel = est["k_f"], est["travel"]
    k_fruit = fruit_stiffness(k_pin, travel)

    y, soft = data["y"].astype(int), data["soft_mask"]
    tr = data["train_idx"]
    thresholds = fit_thresholds(k_fruit[tr], y[tr], order)
    z_min, ratio = fit_soft_rule(est["k_eff"][tr], est["k_eff_se"][tr], soft[tr], bcfg)
    y_pred = classify(k_fruit, thresholds, order)
    soft_pred = detect_soft_spots(est["k_eff"], est["k_eff_se"], z_min, ratio)

    out = {"fraction": fraction, "thresholds": thresholds, "soft_z": z_min, "soft_ratio": ratio,
           "k_pin": k_pin, "k_fruit": k_fruit, "y_pred": y_pred, "soft_pred": soft_pred}
    for name in ("train", "val", "test"):
        idx = data[f"{name}_idx"]
        p, r, f1 = precision_recall(soft_pred[idx], soft[idx])
        with np.errstate(invalid="ignore"):
            rel_err = np.abs(k_fruit[idx] / data["fruit_k_f_base"][idx] - 1.0)
        touched = data["contact_idx"][idx] >= 0
        out[name] = {
            "accuracy": float((y_pred[idx] == y[idx]).mean()),
            "confusion": confusion_matrix(y[idx], y_pred[idx], n_classes),
            "soft_precision": p, "soft_recall": r, "soft_f1": f1,
            "k_f_median_rel_error": float(np.nanmedian(rel_err)),
            "no_estimate": float(np.isnan(k_fruit[idx]).mean()),
            "pins_detected": float((np.isfinite(k_pin[idx]) & touched).sum() / max(touched.sum(), 1)),
        }
    return out


def run_baseline(data: dict, cfg: dict) -> list[dict]:
    return [run_at_fraction(data, cfg, f) for f in cfg["baseline"]["travel_fractions"]]
