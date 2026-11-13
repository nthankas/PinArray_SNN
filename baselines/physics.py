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
     samples after h gives the slope a and the exact crossing h_i.

The slope a is F_i / (d - h_i), i.e. the effective stiffness. Then

    k_f,i = k_s * k_eff,i / (k_s - k_eff,i)                 (series formula inverted)
    k_f   = sum_i (d - h_i) * k_f,i / sum_i (d - h_i)       (travel-weighted mean)

Ripeness = two thresholds on k_f, fitted on the train split.
Soft spot = a pin whose k_f,i is below `ratio` x the median of its grid
neighbours on the same finger; `ratio` is picked on the train split (best F1).

Only data up to a chosen "fraction of travel after both-finger contact" is
used, so the same code answers "how early in the grasp can we tell?".

Not modelled by the baseline: sensor drift (it biases the slopes) and pins
that bottom out (never happens at the configured squeeze depth).
"""
from __future__ import annotations

import warnings

import numpy as np

from sim.contact import invert_series


# --------------------------------------------------------------------------- #
# Per-pin estimation
# --------------------------------------------------------------------------- #
def travel_cut_indices(data: dict, fraction: float) -> np.ndarray:
    """Time index at which `fraction` of the post-both-contact travel is reached."""
    d = data["X"][:, :, -1]
    both, hold = data["both_contact_idx"], data["hold_start_idx"]
    cut = np.empty(len(d), dtype=np.int64)
    for i in range(len(d)):
        target = d[i, both[i]] + fraction * (d[i, hold[i]] - d[i, both[i]])
        cut[i] = both[i] + np.searchsorted(d[i, both[i]:hold[i] + 1], target - 1e-6, side="left")
    return np.minimum(cut, hold)


def estimate_pin_stiffness(X: np.ndarray, cut_idx: np.ndarray, k_s: float, noise_sigma: float,
                           bcfg: dict, chunk: int = 128):
    """Ramp-fit every pin of every grasp using samples up to cut_idx.

    Returns
        k_f    [N, P] estimated flesh stiffness (NaN = no contact detected / not enough data)
        travel [N, P] estimated travel past contact at the cut, d_cut - h_i (NaN likewise)
    """
    n, t_max, n_ch = X.shape
    n_pins = n_ch - 1
    n_cand = int(bcfg["n_candidates"])
    k_eff_cap = k_s * bcfg["k_f_cap_rel"] / (1.0 + bcfg["k_f_cap_rel"])
    frac = np.linspace(0.0, 1.0, n_cand, endpoint=False)

    k_f = np.full((n, n_pins), np.nan)
    travel = np.full((n, n_pins), np.nan)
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
        fw = force * w[:, :, None]
        b_mean = basis.sum(axis=2) / n_w[:, None]
        f_mean = fw.sum(axis=1) / n_w[:, None]
        s_bb = (basis * basis).sum(axis=2) - n_w[:, None] * b_mean ** 2                   # [n, H]
        s_bf = basis @ fw - n_w[:, None, None] * b_mean[:, :, None] * f_mean[:, None, :]  # [n, H, P]
        with np.errstate(divide="ignore", invalid="ignore"):
            score = np.where(s_bf > 0, s_bf ** 2 / s_bb[:, :, None], 0.0)   # drop in squared error
        score = np.nan_to_num(score)
        best = score.argmax(axis=1)                                    # [n, P]
        best_score = np.take_along_axis(score, best[:, None, :], axis=1)[:, 0, :]
        strength = np.sqrt(best_score) / max(noise_sigma, 1e-12)
        h0 = np.take_along_axis(h_grid, best, axis=1)                  # [n, P]
        dh = (span / n_cand)[:, None]

        # ---- 2. zero level before contact, straight line after it -------------
        dd = d[:, :, None]
        before = w[:, :, None] * (dd < (h0 - dh)[:, None, :])
        after = w[:, :, None] * (dd > (h0 + dh)[:, None, :])
        dc = d - d_cut[:, None]                                        # 0 at the cut
        n_before = before.sum(axis=1)
        s0 = after.sum(axis=1)
        sd = np.einsum("ntp,nt->np", after, dc)
        sdd = np.einsum("ntp,nt->np", after, dc * dc)
        af = after * force
        sf = af.sum(axis=1)
        sdf = np.einsum("ntp,nt->np", af, dc)
        with np.errstate(divide="ignore", invalid="ignore"):
            zero = (before * force).sum(axis=1) / n_before
            den = s0 * sdd - sd * sd
            slope = (s0 * sdf - sd * sf) / den
            trav = (sf / s0 - zero) / slope - sd / s0                  # = d_cut - h_i
            ok = ((strength >= bcfg["detect_sigma"]) & (n_before >= 3) & (s0 >= bcfg["min_samples"])
                  & (den > 0) & (slope > 0) & (trav >= bcfg["min_travel_mm"]))
            kf = invert_series(k_s, np.minimum(slope, k_eff_cap))
        k_f[sl] = np.where(ok, kf, np.nan)
        travel[sl] = np.where(ok, trav, np.nan)
    return k_f, travel


def fruit_stiffness(k_f: np.ndarray, travel: np.ndarray) -> np.ndarray:
    """Travel-weighted mean of the per-pin stiffness. NaN if no pin is usable."""
    w = np.nan_to_num(travel)
    with np.errstate(invalid="ignore"):
        return (w * np.nan_to_num(k_f)).sum(axis=1) / np.where(w.sum(axis=1) > 0, w.sum(axis=1), np.nan)


# --------------------------------------------------------------------------- #
# Ripeness thresholds
# --------------------------------------------------------------------------- #
def stiffness_order(cfg: dict) -> np.ndarray:
    """Class ids sorted from softest to stiffest (from the config bands)."""
    f = cfg["fruit"]
    return np.argsort([np.mean(f["k_f_bands_rel"][name]) for name in f["class_names"]])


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
def neighbour_median(k_f: np.ndarray, n_side: int):
    """Median k_f over each pin's (up to 8) grid neighbours on the same finger.

    Returns (median [N, P], number of usable neighbours [N, P]).
    """
    n = len(k_f)
    grid = k_f.reshape(n, 2, n_side, n_side)
    pad = np.full((n, 2, n_side + 2, n_side + 2), np.nan)
    pad[:, :, 1:-1, 1:-1] = grid
    shifts = [pad[:, :, 1 + dz:1 + dz + n_side, 1 + dy:1 + dy + n_side]
              for dz in (-1, 0, 1) for dy in (-1, 0, 1) if (dz, dy) != (0, 0)]
    stack = np.stack(shifts, axis=-1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)      # all-NaN neighbourhoods
        med = np.nanmedian(stack, axis=-1)
    return med.reshape(n, -1), np.isfinite(stack).sum(axis=-1).reshape(n, -1)


def detect_soft_spots(k_f: np.ndarray, ratio: float, n_side: int, min_neighbours: int = 2) -> np.ndarray:
    """Flag pins much softer than their neighbours. Pins without an estimate are never flagged."""
    med, count = neighbour_median(k_f, n_side)
    with np.errstate(invalid="ignore"):
        return (k_f < ratio * med) & (count >= min_neighbours)


def precision_recall(pred: np.ndarray, truth: np.ndarray):
    pred, truth = pred.astype(bool), truth.astype(bool)
    tp = int((pred & truth).sum())
    precision = tp / max(int(pred.sum()), 1)
    recall = tp / max(int(truth.sum()), 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return precision, recall, f1


def fit_soft_ratio(k_f: np.ndarray, truth: np.ndarray, grid, n_side: int) -> float:
    """Ratio with the best F1 on the given (train) grasps."""
    ratios = np.linspace(*grid[:2], int(grid[2]))
    f1 = [precision_recall(detect_soft_spots(k_f, r, n_side), truth)[2] for r in ratios]
    return float(ratios[int(np.argmax(f1))])


# --------------------------------------------------------------------------- #
# Full evaluation
# --------------------------------------------------------------------------- #
def run_at_fraction(data: dict, cfg: dict, fraction: float) -> dict:
    """Estimate, fit on train, evaluate on val and test using `fraction` of the post-contact travel."""
    bcfg = cfg["baseline"]
    n_side = int(cfg["gripper"]["pins_per_side"])
    n_classes = len(cfg["fruit"]["class_names"])
    order = stiffness_order(cfg)

    cut = travel_cut_indices(data, fraction)
    k_pin, travel = estimate_pin_stiffness(
        data["X"], cut, float(data["k_s"]), float(data["noise_sigma"]), bcfg)
    k_fruit = fruit_stiffness(k_pin, travel)

    y, soft = data["y"].astype(int), data["soft_mask"]
    tr = data["train_idx"]
    thresholds = fit_thresholds(k_fruit[tr], y[tr], order)
    ratio = fit_soft_ratio(k_pin[tr], soft[tr], bcfg["soft_ratio_grid"], n_side)
    y_pred = classify(k_fruit, thresholds, order)
    soft_pred = detect_soft_spots(k_pin, ratio, n_side)

    out = {"fraction": fraction, "thresholds": thresholds, "soft_ratio": ratio,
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
