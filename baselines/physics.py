"""Physics baseline (no learning): invert the series-spring model per pin.

Per pin, during closing and before the pin bottoms out,

    F_i = k_eff,i * (d - h_i),      k_eff,i = k_s * k_f,i / (k_s + k_f,i)

The baseline only sees the recorded signals (noisy forces + finger travel), so
h_i is not taken from the ground truth. A straight line F = a * (d - h) is
least-squares fitted to each pin's in-contact samples (force above a noise
threshold). The slope a is exactly F_i / (d - h_i) with h_i the line's zero
crossing, i.e. the effective stiffness. Then

    k_f,i = k_s * k_eff,i / (k_s - k_eff,i)                 (series formula inverted)
    k_f   = sum_i (d - h_i) * k_f,i / sum_i (d - h_i)       (travel-weighted mean)

Ripeness = two thresholds on k_f, fitted on the train split.
Soft spot = a pin whose k_f,i is below `ratio` x the median of its grid
neighbours on the same finger; `ratio` is picked on the train split (best F1).

Only data up to a chosen "fraction of travel after both-finger contact" is
used, so the same code answers "how early in the grasp can we tell?".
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
                           stroke: float, bcfg: dict, chunk: int = 256):
    """Line-fit every pin of every grasp using samples up to cut_idx.

    Returns
        k_f    [N, P] estimated flesh stiffness (NaN = not enough contact data)
        travel [N, P] estimated travel past contact at the cut, d_cut - h_i (NaN likewise)
    """
    n, t_max, n_ch = X.shape
    n_pins = n_ch - 1
    thr = bcfg["detect_sigma"] * noise_sigma
    f_sat = 0.98 * k_s * stroke                     # ignore samples from a bottomed-out pin
    k_eff_cap = k_s * bcfg["k_f_cap_rel"] / (1.0 + bcfg["k_f_cap_rel"])

    k_f = np.full((n, n_pins), np.nan)
    travel = np.full((n, n_pins), np.nan)
    time_idx = np.arange(t_max)
    for s in range(0, n, chunk):
        sl = slice(s, min(s + chunk, n))
        force = X[sl, :, :-1].astype(np.float64)
        cut = cut_idx[sl]
        # travel relative to its value at the cut (keeps the fit well conditioned)
        dc = X[sl, :, -1].astype(np.float64)
        dc = dc - dc[np.arange(len(cut)), cut][:, None]
        m = ((force > thr) & (force < f_sat) & (time_idx[None, :] <= cut[:, None])[:, :, None]).astype(np.float64)

        s0 = m.sum(axis=1)
        sd = np.einsum("ntp,nt->np", m, dc)
        sdd = np.einsum("ntp,nt->np", m, dc * dc)
        mf = m * force
        sf = mf.sum(axis=1)
        sdf = np.einsum("ntp,nt->np", mf, dc)

        with np.errstate(divide="ignore", invalid="ignore"):
            den = s0 * sdd - sd * sd
            slope = (s0 * sdf - sd * sf) / den
            trav = sf / (slope * s0) - sd / s0      # = d_cut - h_i   (dc is 0 at the cut)
            ok = (s0 >= bcfg["min_samples"]) & (den > 0) & (slope > 0) & (trav >= bcfg["min_travel_mm"])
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
    """Class id per grasp. Grasps without an estimate get the middle class."""
    rank = (np.nan_to_num(k, nan=-np.inf)[:, None] >= thresholds[None, :]).sum(axis=1)
    rank = np.where(np.isfinite(k), rank, len(order) // 2)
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
        data["X"], cut, float(data["k_s"]), float(data["noise_sigma"]),
        float(cfg["gripper"]["stroke_mm"]), bcfg)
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
        out[name] = {
            "accuracy": float((y_pred[idx] == y[idx]).mean()),
            "confusion": confusion_matrix(y[idx], y_pred[idx], n_classes),
            "soft_precision": p, "soft_recall": r, "soft_f1": f1,
            "k_f_median_rel_error": float(np.nanmedian(rel_err)),
        }
    return out


def run_baseline(data: dict, cfg: dict) -> list[dict]:
    return [run_at_fraction(data, cfg, f) for f in cfg["baseline"]["travel_fractions"]]
