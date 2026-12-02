"""Physics baseline (no learning): invert the series-spring model per pin.

Per pin, before it bottoms out, F_i = k_eff,i * (d - h_i) with k_eff = k_s k_f / (k_s + k_f).
Only the recorded readings and the finger travel are used, so h_i and each pin's zero level
are estimated. The readings are noisy, offset and slowly sampled, so each pin is fitted as a
whole:

  1. Ramp fit: reading = b + a * max(d - h, 0) + drift * t is least-squares fitted over a grid
     of candidate contact travels h. The pin counts as touching only if the ramp is
     `detect_sigma` noise sigmas strong. The drift term keeps a drifting pin that never touched
     from looking like a soft pin that did; it is told apart from a ramp by the samples before
     contact and the flat hold.
  2. Refinement: b = mean reading before h, a line through the samples after h gives h_i, and
     slope and drift are re-solved together at h_i.

Then k_f,i = k_s k_eff,i / (k_s - k_eff,i), the fruit stiffness is the travel-weighted mean of
the pins, and two thresholds fitted on the train split give the ripeness class. Only data up to
a fraction of the travel after both-finger contact is used; at 100% the hold is included.
"""
from __future__ import annotations

import numpy as np

from sim.contact import invert_series


def travel_cut_indices(data: dict, fraction: float) -> np.ndarray:
    """Last time index to use for a fraction of the travel after both-finger contact (1.0: the whole grasp)."""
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


def estimate_pins(X: np.ndarray, cut_idx: np.ndarray, k_s: float, noise_sigma: float, bcfg: dict,
                  chunk: int = 128):
    """Ramp-fit every pin of every grasp on the samples up to cut_idx.

    Returns (k_f, travel), both [N, P]: flesh stiffness and travel past contact at the cut,
    NaN where no contact was detected.
    """
    n, t_max, n_ch = X.shape
    n_cand = int(bcfg["n_candidates"])
    k_eff_cap = k_s * bcfg["k_f_cap_rel"] / (1.0 + bcfg["k_f_cap_rel"])
    frac = np.linspace(0.0, 1.0, n_cand, endpoint=False)
    # Ramp lengths tried [mm]. inf: the force rises for as long as the pin is pushed. The others: it goes flat after
    # that much travel, because the pin slides against the brake; the slope then comes from the rise alone.
    k = int(bcfg.get("slip_widths", 0))
    widths = np.r_[np.inf, np.geomspace(0.15, 8.0, k)] if k else np.array([np.inf])
    k_f, travel = np.full((n, n_ch - 1), np.nan), np.full((n, n_ch - 1), np.nan)
    time_idx = np.arange(t_max)
    for s in range(0, n, chunk):
        sl = slice(s, min(s + chunk, n))
        force = X[sl, :, :-1].astype(np.float64)                       # [n, T, P]
        d = X[sl, :, -1].astype(np.float64)                            # [n, T]
        cut = cut_idx[sl]
        w = (time_idx[None, :] <= cut[:, None]).astype(np.float64)     # samples in use
        n_w = w.sum(axis=1)
        d_cut = d[np.arange(len(cut)), cut]
        span = d_cut - d[:, 0]

        # 1. ramp fit over a grid of candidate contact travels, with the time trend removed from
        # ramps and readings so that a ramp only counts for what a straight line cannot explain
        h_grid = d[:, :1] + span[:, None] * frac[None, :]              # [n, H]
        dh = (span / n_cand)[:, None]
        dd = d[:, :, None]
        fw = force * w[:, :, None]
        f_mean = fw.sum(axis=1) / n_w[:, None]
        t_rel = time_idx[None, :] - (w * time_idx).sum(axis=1, keepdims=True) / n_w[:, None]
        tw = t_rel * w
        t_ss = (tw * tw).sum(axis=1)
        f_t = np.einsum("ntp,nt->np", fw, tw)
        best_score = np.full(f_t.shape, -1.0)
        h0, width, a_joint, b_t0 = (np.zeros(f_t.shape) for _ in range(4))
        for length in widths:
            basis = np.clip(d[:, None, :] - h_grid[:, :, None], 0.0, length) * w[:, None, :]    # [n, H, T]
            b_mean = basis.sum(axis=2) / n_w[:, None]
            s_bb = (basis * basis).sum(axis=2) - n_w[:, None] * b_mean ** 2
            s_bf = basis @ fw - n_w[:, None, None] * b_mean[:, :, None] * f_mean[:, None, :]      # [n, H, P]
            b_t = (basis * tw[:, None, :]).sum(axis=2)
            s_bf = s_bf - b_t[:, :, None] * f_t[:, None, :] / t_ss[:, None, None]
            s_bb = s_bb - b_t ** 2 / t_ss[:, None]
            with np.errstate(divide="ignore", invalid="ignore"):
                score = np.where(s_bf > 0, s_bf ** 2 / s_bb[:, :, None], 0.0)      # drop in squared error
                score = np.nan_to_num(score)
                best = score.argmax(axis=1)                                # [n, P]
                sc = np.take_along_axis(score, best[:, None, :], axis=1)[:, 0, :]
                a = np.take_along_axis(s_bf, best[:, None, :], axis=1)[:, 0, :] / np.take_along_axis(s_bb, best, axis=1)
            new = sc > best_score
            best_score = np.where(new, sc, best_score)
            h0 = np.where(new, np.take_along_axis(h_grid, best, axis=1), h0)
            a_joint, width = np.where(new, a, a_joint), np.where(new, length, width)
            b_t0 = np.where(new, np.take_along_axis(b_t, best, axis=1), b_t0)
        strength = np.sqrt(best_score) / max(noise_sigma, 1e-12)
        with np.errstate(divide="ignore", invalid="ignore"):
            rate = _bounded((f_t - a_joint * b_t0) / t_ss[:, None])
        before = w[:, :, None] * (dd < (h0 - dh)[:, None, :])
        after = w[:, :, None] * (dd > (h0 + dh)[:, None, :]) * (dd < (h0 + width - dh)[:, None, :])
        dc = d - d_cut[:, None]                                        # 0 at the cut
        n_before = before.sum(axis=1)
        s0 = after.sum(axis=1)
        sd = np.einsum("ntp,nt->np", after, dc)
        sdd = np.einsum("ntp,nt->np", after, dc * dc)
        den = s0 * sdd - sd * sd

        # 2. refinement, repeated once: the grid above is too coarse for the drift rate
        for _ in range(2):
            f_use = force - rate[:, None, :] * t_rel[:, :, None]
            af = after * f_use
            sf = af.sum(axis=1)
            sdf = np.einsum("ntp,nt->np", af, dc)
            with np.errstate(divide="ignore", invalid="ignore"):
                zero = (before * f_use).sum(axis=1) / n_before
                slope = (s0 * sdf - sd * sf) / den
                trav = (sf / s0 - zero) / slope - sd / s0              # = d_cut - h_i
            h_i = np.nan_to_num(d_cut[:, None] - trav, nan=np.inf, posinf=np.inf, neginf=np.inf)
            ramp = np.clip(dd - h_i[:, None, :], 0.0, width[:, None, :]) * w[:, :, None]           # [n, T, P]
            r_mean = ramp.sum(axis=1) / n_w[:, None]
            r_t = np.einsum("ntp,nt->np", ramp, tw)
            with np.errstate(divide="ignore", invalid="ignore"):
                s_rr = (ramp * ramp).sum(axis=1) - n_w[:, None] * r_mean ** 2 - r_t ** 2 / t_ss[:, None]
                s_rf = (ramp * fw).sum(axis=1) - n_w[:, None] * r_mean * f_mean - r_t * f_t / t_ss[:, None]
                slope = s_rf / s_rr
                rate = _bounded((f_t - slope * r_t) / t_ss[:, None])
        with np.errstate(divide="ignore", invalid="ignore"):
            ok = ((strength >= bcfg["detect_sigma"]) & (n_before >= 3) & (s0 >= bcfg["min_samples"])
                  & (den > 0) & (slope > 0) & (trav >= bcfg["min_travel_mm"]))
            kf = invert_series(k_s, np.minimum(slope, k_eff_cap))
        k_f[sl] = np.where(ok, kf, np.nan)
        travel[sl] = np.where(ok, np.minimum(trav, width), np.nan)
    return k_f, travel


def fruit_stiffness(k_f: np.ndarray, travel: np.ndarray) -> np.ndarray:
    """Travel-weighted mean of the per-pin stiffness. NaN if no pin is usable."""
    w = np.nan_to_num(travel)
    with np.errstate(invalid="ignore"):
        return (w * np.nan_to_num(k_f)).sum(axis=1) / np.where(w.sum(axis=1) > 0, w.sum(axis=1), np.nan)


def stiffness_order(cfg: dict) -> np.ndarray:
    """Class ids sorted from softest to stiffest (the config lists them stiffest first)."""
    return np.arange(len(cfg["fruit"]["class_names"]))[::-1]


def fit_thresholds(k: np.ndarray, y: np.ndarray, order: np.ndarray, max_candidates: int = 512) -> np.ndarray:
    """The two thresholds between the three stiffness-ordered classes that maximise train accuracy."""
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
    """Class id per grasp. No estimate (no pin gave a detectable ramp) means the softest class."""
    rank = (np.nan_to_num(k, nan=-np.inf)[:, None] >= thresholds[None, :]).sum(axis=1)
    return order[rank]


def run_baseline(data: dict, cfg: dict) -> list[dict]:
    """Accuracy and median firmness error per travel fraction and split, thresholds fitted on train."""
    order, y, tr = stiffness_order(cfg), data["y"].astype(int), data["train_idx"]
    results = []
    for fraction in cfg["baseline"]["travel_fractions"]:
        cut = travel_cut_indices(data, fraction)
        k_fruit = fruit_stiffness(*estimate_pins(data["X"], cut, float(data["k_s"]), float(data["noise_sigma"]),
                                                 cfg["baseline"]))
        y_pred = classify(k_fruit, fit_thresholds(k_fruit[tr], y[tr], order), order)
        row = {"fraction": fraction}
        for name in ("train", "val", "test"):
            idx = data[f"{name}_idx"]
            with np.errstate(invalid="ignore"):
                rel_err = np.abs(k_fruit[idx] / data["fruit_k_f_base"][idx] - 1.0)
            row[name] = {"accuracy": float((y_pred[idx] == y[idx]).mean()),
                         "k_f_median_rel_error": float(np.nanmedian(rel_err))}
        results.append(row)
    return results
