"""Operations and energy per 25 ms time step of a trained model, for all 50 pins (counts: models/operations.py).

Energy uses the 45 nm figures of Horowitz (ISSCC 2014), the convention of most SNN papers;
Dampfhoffer et al. (2023) show that it flatters SNNs, which is why the dense count is reported too.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from analysis.report import COLORS, save, table
from analysis.runs import load_runs, run_dataset, split_spec
from models.data import pin_view, snn_inputs
from models.nets import load_model
from models.operations import lstm_operations, snn_operations_dense, snn_operations_events
from sim.plotstyle import MUTED, apply_style, plt

OP_TYPES = ("mac", "mul", "add", "cmp", "other")
ENERGY_PJ = {"mac": 4.6, "mul": 3.7, "add": 0.9, "cmp": 0.9, "other": 0.0}
ENERGY_NOTE = ("Horowitz 2014, 45 nm, 32-bit float: 3.7 pJ per multiplication, 0.9 pJ per addition. Comparisons "
               "charged as additions; exp, division, sigmoid and tanh not charged. A convention, not a measurement: "
               "memory access, event addressing and static power are left out.")
SQUEEZE_BINS = 100


def totals(parts: dict, weight=None) -> dict:
    """Sum of the parts per operation type; weight: [B, T] array averaging the time steps (sums to 1)."""
    out = dict.fromkeys(OP_TYPES, 0.0)
    for ops in parts.values():
        for k, v in ops.items():
            out[k] += float((np.asarray(v) * weight).sum()) if np.ndim(v) else float(v)
    out["operations"] = sum(out[k] for k in OP_TYPES)
    out["energy_nJ"] = sum(ENERGY_PJ[k] * out[k] for k in OP_TYPES) / 1000.0
    return out


def summarise_parts(parts: dict, weight=None) -> dict:
    return {"parts": {name: totals({name: ops}, weight) for name, ops in parts.items()}, "total": totals(parts, weight)}


def per_step(parts: dict, energy: bool) -> np.ndarray:
    return sum(ENERGY_PJ[k] / 1000.0 * np.asarray(v, dtype=np.float64) if energy else np.asarray(v, dtype=np.float64)
               for ops in parts.values() for k, v in ops.items())


def grasp_profile(data: dict, idx: np.ndarray, series: dict) -> dict:
    """Mean of [B, T] series over grasps on a common time axis: before contact and the hold step by
    step (aligned on first touch and on the stop), the squeeze stretched onto SQUEEZE_BINS bins."""
    first = data["finger_contact_idx"][idx].min(axis=1)
    hold, length = data["hold_start_idx"][idx], data["lengths"][idx]
    n_pre, n_hold = int(first.max()), int((length - hold).max())
    t = np.arange(data["X"].shape[1])[None, :]
    squeeze_bin = np.clip((t - first[:, None]) * SQUEEZE_BINS // np.maximum(hold - first, 1)[:, None], 0, SQUEEZE_BINS - 1)
    bins = np.where(t < first[:, None], t - first[:, None] + n_pre,
                    np.where(t < hold[:, None], n_pre + squeeze_bin, n_pre + SQUEEZE_BINS + t - hold[:, None]))
    valid = t < length[:, None]
    n_bins = n_pre + SQUEEZE_BINS + n_hold
    weight = np.bincount(bins[valid], minlength=n_bins)
    out = {k: (np.bincount(bins[valid], weights=np.broadcast_to(v, valid.shape)[valid], minlength=n_bins)
               / np.maximum(weight, 1)).tolist() for k, v in series.items()}
    return out | {"steps_before_contact": n_pre, "squeeze_bins": SQUEEZE_BINS, "steps_hold": n_hold,
                  "mean_squeeze_steps": float((hold - first).mean())}


def analyse(run: dict, kind: str, device: str, batch: int = 64) -> dict:
    n_pins = 2 * run["config"]["gripper"]["pins_per_side"] ** 2
    model = load_model(kind, run["weights"], n_pins, device)[0]
    pool, parameters = "attention" if model.score is not None else "mean", sum(q.numel() for q in model.parameters())
    if kind == "lstm":
        return {"dense": summarise_parts(lstm_operations(model)), "architecture": {
            "pins": n_pins, "hidden": model.lstm.hidden_size, "inputs_per_pin": model.lstm.input_size, "pool": pool,
            "parameters": parameters}}
    data = run_dataset(run)
    idx = data["test_idx"]
    x = torch.as_tensor(snn_inputs(data, run["config"])[idx], device=device)
    model.record, parts = True, []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            model(x[i:i + batch])
            xp = pin_view(x[i:i + batch].float(), n_pins)
            parts.append(torch.cat([model.recorded, xp.sum(dim=(2, 3))[..., None], xp[..., 2:].sum(dim=(2, 3))[..., None]],
                                   dim=2).cpu().numpy().astype(np.float64))
    counts = dict(zip(("layer1", "layer2", "layer3", "pooled_active", "input", "input_travel"),
                      np.moveaxis(np.concatenate(parts), 2, 0)))
    t = np.arange(data["X"].shape[1])[None, :]
    first = data["finger_contact_idx"][idx].min(axis=1)[:, None]
    hold, length = data["hold_start_idx"][idx][:, None], data["lengths"][idx][:, None]
    masks = {"all": t < length, "before contact": t < first, "squeeze": (t >= first) & (t < hold),
             "hold": (t >= hold) & (t < length)}
    neurons = {"layer1": n_pins * model.hidden, "layer2": n_pins * model.hidden, "layer3": model.hidden}
    padded = {k: float(counts[k].mean() / n) for k, n in neurons.items()}   # as models.train.spike_rates
    stored = run.get("spikes") or {}
    events = snn_operations_events(model, counts)
    merged = {**events["spike-driven"], **events["every step"]}
    result = {"dense": summarise_parts(snn_operations_dense(model)), "event_driven": {}, "phases": {},
              "spike_rates_including_padding": padded,
              "spike_rates_match_result_file": all(abs(padded[k] - stored[k]["rate"]) < 1e-6 for k in padded
                                                   if k in stored) if stored else None}
    for name, mask in masks.items():
        w = mask / mask.sum()
        entry = {"share_of_steps": float(mask.sum() / masks["all"].sum()), "steps_per_grasp": float(mask.sum() / len(idx)),
                 "input_spikes_per_step": float((counts["input"] * w).sum()),
                 "input_spikes_from_travel_per_step": float((counts["input_travel"] * w).sum()),
                 "spikes_per_neuron_per_step": {k: float((counts[k] * w).sum() / n) for k, n in neurons.items()},
                 "spike-driven": summarise_parts(events["spike-driven"], w),
                 "every step": summarise_parts(events["every step"], w), "total": totals(merged, w)}
        if name == "all":
            result["event_driven"] = entry
        else:
            result["phases"][name] = entry
    zeros = np.zeros(masks["all"].shape)
    result["profile"] = grasp_profile(data, idx, {
        "spike_driven_operations": per_step(events["spike-driven"], False) + zeros,
        "every_step_operations": per_step(events["every step"], False) + zeros, "energy_nJ": per_step(merged, True) + zeros,
        **{f"{k}_spikes": counts[k] for k in ("input", "layer1", "layer2", "layer3")}})
    result["architecture"] = {"pins": n_pins, "hidden": model.hidden, "pool": pool, "neuron": "adlif" if model.adaptive
                              else "lif", "bias": model.fc1.bias is not None, "parameters": parameters}
    return result | {"test_grasps": int(len(idx))}


def average(items: list):
    """Mean over seeds of nested dicts and lists of numbers; other entries are taken from the first."""
    first = items[0]
    if isinstance(first, dict):
        return {k: average([it[k] for it in items]) for k in first}
    if isinstance(first, list):
        return [average([it[j] for it in items]) for j in range(min(len(it) for it in items))]
    if isinstance(first, bool) or first is None or isinstance(first, str):
        return all(items) if isinstance(first, bool) else first
    if isinstance(first, int) and all(it == first for it in items):
        return first
    return float(np.mean(items))


def energy(specs, experiments, device: str, seeds=None) -> None:
    results, rows = [], []
    for spec in specs:
        runs, (name, kind) = load_runs(experiments, spec, seeds, weights=True), split_spec(spec)
        per_seed, used = [analyse(r, kind, device) for r in runs], [r["seed"] for r in runs]
        r = {"experiment": name, "model": kind, "seeds": used, "note": "single seed, no spread known" if len(used) == 1
             else "mean over seeds", "energy_pJ_per_operation": ENERGY_PJ, "energy_note": ENERGY_NOTE, **average(per_seed)}
        if len(used) > 1:
            key = "event_driven" if kind == "snn" else "dense"
            r["std_over_seeds"] = {k: float(np.std([s[key]["total"][k] for s in per_seed], ddof=1)) for k in ("operations", "energy_nJ")}
        save(f"energy_{Path(name).name}_{kind}.json", r, [spec])
        results.append(r)
        rows += [[f"{spec} {title}", *(f"{s['total'][k]:,.0f}" for k in (*OP_TYPES, "operations")), f"{s['total']['energy_nJ']:.1f}"]
                 for title, s in [("dense", r["dense"])] + ([] if kind == "lstm" else [
                     (f"event-driven, {p}", r["phases"].get(p, r["event_driven"])) for p in ("all steps", *r["phases"])])]
    print(f"\nOperations per 25 ms step, all 50 pins (parts in the JSON files). Energy: {ENERGY_NOTE}\n"
          + table(["run", *OP_TYPES, "all", "nJ"], rows))
    snns = [r for r in results if r["model"] == "snn"]
    if snns and len(snns) <= len(COLORS):
        plot(snns, [r for r in results if r["model"] != "snn"], specs)


def plot(snns: list[dict], lstms: list[dict], specs) -> None:
    """Operations and energy per step through an average test grasp: SNNs event-driven and dense, LSTMs dense."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), sharex=True)
    prof = snns[0]["profile"]
    n_pre, n_hold, bins = int(round(prof["steps_before_contact"])), int(round(prof["steps_hold"])), prof["squeeze_bins"]
    n = min(len(r["profile"]["energy_nJ"]) for r in snns)
    for ax, key, label in ((axes[0], "operations", "operations per time step"),
                           (axes[1], "energy_nJ", "estimated energy per time step [nJ]")):
        lowest = []
        for r, col in zip(snns, COLORS):
            p, name = r["profile"], f"SNN {r['experiment']}"
            total = np.array(p["energy_nJ"][:n])
            if key == "operations":
                total = np.array(p["spike_driven_operations"][:n]) + np.array(p["every_step_operations"][:n])
                ax.plot(p["spike_driven_operations"][:n], color=col, lw=1.2, ls=":", label=f"{name}: spike-driven part only")
            ax.plot(total, color=col, label=f"{name}: event-driven, all parts")
            lowest.append(np.percentile(total, 5))
            ax.axhline(r["dense"]["total"][key], color=col, lw=1.2, ls="--", label=f"{name}: dense")
        for r in lstms:
            ax.axhline(r["dense"]["total"][key], color=MUTED, label=f"LSTM {r['experiment']}")
        for edge in (n_pre, n_pre + bins):
            ax.axvline(edge, color=MUTED, lw=0.8, ls=":")
        # the very first steps are near zero (nothing has spiked yet); do not let them stretch the axis
        ax.set(yscale="log", ylim=(0.2 * min(lowest), None), ylabel=label)
        ax.set_xticks([n_pre / 2, n_pre + bins / 2, n_pre + bins + n_hold / 2],
                      [f"before contact\n({n_pre} steps)", f"squeeze\n(mean {prof['mean_squeeze_steps']:.0f} steps)",
                       f"hold\n({n_hold} steps)"])
        ax.grid(axis="x", visible=False)
    axes[0].set_title("Operations of any kind (MAC, multiply, add, compare)")
    axes[1].set_title("Energy by the 45 nm table (a convention, not a measurement)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=8.5, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Computation per 25 ms step through an average test grasp, all 50 pins", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04 + 0.035 * len(handles) / 2, 1, 1))
    save("energy_per_step.png", fig, specs)
