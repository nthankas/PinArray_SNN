#!/usr/bin/env python3
"""Computation per 25 ms time step of a trained model, for the whole gripper (all 50 pins).

    python scripts/count_operations.py 03_matched_equal --model lstm
    python scripts/count_operations.py 05c_snn_adlif_nobias --model snn

Reads the trained weights of one experiment (see run_seeds.py); nothing is trained.

LSTM: counted from the layer sizes. Every time step costs the same whatever the input.

SNN: counted twice, from the spikes the network actually emits on the test split.
  dense         every weight matrix is multiplied out at every step, as on a CPU or GPU.
                This is the same footing as the LSTM.
  event-driven  a spike costs one addition per synapse it reaches, and a neuron that
                receives no spike receives no input work. The parts of this network that
                are not spike-driven are counted in full at every step and listed
                separately, not left out:
                  - the attention score is a dot product over every layer-2 potential of
                    every pin, followed by a softmax across pins;
                  - every neuron's potential decays at every step, and is compared with
                    the threshold;
                  - adaptive neurons update their second variable at every step, with
                    multiplications;
                  - layer 3 receives a weighted average of spikes, not spikes. Its input
                    is counted as one true multiply-accumulate per weight of every
                    layer-2 neuron index that spiked on any pin in that step;
                  - biases, where the model has them, are added at every step.
                Pooling itself needs no multiplication: a layer-2 spike adds its pin's
                attention weight to one entry of the pooled vector.

Operation types: MAC = one multiplication and one addition, mul = multiplication only,
add = addition only (a synaptic event is one add), cmp = threshold comparison, other =
exp, division, sigmoid and tanh evaluations.

Energy: the 45 nm figures of Horowitz (ISSCC 2014) for 32-bit floating point, 3.7 pJ per
multiplication and 0.9 pJ per addition, so 4.6 pJ per MAC and 0.9 pJ per synaptic event.
A comparison is charged as an addition. exp, division, sigmoid and tanh are counted but
not charged (there is no agreed figure; the LSTM has far more of them than the SNN).
This is the convention most SNN papers use. It is an estimate from a table, not a
measurement, and it leaves out memory access, addressing of events and static power.
Dampfhoffer et al. (2023, "Are SNNs really more energy-efficient than ANNs?") show that
this flatters SNNs. The dense count and the every-step rows are there so that the
comparison can be read without that convention. The delta encoder (SNN) and the zeroing
and scaling of the readings (LSTM) are not counted.

Writes outputs/analysis/operations_<experiment>_<model>.json and redraws
outputs/analysis/operations_per_step.png from every such file in that folder.
With several seeds the numbers are averaged over seeds.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from models.data import pin_view, snn_inputs  # noqa: E402
from models.nets import PinLSTM, PinSNN  # noqa: E402
from sim.config import resolve  # noqa: E402
from sim.dataset import generate_dataset  # noqa: E402
from sim.plotstyle import MUTED, apply_style, plt  # noqa: E402

OP_TYPES = ("mac", "mul", "add", "cmp", "other")
ENERGY_PJ = {"mac": 4.6, "mul": 3.7, "add": 0.9, "cmp": 0.9, "other": 0.0}
ENERGY_NOTE = ("Horowitz 2014, 45 nm, 32-bit float: 3.7 pJ per multiplication, 0.9 pJ per addition. Comparisons "
               "charged as additions; exp, division, sigmoid and tanh not charged. A convention, not a measurement: "
               "memory access, event addressing and static power are left out.")
PHASES = ("before contact", "squeeze", "hold")
SQUEEZE_BINS = 100
COLORS = ("#2a78d6", "#eb6834", "#1baf7a")


def load_runs(name: str, kind: str, seeds=None) -> list[dict]:
    """Result files of one experiment and model that also have saved weights, sorted by seed.

    Each entry is the result file's content plus "weights", the path of the .pt file.
    """
    folder = resolve("outputs/experiments") / name
    runs = []
    for path in sorted(folder.glob(f"{kind}_seed*.json")):
        with open(path, encoding="utf-8") as f:
            run = json.load(f)
        if path.with_suffix(".pt").exists() and (seeds is None or run["seed"] in seeds):
            runs.append(dict(run, weights=path.with_suffix(".pt")))
    if not runs:
        raise SystemExit(f"no {kind}_seed*.json with a .pt beside it in {folder}" + (f" for seeds {seeds}" if seeds else ""))
    return sorted(runs, key=lambda r: r["seed"])


def build_model(kind: str, weights: Path, n_pins: int, device: str):
    """Rebuild a trained model. Returns (model in eval mode, target mean, target std).

    The layout (hidden size, pooling, neuron type, biases) is read from the saved weights,
    because the configs of the older experiments do not list all of these settings.
    """
    saved = torch.load(weights, map_location=device)
    state = saved["state_dict"]
    pool = "attention" if "score.weight" in state else "mean"
    if kind == "snn":
        model = PinSNN(n_pins, state["fc1.weight"].shape[0], pool=pool,
                       neuron="adlif" if "adapt_rho" in state else "lif", bias="fc1.bias" in state)
    else:
        hidden, channels = state["lstm.weight_hh_l0"].shape[1], state["lstm.weight_ih_l0"].shape[1]
        model = PinLSTM(n_pins, hidden, channels=channels, pool=pool)
    model.load_state_dict(state)
    return model.to(device).eval(), float(saved["target_mean"]), float(saved["target_std"])


def lstm_operations(model: PinLSTM) -> dict:
    """Operations of one time step of PinLSTM, by part. Each part: {operation type: count}."""
    p, h, c = model.n_pins, model.lstm.hidden_size, model.lstm.input_size
    parts = {
        "gates, input weights": {"mac": p * 4 * h * c},
        "gates, recurrent weights": {"mac": p * 4 * h * h},
        # PyTorch stores two bias vectors per gate; they can be added together once, beforehand
        "gate biases": {"add": p * 4 * h},
        "gate sigmoid and tanh": {"other": p * 5 * h},              # 3 sigmoid gates, tanh of the candidate and of the cell
        # cell = forget * cell + input * candidate (1 mul, 1 MAC), hidden = output * tanh(cell) (1 mul)
        "cell and hidden state update": {"mac": p * h, "mul": p * 2 * h},
    }
    if model.score is not None:
        parts["attention score"] = {"mac": p * h, "add": p}
        parts["attention softmax over pins"] = {"other": 2 * p, "add": p - 1}     # exp and division per pin
        parts["attention weighted sum of pin states"] = {"mac": p * h}
    else:
        parts["mean over pins"] = {"add": p * h, "mul": h}
    parts["readout head"] = {"mac": h * h + h, "add": h + 1, "other": h}
    return parts


@torch.no_grad()
def forward_counting(model: PinSNN, x: torch.Tensor):
    """PinSNN.forward written out again so that the spikes of every time step can be counted.

    Returns (output [B, T], counts) where counts holds [B, T] arrays for one grasp and time step:
        input          input spikes as the pin networks see them: 2 own channels per pin, and the
                       2 travel channels once for every pin
        input_travel   the part of `input` that comes from the travel channels
        layer1/2/3     spikes emitted by the layer (layers 1 and 2: summed over pins)
        pooled_active  layer-2 neuron indices that spiked on at least one pin
    The output must equal model(x) exactly; main() and tests/test_analysis.py check that.
    """
    xp = pin_view(x.float(), model.n_pins)
    b, t, p, _ = xp.shape
    n_in, n_travel = xp.sum(dim=(2, 3)), xp[..., 2:].sum(dim=(2, 3))
    xp = xp.reshape(b, t, p * 4).transpose(0, 1).reshape(t, b * p, 4)
    in1 = model.fc1(xp).unbind(0)
    betas = [beta.clamp(0, 1) for beta in (model.beta1, model.beta2, model.beta3)]
    beta_out = torch.sigmoid(model.beta_out)
    m1 = s1 = w1 = m2 = s2 = w2 = xp.new_zeros(b * p, model.hidden)
    m3 = s3 = w3 = xp.new_zeros(b, model.hidden)
    m_out = xp.new_zeros(b)
    if model.adaptive:
        rho = model.adapt_rho.clamp(0, 1)
        gain_m, gain_s = (1 - rho) * model.adapt_a.clamp(0, 1), (1 - rho) * model.adapt_b.clamp(0, 2)
        leaks = [1 - beta for beta in betas]

    def neuron(layer, current, m, s, w):
        m = betas[layer] * m + current - s
        if not model.adaptive:
            return m, model.spike(m), w
        m = m - leaks[layer] * w
        s = model.spike(m)
        return m, s, rho[layer] * w + gain_m[layer] * m + gain_s[layer] * s

    outputs = []
    counts = {"layer1": [], "layer2": [], "layer3": [], "pooled_active": []}
    for step in range(t):
        m1, s1, w1 = neuron(0, in1[step], m1, s1, w1)
        m2, s2, w2 = neuron(1, model.fc2(s1) + model.rec2(s2), m2, s2, w2)
        s2_pins = s2.view(b, p, -1)
        if model.score is None:
            pooled = s2_pins.mean(dim=1)
        else:
            weight = torch.softmax(model.score(m2).view(b, p, 1), dim=1)
            pooled = (weight * s2_pins).sum(dim=1)
        m3, s3, w3 = neuron(2, model.fc3(pooled), m3, s3, w3)
        m_out = beta_out * m_out + model.out(s3).squeeze(-1)
        outputs.append(m_out)
        counts["layer1"].append(s1.view(b, -1).sum(dim=1))
        counts["layer2"].append(s2.view(b, -1).sum(dim=1))
        counts["layer3"].append(s3.sum(dim=1))
        counts["pooled_active"].append((s2_pins.sum(dim=1) > 0).sum(dim=1))
    counts = {k: torch.stack(v, dim=1).cpu().numpy().astype(np.float64) for k, v in counts.items()}
    counts["input"] = n_in.cpu().numpy().astype(np.float64)
    counts["input_travel"] = n_travel.cpu().numpy().astype(np.float64)
    return torch.stack(outputs, dim=1), counts


def snn_operations_dense(model: PinSNN) -> dict:
    """Operations of one time step of PinSNN when every weight matrix is multiplied out, by part."""
    p, h = model.n_pins, model.hidden
    neurons = (2 * p + 1) * h
    parts = {
        "layer 1 input weights": {"mac": p * 4 * h},
        "layer 2 weights from layer 1": {"mac": p * h * h},
        "layer 2 recurrent weights": {"mac": p * h * h},
    }
    if model.score is not None:
        parts["attention score"] = {"mac": p * h, "add": p}
        parts["attention softmax over pins"] = {"other": 2 * p, "add": p - 1}
        parts["attention weighted sum of pin spikes"] = {"mac": p * h}
    else:
        parts["mean over pins"] = {"add": p * h, "mul": h}
    parts["layer 3 weights"] = {"mac": h * h}
    parts["output weights, decay and bias"] = {"mac": h, "mul": 1, "add": 1}
    parts["potential decay"] = {"mul": neurons}
    parts["reset after a spike"] = {"add": neurons}
    parts["threshold comparison"] = {"cmp": neurons}
    if model.adaptive:
        # potential -= leak * w (MAC); w = rho * w (mul) + gain_m * potential (MAC) + gain_s * spike (MAC)
        parts["adaptation variable"] = {"mac": 3 * neurons, "mul": neurons}
    if model.fc1.bias is not None:
        parts["biases of the spiking layers"] = {"add": neurons}
    return parts


def snn_operations_events(model: PinSNN, counts: dict) -> dict:
    """Event-driven operations of PinSNN, by part, from the spike counts of forward_counting.

    Returns {"spike-driven": parts, "every step": parts}; counts are [B, T] arrays where they depend
    on the spikes and plain numbers where they do not.
    """
    p, h = model.n_pins, model.hidden
    neurons = (2 * p + 1) * h
    n_in, n1, n2, n3 = (counts[k] for k in ("input", "layer1", "layer2", "layer3"))

    def previous(n):                                    # recurrent input and resets use the last step's spikes
        return np.concatenate([np.zeros_like(n[:, :1]), n[:, :-1]], axis=1)

    spike = {
        "input spikes into layer 1": {"add": n_in * h},
        "layer 1 spikes into layer 2": {"add": n1 * h},
        "layer 2 spikes, recurrent": {"add": previous(n2) * h},
        "layer 2 spikes into the pooled vector": {"add": n2},
        "layer 3 spikes into the output": {"add": n3},
        "reset after a spike": {"add": previous(n1) + previous(n2) + previous(n3)},
    }
    if model.adaptive:
        spike["adaptation, spike term"] = {"add": n1 + n2 + n3}
    always = {}
    if model.score is not None:
        always["attention score (all layer-2 potentials)"] = {"mac": p * h, "add": p}
        always["attention softmax over pins"] = {"other": 2 * p, "add": p - 1}
    else:
        always["mean over pins: scaling by 1 / pins"] = {"mul": h}
    always["layer 3 input (graded values, true multiplies)"] = {"mac": counts["pooled_active"] * h}
    always["potential decay"] = {"mul": neurons + 1}                          # + 1: the output integrator
    always["threshold comparison"] = {"cmp": neurons}
    if model.adaptive:
        always["adaptation variable, decay and potential terms"] = {"mac": 2 * neurons, "mul": neurons}
    always["biases"] = {"add": (neurons if model.fc1.bias is not None else 0) + 1}   # + 1: the output bias
    return {"spike-driven": spike, "every step": always}


def totals(parts: dict, weight=None) -> dict:
    """Sum the parts per operation type. weight: [B, T] array that averages the time steps (sums to 1)."""
    out = dict.fromkeys(OP_TYPES, 0.0)
    for ops in parts.values():
        for k, v in ops.items():
            out[k] += float((np.asarray(v) * weight).sum()) if np.ndim(v) else float(v)
    out["operations"] = sum(out[k] for k in OP_TYPES)
    out["energy_nJ"] = sum(ENERGY_PJ[k] * out[k] for k in OP_TYPES) / 1000.0
    return out


def summarise_parts(parts: dict, weight=None) -> dict:
    return {"parts": {name: totals({name: ops}, weight) for name, ops in parts.items()}, "total": totals(parts, weight)}


def phase_masks(data: dict, idx: np.ndarray) -> dict:
    """[B, T] masks of the valid time steps of the grasps idx, whole and split into the three phases."""
    t = np.arange(data["X"].shape[1])[None, :]
    first = data["finger_contact_idx"][idx].min(axis=1)[:, None]
    hold, length = data["hold_start_idx"][idx][:, None], data["lengths"][idx][:, None]
    return {"all": t < length, "before contact": t < first, "squeeze": (t >= first) & (t < hold),
            "hold": (t >= hold) & (t < length)}


def grasp_profile(data: dict, idx: np.ndarray, series: dict) -> dict:
    """Average the per-step series [B, T] over grasps on a common time axis.

    Before contact and the hold are averaged step by step (aligned on first touch and on the stop);
    the squeeze differs in length between grasps and is stretched onto SQUEEZE_BINS bins.
    """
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
    out.update(steps_before_contact=n_pre, squeeze_bins=SQUEEZE_BINS, steps_hold=n_hold,
               mean_squeeze_steps=float((hold - first).mean()))
    return out


def analyse_snn(run: dict, device: str, batch: int) -> dict:
    cfg = run["config"]
    data = generate_dataset(cfg)                                    # as run_seeds.py: the dataset follows from the seed
    idx = data["test_idx"]
    n_pins = data["X"].shape[2] - 1
    model, _, _ = build_model("snn", run["weights"], n_pins, device)
    x = torch.as_tensor(snn_inputs(data, cfg)[idx], device=device)
    counts: dict[str, list] = {}
    for i in range(0, len(x), batch):
        out, c = forward_counting(model, x[i:i + batch])
        with torch.no_grad():
            if not torch.equal(out, model(x[i:i + batch])):
                raise SystemExit("the step-by-step forward pass does not reproduce PinSNN.forward")
        for k, v in c.items():
            counts.setdefault(k, []).append(v)
    counts = {k: np.concatenate(v) for k, v in counts.items()}

    masks = phase_masks(data, idx)
    neurons_per_layer = {"layer1": n_pins * model.hidden, "layer2": n_pins * model.hidden, "layer3": model.hidden}
    # Same definition as models.train.spike_rates (padding included), to compare with the stored result file.
    padded = {k: float(counts[k].mean() / n) for k, n in neurons_per_layer.items()}
    stored = run.get("spikes") or {}
    events = snn_operations_events(model, counts)
    dense = snn_operations_dense(model)
    merged = {**events["spike-driven"], **events["every step"]}

    result = {"dense": summarise_parts(dense), "event_driven": {}, "phases": {},
              "spike_rates_including_padding": padded,
              "spike_rates_match_result_file": all(abs(padded[k] - stored[k]["rate"]) < 1e-6 for k in padded
                                                   if k in stored) if stored else None}
    for name, mask in masks.items():
        weight = mask / mask.sum()
        entry = {
            "share_of_steps": float(mask.sum() / masks["all"].sum()),
            "steps_per_grasp": float(mask.sum() / len(idx)),
            "input_spikes_per_step": float((counts["input"] * weight).sum()),
            "input_spikes_from_travel_per_step": float((counts["input_travel"] * weight).sum()),
            "spikes_per_neuron_per_step": {k: float((counts[k] * weight).sum() / n) for k, n in neurons_per_layer.items()},
            "spike-driven": summarise_parts(events["spike-driven"], weight),
            "every step": summarise_parts(events["every step"], weight),
            "total": totals(merged, weight),
        }
        if name == "all":
            result["event_driven"] = entry
        else:
            result["phases"][name] = entry

    def per_step(parts, key):
        return sum(ENERGY_PJ[k] / 1000.0 * np.asarray(v, dtype=np.float64) if key == "energy_nJ" else
                   np.asarray(v, dtype=np.float64) for ops in parts.values() for k, v in ops.items()) + np.zeros(masks["all"].shape)

    result["profile"] = grasp_profile(data, idx, {
        "spike_driven_operations": per_step(events["spike-driven"], "operations"),
        "every_step_operations": per_step(events["every step"], "operations"),
        "energy_nJ": per_step(merged, "energy_nJ"),
        "input_spikes": counts["input"], "layer1_spikes": counts["layer1"], "layer2_spikes": counts["layer2"],
        "layer3_spikes": counts["layer3"]})
    result["architecture"] = {"pins": n_pins, "hidden": model.hidden, "pool": "attention" if model.score is not None else "mean",
                              "neuron": "adlif" if model.adaptive else "lif", "bias": model.fc1.bias is not None,
                              "parameters": sum(q.numel() for q in model.parameters())}
    result["test_grasps"] = int(len(idx))
    return result


def analyse_lstm(run: dict, device: str) -> dict:
    n_pins = 2 * run["config"]["gripper"]["pins_per_side"] ** 2
    model, _, _ = build_model("lstm", run["weights"], n_pins, device)
    return {"dense": summarise_parts(lstm_operations(model)),
            "architecture": {"pins": n_pins, "hidden": model.lstm.hidden_size, "inputs_per_pin": model.lstm.input_size,
                             "pool": "attention" if model.score is not None else "mean",
                             "parameters": sum(q.numel() for q in model.parameters())}}


def average(items: list):
    """Mean over seeds of nested dicts / lists of numbers. Entries that are not numbers are taken from the first."""
    first = items[0]
    if isinstance(first, dict):
        return {k: average([it[k] for it in items]) for k in first}
    if isinstance(first, list):
        n = min(len(it) for it in items)
        return [average([it[j] for it in items]) for j in range(n)]
    if isinstance(first, bool) or first is None or isinstance(first, str):
        return all(items) if isinstance(first, bool) else first
    if isinstance(first, int) and all(it == first for it in items):
        return first
    return float(np.mean(items))


def print_parts(title: str, summary: dict) -> None:
    print(f"\n{title}")
    print(f"{'part':<52s} {'MAC':>10s} {'mul':>9s} {'add':>10s} {'cmp':>8s} {'other':>7s} {'nJ':>9s}")
    rows = list(summary["parts"].items()) + [("total", summary["total"])]
    for name, r in rows:
        print(f"{name:<52s} {r['mac']:10,.0f} {r['mul']:9,.0f} {r['add']:10,.0f} {r['cmp']:8,.0f} {r['other']:7,.0f} "
              f"{r['energy_nJ']:9.1f}")


def print_report(result: dict, seeds: list[int]) -> None:
    kind = result["model"]
    seed_note = f"seed{'s' if len(seeds) > 1 else ''} {', '.join(map(str, seeds))}" + (
        " (a single seed: no spread known)" if len(seeds) == 1 else ", mean over seeds")
    print(f"{result['experiment']} {kind}, {seed_note}")
    print(f"Layout: {result['architecture']}")
    print("Operations per 25 ms time step, all 50 pins. MAC = multiply-accumulate, add = addition or synaptic "
          "event,\ncmp = threshold comparison, other = exp, division, sigmoid, tanh (counted, not charged).")
    print(f"Energy: {ENERGY_NOTE}")
    if kind == "lstm":
        print_parts("LSTM, every time step (the same whatever the input)", result["dense"])
        return
    ev = result["event_driven"]
    print_parts("SNN dense: every weight multiplied at every step (same footing as the LSTM)", result["dense"])
    print_parts("SNN event-driven, spike-driven part: mean over the valid time steps of the test grasps", ev["spike-driven"])
    print_parts("SNN event-driven, part that runs at every step whether or not anything spikes", ev["every step"])
    t = ev["total"]
    print(f"\nSNN event-driven total per step: {t['operations']:,.0f} operations ({t['mac']:,.0f} MAC, {t['mul']:,.0f} mul, "
          f"{t['add']:,.0f} add, {t['cmp']:,.0f} cmp), {t['energy_nJ']:.1f} nJ")
    print("\nThrough the grasp (event-driven, mean per time step)")
    print(f"{'phase':<15s} {'steps':>6s} {'in spk':>7s} {'travel':>7s} {'L1 rate':>8s} {'L2 rate':>8s} {'L3 rate':>8s} "
          f"{'spike-driven add':>17s} {'every-step ops':>15s} {'total nJ':>9s}")
    for name in (*PHASES, "all"):
        r = ev if name == "all" else result["phases"][name]
        s = r["spikes_per_neuron_per_step"]
        print(f"{name:<15s} {r['steps_per_grasp']:6.0f} {r['input_spikes_per_step']:7.1f} "
              f"{r['input_spikes_from_travel_per_step']:7.1f} {s['layer1']:8.3f} "
              f"{s['layer2']:8.3f} {s['layer3']:8.3f} {r['spike-driven']['total']['add']:17,.0f} "
              f"{r['every step']['total']['operations']:15,.0f} {r['total']['energy_nJ']:9.1f}")
    print("(steps: mean time steps per grasp in that phase; in spk: input spikes per step summed over the 50 pin "
          "networks;\n travel: the part of those that are travel spikes, each counted 50 times because every pin's "
          "network receives it;\n rates: spikes per neuron per step)")
    if result["spike_rates_match_result_file"] is not None:
        print(f"Spike rates with padding included equal those stored in the result file: "
              f"{'yes' if result['spike_rates_match_result_file'] else 'NO'}")


def plot_all(folder: Path, experiments=None) -> Path | None:
    """One figure from the operations_*.json files in the folder: operations and energy per step through the grasp.

    experiments: names to draw (default: all). One colour per SNN, so at most len(COLORS) SNNs.
    """
    results = []
    for path in sorted(folder.glob("operations_*.json")):
        with open(path, encoding="utf-8") as f:
            results.append(json.load(f))
    if experiments:
        results = [r for r in results if r["experiment"] in experiments]
    snns = [r for r in results if r["model"] == "snn"]
    lstms = [r for r in results if r["model"] != "snn"]
    if not snns:
        return None
    if len(snns) > len(COLORS):
        print(f"No plot: {len(snns)} SNN files in {folder}; pick up to {len(COLORS)} experiments with --figure.")
        return None
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), sharex=True)
    prof = snns[0]["profile"]
    n_pre, n_hold = int(round(prof["steps_before_contact"])), int(round(prof["steps_hold"]))
    n = min(len(r["profile"]["energy_nJ"]) for r in snns)
    x = np.arange(n)
    lowest = []
    for ax, key, label in ((axes[0], "operations", "operations per time step"),
                           (axes[1], "energy_nJ", "estimated energy per time step [nJ]")):
        for r, col in zip(snns, COLORS):
            p = r["profile"]
            name = f"SNN {r['experiment']}"
            if key == "operations":
                total = np.array(p["spike_driven_operations"][:n]) + np.array(p["every_step_operations"][:n])
                ax.plot(x, p["spike_driven_operations"][:n], color=col, lw=1.2, ls=":", label=f"{name}: spike-driven part only")
            else:
                total = np.array(p["energy_nJ"][:n])
            ax.plot(x, total, color=col, label=f"{name}: event-driven, all parts")
            lowest.append(np.percentile(total, 5))
            ax.axhline(r["dense"]["total"][key], color=col, lw=1.2, ls="--", label=f"{name}: dense")
        for r in lstms:
            ax.axhline(r["dense"]["total"][key], color=MUTED, label=f"LSTM {r['experiment']}")
        for edge in (n_pre, n_pre + prof["squeeze_bins"]):
            ax.axvline(edge, color=MUTED, lw=0.8, ls=":")
        ax.set_yscale("log")
        # the very first steps are near zero (nothing has spiked yet); do not let them stretch the axis
        ax.set_ylim(bottom=0.2 * min(lowest))
        lowest.clear()
        ax.set_ylabel(label)
        ax.set_xticks([n_pre / 2, n_pre + prof["squeeze_bins"] / 2, n_pre + prof["squeeze_bins"] + n_hold / 2])
        ax.set_xticklabels([f"before contact\n({n_pre} steps)",
                            f"squeeze\n(mean {prof['mean_squeeze_steps']:.0f} steps)",
                            f"hold\n({n_hold} steps)"])
        ax.grid(axis="x", visible=False)
    axes[0].set_title("Operations of any kind (MAC, multiply, add, compare)")
    axes[1].set_title("Energy by the 45 nm table (a convention, not a measurement)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=8.5, bbox_to_anchor=(0.5, -0.02))
    seeds = sorted({s for r in results for s in r["seeds"]})
    fig.suptitle(f"Computation per 25 ms step through an average test grasp, all 50 pins (seed"
                 f"{'s' if len(seeds) > 1 else ''} {', '.join(map(str, seeds))})", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04 + 0.035 * len(handles) / 2, 1, 1))
    out = folder / "operations_per_step.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", help="experiment folder under outputs/experiments/")
    ap.add_argument("--model", default="snn", choices=["lstm", "snn"])
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="default: every seed with saved weights")
    ap.add_argument("--batch", type=int, default=64, help="grasps per forward pass")
    ap.add_argument("--figure", nargs="+", default=None, metavar="NAME",
                    help="experiments to draw in the figure (default: every operations_*.json; at most three SNNs)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    runs = load_runs(args.name, args.model, args.seeds)
    per_seed = []
    for run in runs:
        per_seed.append(analyse_snn(run, args.device, args.batch) if args.model == "snn" else analyse_lstm(run, args.device))
        torch.cuda.empty_cache()
    seeds = [r["seed"] for r in runs]
    result = {"experiment": args.name, "model": args.model, "seeds": seeds,
              "note": "single seed, no spread known" if len(seeds) == 1 else "mean over seeds",
              "energy_pJ_per_operation": ENERGY_PJ, "energy_note": ENERGY_NOTE, **average(per_seed)}
    if len(seeds) > 1:
        key = "event_driven" if args.model == "snn" else "dense"
        result["std_over_seeds"] = {k: float(np.std([r[key]["total"][k] for r in per_seed], ddof=1))
                                    for k in ("operations", "energy_nJ")}
    print_report(result, seeds)

    out_dir = resolve("outputs/analysis")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"operations_{args.name}_{args.model}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"\nNumbers -> {path}")
    plot = plot_all(out_dir, args.figure)
    if plot:
        print(f"Plot -> {plot}")


if __name__ == "__main__":
    main()
