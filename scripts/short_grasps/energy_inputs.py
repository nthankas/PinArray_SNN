"""Energy per step and per grasp of the LSTM and of the SNN with each input, from the operation counts
(models/operations.py) and 45 nm figures (analysis/energy.py). The SNN is counted event-driven. With the changes
input its first layer gets 2 analog values per pin and step, counted as multiply-adds every step instead of one
addition per input spike. A model that steps by travel takes fewer steps per grasp. Test grasps, CPU.
Writes outputs/short_grasps/energy_inputs.json; with "batch24" first, the batch-24 pair and energy_inputs24.json.
Usage: python -m scripts.short_grasps.energy_inputs [batch24] <seed>..."""
import json, sys, numpy as np, torch
torch.set_num_threads(4)
from analysis.energy import totals
from analysis.runs import load_runs, run_dataset
from models.data import pin_view, snn_inputs, travel_steps
from models.nets import load_model
from models.operations import lstm_operations, snn_operations_events

D = "outputs/short_grasps/"
args = sys.argv[1:]; b24 = args[:1] == ["batch24"]; seeds = args[b24:]
RUNS = ([("LSTM, readings", "mujoco_robust_lstm/lstm"), ("SNN, changes per travel step", "mujoco_robust_change24/snn")] if b24 else
        [("LSTM, readings", "earlier/mujoco_robust_lstm48/lstm"), ("SNN, time-step spikes", "earlier/mujoco_robust/snn"),
         ("SNN, travel-step spikes", "earlier/mujoco_robust_travel/snn"), ("SNN, changes per travel step", "earlier/mujoco_robust_change/snn")])
rows = {}
for seed in map(int, seeds):
    for label, spec in RUNS:
        run, = load_runs("outputs/experiments", spec, [seed], weights=True)
        cfg, kind = run["config"], spec.split("/")[1]
        data = run_dataset(run); idx = data["test_idx"]; lengths = data["lengths"][idx]
        model = load_model(kind, run["weights"], data["X"].shape[2] - 1, "cpu")[0]
        if kind == "lstm":
            per_step, steps = totals(lstm_operations(model)), lengths.astype(float)
            entry = {"nJ_per_step": per_step["energy_nJ"], "operations_per_step": per_step["operations"]}
        else:
            x = torch.as_tensor(snn_inputs({"X": data["X"][idx], "lengths": lengths}, cfg))
            steps = lengths.astype(float)
            if cfg["encoding"].get("travel_step_mm"):
                st = travel_steps(data["X"][idx], lengths, cfg); steps = st[np.arange(len(st)), lengths - 1] + 1.0
            analog = cfg["models"]["snn"].get("input") in ("changes", "readings")
            model.record, parts = True, []
            with torch.no_grad():
                for i in range(0, len(x), 50):
                    model(x[i:i + 50])
                    xp = pin_view(x[i:i + 50].float(), model.n_pins)
                    spikes_in = torch.zeros(xp.shape[:2]) if analog else xp.sum(dim=(2, 3))
                    parts.append(torch.cat([model.recorded, spikes_in[..., None]], dim=2).numpy().astype(np.float64))
            counts = dict(zip(("layer1", "layer2", "layer3", "pooled_active", "input"), np.moveaxis(np.concatenate(parts), 2, 0)))
            ev = snn_operations_events(model, counts)
            merged = {**ev["spike-driven"], **ev["every step"]}
            if analog:
                merged["analog input into layer 1"] = {"mac": model.n_pins * 2 * model.hidden}
            mask = np.arange(x.shape[1])[None, :] < steps[:, None]
            per_step = totals(merged, mask / mask.sum())
            neurons = {"layer1": model.n_pins * model.hidden, "layer2": model.n_pins * model.hidden, "layer3": model.hidden}
            entry = {"nJ_per_step": per_step["energy_nJ"], "operations_per_step": per_step["operations"],
                     "input_spikes_per_step": float((counts["input"] * mask).sum() / mask.sum()),
                     **{f"{k}_rate": float((counts[k] * mask).sum() / mask.sum() / n) for k, n in neurons.items()},
                     "nJ_spike_driven_per_step": totals(ev["spike-driven"], mask / mask.sum())["energy_nJ"]}
        entry["steps_per_grasp"] = float(steps.mean())
        entry["uJ_per_grasp"] = entry["nJ_per_step"] * entry["steps_per_grasp"] / 1000.0
        rows.setdefault(label, []).append(entry)
        print(seed, label, {k: round(v, 3) for k, v in entry.items()}, flush=True)
mean = {label: {k: float(np.mean([e[k] for e in es])) for k in es[0]} for label, es in rows.items()}
json.dump({"seeds": seeds, "mean": mean, "per_seed": rows}, open(D + ("energy_inputs24.json" if b24 else "energy_inputs.json"), "w"), indent=1)
ref = mean["LSTM, readings"]
print("\nmean over seeds: nJ per step | steps per grasp | uJ per grasp | LSTM / this (per step, per grasp)")
for label, m in mean.items():
    print(f"{label:30} {m['nJ_per_step']:8.1f} | {m['steps_per_grasp']:6.1f} | {m['uJ_per_grasp']:7.2f} | "
          f"{ref['nJ_per_step'] / m['nJ_per_step']:5.1f}x {ref['uJ_per_grasp'] / m['uJ_per_grasp']:5.1f}x")
