#!/usr/bin/env python3
"""Train the LSTM or the SNN to estimate fruit firmness, and evaluate it like the physics baseline.

    python scripts/train_model.py --model lstm
    python scripts/train_model.py --model snn

Writes outputs/<model>_results.json (same layout as baseline_results.json) and outputs/<model>.pt.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from models.data import cut_table, log_firmness, lstm_inputs, snn_inputs  # noqa: E402
from models.nets import PinLSTM, PinSNN  # noqa: E402
from models.train import evaluate, fit, predict  # noqa: E402
from sim.config import load_config, resolve  # noqa: E402
from sim.dataset import load_dataset  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=["lstm", "snn"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--data", default=None, help="dataset .npz (default: dataset.path)")
    ap.add_argument("--epochs", type=int, default=None, help="override models.epochs")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    cfg = load_config(args.config)
    hp = cfg["models"][args.model]
    if args.epochs:
        hp["epochs"] = args.epochs
    data = load_dataset(resolve(args.data or cfg["dataset"]["path"]))
    fractions = cfg["baseline"]["travel_fractions"]
    n_pins = data["X"].shape[2] - 1
    torch.manual_seed(int(cfg["seed"]))

    inputs = lstm_inputs(data, cfg) if args.model == "lstm" else snn_inputs(data, cfg)
    target = log_firmness(data)
    mean, std = target[data["train_idx"]].mean(), target[data["train_idx"]].std()
    x = torch.as_tensor(inputs, device=args.device)
    y = torch.as_tensor((target - mean) / std, device=args.device)
    cuts = torch.as_tensor(cut_table(data, fractions), device=args.device)

    model = (PinLSTM if args.model == "lstm" else PinSNN)(n_pins, hp["hidden"]).to(args.device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{args.model.upper()} on {args.device}: {n_params} parameters, {hp['epochs']} epochs, "
          f"{len(data['train_idx'])} train grasps")
    t0 = time.time()
    info = fit(model, x, y, cuts, data["train_idx"], data["val_idx"], cfg, hp)
    print(f"trained in {time.time() - t0:.0f} s, best validation loss at epoch {info['best_epoch']}")

    k_pred = np.exp(predict(model, x, cuts, hp["batch_size"]).cpu().numpy() * std + mean)
    results = evaluate(k_pred, data, cfg, fractions)

    print(f"\n{'travel':>7s} | {'train':>6s} {'val':>6s} {'test':>6s} | k_f err (test)")
    for r in results:
        print(f"{100 * r['fraction']:6.0f}% | {100 * r['train']['accuracy']:6.1f} {100 * r['val']['accuracy']:6.1f} "
              f"{100 * r['test']['accuracy']:6.1f} | {100 * r['test']['k_f_median_rel_error']:6.1f}%")
    print("(ripeness accuracy in %, class derived from the predicted firmness; "
          "k_f err = median relative firmness error)")

    out_dir = resolve("outputs")
    out_dir.mkdir(exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "target_mean": float(mean), "target_std": float(std),
                "config": cfg}, out_dir / f"{args.model}.pt")
    with open(out_dir / f"{args.model}_results.json", "w", encoding="utf-8") as f:
        json.dump({"model": args.model, "parameters": n_params, "best_epoch": info["best_epoch"],
                   "history": info["history"], "results": results}, f, indent=2)
    print(f"\nNumbers -> {out_dir / f'{args.model}_results.json'}")


if __name__ == "__main__":
    main()
