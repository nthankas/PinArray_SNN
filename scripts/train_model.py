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

import torch  # noqa: E402

from models.train import train_and_evaluate  # noqa: E402
from sim.config import load_config, resolve  # noqa: E402
from sim.dataset import load_dataset  # noqa: E402


def print_table(results: list[dict]) -> None:
    print(f"\n{'travel':>7s} | {'train':>6s} {'val':>6s} {'test':>6s} | k_f err (test)")
    for r in results:
        print(f"{100 * r['fraction']:6.0f}% | {100 * r['train']['accuracy']:6.1f} {100 * r['val']['accuracy']:6.1f} "
              f"{100 * r['test']['accuracy']:6.1f} | {100 * r['test']['k_f_median_rel_error']:6.1f}%")
    print("(ripeness accuracy in %, class derived from the predicted firmness; "
          "k_f err = median relative firmness error)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=["lstm", "snn"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--data", default=None, help="dataset .npz (default: dataset.path)")
    ap.add_argument("--epochs", type=int, default=None, help="override the model's epochs")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.epochs:
        cfg["models"][args.model]["epochs"] = args.epochs
    data = load_dataset(resolve(args.data or cfg["dataset"]["path"]))

    t0 = time.time()
    model, mean, std, info = train_and_evaluate(args.model, data, cfg, args.device)
    print(f"trained in {time.time() - t0:.0f} s, best validation loss at epoch {info['best_epoch']}")
    print_table(info["results"])

    out_dir = resolve("outputs")
    out_dir.mkdir(exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "target_mean": mean, "target_std": std, "config": cfg},
               out_dir / f"{args.model}.pt")
    with open(out_dir / f"{args.model}_results.json", "w", encoding="utf-8") as f:
        json.dump({k: info[k] for k in ("model", "parameters", "best_epoch", "history", "results")}, f, indent=2)
    print(f"\nNumbers -> {out_dir / f'{args.model}_results.json'}")


if __name__ == "__main__":
    main()
