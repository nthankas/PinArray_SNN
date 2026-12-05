"""Mean over seeds of stop_<exp>_seed<k>.json: accuracy % at 20 / 80% travel / fingers stop / whole grasp, and the
paired SNN - LSTM difference when the fingers stop (mean, seeds where the SNN is ahead). A test set that a seed
does not have is averaged over the seeds that do. Usage: python -m scripts.short_grasps.shifted_table <snn experiment> <seed>..."""
import json, sys, numpy as np
runs = [json.load(open(f"outputs/short_grasps/stop_{sys.argv[1]}_seed{s}.json")) for s in sys.argv[2:]]
keep = [runs[0]["fractions"].index(f) for f in (0.2, 0.8, 0.999, 1.0)]
for name in runs[0]["results"]:
    have = [r["results"][name] for r in runs if name in r["results"]]
    a = {m: 100 * np.array([[h[m]["accuracy"][i] for i in keep] for h in have]) for m in ("baseline", "lstm", "snn")}
    d = a["snn"][:, 2] - a["lstm"][:, 2]
    print(f"| {name} | {len(have)} | " + " | ".join(" / ".join(f"{x:.1f}" for x in a[m].mean(0)) for m in a)
          + f" | {d.mean():+.1f} ({(d > 0).sum()} of {len(d)}) |")
