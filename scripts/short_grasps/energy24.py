"""energy_inputs.py for the batch-24 pair: the same script with its run list and output file replaced.
Usage: python -m scripts.short_grasps.energy24 <seed>..."""
import re, sys
src = open("scripts/short_grasps/energy_inputs.py", encoding="utf-8").read().replace("\r", "")
src, n = re.subn(r"RUNS = \[.*?\]\n", 'RUNS = [("LSTM, readings", "mujoco_robust_lstm/lstm"), '
                 '("SNN, changes per travel step", "mujoco_robust_change24/snn")]\n', src, flags=re.S)
assert n == 1
exec(compile(src.replace("energy_inputs.json", "energy_inputs24.json"), "energy_inputs.py", "exec"))
