'''Mean and standard deviation over seeds of the accuracy when the fingers stop, and the per-seed difference SNN
minus each LSTM (seeds with the SNN ahead). Reads outputs/caging/{cage,cage43}_pressures_seed*.json
(score_pressures.py) and outputs/short_grasps/sweep_seed*.json (sweep_eval.py).
Usage: python -m scripts.caging.seed_spread'''
import glob, json, numpy as np


def line(acc: dict, snn: str, others: list) -> str:
    sd = lambda v: v.std(ddof=1) if len(v) > 1 else 0.0
    text = ' | '.join(f'{name} {v.mean():.1f}+-{sd(v):.1f} (n{len(v)})' for name, v in acc.items())
    for other in others:
        if snn in acc and other in acc and len(acc[snn]) == len(acc[other]):
            d = acc[snn] - acc[other]
            text += f' | snn - {other} {d.mean():+.1f}+-{sd(d):.1f} ({(d > 0).sum()} of {len(d)})'
    return text


for pattern, label in (('cage_pressures', 'trained on 10 to 24 kPa'), ('cage43_pressures', 'trained on 10 to 43 kPa')):
    runs = [json.load(open(f)) for f in sorted(glob.glob(f'outputs/caging/{pattern}_seed*.json'))]
    stop = runs[0]['fractions'].index(0.999)
    print(f'\ncaging grasps, {label}, {len(runs)} seeds')
    for p in runs[0]['pressures']:
        if not all(p in r['pressures'] for r in runs):
            continue
        acc = {n.split(',')[0]: 100 * np.array([r['accuracy'][n][r['pressures'].index(p)][stop] for r in runs if n in r['accuracy']])
               for n in runs[0]['accuracy']}
        print(f'{p:2d} kPa  ' + line(acc, 'snn', ['lstm on changes', 'lstm']))

runs = [json.load(open(f)) for f in sorted(glob.glob('outputs/short_grasps/sweep_seed*.json'))]
stop = runs[0]['fractions'].index(0.999)
print(f'\nshort grasps, {len(runs)} seeds')
for name in runs[0]['results']:
    have = [r['results'][name] for r in runs if name in r['results']]
    acc = {m: 100 * np.array([h[m]['accuracy'][stop] for h in have if m in h]) for m in have[0] if isinstance(have[0][m], dict)}
    print(f'{name:14s} ' + line(acc, 'snn', ['lstmc', 'lstm']))
