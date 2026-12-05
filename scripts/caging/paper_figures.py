'''Paper figures from the saved result files: accuracy through the grasp (brake 10 to 43 kPa) and loss curves.
Writes outputs/figures/acc_travel.pdf and loss.pdf. Usage: python -m scripts.caging.paper_figures'''
import json, glob, sys, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
E = 'outputs/experiments/'; OUT = 'outputs/'
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
def runs(exp, kind):
    return [json.load(open(f)) for f in sorted(glob.glob(f'{E}{exp}/{kind}_seed*.json'))]
def acc(js, who='model'):
    return 100 * np.array([[r['test']['accuracy'] for r in j['results'][who]] for j in js])
SETS = [('Physics formula', 'cage43_lstm', 'lstm', 'baseline', '#2a78d6', 'o', '-'),
        ('LSTM, readings', 'cage43_lstm', 'lstm', 'model', '#f07030', 's', '--'),
        ("LSTM, SNN's input", 'cage43_lstmchange', 'lstm_spikes', 'model', '#8a5bd6', 'D', ':'),
        ("LSTM, SNN's input + pressure", 'brake43_lstmchange', 'lstm_spikes', 'model', '#555555', 'v', '-'),
        ('SNN', 'cage43_snn', 'snn', 'model', '#12a67c', '^', '-.'),
        ('SNN + pressure, grid, learned thresholds', 'final_snn', 'snn', 'model', '#b03060', 'P', '-')]
fig, ax = plt.subplots(figsize=(3.45, 2.7)); x = np.arange(7)
print('accuracy mean (sd) over seeds, fractions 5 10 20 40 60 80 100')
for name, exp, kind, who, col, mk, ls in SETS:
    js = runs(exp, kind); a = acc(js, who)
    print('%-42s n=%d ' % (name, len(js)) + ' '.join('%.1f (%.1f)' % (m, s) for m, s in zip(a.mean(0), a.std(0))) + '  val ' + ' '.join('%.4f' % j['best_val'] for j in js) + '  params %s' % js[0].get('parameters'))
    ax.plot(x, a.mean(0), color=col, marker=mk, ls=ls, lw=1.3, ms=3.5, label=f'{name} ({len(js)})')
    if len(js) > 1: ax.fill_between(x, a.mean(0) - a.std(0), a.mean(0) + a.std(0), color=col, alpha=0.12, lw=0)
ax.set_xticks(x); ax.set_xticklabels(['5', '10', '20', '40', '60', '80', 'end']); ax.set_xlabel('Finger travel after contact [%]'); ax.set_ylabel('Test accuracy [%]')
ax.set_ylim(64, 94); ax.grid(axis='y', color='#e6e6e6', lw=0.6); ax.legend(fontsize=5.6, frameon=False, loc='lower right')
fig.tight_layout(pad=0.3); fig.savefig(OUT + 'figures/acc_travel.pdf'); plt.close(fig)
fig, ax = plt.subplots(figsize=(3.45, 2.2))
for name, exp, kind, col in (('LSTM, readings', 'cage43_lstm', 'lstm', '#f07030'), ("LSTM, SNN's input", 'cage43_lstmchange', 'lstm_spikes', '#8a5bd6'), ('SNN', 'cage43_snn', 'snn', '#12a67c')):
    j = runs(exp, kind)[0]; h = j['history']
    if isinstance(h, dict): tr, va = h['train'], h['val']
    else: tr, va = [e['train'] if isinstance(e, dict) else e[0] for e in h], [e['val'] if isinstance(e, dict) else e[1] for e in h]
    ep = np.arange(1, len(tr) + 1)
    ax.plot(ep, tr, color=col, lw=0.8, alpha=0.55); ax.plot(ep, va, color=col, lw=1.3, label=name)
ax.set_yscale('log'); ax.set_xlabel('Epoch'); ax.set_ylabel('Loss'); ax.grid(axis='y', color='#e6e6e6', lw=0.6, which='both'); ax.legend(fontsize=6.5, frameon=False)
fig.tight_layout(pad=0.3); fig.savefig(OUT + 'figures/loss.pdf'); plt.close(fig)
