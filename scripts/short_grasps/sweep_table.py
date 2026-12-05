'''Mean over seeds of sweep_seed<k>.json. Per test set: accuracy % at 80% travel / fingers stop / end of hold for
each method, and paired differences when the fingers stop (seeds ahead). Usage: python -m scripts.short_grasps.sweep_table [seeds]'''
import json, sys, numpy as np
D = 'outputs/short_grasps/'
seeds = [int(a) for a in sys.argv[1:]] or [0, 1, 2, 3, 4]
runs = [json.load(open(f'{D}sweep_seed{s}.json'))['results'] for s in seeds]
M = ('baseline', 'lstm', 'snn', 'lstmc')
def pair(a, b, rs, name, i=3):
    d = np.array([r[name][a]['accuracy'][i] - r[name][b]['accuracy'][i] for r in rs]) * 100
    return '%+5.1f (%d/%d)' % (d.mean(), (d > 0).sum(), len(d))
print('set          n | ' + ' | '.join('%-17s' % m for m in M) + ' | snn-lstm      | snn-lstmc     | lstmc-lstm    | whole: snn-lstm')
for name in runs[0]:
    rs = [r for r in runs if name in r]
    cells = [' '.join('%5.1f' % (100 * np.mean([r[name][m]['accuracy'][i] for r in rs])) for i in (2, 3, 4)) for m in M]
    print('%-12s %d | ' % (name, len(rs)) + ' | '.join(cells) + ' | ' + ' | '.join(
        [pair('snn', 'lstm', rs, name), pair('snn', 'lstmc', rs, name), pair('lstmc', 'lstm', rs, name), pair('snn', 'lstm', rs, name, 4)]))
