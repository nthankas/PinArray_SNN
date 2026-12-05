'''Block diagram of the LSTM and the SNN side by side.
Usage: python -m scripts.caging.network_figure <output file> <output file at 200 dpi>'''
import sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({'font.size': 7, 'font.family': 'serif'})
fig, ax = plt.subplots(figsize=(3.45, 2.55)); ax.set_xlim(0, 100); ax.set_ylim(0, 74); ax.axis('off')
def box(x, y, w, h, text, fc='white', lw=0.7, fs=5.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4,rounding_size=1.2', fc=fc, ec='black', lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, linespacing=1.15)
def arrow(x0, y0, x1, y1):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', lw=0.7, color='black', shrinkA=0, shrinkB=0, mutation_scale=7))
G, B, O = '#eeeeee', '#dbe8f5', '#fbe6cf'
box(1, 62, 98, 10, 'Per pin $i$ (50 pins, the same weights for every pin)\ninput: force change per 0.05 mm of travel, and the travel', G)
ax.text(4, 57.3, 'LSTM', ha='left', fontsize=7.5, weight='bold'); ax.text(54, 57.3, 'SNN', ha='left', fontsize=7.5, weight='bold')
box(3, 42, 44, 12, 'LSTM layer, 64 cells', B)
box(53, 49, 44, 6, 'adaptive LIF, 83 neurons', O)
box(53, 41, 44, 6, 'adaptive LIF, 83, recurrent', O)
arrow(25, 62, 25, 54.6); arrow(75, 62, 75, 55.6); arrow(75, 49, 75, 47.6)
box(3, 28, 44, 8, 'attention pooling\nover the pins', G); box(53, 28, 44, 8, 'attention pooling\nover the pins', G)
arrow(25, 42, 25, 36.6); arrow(75, 41, 75, 36.6)
box(3, 16, 44, 7, 'dense layer (tanh), 64', G); box(53, 16, 44, 7, 'adaptive LIF, 83 neurons', O)
arrow(25, 28, 25, 23.6); arrow(75, 28, 75, 23.6)
box(3, 6, 44, 6, 'linear read-out', G); box(53, 6, 44, 6, 'leaky integrator read-out', G)
arrow(25, 16, 25, 12.6); arrow(75, 16, 75, 12.6)
ax.text(50, 0.8, r'output at every step: standardized $\log k_f$ of the fruit $\rightarrow$ class by two cutoffs', ha='center', fontsize=6.5)
arrow(25, 6, 25, 3.6); arrow(75, 6, 75, 3.6)
fig.savefig(sys.argv[1], bbox_inches='tight', pad_inches=0.02); fig.savefig(sys.argv[2], dpi=200, bbox_inches='tight')
