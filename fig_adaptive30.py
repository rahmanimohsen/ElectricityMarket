# Figure 6: IEEE 30-bus case, welfare at the end of 40 adaptive-play runs per rule
# (1 000 000 trial moves per run).
# Needs Python 3 with numpy and matplotlib, and the file fig6_data.csv in the same folder.
# fig6_data.csv has one row per run: rule, run number, welfare at the end of the run ($/h).
# Run:  python fig_adaptive30.py   ->  writes adaptive.pdf (for the paper) and adaptive.png
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')            # delete this line and add plt.show() at the end to see a window
import matplotlib.pyplot as plt

plt.rcParams.update({'font.family': 'serif', 'font.size': 8,
                     'axes.linewidth': 0.6, 'pdf.fonttype': 42})

# ---- read the simulation results ----
W = {}
with open('fig6_data.csv') as f:
    for row in csv.DictReader(f):
        W.setdefault(row['rule'], []).append(float(row['welfare']))

rules  = ['hard', 'pen0.75', 'pen1.0', 'pen1.5', 'pen2.0', 'pen3.0', 'adj_penalty', 'adj_price']
labels = ['Hard limit', 'Penalty 0.75', 'Penalty 1', 'Penalty 1.5', 'Penalty 2', 'Penalty 3',
          'Adjusting\npenalty', 'Adjusting\nprice']
VE_W = 64985.0                   # welfare at the VE ($/h)

fig, ax = plt.subplots(figsize=(3.5, 2.4))       # 3.5 in = one IEEE column
for i, r in enumerate(rules):
    # small random sideways shift so the 40 dots don't sit on top of each other
    x = i + np.random.default_rng(i).uniform(-0.18, 0.18, len(W[r]))
    ax.scatter(x, W[r], s=4, color='#1f4e79', alpha=0.6, lw=0)   # one dot per run

ax.axhline(VE_W, color='#c0392b', ls=':', lw=0.8)                 # the VE
ax.text(len(rules) - 0.6, VE_W, 'VE', color='#c0392b', fontsize=7, va='bottom')

ax.set_xticks(range(len(rules)))
ax.set_xticklabels(labels, rotation=60, ha='right', fontsize=6.5)
ax.set_ylabel('Welfare at end of run (\\$/h)')
for s in ['top', 'right']:
    ax.spines[s].set_visible(False)

fig.tight_layout()
fig.savefig('adaptive.pdf')
fig.savefig('adaptive.png', dpi=300)
