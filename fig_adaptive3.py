# Figure 2: three-bus case, end points of 40 adaptive-play runs per rule.
# Needs Python 3 with numpy and matplotlib, and the file fig2_data.csv in the same folder.
# fig2_data.csv has one row per run: rule, run number, flow on line 1-2 (MW), firm 1's implied multiplier mu1.
# Run:  python fig_adaptive3.py   ->  writes adaptive3.pdf (for the paper) and adaptive3.png
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')            # delete this line and add plt.show() at the end to see a window
import matplotlib.pyplot as plt

plt.rcParams.update({'font.family': 'serif', 'font.size': 8,
                     'axes.linewidth': 0.6, 'pdf.fonttype': 42})

# ---- read the simulation results ----
F, MU = {}, {}
with open('fig2_data.csv') as f:
    for row in csv.DictReader(f):
        F.setdefault(row['rule'], []).append(float(row['flow_MW']))
        MU.setdefault(row['rule'], []).append(float(row['mu1']))

rules  = ['hard', 'pen3', 'pen4.18', 'pen6', 'pen12', 'price']
labels = ['Hard\nlimit', 'Pen.\n3', 'Pen.\n4.18', 'Pen.\n6', 'Pen.\n12', 'Adj.\nprice']
# orange: outcomes scatter; grey: line overloaded; blue: every run ends at the VE
colour = {'hard': '#c55a11', 'pen6': '#c55a11', 'pen12': '#c55a11',
          'pen3': '#7f7f7f', 'pen4.18': '#1f4e79', 'price': '#1f4e79'}

LIMIT = 25.0       # MW, rating of line 1-2
SEG   = 8.36       # GNE segment: mu1 + mu2 = 8.36, so 0 <= mu1 <= 8.36
VE    = 4.18       # VE: mu1 = mu2 = 4.18

rng = np.random.default_rng(0)   # small random sideways shift so the 40 dots don't sit on top of each other
fig, axs = plt.subplots(1, 2, figsize=(3.5, 2.1))
for i, r in enumerate(rules):
    x = i + rng.uniform(-0.18, 0.18, len(F[r]))
    axs[0].scatter(x, F[r],  s=4, color=colour[r], lw=0)
    axs[1].scatter(x, MU[r], s=4, color=colour[r], lw=0)

# (a) flow on line 1-2
axs[0].axhline(LIMIT, color='0.3', ls='--', lw=0.7)
axs[0].set_ylabel('Flow on line 1--2 (MW)')
axs[0].set_ylim(20, 42)

# (b) firm 1's implied multiplier
axs[1].axhspan(0, SEG, color='0.92', lw=0, zorder=0)    # the GNE segment
axs[1].axhline(VE, color='0.3', ls=':', lw=0.8)          # the VE
axs[1].set_ylabel('Implied multiplier $\\mu_1$ (\\$/MWh)')
axs[1].set_ylim(0, 8.6)

for a, t in zip(axs, ['(a)', '(b)']):
    a.set_xticks(range(len(rules)))
    a.set_xticklabels(labels, fontsize=5.5)
    a.set_title(t, fontsize=8, loc='left')
    for s in ['top', 'right']:
        a.spines[s].set_visible(False)

fig.tight_layout(pad=0.3)
fig.savefig('adaptive3.pdf')
fig.savefig('adaptive3.png', dpi=300)
