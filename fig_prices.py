# Figure 4: prices at the 20 load buses at the VE (IEEE 30-bus, elastic case).
# Needs only Python 3 with numpy and matplotlib:  pip install numpy matplotlib
# Run:  python fig_prices.py   ->  writes prices.pdf (for the paper) and prices.png
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# VE prices ($/MWh) at each load bus, from our 30-bus model (ve.npz)
prices = {
    2: 101.03, 3: 101.09, 4: 101.10, 7: 100.97, 8: 127.91,
    10: 102.37, 12: 102.24, 14: 102.47, 15: 102.65, 16: 102.29,
    17: 102.35, 18: 102.55, 19: 102.50, 20: 102.47, 21: 102.89,
    23: 102.30, 24: 103.52, 26: 107.26, 29: 102.11, 30: 102.11,
}
ref = 102.27            # common price without line limits
highlight = (8, 26)     # buses to colour and label

plt.rcParams.update({'font.family': 'serif', 'font.size': 8,
                     'axes.linewidth': 0.6, 'pdf.fonttype': 42})

buses = sorted(prices)
p = np.array([prices[b] for b in buses])
x = np.arange(len(buses))
col = ['#1f4e79' if b in highlight else '0.5' for b in buses]

fig, ax = plt.subplots(figsize=(3.5, 2.2))          # 3.5 in = one IEEE column
ax.axhline(ref, color='0.35', ls=':', lw=0.8)      # no-limit price
ax.vlines(x, ref, p, color=col, lw=1.4)            # change at each bus
ax.scatter(x, p, s=14, color=col, zorder=3)        # VE price
ax.text(len(buses) - 0.4, ref - 1.2, 'no limits: %.2f' % ref,
        fontsize=6.5, color='0.3', ha='right', va='top')
for xi, b in zip(x, buses):
    if b in highlight:
        ax.text(xi, prices[b] + 0.8, '%.2f' % prices[b], ha='center',
                va='bottom', fontsize=6.5, color='#1f4e79')

ax.set_xticks(x)
ax.set_xticklabels([str(b) for b in buses], fontsize=6.5)
ax.set_xlabel('Load bus')
ax.set_ylabel('Price at the VE (\\$/MWh)')
ax.set_ylim(97, 132)
ax.set_xlim(-0.6, len(buses) - 0.4)
for s in ['top', 'right']:
    ax.spines[s].set_visible(False)

fig.tight_layout()
fig.savefig('prices.pdf')
fig.savefig('prices.png', dpi=300)
