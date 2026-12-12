"""Fig. 7: line prices learned by the adjusting regulator. (a) firms best-respond each round (kappa=0.2);
(b) adaptive firms, mean and range over 40 runs (needs ad2_price.npy from adapt2.py).
Run:  python fig_learning.py   (needs ad2_price.npy from "python adapt2.py 2 40 1000000 0.2 500 price")
Writes learning.pdf and learning.png.
"""
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from learning import two_timescales, B, sig, lstar, fb, tb
plt.rcParams.update({'font.family':'serif','font.size':8,'pdf.fonttype':42})
k,h=two_timescales(0.2)
a=np.load('ad2_price.npy',allow_pickle=True); H=np.array([x['hist'][:-1,:len(B)] for x in a])*sig
fig,ax=plt.subplots(1,2,figsize=(7.16,2.3))
for q in range(len(B)):
    lab=f'line {fb[B[q]]+1}-{tb[B[q]]+1}'
    l,=ax[0].plot(h[:,q],lw=1,label=lab); ax[0].axhline(lstar[q],ls=':',c=l.get_color(),lw=0.8)
    m=H[:,:,q].mean(0); x=np.arange(len(m))
    ax[1].plot(x,m,lw=1,c=l.get_color(),label=lab); ax[1].fill_between(x,H[:,:,q].min(0),H[:,:,q].max(0),color=l.get_color(),alpha=0.2,lw=0)
    ax[1].axhline(lstar[q],ls=':',c=l.get_color(),lw=0.8)
ax[0].set(xlabel='Regulator round',ylabel='Line price ($/MWh)',title='(a) Best-response firms, $\\kappa=0.2$')
ax[1].set(xlabel='Regulator round (500 trial moves each)',title='(b) Adaptive firms (40 runs)')
for x_ in ax: x_.legend(fontsize=6)
fig.tight_layout(); fig.savefig('learning.pdf'); fig.savefig('learning.png',dpi=200); print('wrote learning.pdf')
