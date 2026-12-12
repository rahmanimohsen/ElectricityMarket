"""Fig. 5: range of welfare and of firm 2's profit over the overload-free equilibria of the penalty
lambda = c*lambda* (Proposition 4(a): GNE with multipliers mu_f <= c*lambda*), and over all GNE (hard limits).
Uses the multi-start search of gne_ranges.py; set QUICK=1 for a faster, rougher figure (about 1 hour), else several hours.
Run:  python fig_enforce.py    (QUICK=1 python fig_enforce.py for a faster, rougher version)
Writes enforce.pdf and enforce.png.
"""
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from gne_ranges import opt, OBJ, lstar
C=[1.0,1.25,1.5,2.0,2.5,3.0]; rows=[]
for c in C+[None]:
    ub=None if c is None else c*lstar
    r=[opt(OBJ[k],s,ub) for k in ('W','prof2') for s in (-1,1)]
    rows.append([x[0] for x in r]); print('c =',c,'W %.1f..%.1f  firm 2 %.1f..%.1f'%tuple(rows[-1]),flush=True)
R=np.array(rows); plt.rcParams.update({'font.family':'serif','font.size':8,'pdf.fonttype':42})
fig,ax=plt.subplots(1,2,figsize=(3.5,2.0)); x=np.arange(len(C)+1); lab=[str(c) for c in C]+['hard']
for i,(a,t) in enumerate(zip(ax,('(a) Welfare ($/h)','(b) Firm 2 profit ($/h)'))):
    a.vlines(x,R[:,2*i],R[:,2*i+1],lw=3,color='#1f4e79'); a.set_xticks(x); a.set_xticklabels(lab,fontsize=6); a.set_title(t); a.set_xlabel('penalty c')
ax[0].axhline(64985.0,ls=':',c='k',lw=0.8); ax[1].axhline(9268.1,ls=':',c='k',lw=0.8)
fig.tight_layout(); fig.savefig('enforce.pdf'); fig.savefig('enforce.png',dpi=200); print('wrote enforce.pdf')
