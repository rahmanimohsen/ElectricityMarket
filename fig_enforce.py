"""Fig. 5: range of welfare and of firm 2's profit over the overload-free equilibria of the penalty
lambda = c*lambda* (Proposition 4(a): GNE with multipliers mu_f <= c*lambda*), and over all GNE (hard limits).
First run the bounds (each is one SLSQP multi-start, a few minutes):
    for c in 1.0 1.25 1.5 2.0 3.0; do for k in W prof2; do for s in -1 1; do python enforce_job.py $c $k $s; done; done; done
and the hard-limit search (gne_ranges.py and gne_stage2.py). Then:  python fig_enforce.py
Only points that pass the exact best-response check (verify_gne.br_gain < 0.05 $/h) are used.
Writes enforce.pdf and enforce.png.
"""
import glob, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from ranges import *
from verify_gne import br_gain
def ok(m):
    M,Pv,Sv,o=evalM(m); return o if br_gain(Pv,Sv)<0.05 else None
C=[1.0,1.25,1.5,2.0,3.0]; rows=[]
for c in C:
    pts=[ok(np.load(fn)[1:]) for fn in glob.glob(f'enf_{c}_*.npy')]
    pts=[o for o in pts if o is not None]
    rows.append([min(o['W'] for o in pts),max(o['W'] for o in pts),min(o['prof'][1] for o in pts),max(o['prof'][1] for o in pts)])
    print('c =',c,'W %.1f..%.1f  firm 2 %.1f..%.1f'%tuple(rows[-1]),f'({len(pts)} verified points)',flush=True)
# hard limits: all verified GNE found by gne_ranges.py for the base case
pts=[ok(m) for fn in glob.glob('gne_r1_prop_*.npy')+glob.glob('gne2_r1_prop_*.npy') if '_np_' not in fn for m in np.load(fn)]
pts=[o for o in pts if o is not None]
rows.append([min(o['W'] for o in pts),max(o['W'] for o in pts),min(o['prof'][1] for o in pts),max(o['prof'][1] for o in pts)])
print('hard  W %.1f..%.1f  firm 2 %.1f..%.1f'%tuple(rows[-1]),flush=True)
R=np.array(rows)
# VE under the penalty at c = 1 (no overload, so no fees are paid): welfare 64 985.0, firm-2 profit from the c = 1 bounds
ve=[64985.0, R[0,2]]
plt.rcParams.update({'font.family':'serif','font.size':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(1,2,figsize=(7.0,2.3)); x=np.arange(len(C)+1); lab=[f'{c:g}' for c in C]+['hard']
for i,(a,t) in enumerate(zip(ax,('Welfare (\\$/h)','Profit of firm 2 (\\$/h)'))):
    a.vlines(x,R[:,2*i],R[:,2*i+1],lw=5,color='#aec3d3',zorder=1)
    a.scatter(np.r_[x,x],np.r_[R[:,2*i],R[:,2*i+1]],s=12,color='#1f4e79',zorder=2)
    a.axhline(ve[i],ls=':',c='#c0392b',lw=0.9,zorder=0); a.text(x[-1]+0.15,ve[i],'VE',color='#c0392b',fontsize=7,va='bottom')
    a.set_xticks(x); a.set_xticklabels(lab); a.set_title(t,loc='left',fontsize=8); a.set_xlabel('Penalty level $c$ (multiple of VE prices)')
fig.tight_layout(); fig.savefig('enforce.pdf'); fig.savefig('enforce.png',dpi=200); print('wrote enforce.pdf')
