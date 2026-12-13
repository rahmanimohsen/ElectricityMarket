"""Check that points found by gne_ranges.py are GNE: no firm can gain by deviating within the shared line limits.
Run:  python verify_gne.py     (after gne_ranges.py and gne_stage2.py)
For each extreme point found, prints its outcomes and the largest gain any firm could get by deviating
(a value near 0 means it is a GNE).
"""
import glob, numpy as np, cvxpy as cp
from ranges import *
def br_gain(Pv,Sv):
    g=[]
    for f in range(NF):
        gi=np.where(firm==f)[0]; Pf=cp.Variable(len(gi),nonneg=True); Sf=cp.Variable(nJ,nonneg=True)
        Sr=Sv.sum(0)-Sv[f]
        prof=alpha*cp.sum(Sf)-cp.sum(cp.multiply(beta,cp.multiply(Sr,Sf)))-cp.sum(cp.multiply(beta,cp.square(Sf)))-cp.sum(0.5*cp.multiply(cq[gi],cp.square(Pf))+cp.multiply(dl[gi],Pf))
        Fx=HG[:,gi]@Pf+HG[:,firm!=f]@Pv[firm!=f]-HJ@(Sr+Sf)
        pr=cp.Problem(cp.Maximize(prof),[Pf<=Pmax[gi],cp.sum(Sf)==cp.sum(Pf),Fx<=rate,-Fx<=rate]); pr.solve(solver=cp.CLARABEL)
        g.append(pr.value-outcome(Pv,Sv)['prof'][f])
    return max(g)
if __name__=='__main__':
    for fn in sorted(glob.glob('gne_r1_prop_*.npy')+glob.glob('gne2_r1_prop_*.npy')):
        for m,side in zip(np.load(fn),('min','max')):
            M,Pv,Sv,o=evalM(m)
            print(f"{fn[:-4]:22s} {side}: W {o['W']:.1f} CS {o['CS']:.1f} p8 {o['p'][j8]:.2f} profits {o['prof'].round(1)}  largest gain from deviating {br_gain(Pv,Sv):.4f} $/h")
