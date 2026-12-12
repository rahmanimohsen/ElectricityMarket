"""Hard-limit adaptive play on the 30-bus case: are the end points equilibria? (Section VI-E)
For each end point (ad_hard.npy from adapt.py), compute each firm's best possible gain from deviating,
then let the firms best-respond in turn until no firm can gain, and report the price at bus 8.
Run:  python polish_hard.py   (needs ad_hard.npy from "python adapt.py hard 40 1000000")
Expected: end points 130.28..132.98 $/MWh with gains of 0.97..7.60 $/h; exact GNE 127.45..131.66 $/MWh.
"""
import numpy as np, cvxpy as cp
from model30 import *
j8=list(J).index(7)
def br(f,Pv,Sv):
    gi=np.where(firm==f)[0]; P=cp.Variable(len(gi),nonneg=True); S=cp.Variable(nJ,nonneg=True); other=Sv.sum(0)-Sv[f]
    rev=alpha*cp.sum(S)-cp.sum(cp.multiply(beta,cp.multiply(other,S)))-cp.sum(cp.multiply(beta,cp.square(S)))
    cost=cp.sum(0.5*cp.multiply(cq[gi],cp.square(P))+cp.multiply(dl[gi],P))
    F=HG[:,firm!=f]@Pv[firm!=f]-HJ@other+HG[:,gi]@P-HJ@S
    pr=cp.Problem(cp.Maximize(rev-cost),[P<=Pmax[gi],cp.sum(S)==cp.sum(P),F<=rate,-F<=rate]); pr.solve(solver=cp.CLARABEL)
    return P.value,S.value,pr.value
ad=np.load('ad_hard.npy',allow_pickle=True); g0=[]; p0=[]; p1=[]
for x in ad:
    Pv,Sv=x['P'].copy(),x['S'].copy(); o=outcome(Pv,Sv)
    g0.append(max(br(f,Pv,Sv)[2]-o['prof'][f] for f in range(NF))); p0.append(o['p'][j8])
    for it in range(50):
        gmax=0
        for f in range(NF):
            o=outcome(Pv,Sv); Pn,Sn,v=br(f,Pv,Sv); g=v-o['prof'][f]; gmax=max(gmax,g)
            if g>1e-7: Pv[firm==f]=Pn; Sv[f]=Sn
        if gmax<1e-5: break
    p1.append(outcome(Pv,Sv)['p'][j8])
print('end points: bus-8 price %.2f..%.2f, largest gain from deviating %.2f..%.2f $/h'%(min(p0),max(p0),min(g0),max(g0)))
print('after best responses (exact GNE): bus-8 price %.2f..%.2f'%(min(p1),max(p1)))
