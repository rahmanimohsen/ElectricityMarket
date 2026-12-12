"""
adapt.py - adaptive play on the IEEE 30-bus market under a fixed enforcement rule (Section VI-E, Fig. 6).

Algorithm 1 of the paper: at each trial move a random firm proposes a small random change to one of its
sales (and, with probability 1/2, an opposite change to another sale), and keeps it only if its payoff
under the rule increases. Trial sizes shrink over the run. 40 runs with seeds 0..39 from zero sales.

Rules (first argument):
    hard          hard limits: a move is rejected if it pushes a line beyond its rating
    pen<c>        overload penalty at c * lambda* on the binding lines, e.g. pen1.0, pen0.75, pen3.0
Run:  python adapt.py hard 40 1000000      (rule, number of runs, trial moves per run)
Saves ad_<rule>.npy: one dictionary per run (outputs P, sales S, welfare W, CS, profits, bus-8 price p8, flows F).
Needs numba (compiled loop) and ve.npz (from ve.py).
"""
import numpy as np, numba as nb, sys, time
from common import *

# PT[l,g,j] = PTDF(l, bus of plant g, bus j): flow on line l when plant g sells 1 MW at load bus j
PT=np.zeros((L,NG,nJ))
for g in range(NG):
    for j in range(nJ): PT[:,g,j]=H[:,gbus[g]]-H[:,J[j]]
Bi=B.astype(np.int64); sgB=sig.astype(np.float64)   # binding lines and their directions, as numba arrays

@nb.njit(cache=True)
def run(seed,T,mode,lv,kap,K,sd,PT,beta,cq,dl,Pmax,firm,rate,Bi,sgB,alpha):
    """One run of adaptive play. mode 0 = hard limits, 1 = overload penalty lv, 2 = adjusting price
    (prices updated every K moves with step kap). sd = initial trial size. Returns sales by plant and bus s,
    outputs P, sales by firm Sf, and the final line prices."""
    np.random.seed(seed)
    NG,nJ=PT.shape[1],PT.shape[2]; L=PT.shape[0]; nB=Bi.shape[0]
    # state: s[g,j] sales of plant g at bus j, P outputs, Sf sales by firm, d consumption, F line flows
    s=np.zeros((NG,nJ)); P=np.zeros(NG); Sf=np.zeros((3,nJ)); d=np.zeros(nJ); F=np.zeros(L)
    mu=np.zeros(L); md=np.zeros(L)        # line prices in the two directions (adjusting rule only)
    gs=np.zeros((3,3),np.int64); ng=np.zeros(3,np.int64)   # list of each firm's plants
    for g in range(NG):
        f=firm[g]; gs[f,ng[f]]=g; ng[f]+=1
    for t in range(T):
        # regulator: every K trial moves, raise the price of each overloaded line direction
        if mode==2 and t%K==0:
            for l in range(L):
                mu[l]=max(0.0,mu[l]+kap*(F[l]-rate[l])); md[l]=max(0.0,md[l]+kap*(-F[l]-rate[l]))
        # draw a firm, one or two of its (plant, bus) sales, and a trial change
        f=np.random.randint(3)
        npair=1 if np.random.random()<0.5 else 2
        g1=gs[f,np.random.randint(ng[f])]; j1=np.random.randint(nJ)
        g2=gs[f,np.random.randint(ng[f])]; j2=np.random.randint(nJ)
        dl1=np.random.normal()*sd*max(0.02,1.0-t/T)      # trial size shrinks linearly to 2% of sd
        dl2=-dl1*np.random.random() if npair==2 else 0.0  # optional opposite change elsewhere
        if npair==2 and g1==g2 and j1==j2: continue
        # proposed new values
        n1=s[g1,j1]+dl1
        if n1<0: n1=0.0
        e1=n1-s[g1,j1]
        e2=0.0
        if npair==2:
            n2=s[g2,j2]+dl2
            if n2<0: n2=0.0
            e2=n2-s[g2,j2]
        if e1==0.0 and e2==0.0: continue
        # reject if a plant would exceed its capacity
        Pn1=P[g1]+e1
        if g2==g1: Pn1+=e2
        if Pn1>Pmax[g1]: continue
        if npair==2 and g2!=g1 and P[g2]+e2>Pmax[g2]: continue
        # change in firm f's profit: revenue at the affected buses minus change in production cost
        dS=np.zeros(nJ); dS[j1]+=e1; dS[j2]+=e2
        dprof=0.0
        nl=1 if (npair==1 or j2==j1) else 2
        for k in range(nl):
            j=j1 if k==0 else j2
            dn=d[j]+dS[j]; Sn=Sf[f,j]+dS[j]
            dprof+=(alpha-beta[j]*dn)*Sn-(alpha-beta[j]*d[j])*Sf[f,j]
        dP=np.zeros(NG); dP[g1]+=e1
        if npair==2: dP[g2]+=e2
        for g in range(NG):
            if dP[g]!=0.0:
                Pn=P[g]+dP[g]
                dprof-=0.5*cq[g]*(Pn*Pn-P[g]*P[g])+dl[g]*dP[g]
        # change in line flows caused by the move
        dF=PT[:,g1,j1]*e1
        if npair==2: dF=dF+PT[:,g2,j2]*e2
        Fn=F+dF
        # the enforcement rule
        if mode==0:                       # hard limits: reject moves that worsen an overload
            ok=True
            for l in range(L):
                if abs(Fn[l])>rate[l]+1e-9 and abs(Fn[l])>abs(F[l]): ok=False; break
            if not ok: continue
        elif mode==1:                     # overload penalty: subtract the change in the penalty
            for q in range(nB):
                l=Bi[q]
                dprof-=lv[q]*(max(0.0,sgB[q]*Fn[l]-rate[l])-max(0.0,sgB[q]*F[l]-rate[l]))
        else:                             # per-MW line prices: subtract the change in line charges
            for l in range(L):
                dprof-=(mu[l]-md[l])*dF[l]
        if dprof<=0: continue             # keep the move only if the firm gains
        # accept
        s[g1,j1]+=e1; P[g1]+=e1; Sf[f,j1]+=e1; d[j1]+=e1
        if npair==2:
            s[g2,j2]+=e2; P[g2]+=e2; Sf[f,j2]+=e2; d[j2]+=e2
        F=Fn
    return s,P,Sf,mu-md
def final(s,P,Sf):
    return outcome(P,Sf)
if __name__=='__main__':
    # command line: rule, number of runs, trial moves per run
    mode=sys.argv[1]; R=int(sys.argv[2]); T=int(sys.argv[3])
    if mode=='hard': m,lv=0,np.zeros(nB)
    elif mode.startswith('pen'): m,lv=1,float(mode[3:])*lstar
    else: m,lv=2,np.zeros(nB)
    out=[]; t0=time.time()
    for r in range(R):                    # run r uses random seed r
        s,Pv,Sf,mu=run(r,T,m,lv,0.2,500,0.5,PT,beta,cq,dl,Pmax,firm,rate,Bi,sgB,alpha)
        o=outcome(Pv,Sf); out.append(dict(P=Pv,S=Sf,mu=mu,W=o['W'],CS=o['CS'],prof=o['prof'],p8=o['p'][list(J).index(7)],F=o['F']))
    np.save('ad_%s.npy'%mode,out,allow_pickle=True)
    # summary: ranges over the runs of welfare, profits and the largest overload
    W=np.array([x['W'] for x in out]); PR=np.array([x['prof'] for x in out]); ov=np.array([(np.abs(x['F'])-rate).max() for x in out])
    print(mode,'time %.0fs'%(time.time()-t0),'W %.1f-%.1f'%(W.min(),W.max()),'prof',[('%.0f-%.0f'%(PR[:,f].min(),PR[:,f].max())) for f in range(3)],'maxover %.2f-%.2f'%(ov.min(),ov.max()),'mu',np.round(np.mean([x['mu'][B] for x in out],0),2) if m==2 else '')
