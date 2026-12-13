"""Ranges of outcomes over the GNE set under hard limits (Section VI-D, Table VI, robustness).
Multi-start local optimization over the firm-specific line prices M (Proposition 2):
starts at the VE, at every 'corner' where each binding line is charged to one firm only, and at random points.
Every reported point is checked afterwards with exact best responses (see verify_gne.py).
Environment: RATE_SCALE (0.8, 1.2), DEMAND=equal, NOPMIN=1 (allow negative prices), QUICK=1 (fewer starts).
Run time: about 1 hour on two cores for all twelve bounds (QUICK=1: about 15 minutes).
Each optimized point is saved; summary.py pools all points of a scenario, checks each with exact best
responses, and prints the range of every outcome over the verified points (the numbers in the paper)."""
import os, sys, itertools, time, warnings
import numpy as np
from scipy.optimize import minimize, least_squares
from ranges import *
warnings.filterwarnings('ignore')
tag=f"r{os.environ.get('RATE_SCALE','1')}_{os.environ.get('DEMAND','prop')}"
# a 'corner': each binding line q is charged to one firm only (assign[q]); solve for the prices that make every line bind
def corner(assign):
    def res(v):
        M=np.zeros((NF,nB))
        for q,f in enumerate(assign): M[f,q]=max(v[q],0)
        return gap(*nashM(M))
    r=least_squares(res,lstar*NF,bounds=(0,np.inf),xtol=1e-10,ftol=1e-10)
    M=np.zeros((NF,nB))
    for q,f in enumerate(assign): M[f,q]=r.x[q]
    return M
# compute the 3^4 = 81 corners once and keep them in a file
cf=f'corners_{tag}.npy'
if not os.path.exists(cf):
    np.save(cf,np.array([corner(a) for a in itertools.product(range(NF),repeat=nB)]))
corners=list(np.load(cf))
rng=np.random.default_rng(1)
# starting points: the VE, all corners, and 10 random points
starts=[np.tile(lstar,(NF,1)).ravel()]+[M.ravel() for M in corners]
starts+=[(np.tile(lstar,(NF,1))*rng.uniform(0,3,(NF,nB))).ravel() for _ in range(10)]
# large prices for one firm: firm 1 runs at capacity and responds weakly, so the equilibria that are
# worst for it need prices of hundreds to thousands of $/MWh on its lines
for f in range(NF):
    for _ in range(24 if f==0 else 6):
        M=np.tile(lstar,(NF,1))*rng.uniform(0,2,(NF,nB)); M[f]=rng.uniform(0,2000 if f==0 else 300,nB); starts.append(M.ravel())
if os.environ.get('QUICK')=='1':
    vals=[evalM(m) for m in starts]
    ok=[m for m,(M,Pv,Sv,o) in zip(starts,vals) if np.abs(gap(Pv,Sv)).max()<1e-3 and o['p'].min()>=0]
    starts=[starts[0]]+ok[:12]+starts[-3:]
pmin=None if os.environ.get('NOPMIN')=='1' else 0.0
OBJX=dict(OBJ, pmin=lambda o,M: o['p'].min())     # also the lowest price at any bus (negative-price check)
# maximize (sense=+1) or minimize (-1) an outcome over the GNE set with SLSQP from every start;
# ub = upper bound on each firm's price per line (used for the penalty sets of Fig. 5). Returns (best value, its m).
def opt(objective,sense,ub=None):
    cons=[{'type':'ineq','fun':lambda m: cons_fun(m,pmin)},{'type':'eq','fun':comp_fun}]
    bnds=[(0,None if ub is None else ub[k%nB]) for k in range(NF*nB)]
    best=None
    for m0 in starts:
        if ub is not None: m0=np.minimum(m0,np.tile(ub,NF))
        f=lambda m: -sense*objective(get(m)[3],get(m)[0])
        try: r=minimize(f,m0,method='SLSQP',bounds=bnds,constraints=cons,options={'maxiter':200,'ftol':1e-9,'eps':1e-5})
        except Exception: continue
        if cons_fun(r.x,pmin).min()>-1e-3 and np.abs(comp_fun(r.x)).max()<1e-2:
            v=-sense*r.fun
            if best is None or sense*v>sense*best[0]: best=(v,r.x.copy())
    return best
# Run:  python gne_ranges.py [W CS p8 prof1 prof2 prof3]  -> prints each outcome's minimum and maximum, saves the points
if __name__=='__main__':
    keys=sys.argv[1:] or list(OBJ)
    print('scenario',tag,'binding lines at the VE:',[f'{fb[k]+1}-{tb[k]+1}' for k in B],'starts',len(starts),flush=True)
    for k in keys:
        t=time.time(); lo=opt(OBJX[k],-1); hi=opt(OBJX[k],+1)
        np.save(f'gne_{tag}{"_np" if pmin is None else ""}_{k}.npy',np.array([lo[1],hi[1]]))
        print(f'  {k}: {lo[0]:.1f} .. {hi[0]:.1f}   ({time.time()-t:.0f}s)',flush=True)
