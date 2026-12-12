"""
ranges.py - building blocks for searching the GNE set (used by gne_ranges.py, verify_gne.py, penalty_sets.py).

A point of the search is a vector m of firm-specific line prices (M = m reshaped to firms x binding lines).
By Proposition 2, x(M) is a GNE exactly when
    (1) feasibility:      no line exceeds its rating               -> cons_fun(m) >= 0
    (2) complementarity:  a firm pays on a line only if it binds   -> comp_fun(m) == 0
cons_fun also asks for non-negative prices p_j >= pmin (pmin=None drops this, for the negative-price check).
OBJ lists the outcomes whose ranges the paper reports.
"""
import numpy as np, warnings
from scipy.optimize import minimize
from common import *
warnings.filterwarnings('ignore')
# lines that do not bind at the VE, and the position of bus 8 among the load buses
nonB=np.setdiff1d(np.arange(L),B); j8=list(J).index(7)
# solve x(M) for a parameter vector m and return M, outputs, sales and the outcome
def evalM(m):
    M=np.maximum(m.reshape(NF,nB),0); Pv,Sv=nashM(M); o=outcome(Pv,Sv); return M,Pv,Sv,o
# cache: the optimizer evaluates the same m several times (objective and constraints)
_cache={}
def get(m):
    k=m.tobytes()
    if k not in _cache:
        if len(_cache)>5000: _cache.clear()
        _cache[k]=evalM(m)
    return _cache[k]
# inequality constraints (>= 0): binding lines within limits, other lines within ratings, prices >= pmin
def cons_fun(m,pmin=0.0):
    M,Pv,Sv,o=get(m); g=gap(Pv,Sv)
    return np.concatenate([-g, rate[nonB]-np.abs(o['F'][nonB]), o['p']-pmin if pmin is not None else []])
# complementarity: sum over firms of M[f,q] * gap_q must be 0 on every binding line q
def comp_fun(m):
    M,Pv,Sv,o=get(m); return (M*gap(Pv,Sv)[None,:]).sum(0)
# simple multi-start search (random starts around lambda*); gne_ranges.py adds corner starts
def run(objective, sense=+1, starts=12, seed=0, pmin=0.0, ub=None):
    """objective(o,M) to maximize if sense=+1, minimize if -1. ub: optional per-line cap on M (penalty sets)."""
    rng=np.random.default_rng(seed); best=None
    cons=[{'type':'ineq','fun':lambda m: cons_fun(m,pmin)},{'type':'eq','fun':comp_fun}]
    bnds=[(0,None if ub is None else ub[k%nB]) for k in range(NF*nB)]
    for s in range(starts):
        m0=(np.tile(lstar,(NF,1))*rng.uniform(0,2,(NF,nB))).ravel() if s else np.tile(lstar,(NF,1)).ravel()
        if ub is not None: m0=np.minimum(m0,np.tile(ub,NF))
        f=lambda m: -sense*objective(get(m)[3],get(m)[0])
        try:
            r=minimize(f,m0,method='SLSQP',bounds=bnds,constraints=cons,options={'maxiter':300,'ftol':1e-9,'eps':1e-5})
        except Exception: continue
        c=cons_fun(r.x,pmin); cc=comp_fun(r.x)
        if c.min()>-1e-3 and np.abs(cc).max()<1e-2:
            v=sense*-r.fun
            if best is None or sense*v>sense*best[0]: best=(v,r.x.copy())
    return best
# the outcomes whose ranges are reported in Section VI-D and Table VI (profits are before line fees)
OBJ={'W':lambda o,M:o['W'],'CS':lambda o,M:o['CS'],'p8':lambda o,M:o['p'][j8],
     'prof1':lambda o,M:o['prof'][0],'prof2':lambda o,M:o['prof'][1],'prof3':lambda o,M:o['prof'][2]}
if __name__=='__main__':
    import sys,time
    for k in (sys.argv[1:] or OBJ):
        t=time.time(); lo=run(OBJ[k],-1); hi=run(OBJ[k],+1)
        print(f'{k}: {lo[0]:.1f} .. {hi[0]:.1f}   ({time.time()-t:.0f}s)',flush=True)
