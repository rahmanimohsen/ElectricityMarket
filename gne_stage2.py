"""Second stage of the range search (after gne_ranges.py): restart SLSQP from every point the first stage found
for this scenario (all outcomes), plus the VE and new random points with large prices for one firm.
Extreme equilibria found for one outcome are often good starts for another.
Run with the same environment variables as gne_ranges.py:  python gne_stage2.py W   (or no argument for all)
Saves gne2_<scenario>_<outcome>.npy; summary.py pools both stages."""
import os, sys, glob, time, warnings
import numpy as np
from scipy.optimize import minimize
from ranges import *
warnings.filterwarnings('ignore')
np_=os.environ.get('NOPMIN')=='1'
tag=f"r{os.environ.get('RATE_SCALE','1')}_{os.environ.get('DEMAND','prop')}"+("_np" if np_ else "")
pmin=None if np_ else 0.0
OBJX=dict(OBJ, pmin=lambda o,M: o['p'].min())
def run(k,sense):
    rng=np.random.default_rng(abs(hash((k,sense,tag)))%2**32)
    starts=[m for fn in sorted(glob.glob(f'gne_{tag}_*.npy')) for m in np.load(fn)]
    starts.append(np.tile(lstar,(NF,1)).ravel())
    for f,n,hi in ((0,24,2000),(1,6,300),(2,6,300)):
        for _ in range(n):
            M=np.tile(lstar,(NF,1))*rng.uniform(0,2,(NF,nB)); M[f]=rng.uniform(0,hi,nB); starts.append(M.ravel())
    cons=[{'type':'ineq','fun':lambda m: cons_fun(m,pmin)},{'type':'eq','fun':comp_fun}]; best=None
    for m0 in starts:
        f=lambda m: -sense*OBJX[k](get(m)[3],get(m)[0])
        try: r=minimize(f,m0,method='SLSQP',bounds=[(0,None)]*(NF*nB),constraints=cons,options={'maxiter':300,'ftol':1e-9,'eps':1e-5})
        except Exception: continue
        if cons_fun(r.x,pmin).min()>-1e-3 and np.abs(comp_fun(r.x)).max()<1e-2:
            v=-sense*r.fun
            if best is None or sense*v>sense*best[0]: best=(v,r.x.copy())
    return best
if __name__=='__main__':
    for k in sys.argv[1:] or list(OBJ):
        t=time.time(); lo=run(k,-1); hi=run(k,1)
        np.save(f'gne2_{tag}_{k}.npy',np.array([lo[1],hi[1]])); print(f'  stage 2 {tag} {k}: {lo[0]:.1f} .. {hi[0]:.1f}   ({time.time()-t:.0f}s)',flush=True)
