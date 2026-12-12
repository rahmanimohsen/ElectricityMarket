"""Overload penalty at and just below lambda* (Section VI-E): overload-free equilibria are GNE with mu_f <= penalty
(Proposition 4(a)). (1) welfare range over them at c = 1; (2) a penalty 1% below lambda* on line 21-22 still has one.
Run:  python penalty_sets.py  (needs ve.npz; about 15 minutes)
Expected: welfare 64985.0 .. 64990.4 $/h at penalty = lambda*; an overload-free equilibrium exists 1% below on 21-22.
"""
import numpy as np, warnings
from scipy.optimize import minimize
from gne_ranges import opt, OBJ
from ranges import *
warnings.filterwarnings('ignore')
lo=opt(OBJ['W'],-1,ub=lstar); hi=opt(OBJ['W'],+1,ub=lstar)
print('penalty = lambda*: welfare over overload-free equilibria %.1f .. %.1f $/h'%(lo[0],hi[0]),flush=True)
lv=lstar.copy(); q=list(B).index(28); lv[q]*=0.99
cons=[{'type':'ineq','fun':lambda m: cons_fun(m,0.0)},{'type':'eq','fun':comp_fun}]
rng=np.random.default_rng(0); ok=False
for k in range(8):
    m0=np.minimum(np.tile(lstar,(NF,1))*(rng.uniform(0.5,1.0,(NF,nB)) if k else 1),np.tile(lv,(NF,1))).ravel()
    r=minimize(lambda m:0.0,m0,method='SLSQP',bounds=[(0,lv[i%nB]) for i in range(NF*nB)],constraints=cons,options={'maxiter':300,'eps':1e-6})
    if cons_fun(r.x,0.0).min()>-1e-4 and np.abs(comp_fun(r.x)).max()<1e-3: ok=True; break
print('penalty 1%% below lambda* on 21-22: overload-free equilibrium %s; firm multipliers on 21-22 %s (penalty %.3f)'%('found' if ok else 'not found',r.x.reshape(NF,nB)[:,q].round(3),lv[q]))
