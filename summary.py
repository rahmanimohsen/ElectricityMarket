"""
summary.py - ranges over the GNE set from the points saved by gne_ranges.py (Section VI-D, VI-F, Table VI).
Pools every point found for a scenario (all outcomes, minima and maxima), keeps those that pass the exact
best-response check (no firm gains more than 0.05 $/h by deviating), and prints the range of each outcome.
Run with the same environment variables as gne_ranges.py, e.g.  RATE_SCALE=0.8 python summary.py
"""
import glob, os
import numpy as np
from ranges import *
from verify_gne import br_gain
tag=f"r{os.environ.get('RATE_SCALE','1')}_{os.environ.get('DEMAND','prop')}"+("_np" if os.environ.get('NOPMIN')=='1' else "")
base=tag.replace('_np','')
# with NOPMIN=1 the equilibria with non-negative prices count too (they are GNE without the restriction)
files=sorted(f for f in glob.glob(f'gne_{base}_*.npy')+glob.glob(f'gne2_{base}_*.npy') if os.environ.get('NOPMIN')=='1' or '_np_' not in f)
pts=[]
for fn in files:
    for m in np.load(fn):
        M,Pv,Sv,o=evalM(m)
        if br_gain(Pv,Sv)<0.05: pts.append((fn,o))
print(f'scenario {tag}: {len(pts)} verified equilibria from {len(files)} files')
for name,f in [('welfare',lambda o:o['W']),('consumer surplus',lambda o:o['CS']),('firm 1 profit',lambda o:o['prof'][0]),
               ('firm 2 profit',lambda o:o['prof'][1]),('firm 3 profit',lambda o:o['prof'][2]),('bus-8 price',lambda o:o['p'][j8]),
               ('lowest price',lambda o:o['p'].min())]:
    v=[f(o) for _,o in pts]; print(f'  {name:17s} {min(v):10.1f} .. {max(v):10.1f}')
W=[o['W'] for _,o in pts]
Wve=outcome(*nashPrice(lstar))['W']      # the VE: every firm pays lambda* per MW
print('  welfare spread %.2f%% of the VE welfare %.1f'%(100*(max(W)-min(W))/Wve,Wve))
