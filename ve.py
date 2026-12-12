"""
ve.py - the variational equilibrium (VE) of the IEEE 30-bus market (Section VI-C).

The VE maximizes the potential Phi subject to all line limits (Proposition 1); the duals of the
line constraints are the VE line prices lambda*. Saves ve.npz, which common.py and later scripts need,
so run this first.
Run:  python ve.py
"""
from model30 import *

P, S, d, phi, cons, F = setup()
up = F <= rate                   # flow limit in the "from -> to" direction
lo = F >= -rate                  # flow limit in the opposite direction
cp.Problem(cp.Maximize(phi), cons + [up, lo]).solve(solver='CLARABEL')

o = outcome(P.value, S.value)
lam = up.dual_value - lo.dual_value          # signed line prices: + if congested from->to, - otherwise
B = np.where(np.abs(lam) > 1e-6)[0]          # binding lines
print('VE line prices:', [(f'{fb[k]+1}-{tb[k]+1}', round(float(abs(lam[k])), 3)) for k in B],
      'W %.1f CS %.1f' % (o['W'], o['CS']), 'profits', np.round(o['prof'], 1))
np.savez('ve.npz', P=P.value, S=S.value, lam=lam)
