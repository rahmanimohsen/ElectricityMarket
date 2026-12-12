"""IEEE 30-bus VE: line prices, Table IV (contributions and payments), Table V (who bears the cost).
Run:  python vetables.py      (needs ve.npz from ve.py)
Compares the VE with the market without line limits; prints the numbers of Tables IV and V.
"""
import numpy as np
from common import *
# the market without line limits (maximize the potential with no flow constraints)
P0,S0,d0,phi0,cons0,F0=setup(); cp.Problem(cp.Maximize(phi0),cons0).solve(solver='CLARABEL'); o0=outcome(P0.value,S0.value)
ve=np.load('ve.npz'); Pv,Sv,lam=ve['P'],ve['S'],ve['lam']; o=outcome(Pv,Sv)
# each firm's contribution to every line; payment = line price x contribution in the congested direction
C=contrib(Pv,Sv)                                    # contributions F_fl (L x NF)
print('VE line prices:',[(f'{fb[k]+1}-{tb[k]+1}',round(float(abs(lam[k])),2)) for k in B])
print('Welfare %.1f (%.1f below no limits); price at bus 8: %.2f'%(o['W'],o0['W']-o['W'],o['p'][list(J).index(7)]))
print('\nTable IV: contribution (MW) / payment ($/h)')
pay=np.zeros(NF)
for q,k in enumerate(B):
    c=sig[q]*C[k]; p=lstar[q]*c; pay+=p
    print(f'  {fb[k]+1}-{tb[k]+1} ({lstar[q]:.2f}): '+'  '.join(f'{c[f]:.2f} / {p[f]:.1f}' for f in range(NF)))
print('  total payment', pay.round(1), '\n  profit before / after', [f'{o["prof"][f]:.1f} / {o["prof"][f]-pay[f]:.1f}' for f in range(NF)])
# consumer surplus at each bus, to see where consumers lose or gain
cs_bus=lambda oo: 0.5*beta*oo['d']**2
dcs=cs_bus(o)-cs_bus(o0); idx={b:list(J).index(b-1) for b in (2,3,4,7,8)}
print('\nTable V (VE minus no limits, $/h)')
print('  consumers, all buses %.1f; bus 8 %.1f; buses 2,3,4,7 %.1f'%(dcs.sum(),dcs[idx[8]],sum(dcs[idx[b]] for b in (2,3,4,7))))
print('  price rise at bus 8: %.2f $/MWh'%(o['p'][idx[8]]-o0['p'][idx[8]]))
for f in range(NF): print(f'  firm {f+1}: before fees {o["prof"][f]-o0["prof"][f]:+.1f}, fees {-pay[f]:.1f}, net {o["prof"][f]-pay[f]-o0["prof"][f]:+.1f}')
print('  congestion rent %.1f; total welfare %.1f'%(pay.sum(),o['W']-o0['W']))
