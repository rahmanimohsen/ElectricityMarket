"""IEEE 30-bus: per-MW price at c*lambda*, overload penalty below lambda*, response matrices.
Run:  python rules30.py       (needs ve.npz)
Expected (Section VI-E): c=0.5 overloads 25-27 (112%) and 6-8 (105%); c=1.5 overloads 21-22 and 15-23;
penalties below lambda* leave overloads of about 1-2 MW.
"""
import numpy as np
from common import *
lname=lambda k: f'{fb[k]+1}-{tb[k]+1}'
print('Per-MW price tau = c*lambda*: lines above 100% of rating')
for c in (0.5,1.0,1.5,2.0):
    Pv,Sv=nashPrice(c*lstar); o=outcome(Pv,Sv); ld=np.abs(o['F'])/rate
    print(f'  c={c}:',[(lname(k),f'{100*ld[k]:.0f}%') for k in np.argsort(-ld) if ld[k]>1+1e-4] or 'none')
print('Overload penalty lambda = c*lambda* (maximizer of the penalty potential)')
for c in (0.5,0.75,0.9):
    Pv,Sv=penaltyMax(c*lstar); o=outcome(Pv,Sv); ov=np.abs(o['F'])-rate
    print(f'  c={c}: largest overload {ov.max():.2f} MW on {lname(np.argmax(ov))}')
lv=lstar.copy(); q=list(B).index(28); lv[q]*=0.99
Pv,Sv=penaltyMax(lv); o=outcome(Pv,Sv)
print('Penalty 1%% below lambda* on 21-22 only: largest overload %.4f MW, largest gain from deviating %.4f $/h'%((np.abs(o['F'])-rate).max(),br_gain_penalty(Pv,Sv,lv).max()))
