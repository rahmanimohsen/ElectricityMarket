"""Robustness (Section VI-F): the VE with line ratings 20% lower/higher and with demand split equally.
Run:  python robust_ve.py
Expected: ratings x0.8 -> four lines bind, 6-8 at 134.0 $/MWh; ratings x1.2 -> only 25-27 binds, at 0.13;
equal demand split -> 15-18 and 25-27 are priced.
"""
import os, subprocess, sys
code='''
import os
from model30 import *
P,S,d,phi,cons,F=setup(); up=F<=rate; lo=F>=-rate
cp.Problem(cp.Maximize(phi),cons+[up,lo]).solve(solver="CLARABEL")
lam=up.dual_value-lo.dual_value; o=outcome(P.value,S.value)
print("ratings x%s, demand %s: priced lines"%(os.environ["RATE_SCALE"],os.environ["DEMAND"]),
      [(f"{fb[k]+1}-{tb[k]+1}",round(float(abs(lam[k])),2)) for k in np.where(np.abs(lam)>1e-6)[0]],"welfare %.1f"%o["W"])
'''
for rs,dm in (("0.8","prop"),("1.2","prop"),("1","equal")):
    subprocess.run([sys.executable,"-c",code],env={**os.environ,"RATE_SCALE":rs,"DEMAND":dm})
