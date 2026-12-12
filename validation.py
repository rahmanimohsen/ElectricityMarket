"""Validation without line limits against Contreras et al. (base case B=2, elastic case B=1).
Run:  python validation.py
Expected: B=2 price 97.19, outputs 46.66/47.16/46.79 MW, lines at most 58% loaded;
          B=1 price 102.27, outputs 80.00/98.00/98.13 MW, line 25-27 at 124% (Section VI-B).
"""
import os, subprocess, sys
code='''
from model30 import *
P,S,d,phi,cons,F=setup(); cp.Problem(cp.Maximize(phi),cons).solve(solver="CLARABEL")
o=outcome(P.value,S.value); Q=[P.value[firm==f].sum() for f in range(NF)]
print("B=%s: price %.2f, firm outputs %s, profits %s, max line loading %.0f%%"%(os.environ["BS"],o["p"][0],[round(float(x),2) for x in Q],o["prof"].round(1),100*(abs(o["F"])/rate).max()))
'''
# each case runs in a fresh Python process because model30 reads BS when imported
for b in ("2","1"):
    subprocess.run([sys.executable,"-c",code],env={**os.environ,"BS":b})
