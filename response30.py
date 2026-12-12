"""Response matrices A_f at the VE (finite differences) and the regulator's step limit.
Run:  python response30.py    (needs ve.npz)
A_f[l,q] = change in the flow on binding line l when firm f's price on line q rises by 1 $/MWh, by finite
differences at the VE (Remark 1). S = A_1 + A_2 + A_3; the regulator's step limit is 2 / largest eigenvalue of -S.
Expected: eigenvalues 7.318, 4.067, 1.300, 0.080; step limit 0.273; about 420 rounds at kappa = 0.2.
"""
import numpy as np
from common import *
# start from the VE prices for every firm; central differences with step 0.001
M0,eps=np.tile(lstar,(NF,1)),1e-3
A=np.zeros((NF,nB,nB))
for f in range(NF):
    for q in range(nB):
        Mp,Mm=M0.copy(),M0.copy(); Mp[f,q]+=eps; Mm[f,q]-=eps
        A[f][:,q]=(gap(*nashM(Mp))-gap(*nashM(Mm)))/(2*eps)
names=[f'{fb[k]+1}-{tb[k]+1}' for k in B]
np.set_printoptions(precision=3,suppress=True)
for f in range(NF): print(f'A_{f+1} (rows/cols {names}):\n',A[f])
Ssum=A.sum(0); ev=np.sort(np.linalg.eigvalsh(-(Ssum+Ssum.T)/2))[::-1]
print('eigenvalues of -S:',ev.round(3),' step limit 2/max =',round(2/ev[0],3),
      ' predicted rounds at kappa=0.2: %.0f'%(np.log(41.6/0.05)/(0.2*ev[-1])))
