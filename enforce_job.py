"""One bound for Fig. 5: python enforce_job.py c key sense  -> saves enf_<c>_<key>_<sense>.npy (value, m)."""
import sys, numpy as np
from gne_ranges import opt, OBJ, lstar
c=float(sys.argv[1]); k=sys.argv[2]; s=int(sys.argv[3])
v,m=opt(OBJ[k],s,c*lstar); np.save(f'enf_{c}_{k}_{s}.npy',np.concatenate([[v],m])); print('c',c,k,s,round(v,1),flush=True)
