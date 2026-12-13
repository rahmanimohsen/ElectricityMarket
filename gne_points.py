"""Table VI and the GNE C paragraph: outcomes, firm-specific line prices and the fees they imply at three extreme GNE
found by gne_ranges.py / gne_stage2.py (base case): A = lowest firm-1 profit, B = highest firm-1 profit, C = highest welfare.
Run after summary.py.  python gne_points.py"""
import glob, numpy as np
from ranges import *
from verify_gne import br_gain
pts=[]
for fn in glob.glob('gne_r1_prop_*.npy')+glob.glob('gne2_r1_prop_*.npy'):
    if '_np_' in fn: continue
    for m in np.load(fn):
        M,Pv,Sv,o=evalM(m)
        if br_gain(Pv,Sv)<0.05: pts.append((M,Pv,Sv,o))
A=min(pts,key=lambda t:t[3]['prof'][0]); Bp=max(pts,key=lambda t:t[3]['prof'][0]); Cp=max(pts,key=lambda t:t[3]['W'])
for name,(M,Pv,Sv,o) in (('A',A),('B',Bp),('C',Cp)):
    fee=np.zeros(NF)
    for f in range(NF):
        gi=np.where(firm==f)[0]; Cf=HG[np.ix_(B,gi)]@Pv[gi]-HJ[B]@Sv[f]; fee[f]=np.sum(M[f]*sig*Cf)
    print(f"GNE {name}: W {o['W']:.1f} CS {o['CS']:.1f} p8 {o['p'][j8]:.2f} profits {o['prof'].round(1)}")
    print('   line prices (rows firms; cols',[f'{fb[k]+1}-{tb[k]+1}' for k in B],')\n',M.round(2))
    print('   fees by firm',fee.round(1),' operator net',round(fee.sum(),1))
