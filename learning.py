"""Adjusting regulator on the 30-bus case (Section VI-G): dual ascent on the line prices, with firms that
settle on their equilibrium x^tau after each price announcement (two timescales)."""
import numpy as np, cvxpy as cp, sys
from common import *
# the firms' response to announced prices: maximize the potential minus the line charges (Proposition 3)
P,S,d,phi,cons,F=setup()
tu=cp.Parameter(L,nonneg=True); tdn=cp.Parameter(L,nonneg=True)   # prices on the two directions of every line
probT=cp.Problem(cp.Maximize(phi-tu@F+tdn@F),cons)
# equilibrium x^tau for prices tp (from->to direction) and tm (opposite direction) on every line
def respond(tp,tm):
    tu.value=tp; tdn.value=tm; probT.solve(solver=cp.CLARABEL); return P.value.copy(),S.value.copy()
# stop when the prices are within 0.05 $/MWh of lambda* and no line is overloaded by more than 0.05 MW
def converged(tp,tm,Fv,tol=0.05):
    t=tp-tm; return np.abs(np.abs(t[B])-lstar).max()<tol and (np.abs(Fv)-rate).max()<tol and np.abs(np.delete(t,B)).max()<tol
# dual ascent (Proposition 6): firms settle on x^tau, then tau <- [tau + kap * h(x^tau)]_+ in each direction
# returns the number of rounds to converge (None if not within T) and the price history (Fig. 7a)
def two_timescales(kap,T=6000):
    tp=np.zeros(L); tm=np.zeros(L); hist=[]
    for k in range(T):
        Pv,Sv=respond(tp,tm); Fv=HG@Pv-HJ@Sv.sum(0); hist.append((tp-tm)[B]*sig)
        if converged(tp,tm,Fv): return k,np.array(hist)
        tp=np.maximum(0,tp+kap*(Fv-rate)); tm=np.maximum(0,tm+kap*(-Fv-rate))
    return None,np.array(hist)
# Run:  python learning.py   -> rounds for kappa = 0.02, 0.05, 0.1, 0.2 (paper: 4153, 1659, 828, 413) and 0.3 (no convergence)
if __name__=='__main__':
    for kap in (0.02,0.05,0.1,0.2,0.3):
        k,h=two_timescales(kap); print(f'two timescales, kappa={kap}: ' + (f'converged in {k} rounds' if k is not None else 'no convergence'),flush=True)
