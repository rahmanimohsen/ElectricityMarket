"""
common.py - shared tools for the 30-bus experiments (imported by many scripts).

On top of model30.py it provides the equilibria of the games used in the paper:
    nashM(M)            equilibrium x(M) when firm f pays its own price M[f, q] per MW on binding line q
                        (Proposition 2: every GNE is such an x(M) for some M >= 0)
    gap(P, S)           sigma_l F_l - rating on the binding lines (<= 0 means within the limits)
    nashPrice(tau)      equilibrium under a common per-MW price tau on the binding lines (Proposition 3)
    penaltyMax(lam)     maximizer of the potential of the overload-penalty game (Proposition 4)
    br_gain_penalty     each firm's best gain from deviating in the penalty game (equilibrium check)
Also defines B (binding lines at the VE), sig (their congested directions), nB and lstar (= lambda*).
Needs ve.npz from ve.py for the base case; for robustness variants it recomputes the VE.
"""
from model30 import *
import os

# ---------------------------------------------------------------- the VE and its binding lines
if os.environ.get('RATE_SCALE', '1') == '1' and os.environ.get('DEMAND', 'prop') == 'prop':
    ve = np.load('ve.npz'); lamVE = ve['lam']
else:                                            # robustness variants: solve the VE again
    _P, _S, _d, _phi, _cons, _F = setup(); _up = _F <= rate; _lo = _F >= -rate
    cp.Problem(cp.Maximize(_phi), _cons + [_up, _lo]).solve(solver='CLARABEL')
    lamVE = _up.dual_value - _lo.dual_value
B = np.where(np.abs(lamVE) > 1e-6)[0]           # binding lines (indices into the 41 lines)
sig = np.sign(lamVE[B])                          # congested direction of each binding line
nB = len(B)
lstar = np.abs(lamVE[B])                         # VE line prices lambda*

P, S, d, phi, cons, F = setup()

# ---------------------------------------------------------------- firm-specific prices: the GNE family
# Firm f pays sum_q M[f,q] * sigma_q * F_fq. The game stays a potential game (Phi minus the charges),
# so its unique equilibrium x(M) is the maximizer of that concave quadratic (Proposition 2).
Mp = cp.Parameter((NF, nB))
pen = 0
for f in range(NF):
    gi = np.where(firm == f)[0]
    Cf = H[np.ix_(B, gbus[gi])] @ P[gi] - H[np.ix_(B, J)] @ S[f]      # firm f's contribution to the B lines
    pen = pen + cp.sum(cp.multiply(Mp[f], cp.multiply(sig, Cf)))
probM = cp.Problem(cp.Maximize(phi - pen), cons)

def nashM(M):
    """Equilibrium x(M) for firm-specific line prices M (NF x nB). Returns plant outputs P and sales S."""
    Mp.value = M
    for sol in ('CLARABEL', 'OSQP', 'SCS'):        # fall back to other solvers if one fails
        try:
            probM.solve(solver=sol)
            if P.value is not None and probM.status in ('optimal', 'optimal_inaccurate'):
                return P.value.copy(), S.value.copy()
        except Exception:
            pass
    raise RuntimeError('QP failed for M=%s' % np.round(M, 2).tolist())

def gap(Pv, Sv):
    """sigma_l F_l - rating_l on the binding lines: 0 = exactly at the limit, > 0 = overloaded."""
    return sig * (HG[B] @ Pv - HJ[B] @ Sv.sum(0)) - rate[B]

# ---------------------------------------------------------------- common per-MW price (Proposition 3)
Pc = cp.Parameter(nB)
probP = cp.Problem(cp.Maximize(phi - cp.sum(cp.multiply(Pc, cp.multiply(sig, F[B])))), cons)

def nashPrice(pr):
    """Equilibrium when every firm pays the same price pr[q] per MW on binding line q."""
    Pc.value = pr; probP.solve(solver='CLARABEL'); return P.value.copy(), S.value.copy()

# ---------------------------------------------------------------- overload penalty (Proposition 4)
# Each firm pays lam_q * max(0, sigma_q F_q - rating_q). The penalty is the same for all firms,
# so it enters the potential once; its maximizer is an equilibrium of the penalty game.
Pl = cp.Parameter(nB, nonneg=True)
probPen = cp.Problem(cp.Maximize(phi - cp.sum(cp.multiply(Pl, cp.pos(cp.multiply(sig, F[B]) - rate[B])))), cons)

def penaltyMax(lv):
    """Maximizer of the penalty potential for penalties lv (one per binding line)."""
    Pl.value = lv; probPen.solve(solver='CLARABEL'); return P.value.copy(), S.value.copy()

def br_gain_penalty(Pv, Sv, lv):
    """Largest gain each firm can get by deviating alone in the penalty game (0 = equilibrium)."""
    o = outcome(Pv, Sv); g = []
    for f in range(NF):
        gi = np.where(firm == f)[0]
        Pf = cp.Variable(len(gi), nonneg=True); Sf = cp.Variable(nJ, nonneg=True)
        Sr = Sv.sum(0) - Sv[f]; dd = Sr + Sf                 # rivals' sales are fixed
        prof = (alpha * cp.sum(Sf) - cp.sum(cp.multiply(beta, cp.multiply(Sr, Sf)))
                - cp.sum(cp.multiply(beta, cp.square(Sf)))
                - cp.sum(0.5 * cp.multiply(cq[gi], cp.square(Pf)) + cp.multiply(dl[gi], Pf)))
        Fx = HG[:, gi] @ Pf + HG[:, firm != f] @ Pv[firm != f] - HJ @ dd
        penf = cp.sum(cp.multiply(lv, cp.pos(cp.multiply(sig, Fx[B]) - rate[B])))
        pen0 = (lv * np.maximum(0, sig * o['F'][B] - rate[B])).sum()   # penalty at the current point
        pr = cp.Problem(cp.Maximize(prof - penf), [Pf <= Pmax[gi], cp.sum(Sf) == cp.sum(Pf)])
        pr.solve(solver='CLARABEL')
        g.append(pr.value - (o['prof'][f] - pen0))
    return np.array(g)
