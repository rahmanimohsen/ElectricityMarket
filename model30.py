"""
model30.py - the IEEE 30-bus Cournot market of the paper (Section VI-A).

Imported by every 30-bus script. It reads the network from MATPOWER's case30.m (same folder),
builds the shift factors, and defines the firms, plants and demand. It also provides:
    setup()            -> CVXPY variables and the exact potential Phi of the game (Lemma 1)
    contrib(P, S)      -> each firm's contribution F_fl to every line flow (eq. (6))
    outcome(P, S)      -> prices, profits, consumer surplus, welfare and line flows

Environment variables (used by validation.py and robust_ve.py):
    BS=2            base case of Contreras et al. (default 1 = elastic case, used in the paper)
    RATE_SCALE=0.8  multiply all line ratings (robustness, Section VI-F)
    DEMAND=equal    split demand equally over the load buses instead of in proportion to the loads
"""
import re, os
import numpy as np
import cvxpy as cp

# ---------------------------------------------------------------- network (MATPOWER case30.m)
src = open('case30.m').read()

def block(name):
    """Read one MATPOWER matrix (e.g. mpc.bus) into a numpy array."""
    body = re.search(r'mpc\.' + name + r' = \[(.*?)\];', src, re.S).group(1)
    return np.array([[float(v) for v in line.strip().rstrip(';').split()]
                     for line in body.strip().splitlines()])

bus, br = block('bus'), block('branch')
NB = 30                      # number of buses
L = len(br)                  # number of lines (41)
fb = br[:, 0].astype(int) - 1    # "from" bus of each line (0-based)
tb = br[:, 1].astype(int) - 1    # "to" bus of each line
x = br[:, 3]                     # line reactance (p.u.)
rate = br[:, 5]                  # line rating (MW)

# Shift factors H(l,i): flow on line l when 1 MW is injected at bus i and withdrawn at the
# reference bus 1 (DC power flow). A = branch-bus incidence, Bl = A scaled by 1/x, Bb = bus matrix.
A = np.zeros((L, NB)); A[np.arange(L), fb] = 1; A[np.arange(L), tb] = -1
Bl = np.diag(1 / x) @ A
Bb = A.T @ Bl
keep = list(range(1, NB))        # all buses except the reference bus 1
H = np.zeros((L, NB))
H[:, keep] = Bl[:, keep] @ np.linalg.inv(Bb[np.ix_(keep, keep)])

# ---------------------------------------------------------------- demand at the 20 load buses
Pd = bus[:, 2]                   # standard MATPOWER loads (MW)
J = np.where(Pd > 0)[0]          # load buses (0-based); bus 8 is J index list(J).index(7)
nJ = len(J)
w = Pd[J] / Pd.sum()             # each load bus's share of total load
alpha = 378.4                    # Contreras' market curve p = 378.4 - B Q
Bs = float(os.environ.get('BS', '1'))
beta = Bs / w                    # p_j = alpha - beta_j q_j, so at a common price total demand = Contreras' curve

# ---------------------------------------------------------------- firms and plants (Contreras et al.)
gbus = np.array([1, 2, 22, 27, 23, 13]) - 1                   # bus of G1..G6
cq = np.array([0.04, 0.035, 0.125, 0.01668, 0.05, 0.05])      # c_g: cost = 0.5 c_g P^2 + d_g P
dl = np.array([2, 1.75, 1, 3.25, 3, 3.0])                     # d_g
Pmax = np.array([80, 80, 50, 55, 30, 40.])                    # capacities (MW)
firm = np.array([0, 1, 1, 2, 2, 2])                           # owner: firm 1 = G1, firm 2 = G2,G3, firm 3 = G4,G5,G6
NF, NG = 3, 6

# ---------------------------------------------------------------- robustness variants
rate = rate * float(os.environ.get('RATE_SCALE', '1'))
if os.environ.get('DEMAND', 'prop') == 'equal':
    beta = Bs * np.full(nJ, float(nJ))                        # same aggregate curve, equal split

HG = H[:, gbus]                  # shift factors at the plants
HJ = H[:, J]                     # shift factors at the load buses


def setup():
    """Decision variables, the exact potential Phi (Lemma 1), the firms' own constraints, and line flows.
    Maximizing Phi without line limits gives the Cournot equilibrium; with limits, the VE (Proposition 1)."""
    P = cp.Variable(NG, nonneg=True)              # plant outputs
    S = cp.Variable((NF, nJ), nonneg=True)        # sales of each firm at each load bus
    d = cp.sum(S, axis=0)                         # total consumption at each bus (q_j in the paper)
    phi = (alpha * cp.sum(d)
           - 0.5 * cp.sum(cp.multiply(beta, cp.square(d)))
           - 0.5 * cp.sum(cp.multiply(np.tile(beta, (NF, 1)), cp.square(S)))
           - cp.sum(0.5 * cp.multiply(cq, cp.square(P)) + cp.multiply(dl, P)))
    cons = [P <= Pmax] + [cp.sum(S[f]) == cp.sum(P[firm == f]) for f in range(NF)]   # capacity, sales = output
    F = HG @ P - HJ @ d                           # flow on every line
    return P, S, d, phi, cons, F


def contrib(Pv, Sv):
    """F_fl: firm f's contribution to the flow on line l (L x NF), eq. (6) of the paper."""
    C = np.zeros((L, NF))
    for f in range(NF):
        C[:, f] = HG[:, firm == f] @ Pv[firm == f] - HJ @ Sv[f]
    return C


def outcome(Pv, Sv):
    """Prices, consumption, profits (before line fees), consumer surplus, welfare and flows."""
    d = Sv.sum(0)
    p = alpha - beta * d
    rev = (Sv * p).sum(1)
    cost = np.array([(0.5 * cq * Pv ** 2 + dl * Pv)[firm == f].sum() for f in range(NF)])
    prof = rev - cost
    CS = (0.5 * beta * d ** 2).sum()
    F = HG @ Pv - HJ @ d
    return dict(p=p, d=d, prof=prof, CS=CS, W=CS + prof.sum(), F=F, P=Pv, S=Sv)
