"""Three-bus example: every number of the hand-worked section (exact, with SymPy).
Run:  python three_bus.py      (needs sympy; no other files)
Prints the firms' exposures to line 1-2, the flow F_12 as a function of the line prices, lambda* = 1137/272,
then prices, sales, contributions, fees, profits, rent, consumer surplus and welfare at four points:
no limit, the two ends of the GNE segment, and the VE; finally the regulator's step limit (Section V).
"""
import sympy as sp

# Network: triangle with equal reactances; reference bus 3.
lines = [(1, 2), (1, 3), (2, 3)]
A = sp.zeros(3, 3)                       # branch-bus incidence
for k, (a, b) in enumerate(lines):
    A[k, a - 1], A[k, b - 1] = 1, -1
Bbus = A.T * A                           # unit susceptances
H = sp.zeros(3, 3)                       # shift factors H(l, i); column of bus 3 is zero
H[:, :2] = A[:, :2] * Bbus[:2, :2].inv()
ptdf = lambda l, i, j: H[l, i - 1] - H[l, j - 1]   # 1 MW from bus i to bus j

alpha = [40, 40, 32]
beta = [sp.Rational(2, 25), sp.Rational(2, 25), sp.Rational(129, 2500)]
d = [15, 20]                             # firms' marginal costs, at buses 1 and 2
a = [[ptdf(0, f + 1, j) for j in (1, 2, 3)] for f in range(2)]   # flow on 1-2 per MW sold
print('exposures a_1j =', a[0], ' a_2j =', a[1])

mu1, mu2 = sp.symbols('mu1 mu2', nonnegative=True)
mu = [mu1, mu2]

# Cournot sales at one bus with two firms: S = (alpha - 2*own cost + rival cost) / (3*beta)
def sales(m):
    """Cournot sales at each bus for given line prices m = (mu1, mu2)."""
    S = [[None] * 3 for _ in range(2)]
    for j in range(3):
        mc = [d[f] + m[f] * a[f][j] for f in range(2)]          # effective marginal cost
        for f in range(2):
            S[f][j] = (alpha[j] - 2 * mc[f] + mc[1 - f]) / (3 * beta[j])
    return S

S = sales(mu)
F = sp.expand(sum(a[f][j] * S[f][j] for f in range(2) for j in range(3)))
print('F_12(mu) =', F)

t = sp.Symbol('t')
lam = sp.solve(F.subs({mu1: t, mu2: t}) - 25, t)[0]
print('lambda* =', lam, '=', float(lam))

def outcome(m1, m2):
    Sv = [[s.subs({mu1: m1, mu2: m2}) for s in row] for row in S]
    q = [Sv[0][j] + Sv[1][j] for j in range(3)]
    p = [alpha[j] - beta[j] * q[j] for j in range(3)]
    prof = [sum((p[j] - d[f]) * Sv[f][j] for j in range(3)) for f in range(2)]
    contrib = [sum(a[f][j] * Sv[f][j] for j in range(3)) for f in range(2)]
    fee = [(m1, m2)[f] * contrib[f] for f in range(2)]
    CS = sum(beta[j] * q[j] ** 2 / 2 for j in range(3))
    r = lambda v: round(float(v), 2)
    print(f'mu=({r(m1)}, {r(m2)})  prices {[r(v) for v in p]}  sales {[[r(v) for v in row] for row in Sv]}')
    print(f'   flow {r(sum(contrib))}  contributions {[r(v) for v in contrib]}  fees {[r(v) for v in fee]}')
    print(f'   profits before fees {[r(v) for v in prof]}  after fees {[r(prof[f] - fee[f]) for f in range(2)]}')
    print(f'   rent {r(sum(fee))}  consumer surplus {r(CS)}  welfare {r(CS + sum(prof))}')

for point in [(0, 0), (0, 2 * lam), (lam, lam), (2 * lam, 0)]:
    outcome(*point)

L = -2 * sp.diff(F, mu1)
print('step limit: L =', float(L), ' kappa < 2/L =', float(2 / L))
