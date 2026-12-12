"""The VE of the 30-bus case as a 7x7 linear system (given the active set).
Run:  python linsys30.py
Solves the VE as a 7x7 linear system: unknowns = the three firms' marginal values nu_f and the signed prices t_l
of the four binding lines; equations = each firm's sales equal its output, and each binding line at its rating.
Expected: nu = (19.32, 3.849, 2.614), lambda* = 41.62, 1.00, 1.68, 10.04 (technical report, hand-worked 30-bus case).
"""
import numpy as np
from model30 import *
c, d = cq, dl                                   # cost coefficients (names used below)

Bl_ = [9, 28, 29, 34]                            # lines 6-8, 21-22, 15-23, 25-27
sig = np.array([1, -1, -1, -1.])                 # congested directions
HB = H[Bl_]
# unknowns z = (nu_1, nu_2, nu_3, t_1..t_4), t_l = sigma_l lambda_l
# w_j = sum_l t_l H(l,j);  p_j = (alpha + sum nu - 3 w_j)/4;  S_fj = (p_j - nu_f + w_j)/beta_j
# P_g = (nu_f - d_g - w_{i_g})/c_g, except G1 = 80 (at capacity)
n, nJ = 7, len(J)
W = np.zeros((nJ, n)); W[:, 3:] = HB[:, J].T     # w_j as a linear function of z
p_a = np.full(nJ, alpha / 4); p_b = -0.75 * W; p_b[:, :3] += 0.25
S_a, S_b = np.zeros((NF, nJ)), np.zeros((NF, nJ, n))
for f in range(NF):
    e = np.zeros(n); e[f] = 1
    S_a[f] = p_a / beta; S_b[f] = (p_b - e + W) / beta[:, None]
P_a, P_b = np.zeros(NG), np.zeros((NG, n))
P_a[0] = 80
for g in range(1, NG):
    e = np.zeros(n); e[firm[g]] = 1
    h = np.zeros(n); h[3:] = HB[:, gbus[g]]
    P_a[g] = -d[g] / c[g]; P_b[g] = (e - h) / c[g]
rows, rhs = [], []
for f in range(NF):                              # sales = output, for each firm
    g = firm == f
    rows.append(S_b[f].sum(0) - P_b[g].sum(0)); rhs.append(P_a[g].sum() - S_a[f].sum())
q_a, q_b = S_a.sum(0), S_b.sum(0)
for k, l in enumerate(Bl_):                      # each binding line at its rating
    rows.append(HB[k, gbus] @ P_b - HB[k, J] @ q_b)
    rhs.append(sig[k] * rate[l] - (HB[k, gbus] @ P_a - HB[k, J] @ q_a))
z = np.linalg.solve(np.array(rows), np.array(rhs))
print('nu =', z[:3].round(4))
print('lambda* (6-8, 21-22, 15-23, 25-27) =', (z[3:] * sig).round(4))
print('rho_1 (value of G1 capacity) =', round(z[0] - (c[0] * 80 + d[0]), 2))
