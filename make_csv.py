# Makes fig2_data.csv and fig6_data.csv from the saved simulation results.
# The simulation programs (adapt3.py for the three-bus case, adapt.py and adapt2.py
# for the 30-bus case) save their results as .npy files. Each .npy file holds a list
# with one entry per run (40 runs); each entry is a dictionary of results for that run,
# e.g. 'F' (flow on the line), 'mu' (firm multipliers), 'W' (welfare), 'CS', 'prof'.
# This script takes the numbers each figure needs and writes them to a CSV file
# that Excel can open.
import numpy as np

# ---------- Figure 2: three-bus case ----------
# ad3_rand.npy holds a dictionary: rule name -> list of 40 runs
res = np.load('ad3_rand.npy', allow_pickle=True).item()
with open('fig2_data.csv', 'w') as f:
    f.write('rule,run,flow_MW,mu1\n')                       # header row
    for rule in ['hard', 'pen3', 'pen4.18', 'pen6', 'pen12', 'price']:
        for i, run in enumerate(res[rule]):
            # run['F'] = flow on line 1-2, run['mu'][0] = firm 1's implied multiplier
            f.write('%s,%d,%.4f,%.4f\n' % (rule, i + 1, run['F'], run['mu'][0]))

# ---------- Figure 6: IEEE 30-bus case ----------
# one .npy file per rule, each a list of 40 runs
files = [('hard',        'ad_hard.npy'),
         ('pen0.75',     'ad_pen0.75.npy'),
         ('pen1.0',      'ad_pen1.0.npy'),
         ('pen1.5',      'ad_pen1.5.npy'),
         ('pen2.0',      'ad_pen2.0.npy'),
         ('pen3.0',      'ad_pen3.0.npy'),
         ('adj_penalty', 'ad2_penmono.npy'),
         ('adj_price',   'ad2_price.npy')]
with open('fig6_data.csv', 'w') as f:
    f.write('rule,run,welfare\n')                           # header row
    for rule, fname in files:
        for i, run in enumerate(np.load(fname, allow_pickle=True)):
            # run['W'] = welfare at the end of the run ($/h)
            f.write('%s,%d,%.2f\n' % (rule, i + 1, run['W']))

print('wrote fig2_data.csv and fig6_data.csv')
