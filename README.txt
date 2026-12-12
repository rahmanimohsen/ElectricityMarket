Code for "Who Pays for Congestion? Enforcement Rules and the Selection of Equilibria in Network-Constrained Cournot Electricity Markets". 

*** The code consists of several Python files, which have been cleaned up, commented, and organized using AI. (Claude) ***
*** This README file is also prepared helping AI (Claude)"


Requirements: Python 3 with numpy, scipy, sympy, matplotlib, cvxpy (with the Clarabel solver) and numba.
    pip install numpy scipy sympy matplotlib cvxpy clarabel numba
Keep all files, including case30.m (MATPOWER, BSD licence), in one folder and run the scripts from there.

On Google Colab: upload this zip file, then in a cell
    !unzip -o paper2_code.zip
    %cd paper2_code
    !pip install -q cvxpy clarabel numba sympy
and run the commands below, each starting with "!" (for example  !python ve.py).

RUN ORDER (times are approximate, on two cores)
Three-bus case (Section V)
    python three_bus.py                          exact numbers                               seconds
    python adapt3.py 80 _rand                    adaptive play, Table III                    1 min
IEEE 30-bus case (Section VI)
    python ve.py                                 the VE; writes ve.npz (needed below)        seconds
    python validation.py                         check against Contreras et al.              seconds
    python vetables.py                           Tables IV and V                             seconds
    python fig_prices.py                         Fig. 4                                      seconds
    python linsys30.py                           VE as a 7x7 linear system                   seconds
    python response30.py                         response matrices, step limit               seconds
    python rules30.py                            per-MW price and penalty                    1 min
    python adapt.py hard 40 1000000              adaptive play, one rule per line            ~15 s each
    python adapt.py pen0.75 40 1000000
    python adapt.py pen1.0 40 1000000
    python adapt.py pen1.5 40 1000000
    python adapt.py pen2.0 40 1000000
    python adapt.py pen3.0 40 1000000
    python adapt2.py 2 40 1000000 0.2 500 price  adjusting price
    python adapt2.py 3 40 1000000 0.2 500 penmono adjusting penalty
    python make_csv.py                           data for Figs. 2 and 6
    python fig_adaptive3.py                      Fig. 2
    python fig_adaptive30.py                     Fig. 6
    python polish_hard.py                        are the hard-limit end points equilibria?   5 min
    python adapt2.py 2 10 1000000 2.0 500 k500   timescales: update every 500 moves
    python adapt2.py 2 10 1000000 2.0 1 k1       ... or after every move
    python learning.py                           regulator with best-responding firms        5 min
    python fig_learning.py                       Fig. 7                                      5 min
    python robust_ve.py                          robustness: the VE                          seconds
    python penalty_sets.py                       overload-free equilibria at lambda*         15 min
Long searches (Section VI-D, Table VI, Fig. 5, robustness ranges, negative prices)
    QUICK=1 python gne_ranges.py                 ranges over the GNE set                     15 min (1-2 h without QUICK)
    python verify_gne.py                         checks each extreme point is a GNE
    RATE_SCALE=0.8 python gne_ranges.py W prof3  robustness ranges (also DEMAND=equal, RATE_SCALE=1.2)
    NOPMIN=1 python gne_ranges.py W p8 prof1     allowing negative prices
    QUICK=1 python fig_enforce.py                Fig. 5                                      ~1 h

FILES
    case30.m        IEEE 30-bus network (MATPOWER)
    model30.py      30-bus market: network, firms, demand, potential, outcomes (imported by the others)
    common.py       equilibria under firm-specific prices, a common price, or a penalty (imported)
    ranges.py       building blocks of the GNE-set search (imported)
    other files     one result each, as listed above; each file's first lines say what it does

NOTES
* Adaptive play uses seeds 0..39, so its results are identical on every run.
* gne_ranges.py was rewritten in December 2026 after the original search code was lost. It finds
  equilibria checked by verify_gne.py, but its ranges differ from the published ones: some are narrower,
  and it finds a bus-8 price of 136.2 $/MWh and a firm-3 profit of 8664 $/h beyond the published ranges.
  Local search only shows that a range is at least this wide.
* The experiment "without timescale separation" with best-responding firms (kappa <= 0.12 in the paper)
  is not included: its code was lost and could not be reconstructed exactly. The adaptive-play version
  (k500 / k1 above) is included and reproduces the paper.
