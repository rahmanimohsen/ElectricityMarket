Code for "Who Pays for Congestion? Enforcement Rules and the Selection of Equilibria
in Network-Constrained Cournot Electricity Markets"

***** The files have been Cleaned up, comment, and organized helping AI (Claude). *****
***** This README file is also built helping AI (Claude). *****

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
Each scenario is set by environment variables: none = base case; RATE_SCALE=0.8 = ratings 20% lower;
DEMAND=equal = demand split equally; NOPMIN=1 = negative prices allowed. Run the same scenario through all three steps.
    python gne_ranges.py                         stage 1: multi-start search, all outcomes   ~50 min on 2 cores*
    python gne_stage2.py                         stage 2: restart from all stage-1 points    ~30 min*
    python summary.py                            verified ranges (the numbers in the paper)  ~2 min
    python gne_points.py                         Table VI: GNE A, B, C and their line prices (base case only)
    python verify_gne.py                         gain from deviating at every base-case point
    for c in 1.0 1.25 1.5 2.0 3.0; do for k in W prof2; do for s in -1 1; do python enforce_job.py $c $k $s; done; done; done
    python fig_enforce.py                        Fig. 5 (after the base case and the loop above)
  * Each outcome can run as its own job, e.g. python gne_ranges.py W, two at a time on two cores.
    QUICK=1 python gne_ranges.py uses fewer starts (about 15 min); its ranges can be narrower.
  Expected base case: welfare 63878-65293, consumer surplus 34534-38769, firm profits 3819-9454,
  7316-11932, 8404-12223 $/h, bus-8 price 121.2-136.2 $/MWh.

FILES
    case30.m        IEEE 30-bus network (MATPOWER)
    model30.py      30-bus market: network, firms, demand, potential, outcomes (imported by the others)
    common.py       equilibria under firm-specific prices, a common price, or a penalty (imported)
    ranges.py       building blocks of the GNE-set search (imported)
    other files     one result each, as listed above; each file's first lines say what it does

NOTES
* Adaptive play uses seeds 0..39, so its results are identical on every run.
* gne_ranges.py and gne_stage2.py replace the original search code, which was lost. The ranges in the
  revised paper (December 2026) are those printed by summary.py: only points where no firm can gain more
  than 0.05 $/h by deviating are counted. Local search only shows that a range is at least this wide.
* The experiment "without timescale separation" with best-responding firms (kappa <= 0.12 in the paper)
  is not included: its code was lost and could not be reconstructed exactly. The adaptive-play version
  (k500 / k1 above) is included and reproduces the paper.
