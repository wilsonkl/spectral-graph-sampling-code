"""
Hyperparameters for samplers that BOTH tables instantiate.

Table 1 measures these samplers' output quality and Table 3 their runtime, so
the settings must agree between the two or the tables would describe different
configurations of the same method.
"""

# CELL (NetGAN w/o GAN) training hyperparameters
CELL_H = 100            # low-rank factor dimension
CELL_STEPS = 200        # Adam training step CEILING (see CELL_EO_LIMIT)
CELL_LR = 0.01         # Adam learning rate

# CELL's edge-overlap stopping criterion. CELL does NOT stop on its own: the
# 52% rule the paper reports is an opt-in callback (cell.cell.EdgeOverlapCriterion)
# that the caller must install via Cell(..., callbacks=[...]). Without it,
# training runs the full CELL_STEPS and the model memorizes the exemplar --
# measured at 93-99% edge overlap across all 11 datasets, versus the ~52% the
# paper trains to. CELL_STEPS is therefore a ceiling the criterion normally
# preempts (it fires at step 23-50 on the datasets measured so far), not the
# step count actually taken.
#
# Note that Cell.train() also accepts an `EO_criterion` keyword. It is DEAD --
# never referenced in the method body -- so passing it there silently does
# nothing. The callback is the only working path.
CELL_EO_LIMIT = 0.52          # stop once a sampled graph reaches this overlap
CELL_EO_INVOKE_EVERY = 10     # steps between checks; CELL's own Demo.ipynb default

# The criterion checks every CELL_EO_INVOKE_EVERY steps and stops on the first
# check that crosses, scoring a single sampled graph, so the REALIZED overlap
# overshoots CELL_EO_LIMIT by a dataset-dependent margin (0.53 on Airport, 0.66
# on Girvan at invoke_every=10; a finer cadence recovers most of it, e.g. Girvan
# 0.52 at invoke_every=1). We keep CELL's default cadence rather than tuning it,
# so the reported overlap is what CELL's own defaults produce. Report the
# measured per-dataset overlap (Table 2), not the nominal 52%.


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
# SKSG (Shine & Kempe) parameters  #
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
# Paper-faithful settings. See SKSG_README.md for the vendored-code fixes
# required to make the reference implementation run at all.
SKSG_NUM_OPT_STEPS = 100   # Stiefel-manifold optimization steps
SKSG_OPT_FLAG = 1          # 1 enables the optimization (the paper's method)

# Every dataset runs the paper's full method (optFlag=1). There is deliberately
# no per-dataset override: CV_Ellis_Island is 66.8% edge-dense and its
# degree-preserving rounding LP is genuinely infeasible for most draws at
# optFlag=1 (verified across all three linprog algorithms, and by a
# zero-objective feasibility solve -- the constraint set is empty, not merely
# hard). Running it ablated at optFlag=0 to dodge that would report a different
# algorithm in the same column. The t/f/s status column now makes the failures
# legible, so the honest reading is a high infeasible count rather than a
# quietly substituted variant.

# SKSG is run SINGLE-THREADED everywhere. It has no fit phase to amortize, so a
# parallel column shows nothing the single-thread column does not; the 20-thread
# timing cell is omitted rather than filled (see timing_methods_for).
SKSG_NUM_THREADS = 1

# Sample-level fan-out. SKSG's draws are independent and it has no fit phase to
# share, so splitting them across concurrent MATLAB processes is pure
# scheduling: it changes neither the algorithm nor the reported timing (the
# wrapper sums per-sample generation time, keeping it a serial-equivalent
# single-thread figure). This is what brings the larger datasets inside the
# wall-clock budget; without it only Airport would fit.
SKSG_NUM_PROCS = 50

# Adaptive per-sample deadline. SKSG can enter a NON-TERMINATING state: one
# Airport draw spun at 100% CPU for ~15 h (and, before the leak fix, to 724 GB)
# while its 99 siblings finished. A fixed timeout cannot serve every dataset --
# legitimate per-sample cost runs from ~50 s (Airport) to ~20000 s (Health) --
# so the deadline is derived from each run's own samples: kill at
# MULTIPLIER x the median of the first MIN_SAMPLES to complete, with CEILING as
# an absolute backstop. The multiplier sits far outside the observed legitimate
# spread (widest seen ~6x), so this targets draws that never terminate rather
# than draws that are merely slow. Excluded draws are counted per trial; the
# sampling-bias caveat is recorded in SKSG_README.md.
# Bar of reasonable effort: a flat wall-clock limit per sample. A draw that has
# not produced a graph within this budget is killed and counted as a timeout.
#
# Deliberately a fixed number rather than a per-dataset adaptive rule. The
# adaptive version (kill at k x the running median) was harder to state in the
# paper and gave a different effective limit on every dataset, which makes the
# reported counts incomparable across rows. A single stated bar is trivial to
# describe, bounds the compute exactly (<= NUM_SAMPLES * this, per dataset), and
# lets a reader interpret the status column directly.
#
# The consequence is a real result, not a measurement artefact: SKSG's per-sample
# cost on Health is 3.2-13.5 h (median 5.2 h, measured over 84 samples), so NONE
# of its draws clear a 2 h bar and the Health row reports 100/0/0. That is the
# honest statement -- the method does not produce a sample for that graph within
# reasonable effort.
SKSG_SAMPLE_TIMEOUT_SEC = 2 * 3600

# (An earlier design projected each run's cost from a fitted power law and
# skipped datasets predicted to exceed a compute budget, rendering them '--'.
# The flat effort bar above replaced it: every dataset is attempted, the bar
# bounds the cost directly, and the t/f/s column reports what happened. Nothing


# Shared sampling conventions.
normalize_laplacian = True
scale_by_evals = True
sparse_eig_solver = True
sample_seed_base = 20260713

# Grid temperature selection (ours only). SpectralGraphSampler.set_temperature
# scans a fixed log2(sigma) grid over [sel_sigma_lo, sel_sigma_hi] at
# sel_resolution octaves. There is no optimizer and no surrogate model: it is an
# exhaustive scan of a fixed grid.
#
# Budget split, 2026-08-17. The objective is a SMOOTH, SHARPLY PEAKED function of
# sigma whose Monte-Carlo noise is far smaller than its curvature, so grid
# RESOLUTION buys much more than draws per grid point. Measured by replaying
# allocation policies over per-draw score pools on all 11 datasets, graded on
# held-out draws at the selected sigma:
#
#   15 x 40 = 600 draws (former setting)   geomean regret 1.240x, worst 3.006x
#   29 x 10 = 290 draws (this setting)     geomean regret 1.091x, worst 1.256x
#
# and 290 draws is also faster end-to-end than 600 at BOTH 1 thread (~0.51x) and
# 20 threads (0.58-0.91x across Girvan/Email/Wiki/Health), despite the extra
# per-sigma probs builds. Averaging over grid phase (to remove the luck of where
# each optimum falls relative to a lattice pinned at 2^-7) the old setting scores
# 1.155x rather than 1.240x, so the honest gain is 1.155x -> 1.091x.
sel_sigma_lo = 2 ** -7
sel_sigma_hi = 2 ** 0
sel_n_samples = 10
sel_resolution = 0.25
sel_seed = 0

# There used to be a "warm bias" here: a tol_rel/tol_k tolerance that took the
# warmest sigma within tol = max(tol_rel*V*, tol_k*noise) of the objective
# floor, justified by the objective being flat near its minimum -- which it is
# not. Measured over 8 replicate selections per dataset it moved the choice on
# only 3 of 11 datasets, costing 2.2% fidelity to buy 1.4% diversity, and it
# scattered where argmin did not. It was set to 0 (degenerating to plain
# argmin) and then removed outright from SpectralGraphSampler.set_temperature;
# see git history for the old tol_rel/tol_k API.
