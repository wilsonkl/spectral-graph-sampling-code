# Figure 4 — the grid-search temperature selection process

Self-contained pipeline for the figure showing HOW the sampler's
auto-temperature selection works, laid out like `figure2_kde/` and
`figure3_temperature/`: **schema → run → viz**.

Extracted from an earlier exploratory script that drew one such pane per
embedding dimension K on `CV_Ellis_Island`. This figure
keeps only **K=10** -- matching Figure 2, Figure 3, and Table 1's headline
column -- and runs the search on **Email** through the shared `expt_common`
infrastructure, so it is drawn at the same sampler settings as the rest of
the manuscript.

```bash
bash figure4_gridsearch/run_all.sh          # everything, from the repo root
```

or step by step:

```bash
python figure4_gridsearch/make_schema.py    # records the search config
python figure4_gridsearch/run.py            # runs the grid search (resumable)
python figure4_gridsearch/viz.py            # renders figs/
```

## What it shows

`SpectralGraphSampler.set_temperature` scans a fixed log2(sigma) grid over
`[sel_sigma_lo, sel_sigma_hi]` at `sel_resolution` octaves,
`sel_n_samples` draws per grid point, and selects the sigma with the lowest
mean objective -- plain argmin, no warm-temperature bias. There is no
optimizer and no surrogate model -- it is an exhaustive scan of a fixed grid.

The single panel shows that scan for Email at K=10: the sampled objective
curve with its ±1 std-error band and the selected sigma*. All knobs -- grid
range, resolution, and draws per point -- come from
`expt_common.sampler_params` (re-exported by `params.py`), the same values
the tables and Figures 2-3 use, rather than being restated or hand-tuned
for this figure.

**No tolerance is drawn.** An earlier version of `set_temperature` took the
warmest sigma within a tolerance of the objective floor
(`tol_rel`/`tol_k`); that behavior was disabled (both set to `0.0`, which
degenerates to the argmin) and then removed from the sampler's API
outright. Unlike that earlier script, which overlaid a hypothetical
tolerance window for comparison, this figure has nothing of that kind left
to draw -- selection just is the argmin.

**The objective is `mean_rel_err_first_k`** -- mean relative error over the
first `FIRST_K=3` non-trivial eigenvalues (`||dLambda_3||`) -- matching
`table1_quality/run.py`'s temperature-selection objective, not the coarser
all-K `mean_rel_err` string metric `characterize_dim` uses. This is the
objective that actually selects `sigma_opt` for the reported tables.

**Why Email, K=10.** Same reasoning as Figures 2 and 3: Email is a
real-world graph from Table 1 (n=1133, m=5451), and K=10 is Table 1's
headline embedding dimension. Restricting to one K (rather than
`characterize_dim`'s four-pane sweep) keeps this figure directly comparable
to the other Email/K=10 figures instead of raising a separate question about
how K affects the search.

**Greyscale by construction**, matching Figures 2 and 3's convention for a
black-and-white submission.

## Why the schema step is thin here

Figures 2 and 3's `make_schema.py` runs the selection cheaply up front and
bakes the resolved sigma into the schema, so their `run.py` (which does the
expensive part -- hundreds of scored draws) has no choices left to make.
Here the grid search itself *is* the expensive part and the figure's whole
subject, so there is nothing to precompute: `make_schema.py` just records
the dataset, K, and the `expt_common` search knobs, and `run.py` runs
`SpectralGraphSampler.fit(..., temperature='auto', ...)` once and keeps the
full objective curve `set_temperature` produces (log2 grid, per-point mean
and std-error, selected index) rather than only the resolved sigma.

## Output

| file | description |
|------|-------------|
| `figs/figure4_gridsearch.pdf` | vector version, for LaTeX |
| `figs/figure4_gridsearch.png` | raster preview |
| `experiments/figure4_gridsearch/schema.json` | the trial config (tracked) |
| `experiments/figure4_gridsearch/results.json` | the pane's objective curve (tracked) |
| `experiments/figure4_gridsearch/trial_*.json` | per-trial data (untracked) |
