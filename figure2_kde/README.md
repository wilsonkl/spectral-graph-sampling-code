# Figure 2 — eigenvalue KDE, Email exemplar

Self-contained pipeline for the figure demonstrating that our sampling method
approximately preserves spectral fidelity, laid out like `table1_quality/`,
`table3_runtime/`, and `figure3_temperature/`: **schema → run → viz**.

Extracted from an earlier exploratory script that rendered this same panel for all 14 non-synthetic, non-CV exemplars in `graphFiles/`. This
figure keeps only **Email** -- the exemplar chosen as the manuscript's
headline example -- and reruns it through the shared `expt_common`
infrastructure so it is drawn at the same sampler settings as the tables and
Figure 3, rather than the ad hoc settings that script used.

```bash
bash figure2_kde/run_all.sh          # everything, from the repo root
```

or step by step:

```bash
python figure2_kde/make_schema.py    # picks sigma, records the trial
python figure2_kde/run.py            # draws and scores (resumable)
python figure2_kde/viz.py            # renders figs/
```

## What it shows

A single panel overlaying KDEs of the first three non-trivial eigenvalues
(`lambda_2`, `lambda_3`, `lambda_4`) of the normalized Laplacian, computed
over 1000 WRS (systematic PPS) draws from `SpectralGraphSampler` at Email's
auto-selected temperature and `K=10`. Each curve is compared against the
corresponding exemplar eigenvalue, marked with a dotted vertical line -- the
figure's whole argument is that the sampled distributions sit tightly around
those lines.

**Why Email.** Same reasoning as Figure 3: it is a real-world graph from
Table 1 (n=1133, m=5451) whose auto-selected sigma sits in the interior of
the search grid rather than pinned to an endpoint, so the sampler is neither
trivially cold nor washed out towards `G(n,m)`.

**Greyscale by construction**, matching Figure 3's convention for a
black-and-white submission. The three curves already carried redundant
color + linestyle coding in that earlier script; here that
becomes grey-level + linestyle instead, so nothing that distinguished the
curves is lost.

## Why the schema step exists

Same reason as Figure 3: `make_schema.py` runs the sampler's own auto
temperature selection and bakes the result into `schema.json`, so the file
states in plain numbers what sigma the figure was drawn at, and `run.py` has
no choices left to make.

## Output

| file | description |
|------|-------------|
| `figs/figure2_kde.pdf` | vector version, for LaTeX |
| `figs/figure2_kde.png` | raster preview |
| `experiments/figure2_kde/schema.json` | the trial, with resolved $\sigma$ (tracked) |
| `experiments/figure2_kde/results.json` | the pane's aggregate (tracked) |
| `experiments/figure2_kde/trial_*.json` | per-sample data (untracked) |
