# Figure 3 — the temperature parameter

Self-contained pipeline for the figure characterizing $\sigma$, laid out like
`table1_quality/` and `table3_runtime/`: **schema → run → viz**.

Replaces an earlier exploratory version of this figure.

```bash
bash figure3_temperature/run_all.sh          # everything, from the repo root
```

or step by step:

```bash
python figure3_temperature/make_schema.py    # picks sigma, records every pane
python figure3_temperature/run.py            # draws and scores (resumable)
python figure3_temperature/viz.py            # renders figs/
```

## The panes

| pane | $\sigma$ | draws | what it shows |
|------|----------|-------|---------------|
| 1 | swept over $[2^{-7}, 2^{2}]$ | 4000 | the fidelity/diversity trade-off, as a curve |
| 2 | $2^{-7}$ — coldest searched | 100 | one end of the range the selector considers |
| 3 | $2^{-5}$ — **selected** | 100 | where auto temperature selection lands |
| 4 | $2^{0}$ — hottest searched | 100 | the other end; already close to $G(n,m)$ |
| 5 | — | 100 | $G(n,m)$: structureless graphs, same $n$ and $m$ |

The sweep runs **hotter than the selector searches** (to $2^{2}$, past
`sel_sigma_hi`). That is deliberate: it puts the curve's approach to $G(n,m)$ on
the page rather than leaving it to be inferred from the last pane. Its upper tail
asymptotes at $\|\delta\Lambda_3\| \approx 1.93$, which is exactly $G(n,m)$'s
value — by $\sigma = 2^{0}$ the sampler has already lost the exemplar's spectrum
entirely.

Both axes are Table 1's statistics, computed by the same functions, so a cloud
here is on the same scale as a cell there:

* **x** — $\|H\|_{G^*}$, the K-spectral graph seminorm (sample diversity)
* **y** — $\|\delta\Lambda_3\|$, mean relative error over the first three
  non-trivial eigenvalues (spectral fidelity)

## Why the schema step exists

`make_schema.py` does a little computation, unlike the tables' schema writers: it
runs the sampler's own auto temperature selection and **bakes the result into
`schema.json`**, along with the cold/hot temperatures resolved from the grid.
Afterwards the schema states in plain numbers exactly what each pane was drawn
at, and `run.py` has no choices left to make. Re-reading it later answers "what
was this figure actually showing?" without re-running anything.

The middle pane is therefore never a hand-tuned constant — it is whatever the
method chooses for this exemplar, so the figure and the method cannot drift
apart. (On `CV_Ellis_Island` at $K=10$ that is $2^{-6}$, matching the
`sigma_opt` Table 1 records for the same exemplar.)

## Choices worth knowing

**Exemplar: `Email`** ($n=1133$, $m=5451$), a real-world graph from Table 1.
Chosen over the smaller `CV_Ellis_Island` because its selected $\sigma$ sits in
the **interior** of the search grid — $2^{-5}$ of a $2^{-7}\ldots2^{0}$ range,
two octaves above the floor — rather than one step off it. On an exemplar whose
selection is already near the floor, the cold and selected panes nearly coincide
and hide the comparison the figure exists to make. Email also produces a curve
with a genuine minimum rather than a monotone one. It is bigger and slower
(~3 minutes for the whole figure) but the panes separate.

**Greyscale by construction.** The submission prints black and white, so nothing
is distinguished by hue. Panes are identified by their titles, and the $G(n,m)$
pane carries a light grey background as a second, non-colour cue that it is not
our sampler.

Every mark is the same ink, and lightness is spent on **alpha** rather than on
encoding $\sigma$: at a thousand overlapping draws, transparency is what makes
the density of the curve readable. A grey ramp keyed to $\sigma$ was tried first
and spent the same perceptual channel on information the axes already carry —
the sweep's ordering is legible from its shape, cold at the low-diversity end.

**Cold and hot are the grid endpoints**, not a fixed offset from the selected
$\sigma$. A symmetric $\pm 2$ octave bracket was tried first and was worse: it is
dataset dependent, it put the cold pane outside the range the selector actually
searched, and on this exemplar it spanned too little of the temperature axis for
the diversity trade-off to be visible at all.

**The sampler path is the shared one.** Draws come from
`SpectralGraphSampler.sample_edges` — the same path Table 2 times and Table 1
scores. The $G(n,m)$ pane is scored by the identical code against the identical
exemplar embedding, so the only difference between it and the others is where the
graphs came from.

**Parallelism sits outside the sampler here.** Scoring is an eigensolve per
sample and dominates at this size, so `run.py` farms out one sample per task
across `NUM_THREADS` workers and switches the sampler's own pool off inside
them. Parallelising the draws alone — all `sample_edges` can do — would have
left most of the work serial, and the swept pane could not use it at all, since
every draw there is at its own $\sigma$. The fitted embedding and the $n\times n$
squared-distance matrix are shared by fork rather than pickled per task.

## Scaling up

`NUM_SAMPLES` in `params.py` is the draws per fixed-sigma pane (100);
`SWEEP_NUM_SAMPLES` is the swept pane's (1000, since it carries the curve).

To change either: raise the number, delete
`experiments/figure3_temperature/schema.json` **and the affected trial files**,
then re-run. Deleting the schema alone is not enough — trials resume by identity
(dataset + pane), not by content, so an existing trial file would be reused with
its old draw count and the figure would silently disagree with the schema. Only
the panes whose spec actually changed need deleting; the rest are reused.

## Output

| file | description |
|------|-------------|
| `figs/figure3_temperature.pdf` | vector version, for LaTeX |
| `figs/figure3_temperature.png` | raster preview |
| `experiments/figure3_temperature/schema.json` | the panes, with resolved $\sigma$ (tracked) |
| `experiments/figure3_temperature/results.json` | per-pane aggregate (tracked) |
| `experiments/figure3_temperature/trial_*.json` | per-sample data (untracked) |
