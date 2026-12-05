# Figure 5 — the embedding dimension parameter

Self-contained pipeline for the figure characterizing $K$, laid out like
`table1_quality/`, `table3_runtime/`, and `figure3_temperature/`:
**schema → run → viz**.

Replaces an earlier exploratory version of this figure.

```bash
bash figure5_embeddim/run_all.sh          # everything, from the repo root
```

or step by step:

```bash
python figure5_embeddim/make_schema.py    # records the three K trials
python figure5_embeddim/run.py            # draws and scores (resumable)
python figure5_embeddim/viz.py            # renders figs/
```

## The panes

Three panes, one per $K$ in Table 1's headline set:

| pane | $K$ | draws | what it shows |
|------|-----|-------|----------------|
| 1 | 3  | 20000 | the fidelity/diversity trade-off, as a curve |
| 2 | 10 | 20000 | same curve, at Table 1's headline $K$ |
| 3 | 20 | 20000 | same curve, at the largest $K$ Table 1 reports |

Each pane is an **instance of Figure 3's pane 1**: temperature is swept
log-uniformly across the identical fixed range
($\sigma \in [2^{-7}, 2^{2}]$), with the identical sample count (20000) and
plotting opacity, rendered as the same dense, unmedianed scatter. Only $K$
changes between panes -- everything about how a pane is drawn and rendered is
copied from Figure 3 verbatim. That is deliberate: Figure 3 already answers
"what does sweeping temperature look like"; this figure asks "does that
answer change with $K$," so holding every other choice fixed is what makes
the three panes comparable to each other and to Figure 3's own sweep pane.

Both axes are Table 1's statistics, computed by the same functions, so a
cloud here is on the same scale as a cell there and as Figure 3's:

* **x** — $\|H\|_{G^*}$, the $K$-spectral graph seminorm (sample diversity)
* **y** — $\|\delta\Lambda_3\|$, mean relative error over the first three
  non-trivial eigenvalues (spectral fidelity)

## Why there is no schema-time computation

Figure 3's schema step runs the sampler's own auto temperature selection and
bakes the result in, because that figure has panes at specific, meaningful
temperatures (cold / selected / hot) that the schema needs to resolve before
`run.py` can draw anything. This figure has no such pane: temperature is
swept across the same fixed range everywhere, and only $K$ varies, so
`make_schema.py` here does no computation at all -- it is closer to the
tables' schema writers than to Figure 3's. Titles carry $K$, not $\sigma$,
because $\sigma$ is not the story in this figure; temperature auto-selection
plays no role here at all.

## Choices worth knowing

**Diversity is measured in a fixed reference embedding, not each pane's
own K.** `EVAL_EMBEDDING_K = 10` in `params.py` matches
`table1_quality/params.py`'s `EVAL_EMBEDDING_K` exactly: `run.py` builds a
*separate* `SpectralGraphEmbedding` at that fixed K purely to compute
`||G||_{G*}`, decoupled from the embedding `SpectralGraphSampler.fit` builds
at each pane's own K to actually draw samples. This matters more here than
anywhere else it's reused, because K is the thing being swept: the
K-dimensional spectral embedding is a nested sequence, so a node pair's
squared distance is monotonically non-decreasing in K (each higher K adds
another non-negative term). Measuring diversity in each pane's own K would
silently inflate the seminorm as K grows regardless of whether the sampled
graphs are actually any more diverse -- an artifact big enough to reverse the
figure's trend relative to Table 1's (K=20 at first appeared *more* diverse
than K=3, the opposite of Table 1, until this was caught and fixed).

**Exemplar: `Email`**, the same graph Figure 3 uses. Chosen for continuity
between the two hyperparameter-characterization figures: Email's curve has a
genuine interior minimum rather than a monotone or squeezed one, which is
what makes a curve worth reading in the first place.

**Greyscale by construction**, matching Figure 3. The submission prints
black and white, so nothing is distinguished by hue. Panes are identified
by their $K$ titles alone -- there is no shaded pane here, since every pane
is our sampler (unlike Figure 3, this figure has no $G(n,m)$ reference).

**Axes are shared** across all three panes (`sharex=True, sharey=True`), so
a reader compares the three curves' positions directly rather than eyeballing
differently-scaled plots.

## Scaling up

To add or change $K$ values, edit `K_VALUES` in `params.py`, delete
`experiments/figure5_embeddim/schema.json` **and the affected trial files**,
then re-run. Deleting the schema alone is not enough -- trials resume by
identity (dataset + pane key), not by content.

## Output

| file | description |
|------|-------------|
| `figs/figure5_embeddim.pdf` | vector version, for LaTeX |
| `figs/figure5_embeddim.png` | raster preview |
| `experiments/figure5_embeddim/schema.json` | the three K trials (tracked) |
| `experiments/figure5_embeddim/results.json` | per-pane aggregate (tracked) |
| `experiments/figure5_embeddim/trial_*.json` | per-sample data (untracked) |
