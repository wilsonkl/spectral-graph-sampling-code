# Table 2: edge overlap with the exemplar

**This directory has no independent experiment.** Table 2 reuses Table 1's
runs (`table1_quality/`): its per-sample scoring (`table1_quality/run.py`'s
`_score_H`) already computes `edge_overlap` -- the fraction of the
exemplar's edges also present in the sample -- for every drawn sample, for
every method, as a cheap byproduct of the symmetric-difference computation
Table 1 needs anyway for `||G||_{G^*}`. `_compute` aggregates it into
`edge_overlap_mean`/`edge_overlap_std` per (dataset, method) cell, alongside
Table 1's existing `delta_lambda3_mean`/`seminorm_mean`, and it rides along
in `table1_quality/results.json` (git-tracked, like the rest of that file).

This directory just reduces those already-computed cells into a table and
renders it as LaTeX. No sampling happens here.

## Why this table exists

The manuscript claims CELL's internal optimization
drives samples to ~52% edge overlap with the exemplar, and contrasts that
with our method's lack of any such constraint. This table quantifies that
claim per-dataset, instead of leaving it as a single aggregate number in
prose.

## Scope: Ours + CELL only

Only `ours_k3`/`ours_k10`/`ours_k20` and `netgan` (CELL) columns are
reported -- **not** SKSG or SGF:

- SKSG is excluded because a rerun to backfill `edge_overlap` on its trials
  would cost far more compute (see Table 1's discussion of
  SKSG's heavy-tailed runtimes and 2-hour-per-sample effort bar) than the
  comparison is worth: the point of this table is the CELL-vs-ours contrast,
  not a fourth method's edge overlap.
- SGF is excluded for the same reason -- it isn't part of the comparison
  this table is making.

Because `_score_H` computes `edge_overlap` for every kind unconditionally,
SKSG's and SGF's trial outputs (if ever rerun for another reason) would also
pick up the field -- this directory would just need `_INCLUDED_KINDS` in
`reduce.py` widened to surface them, no `table1_quality/run.py` change
needed.

## Regenerating

Table 1's `ours_k3`/`ours_k10`/`ours_k20` and `netgan` trial outputs predate
the `edge_overlap` field, so they must be regenerated once before this table
has real data (SKSG/SGF trial files are untouched and skipped -- Table 1's
`run.py` is resumable):

```bash
# on the compute server, from the repo root:
rm -f experiments/table1_quality/trial_*__ours_k*_output.json
rm -f experiments/table1_quality/trial_*__netgan_output.json
python table1_quality/run.py        # resumable; only redoes the cleared trials
```

Sync `experiments/table1_quality/results.json` back to the local checkout
(it's git-tracked, like Table 1's), then:

```bash
python table2_overlap/reduce.py     # results.json -> data/edge_overlap.csv
python table2_overlap/make_table.py # data/edge_overlap.csv -> tex/table_edge_overlap.tex
```

or all at once with `bash table2_overlap/run_all.sh`.

## Manuscript integration

Not done here (see repo convention: manuscript edits are made by hand,
separately) -- see the punch list handed back alongside this directory.
