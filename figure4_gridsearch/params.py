"""
Configuration for Figure 4: the grid-search temperature selection process,
Email exemplar.

Extracted from an earlier exploratory script that rendered one pane per
embedding dimension K on CV_Ellis_Island. This
figure keeps only K=10 -- matching Figure 2, Figure 3, and Table 1's headline
column -- and reruns the search on Email through the shared expt_common
infrastructure, so it is drawn at the same sampler settings as the rest of
the manuscript.

Shared configuration (datasets, sampler hyperparameters) comes from
expt_common, so this figure's grid range, resolution, and draws-per-point
cannot drift from what the tables actually use.
"""

import os

from expt_common.datasets import (          # noqa: F401  (re-exported)
    datasets, graph_stats_json, experiments_root)
from expt_common.sampler_params import (    # noqa: F401  (re-exported)
    sample_seed_base,
    sel_sigma_lo, sel_sigma_hi, sel_n_samples, sel_resolution, sel_seed)

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
# Figure parameters                #
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
# Email: same exemplar Figures 2 and 3 use, for the same reason -- a
# real-world graph from Table 1 (n=1133, m=5451) whose auto-selected sigma
# sits in the interior of the search grid rather than pinned to an endpoint.
DATASET_NAME = 'Email'

K = 10                  # embedding dimension, matching Table 1's headline column

METHOD_KEY = 'grid'     # results.json key and trial-file slug (one pane)

# Target the mean relative error over the first FIRST_K non-trivial
# eigenvalues (||dLambda_3||), matching table1_quality/run.py's
# mean_rel_err_first_k -- the actual objective the tables' sigma_opt is
# selected against, not the coarser all-K 'mean_rel_err' string metric.
FIRST_K = 3

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
# Grid-search knobs                #
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
# Every knob below is re-exported from expt_common.sampler_params (not
# restated), so this figure's search cannot silently diverge from the one the
# tables run: sel_sigma_lo, sel_sigma_hi, sel_n_samples, sel_resolution,
# sel_seed.


def dataset_file(name=DATASET_NAME):
    """GML path for the configured exemplar."""
    for d in datasets:
        if d['Name'] == name:
            return d['Filename']
    raise KeyError(f'{name!r} is not in expt_common.datasets')


# Output locations.
expt_dir = os.path.join(experiments_root, 'figure4_gridsearch')
schema_json = os.path.join(expt_dir, 'schema.json')
results_json = os.path.join(expt_dir, 'results.json')

_HERE = os.path.dirname(os.path.abspath(__file__))
figs_dir = os.path.join(_HERE, 'figs')
figure_stem = 'figure4_gridsearch'
