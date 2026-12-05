"""
Configuration for Figure 2: eigenvalue KDE, Email exemplar.

Extracted from an earlier exploratory script that rendered this panel for
all 14 non-synthetic, non-CV exemplars. This figure keeps only Email -- the
one the manuscript actually uses as its "does our sampler preserve the
spectrum" example -- laid out schema -> run -> viz -> deploy like
figure3_temperature/, table1_quality/, and table3_runtime/.

Shared configuration (datasets, sampler hyperparameters) comes from
expt_common, so this figure is drawn at the same settings the tables and
Figure 3 are.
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
# Email: same exemplar Figure 3 uses, for the same reason -- a real-world
# graph from Table 1 (n=1133, m=5451) whose auto-selected sigma sits in the
# interior of the search grid rather than pinned to an endpoint.
DATASET_NAME = 'Email'

K = 10                  # embedding dimension, matching Table 1's headline column
NUM_SAMPLES = 1000      # WRS draws whose eigenvalues the KDE is built from

METHOD_KEY = 'wrs'      # results.json key and trial-file slug (one pane)


def dataset_file(name=DATASET_NAME):
    """GML path for the configured exemplar."""
    for d in datasets:
        if d['Name'] == name:
            return d['Filename']
    raise KeyError(f'{name!r} is not in expt_common.datasets')


# Output locations.
expt_dir = os.path.join(experiments_root, 'figure2_kde')
schema_json = os.path.join(expt_dir, 'schema.json')
results_json = os.path.join(expt_dir, 'results.json')

_HERE = os.path.dirname(os.path.abspath(__file__))
figs_dir = os.path.join(_HERE, 'figs')
figure_stem = 'figure2_kde'
