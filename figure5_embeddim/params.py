"""
Configuration for Figure 5: the EMBEDDING DIMENSION parameter (K).

Three panes, one per K in Table 1's headline set (K=3/10/20). Each pane is an
instance of Figure 3's pane 1: a temperature sweep, rendered as a dense
scatter that traces the fidelity/diversity trade-off curve, reusing that
pane's exact sweep range, sample count, and opacity verbatim. Only K changes
from pane to pane -- temperature is swept, not fixed or auto-selected, so
unlike Figure 3 there is no schema-time sampler call and no per-pane sigma to
resolve first.

Shared configuration (datasets, the sweep's temperature floor) comes from
expt_common, so this figure sweeps the same range Figure 3 does, at the three
K's Table 1 reports.
"""

import os

from expt_common.datasets import (          # noqa: F401  (re-exported)
    datasets, graph_stats_json, experiments_root)
from expt_common.sampler_params import (    # noqa: F401  (re-exported)
    normalize_laplacian, scale_by_evals, sel_sigma_lo, sample_seed_base)

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
# Figure parameters                #
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
# Same exemplar as Figure 3, for continuity between the two
# hyperparameter-characterization figures: Email's curve has a genuine
# interior minimum rather than a monotone or squeezed one, which is what
# makes a curve worth reading in the first place.
DATASET_NAME = 'Email'

# Table 1's headline embedding dimensions, in display order.
K_VALUES = [3, 10, 20]

# Sample diversity (this figure's x-axis) is measured against a FIXED
# reference embedding of the exemplar, independent of each pane's own
# sampling K -- matching Table 1's policy exactly (table1_quality/params.py's
# EVAL_EMBEDDING_K, same value). The K-dimensional spectral embedding is a
# nested sequence: each higher K adds non-negative terms
# lambda_i*(phi_i(u)-phi_i(v))^2 on top of the lower ones, so a pair's
# squared distance is monotonically non-decreasing in K. Measuring diversity
# in each pane's OWN K would therefore inflate the seminorm as K grows
# regardless of whether the sampled graphs are actually any more diverse --
# an artifact large enough to flip this figure's trend relative to Table 1's.
EVAL_EMBEDDING_K = 10

# Worker processes for drawing and scoring. Scoring is an eigensolve per
# sample and dominates at this exemplar's size (see figure3_temperature/run.py).
NUM_THREADS = 8

# Seed offset per pane, so no two panes share a draw.
PANE_SEED_STRIDE = 10000

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
# Panes, in display order          #
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
panes = [{'key': f'k{K}', 'K': K} for K in K_VALUES]

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
# Sweep range                      #
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
# Identical to figure3_temperature's sweep pane, reused verbatim rather than
# re-derived per K: SWEEP_SIGMA_LO is the auto-selection grid's floor,
# SWEEP_SIGMA_HI runs two octaves past its ceiling so each curve's approach to
# G(n,m)-like behaviour is visible rather than cut off.
SWEEP_SIGMA_LO = sel_sigma_lo
SWEEP_SIGMA_HI = 2.0 ** 2
SWEEP_NUM_SAMPLES = 20000
SWEEP_SEED = 42


def dataset_file(name=DATASET_NAME):
    """GML path for the configured exemplar."""
    for d in datasets:
        if d['Name'] == name:
            return d['Filename']
    raise KeyError(f'{name!r} is not in expt_common.datasets')


# Output locations.
expt_dir = os.path.join(experiments_root, 'figure5_embeddim')
schema_json = os.path.join(expt_dir, 'schema.json')
results_json = os.path.join(expt_dir, 'results.json')

_HERE = os.path.dirname(os.path.abspath(__file__))
figs_dir = os.path.join(_HERE, 'figs')
figure_stem = 'figure5_embeddim'
