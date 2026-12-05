"""
Configuration for Table 1: sample QUALITY.

One cell per (dataset, method): spectral fidelity ||dLambda_3|| and sample
diversity ||G||_{G*}, averaged over NUM_SAMPLES draws. Shared configuration
(datasets, sampler hyperparameters) comes from expt_common; everything here is
specific to this table.
"""

import os

from expt_common.datasets import (          # noqa: F401  (re-exported)
    datasets, dataset_groupings, graph_stats_json, experiments_root)
from expt_common.sampler_params import (    # noqa: F401  (re-exported)
    CELL_H, CELL_STEPS, CELL_LR, CELL_EO_LIMIT, CELL_EO_INVOKE_EVERY,
    SKSG_NUM_OPT_STEPS, SKSG_OPT_FLAG, SKSG_NUM_THREADS, SKSG_NUM_PROCS,
    SKSG_SAMPLE_TIMEOUT_SEC,
    normalize_laplacian, scale_by_evals, sparse_eig_solver, sample_seed_base,
    sel_sigma_lo, sel_sigma_hi, sel_n_samples, sel_resolution, sel_seed)

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
# Method columns                   #
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
# Single source of truth for the comparison methods. Each dict describes one
# column pair (spectral fidelity + sample diversity) in the results table and
# tells the schema writer / runner how to produce that column's samples:
#
#   column   - display label used in the LaTeX header
#   key      - short slug used as the results.json / schema key
#   kind     - which sampler produces the samples ('ours', 'sgf', ...)
#   cite     - bibtex key (rendered as \cite{...} in the header)
#   runnable - True if a sampler is implemented; False columns are left blank
#              in the table until their sampler exists
#
# kind-specific parameters:
#   'ours'   embedding_dimension - the sampling K (temperature is grid-selected)
#   'sgf'    sgf_level           - eigenvalues preserved; alpha = sgf_level / n
#            (uses the K=10 evaluation convention, so SGF is a single,
#             K-agnostic column)
#   'sksg'   no per-method params; see SKSG_* constants below
method_groups = [
    [  # prior work
        {'column': 'SKSG', 'key': 'shine_kempe',
         'kind': 'sksg', 'cite': 'shine_generative_2019',
         'runnable': True},
        {'column': 'SGF', 'key': 'sgf',
         'kind': 'sgf', 'cite': 'baldesi_forge_2018',
         'sgf_level': 10, 'runnable': True},
        {'column': 'CELL', 'key': 'netgan',
         'kind': 'netgan', 'cite': 'rendsburg_netgan_2020',
         'runnable': True},
    ],
    [  # ours, at three sampling dimensions
        {'column': 'Ours, K=3', 'key': 'ours_k3',
         'kind': 'ours', 'embedding_dimension': 3, 'runnable': True},
        {'column': 'Ours, K=10', 'key': 'ours_k10',
         'kind': 'ours', 'embedding_dimension': 10, 'runnable': True},
        {'column': 'Ours, K=20', 'key': 'ours_k20',
         'kind': 'ours', 'embedding_dimension': 20, 'runnable': True},
    ],
]
methods = [m for group in method_groups for m in group]

# Derived view used by the table header. (method_names and num_methods were
# dropped here: they had no references left after the header was rewritten.)
cites = {m['column']: m['cite'] for m in methods if 'cite' in m}

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
# Sampling / scoring conventions   #
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
# Spectral fidelity is the mean relative error over the first FIRST_K non-trivial
# Laplacian eigenvalues (||dLambda_3|| in the manuscript). Sample diversity is
# the K-spectral graph seminorm ||G||_{G*}, always computed from a fixed
# EVAL_EMBEDDING_K embedding of the exemplar, independent of the sampling K
# (see the paper's results section).
FIRST_K = 3                # ||dLambda_3||
EVAL_EMBEDDING_K = 10      # fixed K for the seminorm ||G||_{G*}
NUM_SAMPLES = 100          # samples averaged per (dataset, method) cell


# Output locations for this table's experiment.
expt_dir = os.path.join(experiments_root, 'table1_quality')
schema_json = os.path.join(expt_dir, 'schema.json')
results_json = os.path.join(expt_dir, 'results.json')
