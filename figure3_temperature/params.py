"""
Configuration for Figure 3: the TEMPERATURE parameter.

One pane per sampling condition. Three of them draw from SpectralGraphSampler at
a cold / selected / hot temperature; the fourth draws G(n,m) as a reference for
what "no spectral structure" looks like on the same axes.

The middle temperature is not a hand-picked constant: it is whatever the
sampler's own auto-selection returns for this exemplar, recorded into the schema
by make_schema.py so the figure and the method cannot drift apart. The cold and
hot panes are placed a fixed number of octaves either side of it.

Shared configuration (datasets, sampler hyperparameters) comes from expt_common,
so this figure is drawn at the same settings the tables are computed at.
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
# Email: real-world graph from Table 1 (n=1133, m=5451). Chosen over the smaller
# CV_Ellis_Island because its selected sigma sits in the INTERIOR of the search
# grid (2^-5 of a 2^-7..2^0 range) rather than one step off the floor. That
# matters for this figure specifically: the cold pane is the coldest sigma the
# selector considers, and on an exemplar whose selection is already near the
# floor the two leftmost panes nearly coincide, which hides the very comparison
# the figure exists to make. Bigger and slower, but the panes separate.
DATASET_NAME = 'Email'

K = 10                  # embedding dimension, matching Table 1's headline column
NUM_SAMPLES = 100       # draws per fixed-sigma pane

# Worker processes for drawing and scoring. Scoring is an eigensolve per sample,
# so it dominates on an exemplar this size and is worth spreading even though
# the draws alone would not be.
NUM_THREADS = 8

# Seed offset per pane, so no two panes share a draw.
PANE_SEED_STRIDE = 10000

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
# Panes, in display order          #
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
#   key    - results.json key and trial-file slug
#   kind   - 'sweep' varies sigma per draw; 'ours' holds it fixed;
#            'gnm' ignores it and draws G(n,m)
#   sigma  - 'grid_range' / 'grid_lo' / 'selected' / 'grid_hi', resolved by
#            make_schema.py against the selection grid and its outcome
#   shaded - grey pane background, marking a pane that is NOT our sampler
#
# Pane 1 sweeps sigma across the grid, one draw per sigma, and is what shows the
# fidelity/diversity trade-off as a CURVE. The three fixed-sigma panes are points
# on that curve: the two ends of the range the selector searched, and the sigma
# it chose. Reading left to right, the reader sees the shape, then where the
# method lands on it, then what structureless graphs look like on the same axes.
#
# Cold and hot are the grid ENDPOINTS rather than a fixed offset from the chosen
# sigma. A symmetric octave offset was tried first and was worse: dataset
# dependent, it put the cold pane outside the searched range entirely, and on
# this exemplar it spanned too little of the temperature axis for the diversity
# trade-off to show up at all.
panes = [
    {'key': 'sweep', 'kind': 'sweep', 'sigma': 'grid_range', 'shaded': False},
    {'key': 'cold', 'kind': 'ours', 'sigma': 'grid_lo', 'shaded': False},
    {'key': 'auto', 'kind': 'ours', 'sigma': 'selected', 'shaded': False},
    {'key': 'hot', 'kind': 'ours', 'sigma': 'grid_hi', 'shaded': False},
    {'key': 'gnm', 'kind': 'gnm', 'sigma': None, 'shaded': True},
]

# The sweep pane carries the curve, so it needs enough points to render one --
# far more than a single-sigma cloud does.
SWEEP_NUM_SAMPLES = 20000
SWEEP_SEED = 42

# The sweep deliberately runs HOTTER than the selector searches. The grid stops
# at sel_sigma_hi, but the interesting behaviour past it is the curve flattening
# out towards G(n,m): carrying the sweep to 2^2 shows that approach instead of
# leaving it to be inferred from the last pane.
SWEEP_SIGMA_LO = sel_sigma_lo
SWEEP_SIGMA_HI = 2.0 ** 2


def dataset_file(name=DATASET_NAME):
    """GML path for the configured exemplar."""
    for d in datasets:
        if d['Name'] == name:
            return d['Filename']
    raise KeyError(f'{name!r} is not in expt_common.datasets')


# Output locations.
expt_dir = os.path.join(experiments_root, 'figure3_temperature')
schema_json = os.path.join(expt_dir, 'schema.json')
results_json = os.path.join(expt_dir, 'results.json')

_HERE = os.path.dirname(os.path.abspath(__file__))
figs_dir = os.path.join(_HERE, 'figs')
figure_stem = 'figure3_temperature'
