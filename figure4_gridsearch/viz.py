#!/usr/bin/env python

"""
Render Figure 4: the grid-search temperature selection process, Email
exemplar, K=10.

One panel: the sampled objective curve (mean_rel_err_first_k, i.e.
||dLambda_3||) against sigma on a log2 axis, with its +/-1 std-error band
and the selected sigma* the sampler's own set_temperature returns (plain
argmin over the grid -- no warm-temperature bias) under expt_common's
official search knobs.

Extracted from an earlier exploratory script that drew one such pane per
embedding dimension K and additionally marked
the empirical floor V* and compares a tolerance-based selection rule
(since removed from SpectralGraphSampler) against a hypothetical one. This
figure keeps only K=10 and drops the floor marker: since selection IS the
argmin, the caption states what is being selected, so the panel need only
show where.

GREYSCALE BY CONSTRUCTION, matching Figures 2 and 3: the submission prints
black and white, so the curve, band, and selected-sigma line are
distinguished by grey level and linestyle, not by hue.

Run from repo root, after run.py:
    python figure4_gridsearch/viz.py
"""

import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import params as expt

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
# Greyscale style                  #
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
CURVE_COLOR = '0.15'      # sampled-objective line and markers
BAND_COLOR = '0.15'       # +/-1 std-err band, same ink as the line
BAND_ALPHA = 0.20
SEL_COLOR = '0.0'         # selected sigma*
GRID_COLOR = '0.85'
SPINE_COLOR = '0.6'


def main():
    if not os.path.isfile(expt.results_json):
        print(f'No results at {expt.results_json}. Run figure4_gridsearch/run.py first.')
        return 1
    with open(expt.results_json) as f:
        results = json.load(f)

    rec = results.get(expt.METHOD_KEY)
    if rec is None:
        print(f'No {expt.METHOD_KEY!r} pane in {expt.results_json}.')
        return 1

    log2_grid = np.asarray(rec['log2_grid'])
    sigmas = 2.0 ** log2_grid
    obj = np.asarray(rec['objective_curve'])
    noise = np.asarray(rec['noise'])
    si = rec['sel_idx']
    n, m = rec['exemplar_num_nodes'], rec['exemplar_num_edges']

    print(f'{expt.DATASET_NAME}: n={n}, m={m}, K={rec["embedding_dimension"]}, '
          f'FIRST_K={rec["first_k"]}')
    print(f'argmin selection, {rec["sel_n_samples"]} draws/grid point, '
          f'{rec["sel_resolution"]} oct spacing')
    print(f'  selected 2^{log2_grid[si]:.2f}  (sigma_opt={rec["sigma_opt"]:.6g})')

    fig, ax = plt.subplots(figsize=(5.5, 4.0), constrained_layout=True)

    ax.fill_between(sigmas, obj - noise, obj + noise, color=BAND_COLOR,
                    alpha=BAND_ALPHA, linewidth=0, label=r'$\pm 1$ std-err')
    ax.plot(sigmas, obj, marker='o', ms=4, lw=1.3, color=CURVE_COLOR,
            label='sampled objective')

    ax.axvline(sigmas[si], color=SEL_COLOR, ls='--', lw=1.4,
              label=r'selected $\sigma^*$')

    ax.set_xscale('log', base=2)
    lo = float(np.min(obj - noise))
    hi = float(np.max(obj + noise))
    pad = 0.08 * (hi - lo) if hi > lo else 0.1
    ax.set_ylim(lo - pad, hi + pad)

    ax.set_xlabel(r'$\sigma$')
    ax.set_ylabel(r'$\|\delta\Lambda_3\|$ (spectral fidelity)')
    ax.grid(True, color=GRID_COLOR, linewidth=0.6, linestyle='-')
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(SPINE_COLOR)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(color=SPINE_COLOR)
    ax.legend(fontsize=8.5, frameon=False)

    os.makedirs(expt.figs_dir, exist_ok=True)
    written = []
    for ext in ('pdf', 'png'):
        path = os.path.join(expt.figs_dir, f'{expt.figure_stem}.{ext}')
        fig.savefig(path, dpi=200, bbox_inches='tight')
        written.append(path)
    plt.close(fig)
    for p in written:
        print(f'Saved {p}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
