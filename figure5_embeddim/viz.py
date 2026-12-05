#!/usr/bin/env python

"""
Render Figure 5: the effect of the embedding dimension K.

Three panes on shared axes, so a reader compares positions rather than shapes:

    K=3 | K=10 | K=20

    x  K-spectral graph seminorm ||G||_{G*}  (sample diversity, Table 1)
    y  ||dLambda_3||                         (spectral fidelity, Table 1)

Each pane is an instance of Figure 3's pane 1: a temperature sweep across the
same fixed range, rendered as a dense scatter with the same sample count and
opacity. Only K differs between panes, so titles carry K rather than sigma --
temperature is swept identically everywhere and is not the story here.

Both axes are the statistics Table 1 reports, computed by the same functions,
so a cloud here sits on the same scale as a cell there and as Figure 3's own
sweep pane.

GREYSCALE BY CONSTRUCTION, matching Figure 3: the submission prints black and
white, so nothing is distinguished by hue. Panes are identified by their K
titles alone.

Run from repo root, after run.py:
    python figure5_embeddim/viz.py
"""

import os
import sys
import json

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
# Greyscale style (matches Figure 3)
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
MARK_COLOR = '0.15'      # one ink for every mark, on every pane
MARK_SIZE = 9
# Every pane sweeps the same number of draws Figure 3's sweep pane does, so
# it reuses that pane's alpha rather than picking a new one.
SWEEP_ALPHA = 0.05
GRID_COLOR = '0.85'      # hairline, one shade off the surface, solid
SPINE_COLOR = '0.6'


def pane_title(rec):
    """Title carrying the pane's identity: K, the only thing that varies."""
    return r'$K = ' + str(rec['embedding_dimension']) + r'$'


def main():
    if not os.path.isfile(expt.results_json):
        print(f'No results at {expt.results_json}. Run figure5_embeddim/run.py first.')
        return 1
    with open(expt.results_json) as f:
        results = json.load(f)

    order = [p['key'] for p in expt.panes if p['key'] in results]
    if not order:
        print('No panes present in results.')
        return 1

    data = {k: (np.array([s['seminorm'] for s in results[k]['samples']]),
                np.array([s['delta_lambda3'] for s in results[k]['samples']]))
            for k in order}

    meta = results[order[0]]
    n, m = meta['exemplar_num_nodes'], meta['exemplar_num_edges']
    print(f'{expt.DATASET_NAME}: n={n}, m={m}')
    for k in order:
        x, y = data[k]
        print(f'  {k:5s} K={results[k]["embedding_dimension"]:<3d} '
              f'{len(x):5d} samples   median x={np.median(x):7.2f}  '
              f'median y={np.median(y):.4f}')

    fig, axes = plt.subplots(
        1, len(order), figsize=(2.75 * len(order), 3.3),
        sharex=True, sharey=True, constrained_layout=True)
    axes = np.atleast_1d(axes)

    for ax, k in zip(axes, order):
        rec = results[k]
        x, y = data[k]
        ax.scatter(x, y, s=MARK_SIZE, c=MARK_COLOR, alpha=SWEEP_ALPHA,
                   linewidths=0, rasterized=True)

        ax.set_title(pane_title(rec), fontsize=9.5)
        ax.grid(True, color=GRID_COLOR, linewidth=0.6, linestyle='-')
        ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        for side in ('left', 'bottom'):
            ax.spines[side].set_color(SPINE_COLOR)
            ax.spines[side].set_linewidth(0.8)
        ax.tick_params(labelsize=8, color=SPINE_COLOR)
        if ax is not axes[0]:
            ax.tick_params(labelleft=False)

    axes[0].set_ylabel(r'$\|\delta\Lambda_3\|$ (spectral fidelity)', fontsize=10)
    # One shared x label rather than the same text repeated under every pane.
    fig.supxlabel(r'$\|G\|_{G^*}$   (sample diversity)', fontsize=10)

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
