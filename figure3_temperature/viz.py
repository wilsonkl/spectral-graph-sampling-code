#!/usr/bin/env python

"""
Render Figure 3: the effect of the temperature parameter.

Five panes on shared axes, so a reader compares positions rather than shapes:

    sigma sweep | cold | selected | hot | G(n,m)

    x  K-spectral graph seminorm ||G||_{G*}  (sample diversity, Table 1)
    y  ||dLambda_3||                         (spectral fidelity, Table 1)

Both axes are the statistics Table 1 reports, computed by the same functions, so
a cloud here sits on the same scale as a cell there.

Pane 1 carries the trade-off as a CURVE -- one draw per sigma across the range
the selector searches. The next three are points on that curve: the two ends of
that range and the sigma the method chose. The last shows what structureless
graphs look like on the same axes, which is where the curve is heading as sigma
grows.

GREYSCALE BY CONSTRUCTION. The submission prints black and white, so nothing is
distinguished by hue. Panes are identified by their titles, and the G(n,m) pane
-- the one that is not our sampler -- carries a light grey background as a
second, non-colour cue.

Every mark is the same ink. Lightness is spent on ALPHA rather than on encoding
sigma: at a thousand overlapping draws, transparency is what makes the density
of the curve readable, and the sweep's ordering is already legible from its
shape (cold at the low-diversity end, hot at the high). A grey ramp keyed to
sigma was tried and spent the same perceptual channel on information the axes
already carry.

Run from repo root, after run.py:
    python figure3_temperature/viz.py
"""

import json
import math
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
MARK_COLOR = '0.15'      # one ink for every mark, on every pane
MARK_SIZE = 9
MARK_ALPHA = 0.40        # ~100 draws per fixed-sigma pane
# The swept pane holds ~200x the draws of a fixed pane, so its alpha is scaled
# down to keep the ink density comparable -- roughly 1/sqrt(N), which keeps the
# dense core from saturating to a solid blob while single points in the sparse
# tails stay visible.
SWEEP_ALPHA = 0.05
SHADED_BG = '0.92'       # G(n,m) pane background
GRID_COLOR = '0.85'      # hairline, one shade off the surface, solid
SPINE_COLOR = '0.6'
MEDIAN_COLOR = '0.0'


def _sigma_exp_label(sigma):
    log2 = math.log2(sigma)
    exp = f'{log2:.0f}' if abs(log2 - round(log2)) < 1e-6 else f'{log2:.1f}'
    return r'$\sigma = 2^{' + exp + r'}$'


def pane_title(rec):
    """Title carrying the pane's identity -- the only thing distinguishing
    panes, since colour is unavailable."""
    if rec['kind'] == 'gnm':
        return r'$G(n,m)$' + '\n(not our sampler)'
    if rec['kind'] == 'sweep':
        lo, hi = math.log2(rec['temperature_lo']), math.log2(rec['temperature_hi'])
        return (r'$\sigma \in [2^{' + f'{lo:.0f}' + r'},\,2^{'
                + f'{hi:.0f}' + r'}]$' + '\n(swept)')
    label = _sigma_exp_label(rec['temperature'])
    if rec.get('temperature_is_selected'):
        return label + '\n(selected)'
    off = rec.get('octave_offset')
    which = 'coldest searched' if off is not None and off < 0 else 'hottest searched'
    return label + f'\n({which})'


def main():
    if not os.path.isfile(expt.results_json):
        print(f'No results at {expt.results_json}. Run figure3_temperature/run.py first.')
        return 1
    with open(expt.results_json) as f:
        results = json.load(f)

    order = [p['key'] for p in expt.panes if p['key'] in results]
    if not order:
        print('No panes present in results.')
        return 1

    data = {k: (np.array([s['seminorm'] for s in results[k]['samples']]),
                np.array([s['delta_lambda3'] for s in results[k]['samples']]),
                np.array([s.get('temperature', np.nan)
                          for s in results[k]['samples']]))
            for k in order}

    meta = results[order[0]]
    n, m = meta['exemplar_num_nodes'], meta['exemplar_num_edges']
    print(f'{expt.DATASET_NAME}: n={n}, m={m}, K={expt.K}')
    for k in order:
        x, y, _ = data[k]
        print(f'  {k:5s} {len(x):4d} samples   '
              f'median x={np.median(x):7.2f}  median y={np.median(y):.4f}')

    fig, axes = plt.subplots(
        1, len(order), figsize=(2.75 * len(order), 3.3),
        sharex=True, sharey=True, constrained_layout=True)
    axes = np.atleast_1d(axes)

    for ax, k in zip(axes, order):
        rec = results[k]
        x, y, sig = data[k]
        if rec.get('pane_shaded'):
            ax.set_facecolor(SHADED_BG)

        if rec['kind'] == 'sweep':
            ax.scatter(x, y, s=MARK_SIZE, c=MARK_COLOR, alpha=SWEEP_ALPHA,
                       linewidths=0, rasterized=True)
        else:
            ax.scatter(x, y, s=MARK_SIZE, c=MARK_COLOR, alpha=MARK_ALPHA,
                       linewidths=0, rasterized=True)
            # Median fidelity, drawn only across this cloud's own x extent so it
            # reads as an annotation of these points rather than a threshold
            # running the width of the pane.
            pad = max(0.35, 0.06 * (x.max() - x.min()))
            ax.plot([x.min() - pad, x.max() + pad], [np.median(y)] * 2,
                    color=MEDIAN_COLOR, linewidth=1.1, solid_capstyle='butt',
                    zorder=3)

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
