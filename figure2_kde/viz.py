#!/usr/bin/env python

"""
Render Figure 2: eigenvalue KDE for the Email exemplar.

One panel overlaying the KDEs of the first three non-trivial sampled
eigenvalues (lambda_2, lambda_3, lambda_4) from 1000 WRS draws at the
auto-selected temperature, against the exemplar's true eigenvalues (dotted
vertical lines).

GREYSCALE BY CONSTRUCTION, matching figure3_temperature/viz.py: the
submission prints black and white, so the three curves are distinguished by
linestyle (solid / dashed / dash-dot) and by grey level, not by hue. Each
curve's exemplar line is drawn in the same grey and linestyle-family as its
KDE, marked with the shared dotted style, so the redundant coding this panel
already had for color survives the switch to greyscale.

Run from repo root, after run.py:
    python figure2_kde/viz.py
"""

import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, FuncFormatter
import numpy as np
import seaborn as sns

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import params as expt

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
# Greyscale style                  #
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
EIGENVALUE_LABELS = [r'$\lambda_2$', r'$\lambda_3$', r'$\lambda_4$']
# Direct labels for the exemplar dotted lines, placed above the axes.
EXEMPLAR_LABELS = [r'$\lambda_2^*$', r'$\lambda_3^*$', r'$\lambda_4^*$']
# One grey level per curve, dark to light, plus a distinct linestyle per
# curve -- two independent, redundant cues, so the panel stays legible even
# if one of them is lost in reproduction.
KDE_COLORS = ['0.10', '0.40', '0.65']
KDE_LINESTYLES = ['-', '--', '-.']
EXEMPLAR_LINESTYLE = ':'
KDE_FILL_ALPHA = 0.18
# Padding added on each side of the tight data range, as a fraction of the
# log10 span (i.e. a multiplicative factor on the log-scale axis), so the
# KDE tails aren't clipped against the axes.
X_PAD_FRAC = 0.05
GRID_COLOR = '0.85'
SPINE_COLOR = '0.6'


def main():
    if not os.path.isfile(expt.results_json):
        print(f'No results at {expt.results_json}. Run figure2_kde/run.py first.')
        return 1
    with open(expt.results_json) as f:
        results = json.load(f)

    rec = results.get(expt.METHOD_KEY)
    if rec is None:
        print(f'No {expt.METHOD_KEY!r} pane in {expt.results_json}.')
        return 1

    evals = np.array(rec['eigenvalues'])
    exemplar_evals = np.array(rec['exemplar_eigenvalues'])
    n, m = rec['exemplar_num_nodes'], rec['exemplar_num_edges']
    print(f'{expt.DATASET_NAME}: n={n}, m={m}, K={expt.K}, '
          f'sigma={rec["temperature"]:.6g}, {len(evals)} samples')

    num_cols = min(1 + len(EIGENVALUE_LABELS), evals.shape[1])

    fig, ax = plt.subplots(figsize=(8.45, 4.5))  # 6.5 widened ~30%

    vmin, vmax = np.inf, -np.inf
    for col in range(1, num_cols):
        color = KDE_COLORS[col - 1]
        linestyle = KDE_LINESTYLES[col - 1]
        data = evals[:, col]
        vmin = min(vmin, data.min())
        vmax = max(vmax, data.max())
        sns.kdeplot(data=data, log_scale=True, fill=True, color=color, ax=ax,
                    alpha=KDE_FILL_ALPHA, bw_adjust=0.7)
        sns.kdeplot(data=data, log_scale=True, color=color, ax=ax, linewidth=2,
                    linestyle=linestyle, bw_adjust=0.7)
        ax.axvline(exemplar_evals[col], color=color,
                   linestyle=EXEMPLAR_LINESTYLE, linewidth=1.5)

    # Direct labels above the axes, anchored to each dotted line's x position
    # so readers can identify a line without checking the legend.
    for col in range(1, num_cols):
        # color = KDE_COLORS[col - 1]
        ax.annotate(EXEMPLAR_LABELS[col - 1],
                    xy=(exemplar_evals[col], 1.0),
                    xycoords=('data', 'axes fraction'),
                    xytext=(0, 4), textcoords='offset points',
                    ha='center', va='bottom', fontsize=10,
                    color='black', clip_on=False)

    # Tight, data-driven x-range (padded, not rounded out to whole decades)
    # on a true log-scale axis, with ticks placed at "nice" round values.
    ax.set_xscale('log')
    pad_factor = (vmax / vmin) ** X_PAD_FRAC
    ax.set_xlim(vmin / pad_factor, vmax * pad_factor)
    ax.xaxis.set_major_locator(LogLocator(base=10.0, subs=[1, 2, 3, 5]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))

    ax.set_xlabel("Eigenvalue (log scale)")
    ax.set_ylabel("Density")
    ax.grid(True, color=GRID_COLOR, linewidth=0.6, linestyle='-')
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(SPINE_COLOR)
        ax.spines[side].set_linewidth(0.8)

    legend_handles = [
        Line2D([0], [0], color=KDE_COLORS[col - 1], linestyle=KDE_LINESTYLES[col - 1],
              linewidth=2, label=EIGENVALUE_LABELS[col - 1])
        for col in range(1, num_cols)
    ]
    legend_handles.append(
        Line2D([0], [0], color='0.10', linestyle=EXEMPLAR_LINESTYLE,
              linewidth=1.5, label='exemplar value')
    )
    ax.legend(handles=legend_handles)

    os.makedirs(expt.figs_dir, exist_ok=True)
    fig.tight_layout()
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
