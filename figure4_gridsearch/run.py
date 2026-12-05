#!/usr/bin/env python

"""
Run the trial behind Figure 4: the Email exemplar's grid-search temperature
selection at K=10, exactly as SpectralGraphSampler.fit(temperature='auto')
runs it for the tables.

set_temperature scans a fixed log2(sigma) grid over [sel_sigma_lo,
sel_sigma_hi] at sel_resolution octaves, sel_n_samples draws per grid point,
and stores the sigma with the lowest mean objective (plain argmin -- no
warm-temperature bias). There is no optimizer and no surrogate model -- it
is an exhaustive scan -- and this script keeps the entire scan (the log2
grid, the per-point mean and std-error, and the selected index), not just
the resolved sigma, so viz.py can redraw the selection without re-sampling.

The objective is mean_rel_err_first_k -- mean relative error over the first
FIRST_K=3 non-trivial eigenvalues (||dLambda_3||) -- matching
table1_quality/run.py's temperature-selection objective, not the coarser
all-K 'mean_rel_err' string metric. Must be a module-level function so the
sampler can ship it to its worker pool.

Uses the shared schema/run/aggregate pattern in expt_common.trial_runner, so
the (single) trial is resumable and named by identity rather than schema
position.

Run from repo root:
    python figure4_gridsearch/make_schema.py   # once
    python figure4_gridsearch/run.py
"""

import json
import os
import sys

sys.path.insert(0, './py/')

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np

import params as expt
from expt_common.trial_runner import collect_trials, run_all, trial_slug

from spectral_graph_sampler import SpectralGraphSampler

_LABEL = 'figure4'
_EIGENVALUE_FLOOR = 1e-6


def mean_rel_err_first_k(h_evals, ex_evals, K):
    """Mean relative error over the first FIRST_K non-trivial eigenvalues.
    Matches table1_quality/run.py's temperature-selection objective, so this
    figure shows the search the tables' sigma_opt is actually chosen by."""
    ev = np.asarray(h_evals)
    ex = np.asarray(ex_evals)
    k = min(expt.FIRST_K, K)
    diff = np.abs(ev[1:k + 1] - ex[1:k + 1])
    denom = np.maximum(ex[1:k + 1], _EIGENVALUE_FLOOR)
    return float(np.mean(diff / denom))


def _compute(trial, G):
    K = trial['embedding_dimension']

    sampler = SpectralGraphSampler(num_threads=os.cpu_count() or 1)
    sampler.fit(G, K, temperature='auto', seed=trial['sel_seed'],
                metric=mean_rel_err_first_k,
                sigma_lo=trial['sel_sigma_lo'], sigma_hi=trial['sel_sigma_hi'],
                n_samples=trial['sel_n_samples'], resolution=trial['sel_resolution'])
    tr = sampler.temperature_result

    print(f'[{_LABEL}] {trial["dataset_name"]} K={K}: '
          f'sigma_opt={tr.sigma_opt:.6g} (2^{tr.log2_grid[tr.sel_idx]:.2f})')

    return {
        'embedding_dimension': K,
        'first_k': trial['first_k'],
        'sel_sigma_lo': trial['sel_sigma_lo'],
        'sel_sigma_hi': trial['sel_sigma_hi'],
        'sel_n_samples': trial['sel_n_samples'],
        'sel_resolution': trial['sel_resolution'],
        'exemplar_num_nodes': G.number_of_nodes(),
        'exemplar_num_edges': G.number_of_edges(),
        'sigma_opt': tr.sigma_opt,
        'metric_at_opt': tr.metric_at_opt,
        'log2_grid': [float(x) for x in tr.log2_grid],
        'objective_curve': [float(x) for x in tr.objective_curve],
        'noise': [float(x) for x in tr.noise],
        'sel_idx': int(tr.sel_idx),
    }


def _make_outfile(trial):
    return os.path.join(
        trial['experiment_outdir'],
        f'trial_{trial_slug(trial["dataset_name"], trial["method_key"])}'
        '_output.json')


def _extract(t):
    return {
        'kind': t['kind'],
        'embedding_dimension': t['embedding_dimension'],
        'first_k': t['first_k'],
        'sel_sigma_lo': t['sel_sigma_lo'],
        'sel_sigma_hi': t['sel_sigma_hi'],
        'sel_n_samples': t['sel_n_samples'],
        'sel_resolution': t['sel_resolution'],
        'exemplar_num_nodes': t['exemplar_num_nodes'],
        'exemplar_num_edges': t['exemplar_num_edges'],
        'sigma_opt': t['sigma_opt'],
        'metric_at_opt': t['metric_at_opt'],
        'log2_grid': t['log2_grid'],
        'objective_curve': t['objective_curve'],
        'noise': t['noise'],
        'sel_idx': t['sel_idx'],
    }


def _aggregate():
    results = collect_trials(expt.expt_dir, 'trial_*_output.json', _extract)
    # One dataset, one pane; flatten the dataset level the shared collector adds.
    flat = {}
    for by_method in results.values():
        flat.update(by_method)
    with open(expt.results_json, 'w') as f:
        json.dump(flat, f, indent=2)
    print(f'[{_LABEL}] aggregated {len(flat)} pane(s) -> {expt.results_json}')


def main():
    run_all(expt.schema_json, _make_outfile, _compute, _aggregate, label=_LABEL)


if __name__ == '__main__':
    main()
