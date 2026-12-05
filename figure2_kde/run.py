#!/usr/bin/env python

"""
Draw the samples behind Figure 2: 1000 WRS draws of the Email exemplar at its
auto-selected temperature, scored for their first-K non-trivial normalized-
Laplacian eigenvalues (the KDE panel plots lambda_2, lambda_3, lambda_4 of
those).

Draws come from SpectralGraphSampler.sample -- the same draw path Figure 3
and Table 2 use -- so the panel is drawn from the same sampler code the rest
of the manuscript is scored against.

Uses the shared schema/run/aggregate pattern in expt_common.trial_runner, so
the (single) trial is resumable and named by identity rather than schema
position.

Run from repo root:
    python figure2_kde/make_schema.py   # once
    python figure2_kde/run.py
"""

import json
import os
import sys
import time

sys.path.insert(0, './py/')

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import params as expt
from expt_common.trial_runner import collect_trials, run_all, trial_slug

from spectral_graph_sampler import SpectralGraphSampler
from spectral_utils import normalized_laplacian_evals

_LABEL = 'figure2'


def _compute(trial, G):
    K = trial['embedding_dimension']
    n_samples = trial['num_samples']
    seed = trial['sample_seed_base']

    sampler = SpectralGraphSampler(num_threads=os.cpu_count() or 1)
    sampler.fit(G, K, temperature=float(trial['temperature']))

    t0 = time.time()
    graphs = sampler.sample(n_samples, seed=seed)
    eigenvalues = []
    for H in graphs:
        if H.number_of_nodes() <= K:
            continue
        evals = normalized_laplacian_evals(H, K, normalized=True,
                                           sparse=not sampler.dense)
        eigenvalues.append([float(x) for x in evals])
    skipped = len(graphs) - len(eigenvalues)

    print(f'[{_LABEL}] {trial["method_key"]}: {len(eigenvalues)}/{n_samples} '
          f'scored' + (f' ({skipped} LCC too small)' if skipped else '')
          + f' in {time.time() - t0:.1f}s')

    return {
        'temperature': trial['temperature'],
        'embedding_dimension': K,
        'num_samples_requested': n_samples,
        'exemplar_eigenvalues': [float(v) for v in sampler.ex_evals],
        'num_samples_valid': len(eigenvalues),
        'num_samples_skipped': skipped,
        'eigenvalues': eigenvalues,
    }


def _make_outfile(trial):
    return os.path.join(
        trial['experiment_outdir'],
        f'trial_{trial_slug(trial["dataset_name"], trial["method_key"])}'
        '_output.json')


def _extract(t):
    return {
        'kind': t['kind'],
        'temperature': t['temperature'],
        'embedding_dimension': t['embedding_dimension'],
        'num_samples_valid': t['num_samples_valid'],
        'num_samples_skipped': t['num_samples_skipped'],
        'exemplar_eigenvalues': t['exemplar_eigenvalues'],
        'exemplar_num_nodes': t['n'],
        'exemplar_num_edges': t['m'],
        'eigenvalues': t['eigenvalues'],
    }


def _aggregate():
    results = collect_trials(expt.expt_dir, 'trial_*_output.json', _extract)
    # Figure results are keyed pane -> record; there is only ever one dataset
    # and one pane here, so flatten the dataset level the shared collector adds.
    flat = {}
    for by_method in results.values():
        flat.update(by_method)
    with open(expt.results_json, 'w') as f:
        json.dump(flat, f, indent=2)
    total = sum(v['num_samples_valid'] for v in flat.values())
    print(f'[{_LABEL}] aggregated {len(flat)} pane(s), {total} samples '
          f'-> {expt.results_json}')


def main():
    run_all(expt.schema_json, _make_outfile, _compute, _aggregate, label=_LABEL)


if __name__ == '__main__':
    main()
