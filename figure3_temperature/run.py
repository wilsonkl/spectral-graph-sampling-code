#!/usr/bin/env python

"""
Draw the samples behind Figure 3, one trial per pane.

Every pane is scored on the same two axes, so the panes are directly comparable
and the figure inherits the table's definitions rather than restating them:

  x  K-spectral graph seminorm ||G||_{G*} against the exemplar -- Table 1's
     sample-diversity statistic, at sigma_norm = 1.
  y  ||dLambda_3||, straight from spectral_utils.spectral_deviation_metrics --
     Table 1's spectral-fidelity statistic, the mean relative error over the
     first three non-trivial eigenvalues.

The three sampler panes go through SpectralGraphSampler.sample_edges, i.e. the
same draw path Table 3 times. The G(n,m) pane draws graphs with the exemplar's n
and m and is scored identically, so the only difference between it and the
others is where the graphs came from.

Drawing and scoring are farmed out one sample per task. Scoring is an eigensolve
per sample and dominates at this exemplar's size, so parallelising the draws
alone -- which is all sample_edges can do -- would leave most of the work
serial. The sampler's own pool is switched off inside the workers so it cannot
nest.

Uses the shared schema/run/aggregate pattern in expt_common.trial_runner, so
trials are resumable and named by identity rather than schema position.

Run from repo root:
    python figure3_temperature/make_schema.py   # once
    python figure3_temperature/run.py
"""

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

# Cap BLAS/OMP before importing numpy/scipy: the sampler fans draws across
# worker processes and each worker pins BLAS to 1, but the parent's own
# eigendecomposition should not grab every core on top of that.
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, str(min(8, os.cpu_count() or 1)))

sys.path.insert(0, './py/')

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import networkx as nx
import numpy as np

import params as expt
from expt_common.trial_runner import collect_trials, run_all, trial_slug

from kspectral_norm import KSpectralNorm
from sampling import filterLargestComponent
from spectral_graph_sampler import (SpectralGraphSampler, draw_to_graph,
                                    _worker_limit)
from spectral_utils import normalized_laplacian_evals, spectral_deviation_metrics

_LABEL = 'figure3'
_FIRST_K = 3          # ||dLambda_3||


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
# Worker side                      #
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
# Set in the parent before the pool is created; workers inherit it by fork
# copy-on-write, the same way SpectralGraphSampler shares its own state. That
# keeps the fitted embedding and the n-by-n squared-distance matrix out of the
# per-task pickle traffic -- they are built once, not once per worker and not
# once per sample.
_W = {}


def _score(H):
    """(seminorm, mean_rel_err) for one sample graph, or None if too small.

    Both statistics are the ones Table 1 reports, computed by the same
    functions, so a point in this figure is directly comparable to a cell in
    that table.
    """
    if H.number_of_nodes() <= _FIRST_K:
        return None
    evals = normalized_laplacian_evals(H, _FIRST_K, normalized=True, sparse=True)
    _, _, mean_rel = spectral_deviation_metrics(evals, _W['ex_evals'], _FIRST_K)
    seminorm = float(_W['knorm'].seminorm(_W['exemplar_edges'], list(H.edges())))
    return seminorm, float(mean_rel)


def _draw_and_score(task):
    """One sample, drawn and scored. (sigma, seed) -> record or None.

    sigma is None for the G(n,m) pane. Everything else goes through
    SpectralGraphSampler.sample_edges -- the shared draw path -- with the
    sampler's own parallelism switched off, because the parallelism lives out
    here instead: one process per sample rather than a nested pool per draw.
    """
    sigma, seed = task
    n = _W['n']
    if sigma is None:
        H = filterLargestComponent(nx.gnm_random_graph(n, _W['m'], seed=seed))
    else:
        sampler = _W['sampler']
        sampler.temperature = float(sigma)
        H = draw_to_graph(sampler.sample_edges(1, seed=seed)[0], n)
    s = _score(H)
    if s is None:
        return None
    rec = {'seminorm': s[0], 'delta_lambda3': s[1],
           'lcc_num_nodes': H.number_of_nodes()}
    if sigma is not None:
        rec['temperature'] = float(sigma)
    return rec


def _compute(trial, G):
    n, m = G.number_of_nodes(), G.number_of_edges()
    K = trial['embedding_dimension']
    n_samples = trial['num_samples']
    seed_base = trial['sample_seed_base']
    kind = trial['kind']

    # Fit ONCE in the parent. Even the G(n,m) pane fits: its embedding is what
    # the seminorm is measured against, so both kinds are scored in the same
    # geometry rather than each against its own.
    sampler = SpectralGraphSampler(num_threads=expt.NUM_THREADS)
    sampler.fit(G, K, temperature=(float(trial['temperature'])
                                   if kind == 'ours' else None))
    # The draws are farmed out one sample per task below, so the sampler's own
    # pool would only nest inside that one.
    sampler.num_threads = 1

    _W.update({
        'sampler': sampler,
        'knorm': KSpectralNorm(sampler.emb, 1.0),
        'exemplar_edges': list(G.edges()),
        'ex_evals': normalized_laplacian_evals(G, _FIRST_K, normalized=True,
                                               sparse=True),
        'n': n, 'm': m,
    })

    if kind == 'ours':
        sigma = float(trial['temperature'])
        tasks = [(sigma, seed_base + i) for i in range(n_samples)]
    elif kind == 'sweep':
        rng = np.random.default_rng(trial['temperature_seed'])
        sweep = np.exp(rng.uniform(np.log(trial['temperature_lo']),
                                   np.log(trial['temperature_hi']),
                                   n_samples))
        tasks = [(float(sg), seed_base + i) for i, sg in enumerate(sweep)]
    elif kind == 'gnm':
        tasks = [(None, seed_base + i) for i in range(n_samples)]
    else:
        raise ValueError(f'unknown pane kind: {kind!r}')

    t0 = time.time()
    workers = max(1, min(expt.NUM_THREADS, len(tasks)))
    with ProcessPoolExecutor(max_workers=workers,
                             initializer=_worker_limit) as pool:
        scored = list(pool.map(_draw_and_score, tasks,
                               chunksize=max(1, len(tasks) // (workers * 8))))
    samples = [r for r in scored if r is not None]
    skipped = len(scored) - len(samples)

    print(f'[{_LABEL}] {trial["method_key"]}: {len(samples)}/{n_samples} scored'
          + (f' ({skipped} LCC too small)' if skipped else '')
          + f' in {time.time() - t0:.1f}s on {workers} workers')
    return {
        # Echo the pane's provenance into the trial file. trial_runner persists
        # a fixed set of schema keys plus whatever compute() returns, so without
        # this the temperature each pane was drawn at would live only in the
        # schema -- and a trial output that cannot say what it is defeats the
        # point of having a schema step.
        'temperature': trial.get('temperature'),
        'temperature_lo': trial.get('temperature_lo'),
        'temperature_hi': trial.get('temperature_hi'),
        'octave_offset': trial.get('octave_offset'),
        'temperature_is_selected': trial.get('temperature_is_selected', False),
        'sigma_auto': trial.get('sigma_auto'),
        'pane_shaded': trial.get('pane_shaded', False),
        'embedding_dimension': K,
        'num_samples_requested': n_samples,
        'exemplar_num_nodes': n,
        'exemplar_num_edges': m,
        'exemplar_eigenvalues': [float(v) for v in _W['ex_evals'][1:_FIRST_K + 1]],
        'num_samples_valid': len(samples),
        'num_samples_skipped': skipped,
        'samples': samples,
    }


def _make_outfile(trial):
    return os.path.join(
        trial['experiment_outdir'],
        f'trial_{trial_slug(trial["dataset_name"], trial["method_key"])}'
        '_output.json')


def _extract(t):
    return {
        'kind': t['kind'],
        'temperature': t.get('temperature'),
        'temperature_lo': t.get('temperature_lo'),
        'temperature_hi': t.get('temperature_hi'),
        'octave_offset': t.get('octave_offset'),
        'temperature_is_selected': t.get('temperature_is_selected', False),
        'pane_shaded': t.get('pane_shaded', False),
        'num_samples_valid': t['num_samples_valid'],
        'num_samples_skipped': t['num_samples_skipped'],
        'exemplar_num_nodes': t['exemplar_num_nodes'],
        'exemplar_num_edges': t['exemplar_num_edges'],
        'samples': t['samples'],
    }


def _aggregate():
    results = collect_trials(expt.expt_dir, 'trial_*_output.json', _extract)
    # Figure results are keyed pane -> record; there is only ever one dataset,
    # so flatten the dataset level the shared collector adds.
    flat = {}
    for by_method in results.values():
        flat.update(by_method)
    with open(expt.results_json, 'w') as f:
        json.dump(flat, f, indent=2)
    total = sum(v['num_samples_valid'] for v in flat.values())
    print(f'[{_LABEL}] aggregated {len(flat)} panes, {total} samples '
          f'-> {expt.results_json}')


def main():
    run_all(expt.schema_json, _make_outfile, _compute, _aggregate, label=_LABEL)


if __name__ == '__main__':
    main()
