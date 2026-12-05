#!/usr/bin/env python

"""
Draw the samples behind Figure 5, one trial per K.

Every pane is scored on the same two axes Table 1 and Figure 3 use, so a
cloud here is directly comparable to a cell there and to Figure 3's own
sweep pane:

  x  K-spectral graph seminorm ||G||_{G*} against the exemplar -- Table 1's
     sample-diversity statistic, at sigma_norm = 1. Measured against a FIXED
     reference embedding (params.EVAL_EMBEDDING_K), never against this pane's
     own sampling embedding -- see the comment in _compute for why varying it
     with K is a metric artifact, not a real effect.
  y  ||dLambda_3||, straight from spectral_utils.spectral_deviation_metrics --
     Table 1's spectral-fidelity statistic, the mean relative error over the
     first three non-trivial eigenvalues.

Every pane sweeps temperature across the same fixed range (params.py's
SWEEP_SIGMA_LO/HI); only the embedding dimension K differs between them, via
SpectralGraphSampler.fit -- for the DRAWS, i.e. what sample_edges actually
produces. Draws go through sample_edges -- the same path Table 3 times --
exactly as Figure 3's sweep pane does.

Drawing and scoring are farmed out one sample per task. Scoring is an
eigensolve per sample and dominates at this exemplar's size, so
parallelising the draws alone -- which is all sample_edges can do -- would
leave most of the work serial. The sampler's own pool is switched off inside
the workers so it cannot nest.

Uses the shared schema/run/aggregate pattern in expt_common.trial_runner, so
trials are resumable and named by identity rather than schema position.

Run from repo root:
    python figure5_embeddim/make_schema.py   # once
    python figure5_embeddim/run.py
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

import numpy as np

import params as expt
from expt_common.trial_runner import collect_trials, run_all, trial_slug

from kspectral_norm import KSpectralNorm
from spectral_graph_sampler import (SpectralGraphSampler, draw_to_graph,
                                    _worker_limit)
from spectral_utils import normalized_laplacian_evals, spectral_deviation_metrics
from spectralgraphembedding import SpectralGraphEmbedding

_LABEL = 'figure5'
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
    """One sample, drawn and scored. (sigma, seed) -> record or None."""
    sigma, seed = task
    n = _W['n']
    sampler = _W['sampler']
    sampler.temperature = float(sigma)
    H = draw_to_graph(sampler.sample_edges(1, seed=seed)[0], n)
    s = _score(H)
    if s is None:
        return None
    return {'seminorm': s[0], 'delta_lambda3': s[1],
            'lcc_num_nodes': H.number_of_nodes(), 'temperature': float(sigma)}


def _compute(trial, G):
    n, m = G.number_of_nodes(), G.number_of_edges()
    K = trial['embedding_dimension']
    n_samples = trial['num_samples']
    seed_base = trial['sample_seed_base']

    # Fit ONCE in the parent, at this pane's K. Temperature is swept per draw
    # below, so the fit itself carries none.
    sampler = SpectralGraphSampler(num_threads=expt.NUM_THREADS)
    sampler.fit(G, K, temperature=None)
    # The draws are farmed out one sample per task below, so the sampler's own
    # pool would only nest inside that one.
    sampler.num_threads = 1

    # Diversity is measured against a SEPARATE, fixed-K embedding (see
    # params.EVAL_EMBEDDING_K), never against sampler.emb -- which is fit at
    # this pane's own K and would make the metric's reference space vary with
    # the very quantity the figure is trying to characterize. Mirrors
    # table1_quality/run.py's eval_emb exactly, including doSparse=False.
    eval_emb = SpectralGraphEmbedding(
        normalized=expt.normalize_laplacian, k=expt.EVAL_EMBEDDING_K,
        doScale=expt.scale_by_evals, doSparse=False)
    eval_emb.fit(G)

    _W.update({
        'sampler': sampler,
        'knorm': KSpectralNorm(eval_emb, 1.0),
        'exemplar_edges': list(G.edges()),
        'ex_evals': normalized_laplacian_evals(G, _FIRST_K, normalized=True,
                                               sparse=True),
        'n': n, 'm': m,
    })

    rng = np.random.default_rng(trial['temperature_seed'])
    sweep = np.exp(rng.uniform(np.log(trial['temperature_lo']),
                               np.log(trial['temperature_hi']),
                               n_samples))
    tasks = [(float(sg), seed_base + i) for i, sg in enumerate(sweep)]

    t0 = time.time()
    workers = max(1, min(expt.NUM_THREADS, len(tasks)))
    with ProcessPoolExecutor(max_workers=workers,
                             initializer=_worker_limit) as pool:
        scored = list(pool.map(_draw_and_score, tasks,
                               chunksize=max(1, len(tasks) // (workers * 8))))
    samples = [r for r in scored if r is not None]
    skipped = len(scored) - len(samples)

    print(f'[{_LABEL}] {trial["method_key"]} (K={K}): {len(samples)}/{n_samples} '
          f'scored' + (f' ({skipped} LCC too small)' if skipped else '')
          + f' in {time.time() - t0:.1f}s on {workers} workers')
    return {
        # Echo the pane's provenance into the trial file. trial_runner
        # persists a fixed set of schema keys plus whatever compute() returns,
        # so without this the sweep range each pane was drawn at would live
        # only in the schema.
        'temperature_lo': trial['temperature_lo'],
        'temperature_hi': trial['temperature_hi'],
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
        'temperature_lo': t['temperature_lo'],
        'temperature_hi': t['temperature_hi'],
        'embedding_dimension': t['embedding_dimension'],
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
