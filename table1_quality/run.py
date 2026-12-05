#!/usr/bin/env python

"""
Run the comparisons-table experiment described by
experiments/table1_quality/schema.json (written by make_schema.py).

Each trial is one (dataset, method) pair. For every trial we:

  1. Load the exemplar, restrict to its largest connected component, and relabel
     nodes to 0..n-1 so node id == embedding row index.
  2. Build ONE evaluation embedding of the exemplar at EVAL_EMBEDDING_K=10 and
     cache its squared pairwise-distance matrix D2. The sample-diversity
     statistic ||G||_{G*} is always measured against this fixed K=10 embedding,
     independent of the sampling K (see the paper). Building it once per trial
     and reusing it across all NUM_SAMPLES draws is the main saving here.
  3. Compute the exemplar's first FIRST_K non-trivial Laplacian eigenvalues once,
     for the spectral-fidelity statistic ||dLambda_3||.
  4. Draw NUM_SAMPLES graphs with the trial's method and, per sample, compute
     ||dLambda_3|| (mean relative eigenvalue error over the first FIRST_K
     non-trivial eigenvalues) and the K-spectral seminorm ||G||_{G*}.

Sample draws within a trial are farmed out to a ProcessPoolExecutor. Trials
themselves run sequentially: the 'ours' method drives a SpectralGraphSampler,
which spins up its OWN pool for the temperature grid search and for the draws,
so an outer per-trial pool would nest and oversubscribe.

Output is one resumable trial_NNNNNN_output.json per trial; after all trials the
present outputs are aggregated into results.json (dataset -> method -> stats),
which make_table.py reads to fill the table cells.

Run from the repo root:
    python table1_quality/make_schema.py
    python table1_quality/run.py
"""

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

# Pin BLAS/OpenMP to ONE thread per process BEFORE importing numpy/scipy/networkx
# (BLAS reads these at load time). We fan out with a ProcessPoolExecutor -- and
# SpectralGraphSampler spawns its own pool -- at roughly one worker per core. If
# each worker's BLAS also grabbed one thread per core, N workers x N BLAS threads
# would oversubscribe the machine N-fold (load average >> ncpu) and thrash rather
# than speed up. setdefault lets an explicit environment override still win.
for _blas_var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                  'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_blas_var, '1')

import networkx as nx
import numpy as np

# Scripts live in this table's directory but are run from the repo root. Put
# both the repo root (for the expt_common package) and this directory (for
# params) on sys.path, resolved from __file__ so it holds however the script is
# invoked. This must precede the local imports below, because params itself
# imports expt_common.
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import params as expt
from expt_common.trial_runner import collect_trials, run_all, trial_slug

sys.path.insert(0, './py/')
sys.path.insert(0, './extern/driver_scripts/')
import graphzoo
# The seminorm ||G||_{G*} is defined in kspectral_norm.KSpectralNorm; _score_H
# inlines its formula (weighted symmetric difference of edge sets) so workers
# only need the exemplar's squared-distance matrix D2, not the embedding object.
from sampling import filterLargestComponent
from spectral_utils import normalized_laplacian_evals, spectral_deviation_metrics
from spectralgraphembedding import SpectralGraphEmbedding
from spectral_graph_sampler import SpectralGraphSampler, draw_to_graph
# CELLWrapper (torch) and SKSGWrapper are imported inside their branches of
# _compute. Only those two trial kinds need them, and at module scope they make
# the whole runner unimportable wherever extern/CELL is not cloned -- which also
# blocks the 'ours' and 'sgf' trials, which have no such dependency.


_LABEL = 'run_results'


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
# Temperature-selection objective    #
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
# Target the mean relative error over the first FIRST_K non-trivial eigenvalues
# (i.e. ||dLambda_3||), matching the table's fidelity column. Must be a
# module-level function so the sampler can ship it to its workers.
_EIGENVALUE_FLOOR = 1e-6


def mean_rel_err_first_k(h_evals, ex_evals, K):
    ev = np.asarray(h_evals)
    ex = np.asarray(ex_evals)
    k = min(expt.FIRST_K, K)
    diff = np.abs(ev[1:k + 1] - ex[1:k + 1])
    denom = np.maximum(ex[1:k + 1], _EIGENVALUE_FLOOR)
    return float(np.mean(diff / denom))


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
# Per-sample scoring (worker side)  #
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
# Shipped to each worker once via the pool initializer, rather than pickled per
# sample. Both 'ours' and 'sgf' pools set these.
_W = {}


def _score_H(H):
    """
    Score one sample graph H against the cached exemplar. Returns a dict with
    'delta_lambda3', 'seminorm', and 'edge_overlap', or None if H's component
    is too small to compare FIRST_K eigenvalues.

    H's node ids index rows of the exemplar's D2 (the exemplar was relabelled to
    0..n-1 and every sampler works over that vertex set), so the seminorm is just
    the weighted symmetric difference of edge sets.
    """
    first_k = _W['first_k']
    if H.number_of_nodes() <= first_k:
        return None

    # sample diversity: seminorm against the fixed K=10 embedding
    D2 = _W['D2']
    exemplar_edges_canon = _W['exemplar_edges_canon']
    sample_edges = frozenset((min(u, v), max(u, v)) for u, v in H.edges())
    symdiff = sample_edges ^ exemplar_edges_canon
    seminorm = math.sqrt(sum(D2[u, v] for u, v in symdiff))

    # edge overlap: fraction of the exemplar's edges also present in this
    # sample (CELL's ~52% overlap, quoted in the paper, is the same
    # quantity). Cheap given sample_edges/exemplar_edges_canon are already
    # in hand for the seminorm above. Computed for every kind -- Table 2
    # (edge overlap) reduces it for 'ours' and 'netgan' (CELL) only, but the
    # per-sample cost is the same for all methods so there's no reason to
    # special-case it here.
    edge_overlap = (len(sample_edges & exemplar_edges_canon)
                    / len(exemplar_edges_canon))

    # spectral fidelity: ||dLambda_{first_k}||. normalized_laplacian_evals returns
    # the null eigenvalue at index 0 followed by the first_k non-trivial ones; we
    # already have them, so keep the first_k non-zero eigenvalues (indices
    # 1..first_k) for downstream inspection of how the sample's low spectrum sits
    # relative to the exemplar's.
    h_evals = normalized_laplacian_evals(
        H, first_k, normalized=_W['normalize'], sparse=_W['sparse'])
    _, _, dl = spectral_deviation_metrics(h_evals, _W['ex_evals'], first_k)

    return {
        'delta_lambda3': float(dl),
        'seminorm': float(seminorm),
        'edge_overlap': float(edge_overlap),
        'eigenvalues': [float(v) for v in h_evals[1:first_k + 1]],
    }


def _common_init(D2, exemplar_edges_canon, ex_evals, first_k, normalize, sparse,
                 n):
    _W.update({'D2': D2, 'exemplar_edges_canon': exemplar_edges_canon,
               'ex_evals': ex_evals, 'first_k': first_k,
               'normalize': normalize, 'sparse': sparse, 'n': n})


# --- ours -------------------------------------------------------------------
def _ours_worker(draw):
    """Score one SpectralGraphSampler.sample_edges() draw.

    The draw itself comes from the sampler, so this path and the one Table 3
    times are the same code. Only the materialization happens here, in the
    worker, where it parallelizes.
    """
    return _score_H(draw_to_graph(draw, _W['n']))


# --- SGF (spectral graph forge) ---------------------------------------------
def _sgf_init(D2, exemplar_edges_canon, ex_evals, first_k, normalize, sparse, n,
              G_star, alpha, seed_base):
    _common_init(D2, exemplar_edges_canon, ex_evals, first_k, normalize, sparse,
                 n)
    _W['G_star'] = G_star
    _W['alpha'] = alpha
    _W['seed_base'] = seed_base


def _sgf_worker(slot):
    """
    Draw one SGF sample for this slot and restrict it to its largest connected
    component, mirroring the 'ours' path and the manuscript's stated policy:
    samples from our sampler AND from related work are LCC-restricted after
    generation. spectral_graph_forge rarely returns a globally connected
    graph even at moderate alpha, so rejecting disconnected draws throws away
    almost every sample; LCC-filtering keeps them.
    """
    H = filterLargestComponent(nx.spectral_graph_forge(
        _W['G_star'], _W['alpha'], transformation='identity',
        seed=_W['seed_base'] + slot))
    return _score_H(H)


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
# Per-trial compute                 #
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
def _compute(trial, G):
    t0 = time.time()
    index = trial['index']
    tag = f'{trial["dataset_name"]} / {trial["method_column"]}'
    normalize = trial['normalize_laplacian']
    scale = trial['scale_by_evals']
    sparse = trial['sparse_eig_solver']
    first_k = trial['first_k']
    num_samples = trial['num_samples']
    n, m = G.number_of_nodes(), G.number_of_edges()
    n_workers = os.cpu_count() or 1

    eval_emb = SpectralGraphEmbedding(
        normalized=normalize, k=trial['eval_embedding_k'],
        doScale=scale, doSparse=False)
    eval_emb.fit(G)
    D2 = np.power(eval_emb.getPairwiseDistances(), 2)
    exemplar_edges_canon = frozenset(
        (min(u, v), max(u, v)) for u, v in G.edges())
    ex_evals = normalized_laplacian_evals(
        G, first_k, normalized=normalize, sparse=sparse)

    common = (D2, exemplar_edges_canon, ex_evals, first_k, normalize, sparse, n)

    result = {
        'exemplar_eigenvalues': [float(v) for v in ex_evals[1:first_k + 1]],
        'num_samples_requested': num_samples,
    }

    kind = trial['kind']
    if kind == 'ours':
        K = trial['embedding_dimension']
        print(f'[{_LABEL}] trial {index} ({tag}): selecting temperature '
              f'(K={K}, n={n})...')
        # ONE SpectralGraphSampler does the embedding, the temperature search
        # and the draws -- the same object Table 3 times and the figures
        # visualize. This used to call a select_temperature wrapper (which
        # built a sampler internally), throw that sampler away, and rebuild the
        # embedding here with doSparse=False before constructing probs by hand.
        # The rebuilt pipeline was equivalent in distribution but not identical
        # in code, and had already drifted: it forced a dense solver where the
        # sampler follows use_dense (9 of 11 datasets), and it kept the
        # networkx largest-component rule after the sampler moved to the scipy
        # one, so the two disagreed whenever components tied for largest.
        sampler = SpectralGraphSampler(num_threads=n_workers)
        sampler.fit(
            G, K, temperature='auto', seed=trial['sel_seed'],
            metric=mean_rel_err_first_k,
            n_samples=trial['sel_n_samples'],
            sigma_lo=trial['sel_sigma_lo'], sigma_hi=trial['sel_sigma_hi'],
            resolution=trial['sel_resolution'])
        sigma = sampler.temperature
        result['sigma_opt'] = float(sigma)
        result['embedding_dimension'] = K
        # Draws cross as edge arrays and are materialized worker-side by
        # _ours_worker, so the parent never builds NUM_SAMPLES graphs serially.
        draws = sampler.sample_edges(num_samples,
                                     seed=trial['sample_seed_base'])
        with ProcessPoolExecutor(
                max_workers=min(n_workers, num_samples),
                initializer=_common_init,
                initargs=common) as pool:
            scored = list(pool.map(_ours_worker, draws))

    elif kind == 'sgf':
        alpha = trial['sgf_level'] / n
        result['sgf_level'] = trial['sgf_level']
        result['sgf_alpha'] = float(alpha)
        with ProcessPoolExecutor(
                max_workers=min(n_workers, num_samples),
                initializer=_sgf_init,
                initargs=(*common, G, alpha, trial['sample_seed_base'])) as pool:
            scored = list(pool.map(_sgf_worker, range(num_samples)))

    elif kind == 'netgan':
        from cell_wrapper import CELLWrapper

        # eo_limit installs CELL's edge-overlap stopping criterion. Without it
        # CELL trains all cell_steps iterations and memorizes the exemplar
        # (93-99% edge overlap); with it, training stops where the paper stops.
        cell = CELLWrapper(H=trial['cell_h'], steps=trial['cell_steps'],
                           lr=trial['cell_lr'],
                           eo_limit=trial['cell_eo_limit'],
                           eo_invoke_every=trial['cell_eo_invoke_every'])
        cell.fit(G, num_threads=1)
        # Where the criterion actually stopped -- the realized overlap in
        # Table 2 is only interpretable alongside it.
        result['cell_steps_taken'] = cell.steps_taken
        samples = [filterLargestComponent(H)
                   for H in cell.sample(num_samples,
                                        seed=trial['sample_seed_base'])]
        with ProcessPoolExecutor(
                max_workers=min(n_workers, num_samples),
                initializer=_common_init,
                initargs=common) as pool:
            scored = list(pool.map(_score_H, samples))

    elif kind == 'sksg':
        # SKSG has no fit phase; every sample re-runs the whole pipeline, so
        # the draw is fanned out across MATLAB processes (see SKSGWrapper).
        # It may return FEWER than num_samples: some configuration-model draws
        # make its rounding LP infeasible. That is recorded rather than treated
        # as an error, so the cell reports honestly on how many samples it rests
        # on (see num_samples_valid, already in the output schema).
        from sksg_wrapper import SKSGWrapper

        sksg = SKSGWrapper(
            num_opt_steps=trial['sksg_num_opt_steps'],
            opt_flag=trial['sksg_opt_flag'],
            sample_timeout_sec=trial['sksg_sample_timeout_sec'])
        sksg.fit(G)
        samples = [filterLargestComponent(H)
                   for H in sksg.sample(num_samples,
                                        seed=trial['sample_seed_base'],
                                        num_threads=expt.SKSG_NUM_THREADS,
                                        num_procs=trial['sksg_num_procs'])]
        info = sksg.last_run_info
        # Recorded so the table can flag cells run with the ablated optFlag=0
        # Provenance only -- every dataset now runs the paper's full method.
        result['sksg_opt_flag'] = trial['sksg_opt_flag']
        result['sksg_num_opt_steps'] = trial['sksg_num_opt_steps']
        result['sksg_gen_time_sec'] = sksg.last_gen_time_sec
        result['sksg_num_attempted'] = info['num_requested']
        result['sksg_num_generated'] = info['num_succeeded']
        result['sksg_num_failed'] = (info['num_requested']
                                     - info['num_succeeded'])
        # Draws killed at the effort bar, reported separately from draws that
        # failed on their own (LP infeasibility and the other SKSG errors).
        n_timeout = info.get('num_timed_out', 0)
        n_generated = info['num_succeeded']
        n_other = info['num_requested'] - n_generated - n_timeout
        result['sksg_num_timed_out'] = n_timeout
        result['sksg_num_other_failures'] = n_other
        result['sksg_sample_timeout_sec'] = info.get('sample_timeout_sec')
        result['sksg_slowest_sample_sec'] = info.get('slowest_sample_sec')
        # Table 1's SKSG-only status cell: timeouts / infeasible / successful.
        # The three always sum to the number of draws attempted, so a reader can
        # see at a glance what a cell's mean actually rests on.
        result['sksg_status'] = f'{n_timeout}/{n_other}/{n_generated}'
        result['sksg_failure_messages'] = sorted(set(info['failure_messages']))
        if not samples:
            print(f'[{_LABEL}] trial {index} ({tag}): SKSG produced no samples '
                  f'({result["sksg_num_failed"]} failures)')
            scored = []
        else:
            with ProcessPoolExecutor(
                    max_workers=min(n_workers, len(samples)),
                    initializer=_common_init,
                    initargs=common) as pool:
                scored = list(pool.map(_score_H, samples))

    else:
        raise ValueError(f'unknown method kind: {kind!r}')

    valid = [s for s in scored if s is not None]
    dl = np.array([s['delta_lambda3'] for s in valid]) if valid else np.array([])
    sn = np.array([s['seminorm'] for s in valid]) if valid else np.array([])
    eo = np.array([s['edge_overlap'] for s in valid]) if valid else np.array([])
    result.update({
        'num_samples_valid': len(valid),
        'delta_lambda3_mean': float(dl.mean()) if valid else None,
        'delta_lambda3_std': float(dl.std()) if valid else None,
        'seminorm_mean': float(sn.mean()) if valid else None,
        'seminorm_std': float(sn.std()) if valid else None,
        'edge_overlap_mean': float(eo.mean()) if valid else None,
        'edge_overlap_std': float(eo.std()) if valid else None,
        'samples': valid,
        'trial_time_sec': time.time() - t0,
    })
    print(f'[{_LABEL}] trial {index} ({tag}) done: '
          f'{len(valid)}/{num_samples} valid, '
          f'dLambda3={result["delta_lambda3_mean"]}, '
          f'||G||={result["seminorm_mean"]} ({result["trial_time_sec"]:.1f}s).')
    return result


def _make_outfile(trial):
    # Named by identity, not schema position -- see trial_runner.trial_slug.
    return os.path.join(
        trial['experiment_outdir'],
        f'trial_{trial_slug(trial["dataset_name"], trial["method_key"])}'
        '_output.json')


def _extract(t):
    return {
        'column': t['method_column'],
        'delta_lambda3_mean': t['delta_lambda3_mean'],
        'delta_lambda3_std': t['delta_lambda3_std'],
        'seminorm_mean': t['seminorm_mean'],
        'seminorm_std': t['seminorm_std'],
        'edge_overlap_mean': t.get('edge_overlap_mean'),
        'edge_overlap_std': t.get('edge_overlap_std'),
        'num_samples_valid': t['num_samples_valid'],
        'num_samples_requested': t['num_samples_requested'],
        'sigma_opt': t.get('sigma_opt'),
        # None for every method except SKSG; 0 marks the ablated variant.
        'sksg_opt_flag': t.get('sksg_opt_flag'),
        # 'timeouts/infeasible/successful'; None for every method but SKSG.
        'sksg_status': t.get('sksg_status'),
    }


def _aggregate():
    results = collect_trials(expt.expt_dir, 'trial_*_output.json', _extract)
    n_cells = sum(len(v) for v in results.values())

    # The aggregate is rebuilt from the per-trial files on disk, but those are
    # untracked while results.json IS tracked -- so in a fresh clone (which has
    # the aggregate and none of its inputs) a run would replace a complete table
    # with whatever few trials it just executed, losing days of compute with no
    # visible symptom. Shrinking is never what the caller wanted; refuse and
    # leave the existing file alone. Mirrors table3_runtime/run.py.
    prior = 0
    if os.path.isfile(expt.results_json):
        with open(expt.results_json) as f:
            prior = sum(len(v) for v in json.load(f).values())
    if prior and n_cells < prior:
        print(f'[{_LABEL}] REFUSING to write {expt.results_json}: rebuilt from '
              f'disk it would have {n_cells} cells, down from {prior}. The '
              f'per-trial trial_*_output.json files in {expt.expt_dir} are '
              'missing (they are untracked, so a fresh clone has none). Run '
              'where the trial outputs live, or delete the aggregate '
              'deliberately if the shrink is intended.')
        return

    with open(expt.results_json, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'[{_LABEL}] aggregated {n_cells} cells '
          f'over {len(results)} datasets -> {expt.results_json}')


def main():
    run_all(expt.schema_json, _make_outfile, _compute, _aggregate, label=_LABEL)


if __name__ == '__main__':
    main()
