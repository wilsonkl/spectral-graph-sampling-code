#!/usr/bin/env python

"""
Run the timing experiment (fit + 100 samples per method) described by
experiments/table3_runtime/timing_schema.json.

Uses the shared schema/run/aggregate pattern in trial_runner.py.
SKSG runs inline like every other method (single-threaded; see
experiment_params.timing_methods_for).

IMPORTANT -- run 'ours' in its own process:

    python table3_runtime/run.py --methods ours     # no torch in the parent
    python table3_runtime/run.py                    # everything else

CELL's wrapper pulls in torch, which takes this process from ~0.02 GB to
~0.5 GB resident. Both fit() and sample() spawn a worker pool, and fork cost
scales with the parent's page tables, so an 'ours' trial sharing a process with
CELL pays ~1-2 s per pool spawn for a library it never calls -- roughly 2.5-4 s
per 20-thread cell, measured against a clean process on gauss. The single-thread
column is unaffected because _run stays in-process and never forks.

The wrapper imports below are therefore deliberately INSIDE their branches of
_compute rather than at module scope. That alone is not enough: the schema
orders CELL first, so a full run imports torch on trial 0 and it stays resident
for every trial after. --methods is what actually keeps the parent clean.

Run from repo root:
    python table3_runtime/make_schema.py   # once
    python table3_runtime/run.py --methods ours
    python table3_runtime/run.py
"""

import argparse
import json
import os
import sys
import time

# Cap BLAS/OMP/torch thread pools before any library import so that any library
# that reads the env vars at load time (OpenBLAS, MKL, PyTorch OpenMP) starts
# with the cap, not the machine's full 128-core default. Each wrapper's fit()
# still calls threadpool_limits(limits=num_threads) / torch.set_num_threads()
# explicitly, which takes precedence over the env vars, so this is only a safe
# ceiling, not an accidental clamp below the intended count.
_THREAD_CAP = '20'
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, _THREAD_CAP)

sys.path.insert(0, './py/')
sys.path.insert(0, './extern/driver_scripts/')

import networkx as nx
from threadpoolctl import threadpool_limits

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

# Only the light import lives at module scope. CELLWrapper (torch) and
# SKSGWrapper are imported inside their branches of _compute -- see the module
# docstring: keeping torch out of the parent process is worth ~2.5-4 s per
# 20-thread 'ours' cell.
from spectral_graph_sampler import SpectralGraphSampler

_LABEL = 'run_timing'


def _compute(trial, G):
    kind = trial['kind']
    num_threads = trial['num_threads']
    num_samples = trial['num_samples']
    index = trial['index']
    tag = f'{trial["dataset_name"]} / {trial["method_column"]}'

    if kind == 'ours':
        sampler = SpectralGraphSampler(num_threads=num_threads)
        t0 = time.time()
        sampler.fit(G, trial['timing_k'],
                    sigma_lo=trial['sel_sigma_lo'],
                    sigma_hi=trial['sel_sigma_hi'],
                    n_samples=trial['sel_n_samples'],
                    resolution=trial['sel_resolution'],
                    seed=trial['sel_seed'])
        t_fit = time.time() - t0
        t1 = time.time()
        # sample_edges, not sample: the timed quantity is the algorithm, and
        # materializing networkx objects is output formatting on top of it.
        # sample() is the same draws plus a parent-side graph-construction loop.
        # The baselines are timed on the same convention -- each to the point
        # where it has produced its sample in its own native representation
        # (SGF's is nx.Graph, since it IS a networkx algorithm; SKSG's timing is
        # MATLAB-internal and never included marshalling).
        sampler.sample_edges(num_samples)
        t_sample = time.time() - t1

    elif kind == 'sgf':
        # Reference implementation: nx.spectral_graph_forge re-runs eigh on
        # every call. No fit/sample split. 20 BLAS threads via threadpool_limits.
        alpha = trial['timing_k'] / G.number_of_nodes()
        t_fit = 0.0
        t0 = time.time()
        with threadpool_limits(limits=num_threads):
            for i in range(num_samples):
                nx.spectral_graph_forge(G, alpha, transformation='identity',
                                        seed=expt.sample_seed_base + i)
        t_sample = time.time() - t0

    elif kind == 'sksg':
        from sksg_wrapper import SKSGWrapper

        # No fit/sample split, so all cost is charged to sampling (as for SGF).
        # The timing is NOT the wall-clock of this call: MATLAB startup alone
        # is ~13 s, and the draw is fanned out across processes. sksg_run.m
        # brackets each generation with tic/toc inside MATLAB and the wrapper
        # sums them, giving the serial-equivalent single-thread cost.
        sksg = SKSGWrapper(
            num_opt_steps=trial['sksg_num_opt_steps'],
            opt_flag=trial['sksg_opt_flag'],
            sample_timeout_sec=trial['sksg_sample_timeout_sec'])
        sksg.fit(G)
        sksg.sample(num_samples, seed=expt.sample_seed_base,
                    num_threads=num_threads,
                    num_procs=trial['sksg_num_procs'])
        t_fit = 0.0
        # Includes time burned by draws killed at the effort bar: they really
        # did cost that, and excluding them would report 0 s for a dataset
        # where nothing finishes. Cells with any timeout are rendered '>t' --
        # a lower bound, since completing those draws would cost strictly more.
        t_sample = sksg.last_gen_time_sec
        info = sksg.last_run_info
        sksg_extra = {
            'sksg_num_timed_out': info.get('num_timed_out', 0),
            'sksg_num_succeeded': info['num_succeeded'],
            'sksg_num_requested': info['num_requested'],
            'sksg_sample_timeout_sec': info.get('sample_timeout_sec'),
        }
        if info['num_succeeded'] < info['num_requested']:
            print(f'[{_LABEL}] trial {index} ({tag}): '
                  f'{info["num_succeeded"]}/{info["num_requested"]} samples '
                  f'generated, {sksg_extra["sksg_num_timed_out"]} hit the '
                  'effort bar; timing is a lower bound')

    elif kind == 'cell':
        from cell_wrapper import CELLWrapper

        # eo_limit installs CELL's edge-overlap stopping criterion, so fit
        # time is the time to REACH that criterion (checks included -- each one
        # costs an eigs solve and a draw, and CELL counts them in its own
        # total_time), not the time to run cell_steps iterations.
        cell = CELLWrapper(H=trial['cell_h'], steps=trial['cell_steps'],
                           lr=trial['cell_lr'],
                           eo_limit=trial['cell_eo_limit'],
                           eo_invoke_every=trial['cell_eo_invoke_every'])
        t0 = time.time()
        cell.fit(G, num_threads=num_threads)
        t_fit = time.time() - t0
        t1 = time.time()
        # sample_adj, not sample: same convention as 'ours' above. CELL's own
        # output is the scipy adjacency graph_from_scores returns; the nx.Graph
        # conversion belongs to our wrapper, so charging CELL for it while
        # timing our sampler on its native output would flatter us by
        # measurement convention rather than by engineering.
        cell.sample_adj(num_samples, num_threads=num_threads)
        t_sample = time.time() - t1
        cell_extra = {'cell_steps_taken': cell.steps_taken}

    else:
        raise ValueError(f'unknown kind: {kind!r}')

    print(f'[{_LABEL}] trial {index} ({tag}): '
          f'fit={t_fit:.1f}s, sample={t_sample:.1f}s, '
          f'total={t_fit + t_sample:.1f}s')
    out = {
        'num_threads': num_threads,
        'num_samples': num_samples,
        'fit_time_sec': t_fit,
        'sample_time_sec': t_sample,
        'total_time_sec': t_fit + t_sample,
    }
    if kind == 'sksg':
        out.update(sksg_extra)
    if kind == 'cell':
        out.update(cell_extra)
    return out


def _make_outfile(trial):
    # Named by identity, not schema position -- see trial_runner.trial_slug.
    # method_key here is already composite (e.g. ours_t20), so the thread count
    # is carried in the slug.
    return os.path.join(
        trial['experiment_outdir'],
        f'timing_{trial_slug(trial["dataset_name"], trial["method_key"])}.json')


def _extract(t):
    return {
        'column': t['method_column'],
        'fit_time_sec': t['fit_time_sec'],
        'sample_time_sec': t['sample_time_sec'],
        'total_time_sec': t['total_time_sec'],
        'num_threads': t['num_threads'],
        'num_samples': t['num_samples'],
        # SKSG only; >0 means the cell is a lower bound and renders as '>t'.
        'sksg_num_timed_out': t.get('sksg_num_timed_out'),
        # CELL only: the step its edge-overlap criterion stopped at. Carried
        # into the aggregate because fit_time_sec is only interpretable
        # alongside it -- CELL trains to a criterion, not to a step count.
        'cell_steps_taken': t.get('cell_steps_taken'),
    }


def _aggregate():
    results = collect_trials(expt.timing_expt_dir, 'timing_*__*.json',
                             _extract)
    n_cells = sum(len(v) for v in results.values())

    # The aggregate is rebuilt from the per-trial files on disk, but those are
    # untracked while timing_results.json IS tracked -- so in a fresh clone
    # (which has the aggregate and none of its inputs) a run would replace a
    # complete table with whatever few trials it just executed, losing days of
    # compute with no visible symptom. Shrinking is never what the caller
    # wanted; refuse and leave the existing file alone.
    prior = 0
    if os.path.isfile(expt.timing_results_json):
        with open(expt.timing_results_json) as f:
            prior = sum(len(v) for v in json.load(f).values())
    if prior and n_cells < prior:
        print(f'[{_LABEL}] REFUSING to write {expt.timing_results_json}: '
              f'rebuilt from disk it would have {n_cells} cells, down from '
              f'{prior}. The per-trial timing_*__*.json files in '
              f'{expt.timing_expt_dir} are missing (they are untracked, so a '
              'fresh clone has none). Run where the trial outputs live, or '
              'delete the aggregate deliberately if the shrink is intended.')
        return

    with open(expt.timing_results_json, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'[{_LABEL}] aggregated {n_cells} cells '
          f'over {len(results)} datasets -> {expt.timing_results_json}')


def main():
    kinds = sorted({m['kind'] for m in expt.timing_methods})
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--methods', nargs='*', choices=kinds, default=None,
                    metavar='KIND',
                    help='run only these method kinds (%(choices)s). Use '
                         '"--methods ours" to time our sampler in a process '
                         'that never imports torch; see the module docstring.')
    ap.add_argument('--datasets', nargs='*', default=None, metavar='NAME',
                    help='run only these datasets (exact names)')
    ap.add_argument('--threads', nargs='*', type=int, default=None,
                    metavar='N',
                    help='run only these thread counts')
    args = ap.parse_args()

    if args.methods is None and args.datasets is None and args.threads is None:
        trial_filter = None
    else:
        def trial_filter(t):
            return ((args.methods is None or t['kind'] in args.methods)
                    and (args.datasets is None
                         or t['dataset_name'] in args.datasets)
                    and (args.threads is None
                         or t['num_threads'] in args.threads))

    # _aggregate always rebuilds from every trial file on disk, so a filtered
    # run still leaves timing_results.json complete and consistent.
    run_all(expt.timing_schema_json, _make_outfile, _compute, _aggregate,
            label=_LABEL, trial_filter=trial_filter)


if __name__ == '__main__':
    main()
