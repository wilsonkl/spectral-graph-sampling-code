"""
SpectralGraphSampler -- one object for the whole pipeline: fit a spectral
embedding of an exemplar graph, (auto-)select a sampling temperature, draw
samples, and score them for spectral fidelity. Mirrors SpectralGraphEmbedding's
sklearn-style API.

Parallelism:
one `num_threads` knob placed where the parallelism actually is --
  * the exemplar eigendecomposition is ONE big solve, so it runs under
    `threadpool_limits(num_threads)` (num_threads BLAS threads);
  * the per-sample draws are MANY small independent solves, so they run as
    num_threads worker processes, each pinned to BLAS=1 (no oversubscription).
The draw+score work is flattened over the (sigma x sample) product into one pool
so both the temperature grid search and the sample draws get near-linear speedup.
`num_threads == 1` runs in-process (no pool / IPC) as an honest baseline.

Worker data sharing: probs vectors (one per sigma, O(n^2) to build) are
precomputed in the parent process, stored in _SHARED, and inherited by all
worker processes via fork copy-on-write. Jobs carry only (sidx, seed_start,
count); workers index _SHARED['probs'][sidx] directly. This eliminates the
redundant per-task rebuilds that were the dominant serial anchor.

Solver policy (see spectral_utils.use_dense): dense eigh for small/dense graphs,
sparse eigsh for large sparse ones, applied consistently at the exemplar
embedding, its eigenvalues, and every per-draw LCC.

Sample-diversity metrics (the seminorm ||G||_{G*}) are intentionally NOT computed
here -- they live in the reporting layer so the common path does no extra work.
"""

import os
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from typing import Callable, NamedTuple, Optional, Union

import networkx as nx
import numpy as np
from threadpoolctl import threadpool_limits

from sampling import filterLargestComponent
from systematic_pps import sample_systematic_pps
from spectralgraphembedding import SpectralGraphEmbedding
from spectral_utils import (normalized_laplacian_evals, lcc_edges,
                            lcc_normalized_laplacian_evals,
                            spectral_deviation_metrics, use_dense)

# Loose eigsh tolerance for the per-draw objective: eigenvalue error ~1e-8,
# negligible against the Monte-Carlo noise of the objective, ~1.2-1.4x faster.
_OBJECTIVE_EIGSH_TOL = 1e-4

_VALID_METRICS = ('l2_dev', 'lambda2_rel_err', 'mean_rel_err')

# Oversubscription factor for the temperature grid: aim for this many tasks per
# worker so task count >> num_threads and work-stealing absorbs the cold-sigma
# eigsh tail. Applies ONLY when there is more than one sigma -- see _jobs.
_TASKS_PER_WORKER = 6


class TemperatureResult(NamedTuple):
    sigma_opt: float          # sigma at the grid's minimum objective
    metric_at_opt: float      # mean metric at sigma_opt
    log_sigma_opt: float      # log(sigma_opt)
    log2_grid: np.ndarray     # grid in log2(sigma)
    objective_curve: np.ndarray   # mean metric per grid point
    noise: np.ndarray         # std-error of the mean per grid point
    sel_idx: int              # argmin of objective_curve; index of sigma_opt in the grid


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Shared state: set by parent before fork; inherited by workers via CoW.
# Workers read only (except _limiter which is per-process).
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
_SHARED = {}


@lru_cache(maxsize=8)
def _tril_indices(n):
    # n is fixed for a sampler's lifetime, but _build_probs is called once per
    # sigma in the temperature grid; cache
    # the index arrays instead of rebuilding them on every call.
    return np.tril_indices(n, k=-1)


def _build_probs(coords, sigma):
    """L1-normalized lower-triangle edge weights exp(-d^2/sigma) from the n-by-K
    embedding `coords`. Equivalent to getL1Vec(getLowerTriangleVector(emb, sigma, n)),
    but from the small n-by-K coordinates (~200KB) instead of the n-by-n distance
    matrix (~tens of MB)."""
    sq = np.einsum('ij,ij->i', coords, coords)
    d2 = sq[:, None] + sq[None, :] - 2.0 * (coords @ coords.T)
    np.maximum(d2, 0.0, out=d2)          # clamp tiny negatives from roundoff
    w = np.exp(-d2 / sigma)
    rows, cols = _tril_indices(coords.shape[0])
    flat = w[rows, cols]
    return flat / np.linalg.norm(flat, 1)


def _worker_limit():
    """Worker initializer: pin BLAS to 1 thread for this process lifetime.
    All other data is already in _SHARED via fork inheritance."""
    _SHARED['_limiter'] = threadpool_limits(limits=1)


def _draw_edges(probs, seed):
    """Draw one sample's edge list, nx-free. Returns (rows, cols).

    The single draw primitive: the scoring path and the sampling path both go
    through this, so a drawn graph is the same object of study whether it is
    being scored during temperature selection or returned to the caller.
    Decodes flat lower-triangle indices back to (row, col) -- for flat index k,
    row = i + 1 where i = floor((sqrt(1 + 8k) - 1) / 2), col = k - i(i+1)/2.
    """
    idx = np.asarray(sample_systematic_pps(probs, _SHARED['m'], seed=seed))
    i = np.floor((np.sqrt(1 + 8 * idx) - 1) / 2).astype(int)
    j = idx - (i * (i + 1) // 2)
    return i + 1, j


def _score_one(probs, seed):
    """Draw one sample and score its spectral fidelity.
    Returns the scalar metric, or None if the LCC is too small to compare."""
    rows, cols = _draw_edges(probs, seed)
    h_evals, _ = lcc_normalized_laplacian_evals(
        rows, cols, _SHARED['n'], _SHARED['K'], normalized=True, seed=seed,
        tol=_OBJECTIVE_EIGSH_TOL, sparse=_SHARED['sparse'])
    if h_evals is None:
        return None
    metric, ex, K = _SHARED['metric'], _SHARED['ex_evals'], _SHARED['K']
    if callable(metric):
        return metric(h_evals, ex, K)
    l2, lam2, mean_rel = spectral_deviation_metrics(h_evals, ex, K)
    return {'l2_dev': l2, 'lambda2_rel_err': lam2, 'mean_rel_err': mean_rel}[metric]


def _score_task(job):
    sidx, seed_start, count = job
    probs = _SHARED['probs'][sidx]
    scores = [_score_one(probs, seed_start + t) for t in range(count)]
    return sidx, [s for s in scores if s is not None]


def _draw_task(job):
    """Draw `count` samples and return their LCC edge lists.

    Returns int32 arrays rather than nx.Graph objects. A returned graph is a
    dict-of-dict-of-dicts that the worker pickles and the PARENT deserializes
    one task at a time with no overlap -- measured at 5-72% of the 20-thread
    wall, and 245 MB of pipe traffic for 100 CV_Roman_Forum draws against 70
    bytes per task on the scoring path. Edge arrays cut the payload ~4x and the
    deserialization to nothing. Callers wanting nx.Graph objects get them from
    sample(), which rebuilds in the parent.
    """
    sidx, seed_start, count = job
    probs = _SHARED['probs'][sidx]
    out = []
    for t in range(count):
        rows, cols = _draw_edges(probs, seed_start + t)
        rows, cols, node_ids = lcc_edges(rows, cols, _SHARED['n'])
        out.append((rows.astype(np.int32), cols.astype(np.int32),
                    None if node_ids is None else node_ids.astype(np.int32)))
    return sidx, out


_TIMED_PHASES = ('probs_build_sec', 'pool_enter_sec', 'map_sec', 'pool_exit_sec',
                 'assemble_sec', 'graph_build_sec')


def _finish_timing(timing, t0):
    """Close out a phase-timing dict: total, and the residual it leaves.

    unaccounted_sec is the honesty check -- if the named phases stop covering
    the call, it grows instead of the discrepancy hiding somewhere unmeasured.
    """
    timing['total_sec'] = time.perf_counter() - t0
    timing['unaccounted_sec'] = timing['total_sec'] - sum(
        timing[p] for p in _TIMED_PHASES)
    return timing


def draw_to_graph(draw, n):
    """Build the nx.Graph for one sample_edges() draw, labelled as the exemplar.

    Public because more than one caller needs it: sample() below, and any
    consumer that takes the cheap edge-array output and materializes graphs
    itself (Table 1 scores draws in its own worker pool). Keeping the labelling
    rule in one place is the point -- a second copy is how the sampling and
    scoring paths drifted apart before.

    node_ids is None for a draw that came out connected, in which case the LCC
    is all n nodes and the edge labels are already the exemplar's.
    """
    rows, cols, node_ids = draw
    H = nx.Graph()
    if node_ids is None:
        H.add_nodes_from(range(n))
        H.add_edges_from(zip(rows.tolist(), cols.tolist()))
    else:
        H.add_nodes_from(node_ids.tolist())
        H.add_edges_from(zip(node_ids[rows].tolist(), node_ids[cols].tolist()))
    return H


def _chunk_sizes(n_samples, n_chunks):
    base, rem = divmod(n_samples, n_chunks)
    return [base + (1 if c < rem else 0) for c in range(n_chunks) if base + (1 if c < rem else 0) > 0]


class SpectralGraphSampler:
    """Fit an exemplar, (auto-)select a temperature, draw and score samples."""

    def __init__(self, num_threads: Optional[int] = None):
        self.num_threads = num_threads or os.cpu_count() or 1
        # Phase timings of the most recent _run / sample call. Populated on
        # every call (see _run); None until one has happened.
        self.last_run_timing = None
        self.last_sample_timing = None
        self._reset()

    def _reset(self):
        self.G = None
        self.n = self.m = self.K = None
        self.dense = None            # solver choice for this exemplar
        self.emb = None
        self.coords = None           # n-by-K embedding coordinates
        self.ex_evals = None
        self._temperature = None
        self.temperature_result = None

    # -- fit ------------------------------------------------------------------
    def fit(self, G: nx.Graph, K: int, *, solver: str = "auto",
            temperature: Union[str, float] = "auto",
            seed: int = 0, **temperature_kwargs) -> "SpectralGraphSampler":
        """Embed the exemplar and pick the eig solver, then (by default) auto-select
        the temperature. `solver` in {"auto","dense","sparse"}. `temperature` is
        "auto" (grid search), or a known sigma to set directly. Extra keyword args
        are forwarded to set_temperature. The normalized Laplacian and eigenvalue
        scaling are always used."""
        self._reset()
        G = nx.convert_node_labels_to_integers(G)
        self.G, self.n, self.m, self.K = G, G.number_of_nodes(), G.number_of_edges(), K

        if solver == "auto":
            self.dense = use_dense(self.n, self.m)
        elif solver in ("dense", "sparse"):
            self.dense = (solver == "dense")
        else:
            raise ValueError(f"solver must be 'auto'|'dense'|'sparse'; got {solver!r}")

        # ONE eigendecomposition of the exemplar's normalized Laplacian, given all
        # num_threads BLAS threads. It yields both the embedding vectors AND the
        # eigenvalues, so ex_evals is just a slice of emb.evals -- not a second solve.
        with threadpool_limits(limits=self.num_threads):
            self.emb = SpectralGraphEmbedding(
                normalized=True, k=K, doScale=True, doSparse=not self.dense, seed=seed)
            self.emb.fit(G)
        self.coords = np.ascontiguousarray(self.emb.getEmbedding())
        self.ex_evals = np.sort(self.emb.evals)[:K + 1]

        if temperature == "auto":
            self.set_temperature(seed=seed, **temperature_kwargs)
        elif isinstance(temperature, (int, float)):
            self.temperature = float(temperature)
        elif temperature is not None:
            raise ValueError(f"temperature must be 'auto', a number, or None; got {temperature!r}")
        return self

    # -- temperature ----------------------------------------------------------
    @property
    def temperature(self):
        return self._temperature

    @temperature.setter
    def temperature(self, sigma):
        if sigma is not None and sigma <= 0:
            raise ValueError(f"temperature (sigma) must be positive; got {sigma}")
        self._temperature = None if sigma is None else float(sigma)

    def set_temperature(self, *, metric: Union[str, Callable] = 'mean_rel_err',
                        sigma_lo: float = 2 ** -7, sigma_hi: float = 1.0,
                        resolution: float = 0.25, n_samples: int = 10,
                        seed: int = 0) -> TemperatureResult:
        """Grid-search temperature selection.
        Scans a fixed log2(sigma) grid and stores the sigma with the lowest mean
        objective (ties -- vanishingly rare given Monte-Carlo noise -- broken
        toward the smaller/colder sigma, i.e. plain np.argmin: no bias toward
        warmer temperatures). Returns (and stores) the full TemperatureResult."""
        self._check_fitted()
        if not (callable(metric) or metric in _VALID_METRICS):
            raise ValueError(f"metric must be one of {_VALID_METRICS} or a callable; got {metric!r}")
        if sigma_hi <= sigma_lo or sigma_lo <= 0 or resolution <= 0:
            raise ValueError("require 0 < sigma_lo < sigma_hi and resolution > 0")

        log2_lo, log2_hi = np.log2(sigma_lo), np.log2(sigma_hi)
        n_points = int(round((log2_hi - log2_lo) / resolution)) + 1
        log2_grid = np.linspace(log2_lo, log2_hi, n_points)
        sigmas = 2.0 ** log2_grid

        per_sigma = self._draw_and_score(sigmas, n_samples, metric, seed)
        obj = np.array([np.mean(s) if s else np.inf for s in per_sigma])
        noise = np.array([(np.std(s) / np.sqrt(len(s))) if s else 0.0 for s in per_sigma])

        sel_idx = int(np.argmin(obj))

        self.temperature = float(sigmas[sel_idx])
        self.temperature_result = TemperatureResult(
            sigma_opt=float(sigmas[sel_idx]), metric_at_opt=float(obj[sel_idx]),
            log_sigma_opt=float(np.log(sigmas[sel_idx])), log2_grid=log2_grid,
            objective_curve=obj, noise=noise, sel_idx=sel_idx)
        return self.temperature_result

    # -- sample / score -------------------------------------------------------
    def sample_edges(self, n: int, *, seed: int = 0):
        """Draw n samples at the current temperature, as LCC edge lists.

        The sampler's native output, and the cheapest thing it can produce: a
        list of n (rows, cols, node_ids) int32 triples, where rows/cols index a
        contiguous 0..n_lcc-1 relabelling of the largest connected component and
        node_ids gives each new label's index in the exemplar (None when the
        draw was already connected, so nothing was relabelled).

        Prefer this to sample() when you do not need networkx objects -- for a
        scoring or throughput loop it avoids building n graphs and, in the
        parallel case, avoids serializing them between processes.
        """
        self._check_temperature()
        t0 = time.perf_counter()
        tagged = self._run(self._jobs([self._temperature], n, seed), _draw_task,
                           [self._temperature], 'mean_rel_err')
        t1 = time.perf_counter()
        draws = []
        for _, ds in tagged:
            draws.extend(ds)
        # Full decomposition of this call: the _run phases plus the parent-side
        # assembly, and the total they have to add up to. 'unaccounted_sec' is
        # the residual, and is what tells us the phase list is complete.
        timing = dict(self.last_run_timing)
        timing['assemble_sec'] = time.perf_counter() - t1
        timing['graph_build_sec'] = 0.0   # sample() fills this in
        timing['num_samples'] = n
        self.last_sample_timing = _finish_timing(timing, t0)
        return draws

    def sample(self, n: int, *, seed: int = 0):
        """Draw n sample graphs at the current temperature (LCC-filtered).

        Convenience wrapper over sample_edges: the graphs are built here in the
        parent, so the cost of materializing networkx objects is the caller's
        and is not paid inside the worker pool. Node labels match the exemplar's
        (as the previous nx subgraph-copy path produced), not the compacted
        0..n_lcc-1 indices sample_edges returns.
        """
        t0 = time.perf_counter()
        draws = self.sample_edges(n, seed=seed)
        timing = self.last_sample_timing        # already a fresh dict
        t1 = time.perf_counter()
        graphs = [draw_to_graph(d, self.n) for d in draws]
        timing['graph_build_sec'] = time.perf_counter() - t1
        self.last_sample_timing = _finish_timing(timing, t0)
        return graphs

    def score(self, H: nx.Graph, *, metric: Union[str, Callable] = 'mean_rel_err'):
        """Spectral fidelity of one sample graph H vs the exemplar (temperature-free).
        Diversity/seminorm is deliberately not computed here (reporting layer)."""
        self._check_fitted()
        H = filterLargestComponent(H) if not nx.is_connected(H) else H
        if H.number_of_nodes() <= self.K:
            return None
        h_evals = normalized_laplacian_evals(H, self.K, normalized=True,
                                             sparse=not self.dense)
        if callable(metric):
            return metric(h_evals, self.ex_evals, self.K)
        l2, lam2, mean_rel = spectral_deviation_metrics(h_evals, self.ex_evals, self.K)
        return {'l2_dev': l2, 'lambda2_rel_err': lam2, 'mean_rel_err': mean_rel}[metric]

    def sample_and_score(self, n: int, *, metric: Union[str, Callable] = 'mean_rel_err',
                         seed: int = 0):
        """Draw and fidelity-score n samples at the current temperature, in parallel.
        Returns the list of scores (None draws dropped). The reusable primitive."""
        self._check_temperature()
        return self._draw_and_score([self._temperature], n, metric, seed)[0]

    # -- internals ------------------------------------------------------------
    def _draw_and_score(self, sigmas, n_samples, metric, seed):
        tagged = self._run(self._jobs(sigmas, n_samples, seed), _score_task, sigmas, metric)
        per_sigma = [[] for _ in sigmas]
        for sidx, scores in tagged:
            per_sigma[sidx].extend(scores)
        return per_sigma

    def _jobs(self, sigmas, n_samples, seed):
        """Flatten (sigma x sample) into pool tasks.

        Task size is chosen by whether the tasks are homogeneous, because the
        two callers are in genuinely different regimes:

        * Temperature grid (many sigmas). Per-draw cost varies a lot across the
          grid -- cold sigmas produce sparser draws whose eigsh takes longer --
          so the makespan is set by a straggler. Oversubscribe by
          _TASKS_PER_WORKER and let work-stealing absorb the tail.

        * Sampling (one sigma). Every task draws from the same distribution at
          the same size, so cost is near-uniform and stealing has nothing to
          balance. Oversubscription then buys nothing and costs a dispatch per
          task: one chunk per worker is the minimum-overhead split that still
          uses every worker.

        The second case used to fall out of the first as ~120 tasks capped at
        n_samples -- i.e. 100 tasks of ONE draw. That was harmless while each
        draw carried an nx.Graph construction, and became the dominant cost once
        it did not: draws now run 0.8-228 ms, against a pool spawn measured in
        hundreds of ms, so per-draw tasks were nearly all overhead.

        Either way each sigma's chunks partition 0..n_samples-1, so the multiset
        of seeds -- and therefore the draws themselves -- does not depend on how
        the work is chunked.
        """
        if len(sigmas) == 1:
            chunks_per_sigma = min(n_samples, self.num_threads)
        else:
            target = max(self.num_threads * _TASKS_PER_WORKER, len(sigmas))
            chunks_per_sigma = min(n_samples, max(1, round(target / len(sigmas))))
        jobs = []
        for sidx in range(len(sigmas)):
            offset = 0
            for count in _chunk_sizes(n_samples, chunks_per_sigma):
                jobs.append((sidx, seed + offset, count))
                offset += count
        return jobs

    def _run(self, jobs, task_fn, sigmas, metric):
        # Phase timings are recorded into last_run_timing on every call. Only the
        # map phase is parallel: probs construction is O(n^2) in the parent, and
        # pool setup/teardown are serial. Table 3's sample column was running
        # 2-3 s slower than the pool loop alone, and attributing that gap needs
        # the phases separated, not the total. Cost is a few perf_counter calls.
        t0 = time.perf_counter()
        # Precompute probs once per sigma in the parent; workers inherit via fork CoW.
        _SHARED.clear()
        _SHARED.update({
            'probs': [_build_probs(self.coords, s) for s in sigmas],
            'ex_evals': self.ex_evals,
            'm': self.m,
            'n': self.n,
            'K': self.K,
            'sparse': not self.dense,
            'metric': metric,
        })
        timing = {
            'num_threads': self.num_threads,
            'num_tasks': len(jobs),
            'num_sigmas': len(sigmas),
            'probs_build_sec': time.perf_counter() - t0,
            'pool_enter_sec': 0.0,
            'pool_exit_sec': 0.0,
        }

        if self.num_threads == 1:                        # honest single-thread baseline
            t0 = time.perf_counter()
            with threadpool_limits(limits=1):
                out = [task_fn(job) for job in jobs]
            timing['map_sec'] = time.perf_counter() - t0
            self.last_run_timing = timing
            return out

        t0 = time.perf_counter()
        with ProcessPoolExecutor(max_workers=self.num_threads,
                                 initializer=_worker_limit) as pool:
            # Workers are forked lazily on first submit, so the fork cost lands
            # in map_sec rather than here; pool_enter_sec is the executor object
            # alone and is expected to be near zero.
            timing['pool_enter_sec'] = time.perf_counter() - t0
            t1 = time.perf_counter()
            out = list(pool.map(task_fn, jobs))
            timing['map_sec'] = time.perf_counter() - t1
            t2 = time.perf_counter()
        # Measured after the block: __exit__ shuts the pool down and joins every
        # worker, which is serial parent-side cost the map phase does not see.
        timing['pool_exit_sec'] = time.perf_counter() - t2
        self.last_run_timing = timing
        return out

    def _check_fitted(self):
        if self.emb is None:
            raise RuntimeError("call fit(...) before this operation")

    def _check_temperature(self):
        self._check_fitted()
        if self._temperature is None:
            raise RuntimeError("no temperature set; call set_temperature(...) or fit(temperature='auto')")
