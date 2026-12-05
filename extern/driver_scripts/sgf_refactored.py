"""
SGF (Spectral Graph Forge) refactored for fair timing comparison.

NetworkX's spectral_graph_forge() reruns eigh() on every call. This module
exposes a proper fit/sample split: eigh() runs once in fit(), then N samples
are drawn in parallel via fork copy-on-write — the same pattern as our sampler.

sgf_level (= K) is the number of adjacency-matrix eigenvectors retained
(those with largest absolute eigenvalue), matching our method's K=10 so both
methods operate with the same number of "structural" directions.
"""

import numpy as np
import networkx as nx
from concurrent.futures import ProcessPoolExecutor
from threadpoolctl import threadpool_limits

# Shared state: set by parent before fork, inherited by workers via CoW.
_SGF = {}


def _sgf_worker(seed):
    evecs_k = _SGF['evecs_k']   # n × K
    evals_k = _SGF['evals_k']   # K
    n = _SGF['n']
    rng = np.random.default_rng(seed)
    # Rank-K adjacency reconstruction, clipped to [0,1] as a Bernoulli probability.
    B = (evecs_k * evals_k) @ evecs_k.T
    np.clip(B, 0.0, 1.0, out=B)
    np.fill_diagonal(B, 0.0)
    # Vectorised upper-triangle Bernoulli sampling (replaces NetworkX's Python loop).
    i, j = np.triu_indices(n, k=1)
    drawn = rng.random(len(i)) < B[i, j]
    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_edges_from(zip(i[drawn].tolist(), j[drawn].tolist()))
    return G


def _sgf_limit():
    _SGF['_limiter'] = threadpool_limits(limits=1)


class SGFRefactored:
    """SGF with explicit fit/sample split and parallel sampling."""

    def __init__(self, sgf_level=10):
        self.sgf_level = sgf_level

    def fit(self, G, num_threads=1):
        """One-time adjacency-matrix eigendecomposition under num_threads BLAS threads."""
        A = nx.to_numpy_array(G)
        n = A.shape[0]
        level = min(self.sgf_level, n)
        with threadpool_limits(limits=num_threads):
            evals, evecs = np.linalg.eigh(A)
        k_idx = np.argsort(np.abs(evals))[::-1][:level]
        self._evecs_k = np.ascontiguousarray(evecs[:, k_idx])
        self._evals_k = evals[k_idx]
        self._n = n
        return self

    def sample(self, n_samples, num_threads=1, seed=0):
        """Draw n_samples graphs. num_threads > 1 uses a process pool (fork CoW)."""
        _SGF.clear()
        _SGF.update({'evecs_k': self._evecs_k, 'evals_k': self._evals_k, 'n': self._n})
        seeds = range(seed, seed + n_samples)
        if num_threads == 1:
            with threadpool_limits(limits=1):
                return [_sgf_worker(s) for s in seeds]
        with ProcessPoolExecutor(max_workers=num_threads, initializer=_sgf_limit) as pool:
            return list(pool.map(_sgf_worker, seeds))
