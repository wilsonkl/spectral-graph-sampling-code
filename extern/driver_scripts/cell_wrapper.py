# Portions of this file are derived from CELL (https://github.com/hheidrich/CELL),
# MIT License, Copyright (c) 2020 Holger Heidrich. graph_from_scores_fast below
# is a bit-identical reimplementation of cell.utils.graph_from_scores and reuses
# its arithmetic verbatim. See THIRD_PARTY_NOTICES.md for the full MIT notice.
"""
CELLWrapper: fit/sample wrapper around the CELL (NetGAN without GAN) model.

No pip install required — the CELL source is added to sys.path from the
cloned repo at extern/CELL/. Run setup first:
    bash extern/setup_scripts/setup_cell.sh

Fit: Adam training of low-rank logit factors W_down (N x H) and W_up (H x N),
     then one stationary-distribution eigs solve to build the scores matrix.
     Training stops at CELL's edge-overlap criterion (eo_limit), NOT after a
     fixed number of steps -- see the eo_limit note on __init__.
Sample: independently draw n graphs from the scores matrix using the graph_from_scores
        procedure from the CELL paper. Sampling is serial (no parallel implementation
        in the original code).
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

_CELL_SRC = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', 'CELL', 'src'))
if _CELL_SRC not in sys.path:
    sys.path.insert(0, _CELL_SRC)

import numpy as np
import networkx as nx
import scipy.sparse as sp
import torch
from threadpoolctl import threadpool_limits

from cell.cell import Cell, EdgeOverlapCriterion
import cell.utils as cell_utils


# --- CELL's graph_from_scores, assembled efficiently -------------------------
# Upstream's graph_from_scores draws one target per node and records each edge
# with FOUR scalar assignments into a csr_matrix that starts empty:
#
#     target_g = sp.csr_matrix(scores_matrix.shape)
#     for n in range(N):
#         target = np.random.choice(N, p=scores_matrix[n] / degrees[n])
#         target_g[n, target] = 1
#         target_g[target, n] = 1
#
# Every one of those assignments changes the sparsity structure, so scipy
# reallocates indices/indptr/data each time -- the SparseEfficiencyWarning it
# emits on every call. Profiled per draw, those writes are 68-77% of the whole
# draw and 5-8x the cost of the sampling they record (Health: 0.494 s of CSR
# churn against 0.104 s of np.random.choice).
#
# That is an artefact of the data structure, not of CELL's method, and it is
# charged to CELL twice over: once per criterion check during fit, and 100
# times in the sampling column. So we assemble the same edges from COO
# triplets in one shot instead.
#
# This is an ASSEMBLY change only. The arithmetic is untouched and the RNG is
# consumed in the identical order with identical arguments, so the output is
# bit-identical to upstream's, not merely distributionally equal -- asserted
# over all 11 datasets x 25 seeds by py/validate_cell_native.py. Keep it that
# way: anything that alters a draw would make the timing comparison report a
# method other than CELL's.
def graph_from_scores_fast(scores_matrix, n_edges):
    """Bit-identical drop-in for cell.utils.graph_from_scores."""
    N = scores_matrix.shape[0]
    shape = scores_matrix.shape

    # Upstream mutates the caller's array here; Cell.sample_graph relies on
    # passing _scores_matrix in uncopied, so preserve the in-place zeroing.
    np.fill_diagonal(scores_matrix, 0)
    degrees = scores_matrix.sum(1)

    targets = np.empty(N, dtype=np.intp)
    for n in range(N):
        targets[n] = np.random.choice(N, p=scores_matrix[n] / degrees[n])

    nodes = np.arange(N, dtype=np.intp)
    rows = np.concatenate((nodes, targets))
    cols = np.concatenate((targets, nodes))
    target_g = _binary_csr(rows, cols, shape)

    # Upstream reads target_g.sum() -- the count of distinct stored entries,
    # which is what _binary_csr produces after collapsing duplicates.
    diff = np.round((2 * n_edges - target_g.sum()) / 2)
    if diff > 0:
        triu = np.triu(scores_matrix)
        triu[target_g.nonzero()] = 0
        triu = triu / triu.sum()

        triu_ixs = np.triu_indices_from(scores_matrix)
        extra_edges = np.random.choice(
            triu_ixs[0].shape[0], replace=False, p=triu[triu_ixs], size=int(diff)
        )
        er, ec = triu_ixs[0][extra_edges], triu_ixs[1][extra_edges]
        rows = np.concatenate((rows, er, ec))
        cols = np.concatenate((cols, ec, er))
        target_g = _binary_csr(rows, cols, shape)

    return target_g


def _binary_csr(rows, cols, shape):
    """CSR with 1.0 at every (row, col) pair, duplicates collapsed to one."""
    # coo -> csr sums duplicates, which is why the data is overwritten rather
    # than trusted: a node picked as a target twice must still weigh 1, exactly
    # as repeated `target_g[i, j] = 1` assignments would leave it.
    g = sp.csr_matrix((np.ones(rows.shape[0]), (rows, cols)), shape=shape)
    g.data[:] = 1.0
    return g


# Installed over upstream so that CELL's OWN call path uses it too:
# EdgeOverlapCriterion -> Cell.sample_graph -> utils.graph_from_scores. Patching
# is the only way to reach that inner call, since extern/CELL is an unmodified
# upstream clone (untracked, restored by setup_cell.sh) and must stay pristine.
# _graph_from_scores_upstream is kept so the validator can diff against it.
graph_from_scores_upstream = cell_utils.graph_from_scores
cell_utils.graph_from_scores = graph_from_scores_fast


# --- parallel sampling worker -----------------------------------------------
# graph_from_scores is a per-node Python loop (np.random.choice + scalar CSR
# writes): most of its time is spent in Python bytecode holding the GIL, so a
# ThreadPoolExecutor would not parallelize it. Each sample is independent
# given the fitted scores matrix, so we fan out across worker processes
# instead, following the _init/_worker/global-dict pattern used in
# table1_quality/run.py. initializer sends the scores matrix once per worker
# rather than once per sample.
_W = {}


def _sample_init(scores_matrix, n_edges):
    _W['scores_matrix'] = scores_matrix
    _W['n_edges'] = n_edges


def _sample_worker(seed):
    # Returns the scipy adjacency graph_from_scores produced, NOT an nx.Graph.
    # The conversion is the wrapper's, not CELL's, and doing it here would put
    # a dict-of-dict-of-dicts through the pool's pickle round trip -- the
    # parent deserializes those one task at a time with no overlap. A CSR
    # matrix is three numpy arrays and costs almost nothing to ship.
    np.random.seed(seed)
    return cell_utils.graph_from_scores(_W['scores_matrix'].copy(), _W['n_edges'])


class CELLWrapper:
    """CELL with explicit fit/sample split for timing comparisons."""

    def __init__(self, H: int = 100, steps: int = 200, lr: float = 0.01,
                 eo_limit: float = 0.52, eo_invoke_every: int = 10):
        """
        eo_limit is CELL's edge-overlap stopping criterion, and installing it is
        REQUIRED to reproduce the paper: CELL does not stop on its own. The 52%
        rule lives in the optional EdgeOverlapCriterion callback, which only
        takes effect if the caller passes it to Cell(..., callbacks=[...]).
        Omitting it (as this wrapper originally did) runs all `steps` Adam
        iterations and drives the model to 93-99% overlap with the exemplar --
        an unintended, memorizing configuration of CELL.

        `steps` is therefore a CEILING the criterion normally preempts, not the
        step count taken. Pass eo_limit=None to disable the criterion and train
        for exactly `steps` steps.

        Do not be tempted by Cell.train()'s `EO_criterion` keyword: it is never
        referenced in that method's body and silently does nothing.
        """
        self.H = H
        self.steps = steps
        self.lr = lr
        self.eo_limit = eo_limit
        self.eo_invoke_every = eo_invoke_every
        self._cell = None
        self._n_edges = None
        self._scores_matrix = None
        self.steps_taken = None

    def fit(self, G: nx.Graph, num_threads: int = 1) -> 'CELLWrapper':
        """Fit CELL on G. num_threads caps both PyTorch and BLAS parallelism."""
        torch.set_num_threads(num_threads)
        A = nx.adjacency_matrix(G)    # returns scipy csr_matrix
        H = min(self.H, G.number_of_nodes())
        callbacks = ([] if self.eo_limit is None else
                     [EdgeOverlapCriterion(self.eo_invoke_every,
                                           edge_overlap_limit=self.eo_limit)])
        with threadpool_limits(limits=num_threads):
            self._cell = Cell(A, H, callbacks=callbacks)
            self._cell.train(
                steps=self.steps,
                optimizer_fn=torch.optim.Adam,
                optimizer_args={'lr': self.lr},
            )
            # One stationary-distribution eigs solve: also capped. Needed only
            # when the criterion did NOT fire (eo_limit=None, or the limit
            # never reached within self.steps). When it did fire, its last
            # check already solved from the same W -- train() breaks out
            # immediately after the callback, so no Adam step has touched W
            # since -- and repeating the solve is pure cost charged to CELL.
            # scores_matrix_needs_update is CELL's own guard for exactly this
            # (Cell.sample_graph consults it); train() sets it True on entry
            # and update_scores_matrix clears it.
            #
            # One side effect to be aware of: Cell.sample_graph passes
            # _scores_matrix to graph_from_scores WITHOUT copying, and
            # graph_from_scores starts with np.fill_diagonal(scores_matrix, 0).
            # So a fired criterion leaves the model's scores matrix with a
            # zeroed diagonal, and the old unconditional re-solve was silently
            # restoring it. That is immaterial: graph_from_scores zeroes the
            # diagonal again before it computes degrees, and it is the only
            # consumer of _scores_matrix anywhere in this repo. Verified
            # directly -- guarded vs unconditional agree off-diagonal to 1e-10
            # (ARPACK's random start vector), and differ only on the diagonal.
            if self._cell.scores_matrix_needs_update:
                self._cell.update_scores_matrix()
        # Where training actually stopped. Under the criterion this is well
        # below self.steps, and the gap between the two is the whole difference
        # between reproducing CELL and memorizing the exemplar, so it is worth
        # recording per fit rather than inferring from the config.
        self.steps_taken = int(self._cell.step)
        # Copy out scores matrix so sample() doesn't need the Cell object internals.
        self._scores_matrix = self._cell._scores_matrix.copy()
        self._n_edges = int(G.number_of_edges())
        return self

    def sample_adj(self, n_samples: int, seed: int = 0,
                   num_threads: int = 1) -> list:
        """Draw n_samples adjacency matrices -- CELL's native output.

        graph_from_scores returns a scipy sparse adjacency; turning it into an
        nx.Graph is this wrapper's convenience, not part of CELL. Timing
        comparisons should measure each method to the point where it has
        produced its sample in its own representation, so they call this.

        num_threads > 1 fans sampling out across worker processes (see
        _sample_worker); num_threads=1 keeps the original serial RNG stream
        (a single np.random.seed(seed) call followed by n_samples draws).
        """
        if self._scores_matrix is None:
            raise RuntimeError("call fit() first")
        if num_threads <= 1:
            np.random.seed(seed)
            return [cell_utils.graph_from_scores(
                        self._scores_matrix.copy(), self._n_edges)
                    for _ in range(n_samples)]

        seeds = [seed + i for i in range(n_samples)]
        with ProcessPoolExecutor(
                max_workers=min(num_threads, n_samples),
                initializer=_sample_init,
                initargs=(self._scores_matrix, self._n_edges)) as pool:
            return list(pool.map(_sample_worker, seeds))

    def sample(self, n_samples: int, seed: int = 0, num_threads: int = 1) -> list:
        """Draw n_samples graphs. Returns list of nx.Graph.

        Convenience wrapper over sample_adj: the conversion happens here in the
        parent, so callers that do not need networkx objects can skip it. The
        draws themselves are unchanged -- same RNG stream, same graphs -- so
        anything consuming these samples sees exactly what it saw before.
        """
        return [nx.from_scipy_sparse_array(adj)
                for adj in self.sample_adj(n_samples, seed=seed,
                                           num_threads=num_threads)]
