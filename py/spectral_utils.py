"""
spectral_utils.py

Lightweight Laplacian-eigenvalue computation, shared by the exemplar and by
every neighbor in the neighborhood experiments.

This deliberately does *not* go through SpectralGraphEmbedding: that class also
builds the n-by-n pairwise-distance matrix via an O(n^2) Python loop, which the
eigenvalue analysis does not need. We only want the low end of the Laplacian 
spectrum here.

Eigenvalue convention matches the rest of the project: evals[0] is the (~0) null
eigenvalue. Callers keep it (so disconnected graphs are visible as extra ~0
eigenvalues) and discard it during analysis.
"""

import networkx as nx
import numpy as np
from scipy.sparse import csr_matrix, coo_matrix, diags, identity
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh


def normalized_laplacian_evals(G, num_evals, normalized=True, sparse=True, seed=0, tol=0):
    """
    Return the `num_evals + 1` smallest eigenvalues of G's Laplacian (including
    the null eigenvalue at index 0), sorted ascending.

    params:
        G          - a networkx graph
        num_evals  - number of non-trivial eigenvalues wanted (the null
                     eigenvalue is returned in addition to these)
        normalized - use the normalized Laplacian if True, else the standard one
        sparse     - use sparse eigsh(which='SM') if True, else dense eigh
        seed       - starting-vector seed for the sparse eigensolver, so eigsh is
                     bit-reproducible (its default v0 is random). Only affects the
                     convergence path, not the converged eigenvalues (~1e-15).
        tol        - eigsh relative tolerance (0 = machine precision). Loosening to
                     ~1e-4 speeds eigsh ~1.2-1.4x with eigenvalue error ~1e-8, which
                     is negligible for the noisy Monte-Carlo objective in
                     temperature selection but not wanted for final reported metrics.

    Returns a 1-D numpy array of length min(num_evals + 1, n).
    """
    n = G.number_of_nodes()
    if num_evals > n:
        raise ValueError(
            f'num_evals={num_evals} exceeds graph size n={n}; '
            f'at most n-1={n - 1} non-trivial eigenvalues exist'
        )
    want = min(num_evals + 1, n)

    if normalized:
        L_sparse = nx.normalized_laplacian_matrix(G)
    else:
        L_sparse = nx.laplacian_matrix(G)

    if sparse and want < n:
        L = csr_matrix.asfptype(L_sparse)
        ncv = min(3 * want, n)
        # Shift-invert around a point just below the spectrum (Laplacian
        # eigenvalues are >= 0) instead of which='SM': plain 'SM' mode runs
        # ARPACK without a spectral transform and converges far too slowly
        # for the smallest eigenvalues on graphs of any real size. sigma must
        # stay off 0 exactly, since L is singular there (connected graphs
        # have a 1-dimensional null space) and shift-invert needs to factor
        # (L - sigma*I).
        # Seeded starting vector so eigsh is bit-reproducible: its default v0 is a
        # random vector, which leaves the converged eigenvalues unchanged to
        # ~1e-15 but makes them differ run-to-run. Averaged over samples and fed
        # through temperature selection, that jitter makes the search
        # nondeterministic. The seed propagates from the caller so a chosen seed
        # controls this too.
        v0 = np.random.default_rng(seed).standard_normal(L.shape[0])
        evals = eigsh(L, k=want, sigma=-1e-5, which="LM", ncv=ncv, return_eigenvectors=False, v0=v0, tol=tol)
        evals = np.sort(evals)
    else:
        # dense path (also used whenever want == n, where eigsh cannot be applied)
        L = L_sparse.toarray()
        evals = np.linalg.eigvalsh(L)

    return evals[:want]


# --- eig-solver selection policy --------------------------------------------
# Dense eigh is O(n^3) time / O(n^2) memory: best for SMALL or DENSE graphs.
# Sparse shift-invert eigsh is best for LARGE SPARSE graphs (its factorization
# cost grows with fill-in, i.e. with density). Applied consistently at every eig
# site (exemplar embedding, ex_evals, and every per-draw LCC) so one graph uses a
# single solver throughout.
#
# Thresholds calibrated on an AMD EPYC 7H12 (2x64-core) server under BLAS=1
# (worker-process conditions, the hot path). Crossover measured by timing eigh
# vs eigsh(K=10, shift-invert) across the full graph set:
#   n <  500              -> dense wins for all densities
#   500 <= n < 700, avg_deg >= 250  -> dense still wins (very dense CV graphs)
#   n >= 700 or avg_deg < 250       -> sparse wins; density alone is not a
#                                      reliable predictor at large n
_DENSE_MAX_N = 500       # below this: always dense regardless of density
_DENSE_MEDIUM_N = 700    # below this: dense if graph is also very dense
_DENSE_HIGH_DEGREE = 250.0  # avg-degree threshold for medium-n dense-wins zone


def use_dense(n, n_edges):
    """True -> dense eigh, False -> sparse eigsh.
    See threshold comments above for calibration details."""
    if n < _DENSE_MAX_N:
        return True
    avg_degree = 2.0 * n_edges / n if n else 0.0
    return n < _DENSE_MEDIUM_N and avg_degree >= _DENSE_HIGH_DEGREE


def edge_adjacency(rows, cols, n):
    """Symmetric CSR adjacency of the simple undirected graph on n nodes whose
    edges are (rows[k], cols[k]). Edges are given as one triangle, so A + A.T
    symmetrizes with no diagonal and no duplicates."""
    A = coo_matrix((np.ones(np.asarray(rows).shape[0]),
                    (np.asarray(rows), np.asarray(cols))), shape=(n, n)).tocsr()
    return A + A.T


def lcc_node_ids(A):
    """Node indices of A's largest connected component, or None if A is already
    connected (in which case every node is in it, already in order).

    Factored out so the scoring path and the draw path select the SAME
    component. They used to choose independently -- scipy's bincount argmax here
    versus max(nx.connected_components, key=len) in the sampler -- which pick
    different components when two tie for largest. The temperature was therefore
    selected against a slightly different draw distribution than sample()
    returned. One implementation, one tie-break.
    """
    n_comp, labels = connected_components(A, directed=False)
    if n_comp == 1:
        return None
    big = np.bincount(labels).argmax()
    return np.flatnonzero(labels == big)


def lcc_edges(rows, cols, n):
    """Restrict an edge list to its largest connected component.

    Returns (rows_lcc, cols_lcc, node_ids): the edges relabelled to a contiguous
    0..n_lcc-1 range, plus the original node index of each new label so the
    caller can recover the input's labelling. node_ids is None when the graph is
    already connected and nothing was dropped or relabelled.

    Pure scipy/numpy -- no networkx Graph construction or subgraph copy, which
    is what makes this usable inside a worker whose result has to cross a
    process boundary.
    """
    rows = np.asarray(rows)
    cols = np.asarray(cols)
    node_ids = lcc_node_ids(edge_adjacency(rows, cols, n))
    if node_ids is None:
        return rows, cols, None
    # Both endpoints of an edge are in the same component by construction, so
    # testing one of them is enough to select the component's edges.
    relabel = np.full(n, -1, dtype=np.int64)
    relabel[node_ids] = np.arange(node_ids.shape[0])
    keep = relabel[rows] >= 0
    return relabel[rows[keep]], relabel[cols[keep]], node_ids


def lcc_normalized_laplacian_evals(rows, cols, n, num_evals, normalized=True, seed=0,
                                   tol=0, sparse=None):
    """
    Eigenvalues of the largest connected component's (normalized) Laplacian for
    the simple undirected graph on n nodes whose edges are (rows[k], cols[k]),
    computed entirely with scipy.sparse -- no networkx Graph construction or
    subgraph copy. This is the fast path for the temperature-selection objective,
    which only needs the sampled graph's low spectrum.

    Equivalent, to eigsh's convergence tolerance (~1e-12), to building the
    nx.Graph, restricting to its largest connected component, and calling
    normalized_laplacian_evals on it: the normalized-Laplacian spectrum is a
    labelling-invariant of the graph, so node ordering does not matter.

    Returns (evals, n_lcc). `evals` is the length-min(num_evals+1, n_lcc) array of
    smallest eigenvalues (null eigenvalue at index 0), or None if n_lcc <= num_evals
    (LCC too small to compare num_evals non-trivial eigenvalues -- caller skips it).
    """
    A = edge_adjacency(rows, cols, n)
    idx = lcc_node_ids(A)
    if idx is None:
        A_lcc, n_lcc = A, n
    else:
        A_lcc, n_lcc = A[idx][:, idx], idx.shape[0]

    if n_lcc <= num_evals:
        return None, n_lcc

    want = min(num_evals + 1, n_lcc)
    n_edges_lcc = A_lcc.nnz // 2  # A_lcc is symmetric with no diagonal
    deg = np.asarray(A_lcc.sum(axis=1)).ravel()  # all >= 1 within a connected component
    if normalized:
        dinv = diags(1.0 / np.sqrt(deg))
        L = (identity(n_lcc, format='csr') - dinv @ A_lcc @ dinv).tocsr()
    else:
        L = (diags(deg) - A_lcc).tocsr()

    # Solver policy (see use_dense): dense eigh for small/dense LCCs, sparse
    # shift-invert eigsh for large sparse ones. `sparse` overrides: None -> auto
    # via use_dense on THIS LCC; True/False force. want == n_lcc needs the whole
    # spectrum, which eigsh cannot supply, so it is always dense.
    if want >= n_lcc:
        dense = True
    elif sparse is None:
        dense = use_dense(n_lcc, n_edges_lcc)
    else:
        dense = not sparse

    if dense:
        evals = np.sort(np.linalg.eigvalsh(L.toarray()))
    else:
        # Same shift-invert + seeded v0 as normalized_laplacian_evals (see there).
        v0 = np.random.default_rng(seed).standard_normal(n_lcc)
        evals = np.sort(eigsh(csr_matrix.asfptype(L), k=want, sigma=-1e-5, which="LM",
                              ncv=min(3 * want, n_lcc), return_eigenvectors=False, v0=v0, tol=tol))
    return evals[:want], n_lcc


LAMBDA2_SMALL_THRESHOLD = 1e-3
_EIGENVALUE_FLOOR = 1e-6


def spectral_deviation_metrics(evals, ex, K):
    """
    Return (l2_dev, lambda2_rel_err, mean_rel_err) comparing a sample's spectrum
    to the exemplar's over the first K non-trivial eigenvalues (indices 1..K).

    NOTE: mean_rel_err looks only at the first 3 non-trivial eigenvalues, since
    that is our performance metric -- so it is unchanged by K above 3, while
    l2_dev and the slice width still follow K.

    evals / ex: arrays whose index-0 entry is the null eigenvalue. diff is
    indexed from the FIRST non-trivial eigenvalue, so diff[0] is lambda_2.
    Slicing diff[1:4] here silently drops lambda_2 -- and at K=3 averages two
    eigenvalues rather than three -- which is what this did until 2026-08-15.

    Denominators are floored at 1e-6 to guard against near-zero exemplar eigenvalues.
    If ex[1] < LAMBDA2_SMALL_THRESHOLD the relative-error metrics may be inflated;
    callers should flag such exemplars.

      l2_dev:          L2 norm of eigenvalue differences (original metric)
      lambda2_rel_err: |λ₂(G) - λ₂(G*)| / max(λ₂(G*), 1e-6)  (Option A)
      mean_rel_err:    mean over i=1..3 of |λᵢ(G) - λᵢ(G*)| / max(λᵢ(G*), 1e-6)  (Option B)
    """
    ev = np.asarray(evals)
    ex_arr = np.asarray(ex)
    diff = ev[1:K+1] - ex_arr[1:K+1]
    l2_dev = float(np.linalg.norm(diff))
    lambda2_rel_err = float(abs(diff[0]) / max(float(ex_arr[1]), _EIGENVALUE_FLOOR))
    denominators = np.maximum(ex_arr[1:K+1], _EIGENVALUE_FLOOR)
    mean_rel_err = float(np.mean(np.abs(diff[0:3]) / denominators[0:3]))
    return l2_dev, lambda2_rel_err, mean_rel_err
