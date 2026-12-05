#!/usr/bin/env python

"""
Validate CELLWrapper's native-output refactor. Run on a machine with the CELL
source cloned (extern/CELL/); it cannot run without it.

_sample_worker and the serial branch used to call nx.from_scipy_sparse_array
before returning, so CELL was timed on a conversion this wrapper adds rather
than on its own output, and at num_threads > 1 it shipped nx.Graph objects
through pool.map for the parent to deserialize one task at a time. sample_adj
now returns the scipy adjacency graph_from_scores produced; sample() converts
in the parent and keeps its old contract.

What this checks:
  * sample_adj returns scipy sparse matrices, not graphs -- i.e. the type
    actually changed and the pool is no longer shipping dict-of-dicts.
  * sample() still returns nx.Graph with the same nodes and edges those
    matrices describe, on both the serial and the parallel path.
  * Both are deterministic at a fixed seed.

What this does NOT check, and does not need to: that the draws match the
pre-refactor code. That follows from the RNG stream being untouched -- the
serial branch still does one np.random.seed(seed) followed by n
graph_from_scores calls, the parallel branch still seeds per sample, and
nx.from_scipy_sparse_array never consumed numpy's global RNG. Moving it out of
the loop cannot perturb the sequence, which is why Table 1's CELL results stand
without a re-run.

Run from repo root:
    python py/validate_cell_native.py
"""

import os
import zlib
import sys

sys.path.insert(0, '.')
sys.path.insert(0, './py/')
sys.path.insert(0, './extern/driver_scripts/')

import networkx as nx
import scipy.sparse as sp

_FAILURES = []


def check(name, ok, detail=''):
    print(f'  {"PASS" if ok else "FAIL"}  {name}' + (f'  -- {detail}' if detail else ''))
    if not ok:
        _FAILURES.append(name)


def edges_of_matrix(A):
    """Undirected edge set of a sparse adjacency, ignoring any diagonal."""
    rows, cols = A.nonzero()
    return {frozenset((int(i), int(j))) for i, j in zip(rows, cols) if i != j}


def edges_of_graph(G):
    return {frozenset((int(u), int(v))) for u, v in G.edges() if u != v}


def check_draw_is_bit_identical(n_seeds=25):
    """cell_wrapper.graph_from_scores_fast vs upstream's graph_from_scores.

    The fast version only changes how the adjacency is ASSEMBLED (COO triplets
    in one shot, instead of 2N structure-changing scalar writes into a csr
    matrix that starts empty). Arithmetic and RNG consumption are untouched, so
    the two must agree exactly -- not approximately, not in distribution. If
    this check ever fails, the timing table is no longer measuring CELL.

    Run over a fixed scores matrix so ARPACK's random start vector in
    update_scores_matrix cannot confound the comparison: the two
    implementations must be handed the same input to be compared at all.
    """
    import numpy as np
    import cell_wrapper
    from expt_common.datasets import datasets
    from expt_common.trial_runner import load_graph

    upstream = cell_wrapper.graph_from_scores_upstream
    fast = cell_wrapper.graph_from_scores_fast

    for spec in datasets:
        G = load_graph(spec['Filename'])
        n, m = G.number_of_nodes(), G.number_of_edges()
        # A plausible scores matrix, built without touching CELL: symmetric,
        # non-negative, zero diagonal. What is under test is the assembly, and
        # it does not care where the scores came from.
        # crc32, not hash(): PYTHONHASHSEED is randomized per process, and a
        # validator that draws different inputs on every run cannot be quoted.
        rng = np.random.RandomState(zlib.crc32(spec['Name'].encode()) % (2 ** 31))
        S = rng.random_sample((n, n)) ** 8      # skewed, like a real scores matrix
        S = S + S.T
        np.fill_diagonal(S, 0)

        mismatched = []
        for s in range(n_seeds):
            np.random.seed(s)
            a = upstream(S.copy(), m)
            np.random.seed(s)
            b = fast(S.copy(), m)
            if (a != b).nnz or a.shape != b.shape or a.dtype != b.dtype:
                mismatched.append(s)
        check(f'draw is bit-identical to upstream ({spec["Name"]}, n={n})',
              not mismatched,
              f'{n_seeds - len(mismatched)}/{n_seeds} seeds match'
              + (f'; first mismatch at seed {mismatched[0]}' if mismatched else ''))


def main():
    try:
        from cell_wrapper import CELLWrapper
    except ImportError as exc:
        print(f'Cannot import CELLWrapper: {exc}')
        print('extern/CELL/ is not cloned here. Run this where the CELL source '
              'lives (bash extern/setup_scripts/setup_cell.sh).')
        return 2

    G = nx.convert_node_labels_to_integers(nx.karate_club_graph())
    # Small and short: this validates plumbing, not sample quality.
    cell = CELLWrapper(H=16, steps=20).fit(G, num_threads=1)
    n_draws, seed = 5, 1

    print('CELL native-output validation\n')

    for nt in (1, 4):
        label = 'serial' if nt == 1 else f'{nt} workers'
        adjs = cell.sample_adj(n_draws, seed=seed, num_threads=nt)
        graphs = cell.sample(n_draws, seed=seed, num_threads=nt)

        check(f'sample_adj returns sparse matrices ({label})',
              all(sp.issparse(A) for A in adjs),
              f'got {sorted({type(A).__name__ for A in adjs})}')
        check(f'sample returns nx.Graph ({label})',
              all(isinstance(H, nx.Graph) for H in graphs))
        check(f'sample_adj and sample describe the same graphs ({label})',
              all(edges_of_matrix(A) == edges_of_graph(H)
                  for A, H in zip(adjs, graphs)),
              f'{sum(edges_of_matrix(A) == edges_of_graph(H) for A, H in zip(adjs, graphs))}/{n_draws}')

        again = cell.sample_adj(n_draws, seed=seed, num_threads=nt)
        check(f'sample_adj is deterministic at a fixed seed ({label})',
              all(edges_of_matrix(a) == edges_of_matrix(b)
                  for a, b in zip(adjs, again)))
        print()

    print('graph_from_scores assembly rewrite\n')
    check_draw_is_bit_identical()
    print()

    if _FAILURES:
        print(f'FAILED: {len(_FAILURES)} check(s): ' + ', '.join(_FAILURES))
        return 1
    print('All checks passed.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
