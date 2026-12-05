#!/usr/bin/env python

"""
Compute per-dataset graph statistics (|V|, |E|, algebraic connectivity) into
experiments/graph_stats.json, which BOTH table writers read.

Run from the repo root:
    python expt_common/compute_graph_stats.py

INCREMENTAL: datasets already present in the JSON are left untouched and only
missing ones are computed. The previous version refused to run at all if the
file existed, so adding a dataset meant deleting the file and recomputing every
row -- redoing work that was already correct, and risking losing it if the
recompute failed partway.
"""

import json
import os
import sys

import networkx as nx
import numpy as np

# Resolved from __file__ so this works however the script is invoked, and it
# must precede the local imports below: expt_common is a package at the repo
# root, and graphzoo lives in py/.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_ROOT, os.path.join(_ROOT, 'py')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from expt_common import datasets as expt
import graphzoo


# Above this, dense eigh (O(n^3) time, O(n^2) memory) gets uncomfortable and an
# iterative solver would be needed. Every dataset here is well under it.
DENSE_MAX_NODES = 6000


def algebraic_connectivity(G):
    """
    lambda_2 of the normalized Laplacian, by dense symmetric eigendecomposition.

    networkx's algebraic_connectivity() is NOT used. Its default tracemin_pcg
    solver fails to converge on the planted-community benchmarks and spins
    indefinitely -- Girvan (n=128!) and Lancichinetti (n=1000) both ran for
    42 hours at 100% CPU without returning, while the larger, denser Facebook
    graph (n=1034, m=26749) solved in 0.9 s. The failure tracks the regular
    structure and clustered spectra of those benchmarks, not their size, so it
    is not something a larger iteration budget fixes.

    Dense eigh is exact and reproduces networkx's values on the graphs where
    networkx does converge, to 1e-12 relative or better (checked against the
    previously stored Airport / Grid 900 / Euro Road / Wiki figures), so
    switching solvers does not perturb existing numbers.
    """
    n = G.number_of_nodes()
    if n > DENSE_MAX_NODES:
        raise ValueError(
            f'{n} nodes exceeds DENSE_MAX_NODES={DENSE_MAX_NODES}; '
            'use an iterative solver for a graph this size')
    L = nx.normalized_laplacian_matrix(G).toarray()
    # Symmetrize to kill any asymmetry from floating-point assembly, so eigvalsh
    # gets an exactly Hermitian input.
    evals = np.linalg.eigvalsh((L + L.T) / 2.0)
    return float(np.sort(evals)[1])


def main():
    results = {}
    if os.path.isfile(expt.graph_stats_json):
        with open(expt.graph_stats_json) as f:
            results = json.load(f)
        print(f'Loaded {len(results)} existing entries from '
              f'{expt.graph_stats_json}')

    present = [d for d in expt.datasets if os.path.isfile(d['Filename'])]
    todo = [d for d in present if d['Name'] not in results]
    if not todo:
        print('All present datasets already have stats; nothing to do.')
        return
    print(f'Computing {len(todo)} missing: ' + ', '.join(d['Name'] for d in todo))

    for info in todo:
        G = graphzoo.readOneGraph(info['Filename'])
        results[info['Name']] = {
            'num_edges': G.number_of_edges(),
            'num_nodes': G.number_of_nodes(),
            'algebraic_connectivity': algebraic_connectivity(G),
        }
        print(f'  {info["Name"]:<16} n={G.number_of_nodes():<6} '
              f'm={G.number_of_edges():<7} '
              f'lambda2={results[info["Name"]]["algebraic_connectivity"]:.6f}')

    with open(expt.graph_stats_json, 'w') as f:
        json.dump(results, f)
    print(f'Wrote {len(results)} entries to {expt.graph_stats_json}')


if __name__ == '__main__':
    main()
