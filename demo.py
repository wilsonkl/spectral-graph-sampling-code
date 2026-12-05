#!/usr/bin/env python3
"""
Smallest end-to-end demonstration of Spectral Graph Sampling.

Embeds an exemplar graph, selects a temperature by grid search, draws one
random graph from the resulting distribution, and compares its Laplacian
spectrum to the exemplar's.

    python demo.py                      # Zachary's karate club (no download needed)
    python demo.py graphFiles/Email.gml # any GML, e.g. after the download scripts
    python demo.py --help

Defaults to networkx's built-in karate club graph so this runs immediately
after `pip install -r py/requirements.txt`, with no data acquisition step.
"""

import argparse
import os
import sys

import networkx as nx
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'py'))

from spectral_graph_sampler import SpectralGraphSampler, _VALID_METRICS
from spectral_utils import normalized_laplacian_evals


def load_exemplar(path=None):
    """The exemplar as an unweighted, integer-labelled graph on its largest
    connected component -- the form every pipeline here feeds the sampler."""
    if path is None:
        # nx ships the WEIGHTED karate club, and networkx's Laplacian routines
        # honour edge weights. Our exemplars are unweighted, so rebuild from
        # the edge set alone (see py/make_classic_graphs.py).
        src = nx.karate_club_graph()
        name = 'karate (networkx built-in)'
    else:
        src = nx.read_gml(path, label=None)
        name = os.path.basename(path)
    G = nx.Graph()
    G.add_nodes_from(src.nodes())
    G.add_edges_from(src.edges())
    G.remove_edges_from(list(nx.selfloop_edges(G)))
    G = G.subgraph(max(nx.connected_components(G), key=len))
    return nx.convert_node_labels_to_integers(G), name


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('graph', nargs='?', default=None,
                    help='path to a .gml exemplar (default: networkx karate club)')
    ap.add_argument('-k', '--embedding-dimension', type=int, default=10,
                    help="spectral embedding dimension K (default: 10, the paper's "
                         "headline column)")
    ap.add_argument('--temperature', default='auto',
                    help="sigma, or 'auto' to grid-search it (default: auto)")
    ap.add_argument('--metric', default='mean_rel_err', choices=list(_VALID_METRICS),
                    help='objective the temperature search minimizes')
    ap.add_argument('--seed', type=int, default=0, help='random seed (default: 0)')
    ap.add_argument('--threads', type=int, default=None,
                    help='worker processes (default: up to 8 of the available CPUs)')
    args = ap.parse_args()

    if args.graph is not None and not os.path.isfile(args.graph):
        sys.exit(f'error: no such file: {args.graph}\n'
                 'Run one of the py/download_*.py scripts first, or omit the '
                 'argument to use the built-in karate club graph.')

    G, name = load_exemplar(args.graph)
    n, m = G.number_of_nodes(), G.number_of_edges()
    K = args.embedding_dimension
    if n <= K:
        sys.exit(f'error: K={K} must be smaller than n={n}; pass a smaller -k.')

    # os.cpu_count() ignores cgroup and affinity limits, which oversubscribes
    # badly inside a container or a scheduler allocation. Prefer what we are
    # actually allowed to run on, and cap it: these graphs are small enough
    # that pool overhead dominates past a handful of workers, and this demo
    # draws a single sample.
    available = (len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity')
                 else os.cpu_count() or 1)
    threads = args.threads or min(8, available)

    print(f'exemplar : {name}  (n={n}, m={m})')
    print(f'K        : {K}')
    print(f'workers  : {threads}')

    temperature = args.temperature
    if temperature != 'auto':
        temperature = float(temperature)

    #
    # These are the two lines that run the method!
    # 
    sampler = SpectralGraphSampler(num_threads=threads)
    sampler.fit(G, K, temperature=temperature, seed=args.seed, metric=args.metric)

    if args.temperature == 'auto':
        r = sampler.temperature_result
        print(f'sigma    : {sampler.temperature:.6g}  '
              f'(grid-searched, {args.metric}={r.metric_at_opt:.4g} at the minimum)')
    else:
        print(f'sigma    : {sampler.temperature:.6g}  (fixed)')

    H = sampler.sample(1, seed=args.seed)[0]
    print(f'\nsample   : n={H.number_of_nodes()}, m={H.number_of_edges()}'
          f'   (exemplar: n={n}, m={m})')

    ex = sampler.ex_evals
    hv = normalized_laplacian_evals(H, K, normalized=True, sparse=not sampler.dense)
    last = min(K, len(ex) - 1)
    print(f'\nfirst {last} non-trivial normalized-Laplacian eigenvalues:')
    print(f'  {"":>5}  {"exemplar":>10}  {"sample":>10}  {"rel err":>9}')
    rels = []
    for i in range(1, last + 1):
        rel = abs(hv[i] - ex[i]) / max(ex[i], 1e-12)
        rels.append(rel)
        print(f'  λ{i + 1:<4} {ex[i]:>10.6f}  {hv[i]:>10.6f}  {rel:>8.1%}')

    head = min(3, len(rels))   # table1_quality/params.py FIRST_K
    print('\nmean relative error, this draw:')
    label = f'over λ2..λ{head + 1}'
    print(f'  {label:<24} {np.mean(rels[:head]):>6.1%}'
          '   <- what the temperature search minimizes')
    if last > head:
        label = f'over all {last} eigenvalues'
        print(f'  {label:<24} {np.mean(rels):>6.1%}')
    if args.temperature == 'auto':
        print(f'\nOne draw is noisy. Averaged over the draws the temperature '
              f'search took at\nsigma={sampler.temperature:.4g}, the mean '
              f'{args.metric} was '
              f'{sampler.temperature_result.metric_at_opt:.1%}.')
    print('\nThe sample is a different graph whose low-order spectrum tracks the '
          'exemplar\'s.\nSee README.md to reproduce the paper\'s tables and figures.')


if __name__ == '__main__':
    main()
