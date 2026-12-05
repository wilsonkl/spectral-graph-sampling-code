"""
zero_temp_support.py

Deterministic characterization of the zero-temperature limit support
G^0 from Proposition 3.2 of the paper.

As sigma -> 0, SGS(G*, sigma, K) converges to the discrete uniform
distribution over G^0: graphs whose edge set is {e_1, ..., e_a} (the "forced"
shortest-distance candidate edges) union any (m - a)-subset of the tied pool
{e_{a+1}, ..., e_b} at the threshold distance d_{m+1}, where the candidate
edges e_1, ..., e_N are all C(n, 2) vertex pairs sorted by pairwise distance
in G*'s K-dimensional spectral embedding (nondecreasing), a = #{i : d_i <
d_{m+1}}, and b = #{i : d_i = d_{m+1}}.

This module answers, purely from the embedding's squared-distance matrix (no
sampling required), whether the exemplar G* itself is even a member of G^0,
and if so with what limiting probability -- the deterministic evidence behind
the manuscript's follow-up claim that the sigma -> 0 samples are "neither
necessarily nor usually the exemplar".
"""

from math import comb

import numpy as np


def characterize_zero_temperature_support(D2, exemplar_edges, m):
    """
    params:
        D2              - n-by-n squared pairwise-distance matrix from G*'s
                           fitted K-dimensional spectral embedding (e.g.
                           KSpectralNorm(embedding, sigma).D2)
        exemplar_edges  - iterable of (u, v) row-index pairs, G*'s edges
        m               - target edge count (usually |E(G*)|)

    Returns a dict:
        a                    - # candidate edges strictly closer than the
                                (m+1)-th smallest distance (forced-in edges)
        b                    - # candidate edges at or closer than the
                                (m+1)-th smallest distance (tie-pool bound)
        num_G0               - |G^0| = C(b - a, m - a)
        exemplar_in_G0       - bool: is E(G*) itself a valid member of G^0?
        theoretical_p_exact  - 1 / num_G0 if exemplar_in_G0 else 0.0
    """
    n = D2.shape[0]
    rows, cols = np.tril_indices(n, k=-1)
    dists = D2[rows, cols]

    order = np.argsort(dists, kind='stable')
    sorted_d = dists[order]
    # tril_indices yields (row, col) with row > col; canonicalize to (min, max)
    # so these tuples compare equal to canonicalized exemplar edges below.
    sorted_edges = list(zip(cols[order].tolist(), rows[order].tolist()))

    N = len(sorted_d)
    if not (0 <= m <= N):
        raise ValueError(f'm={m} out of range for N={N} candidate edges')

    t = sorted_d[m]  # (m+1)-th smallest distance, 0-indexed position m
    a = int(np.searchsorted(sorted_d, t, side='left'))
    b = int(np.searchsorted(sorted_d, t, side='right'))

    forced = set(sorted_edges[:a])
    tie_pool = set(sorted_edges[a:b])

    def canon(edges):
        return {(min(u, v), max(u, v)) for (u, v) in edges}

    E_star = canon(exemplar_edges)
    exemplar_in_G0 = forced.issubset(E_star) and (E_star - forced).issubset(tie_pool)

    num_G0 = comb(b - a, m - a)
    theoretical_p_exact = (1.0 / num_G0) if exemplar_in_G0 else 0.0

    return {
        'a': a,
        'b': b,
        'num_G0': num_G0,
        'exemplar_in_G0': exemplar_in_G0,
        'theoretical_p_exact': theoretical_p_exact,
    }


if __name__ == '__main__':
    import itertools

    import networkx as nx

    from spectralgraphembedding import SpectralGraphEmbedding

    G = nx.convert_node_labels_to_integers(nx.petersen_graph())
    n, m = G.number_of_nodes(), G.number_of_edges()
    embed = SpectralGraphEmbedding(normalized=True, k=3, doScale=True, doSparse=False)
    embed.fit(G)
    D2 = np.power(embed.getPairwiseDistances(), 2)

    result = characterize_zero_temperature_support(D2, list(G.edges()), m)
    print('Petersen graph, K=3:', result)

    # (1) brute-force cross-check of num_G0 and exemplar_in_G0 against a
    # direct enumeration over all C(n,2) candidate edges.
    rows, cols = np.tril_indices(n, k=-1)
    dists = D2[rows, cols]
    order = np.argsort(dists, kind='stable')
    sorted_d = dists[order]
    sorted_edges = list(zip(cols[order].tolist(), rows[order].tolist()))  # (min, max)
    t = sorted_d[m]
    a_bf = sum(1 for d in sorted_d if d < t)
    b_bf = sum(1 for d in sorted_d if d <= t)
    assert a_bf == result['a']
    assert b_bf == result['b']
    assert comb(b_bf - a_bf, m - a_bf) == result['num_G0']

    forced_bf = set(sorted_edges[:a_bf])
    tie_pool_bf = set(sorted_edges[a_bf:b_bf])
    E_star = set((min(u, v), max(u, v)) for (u, v) in G.edges())
    in_G0_bf = forced_bf.issubset(E_star) and (E_star - forced_bf).issubset(tie_pool_bf)
    assert in_G0_bf == result['exemplar_in_G0']

    a_, b_ = result['a'], result['b']
    if b_ - a_ >= m - a_ >= 0:
        # (2) a candidate graph built directly from forced + tie_pool edges
        # (a genuine member of G^0 by construction) must be recognized as such.
        member_edges = sorted_edges[:a_] + sorted_edges[a_:a_ + (m - a_)]
        member_result = characterize_zero_temperature_support(D2, member_edges, m)
        assert member_result['exemplar_in_G0'] is True, \
            'a graph built from forced + tie-pool edges must be in G^0'

        # (3) ...but swapping one of its tie-pool edges for an edge just
        # outside the tie pool's boundary must knock it back out of G^0.
        if b_ < len(sorted_edges) and (m - a_) >= 1:
            outside_edge = sorted_edges[b_]
            dropped = sorted_edges[a_]  # a tie-pool edge actually in member_edges
            bad_edges = (set(member_edges) - {dropped}) | {outside_edge}
            bad_result = characterize_zero_temperature_support(D2, bad_edges, m)
            assert bad_result['exemplar_in_G0'] is False, \
                'graph using an edge outside the tie pool should not be in G^0'

        # (4) if a > 0, dropping a forced edge in favor of any non-candidate
        # edge must also be excluded from G^0.
        if a_ > 0:
            forced_edge = sorted_edges[0]
            non_candidate_edges = [e for e in itertools.combinations(range(n), 2)
                                    if e not in set(sorted_edges[:b_])]
            if non_candidate_edges:
                bad_edges = (set(member_edges) - {forced_edge}) | {non_candidate_edges[0]}
                bad_result = characterize_zero_temperature_support(D2, bad_edges, m)
                assert bad_result['exemplar_in_G0'] is False, \
                    'graph missing a forced edge should not be in G^0'

    print('zero_temp_support self-check passed.')
