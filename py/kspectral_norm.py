"""
kspectral_norm.py

Distances between a graph G and an exemplar G* over a shared vertex set, derived
from the K-dimensional spectral embedding of G*.

Embed G* in K dimensions, giving each node a coordinate. Let D be the n-by-n
matrix of pairwise Euclidean distances. For an edge e = (u, v) define its
squared length d_e^2 = D[u, v]^2 and the fixed per-edge weight w_e = d_e^2
(from G*'s embedding only -- never re-embed G or H).

Two quantities relate G to G*:

* seminorm -- the K-SPECTRAL GRAPH SEMINORM (see the paper, Prop.
  \\ref{prop:seminorm})

      ||G||_{G*} = sqrt( sum_{e in E(G) symdiff E(G*)} d_e^2 ).

  Writing each graph as its edge-indicator vector x_G in {0,1}^(n choose 2)
  and putting v_G = x_G - x_{G*} in {-1,0,1}^(n choose 2), this is exactly the
  weighted-Euclidean (L2) seminorm ||v_G||_W = sqrt(v_G^T W v_G) for the
  diagonal PSD matrix W = diag(w_e), since v_e^2 = |v_e| on {-1,0,1}. Being
  the norm induced by a PSD quadratic form, it is automatically absolutely
  homogeneous and satisfies the triangle inequality (Cauchy-Schwarz /
  Minkowski) on the whole ambient vector space -- see the proof in
  the paper. It is a genuine norm (not just a seminorm) iff every
  d_e > 0, i.e. the embedding places all vertices at distinct points.
  Always nonnegative and symmetric. Sigma-independent -- this is a purely
  geometric quantity, not an energy.

* loglik_ratio -- the SIGNED energy difference (kept as a diagnostic, NOT a
  distance), where f(G) = (1/sigma) * sum_{e in E(G)} d_e^2 is the sampler's
  per-graph energy (negative log sampling-likelihood, up to a constant):

      f(G) - f(G*) = (1/sigma) * ( sum_{added} d_e^2 - sum_{removed} d_e^2 )
                   = log( p[G*] / p[G] ).

  Antisymmetric and can be negative; |f(G) - f(G*)| <= ||G||_{G*}^2 / sigma
  with equality only when the edits are one-directional (G contains or is
  contained in G*). For equal-edge-count swaps the added/removed energies
  partially cancel, which is exactly why this is a poor stand-in for
  distance there. Unlike the seminorm, this quantity is sigma-dependent by
  design, since it reflects the sampler's actual likelihood model.

All edge indices are *row indices* into the embedding's distance matrix, i.e.
they index nodes in the order returned by the embedded graph's .nodes(). The
experiment runner relabels exemplars to integers 0..n-1 so that node id == row
index.
"""

import numpy as np


class KSpectralNorm:
    """
    Precompute the squared-distance matrix of an exemplar embedding once, then
    answer many seminorm / log-likelihood-ratio queries cheaply.

    Usage:
        embed = SpectralGraphEmbedding(...); embed.fit(G_star)
        knorm = KSpectralNorm(embed, sigma)
        knorm.seminorm_from_swap(removed=[(0, 1)], added=[(2, 5)])
    """

    def __init__(self, embedding, sigma):
        """
        params:
            embedding - a *fitted* SpectralGraphEmbedding for the exemplar G*
            sigma     - heat-kernel temperature (same sigma as the sampler);
                        only used by loglik_ratio, not by the seminorm
        """
        pwd = embedding.getPairwiseDistances()
        if pwd is None:
            raise ValueError("embedding must be fitted before building a KSpectralNorm")
        self.D2 = np.power(pwd, 2)   # squared Euclidean distances, n-by-n
        self.sigma = sigma
        self.n = self.D2.shape[0]

    def sum_sq_dist(self, edges):
        """
        sum_{(u,v) in edges} d_{uv}^2.  Always >= 0. Sigma-independent.

        `edges` is any iterable of (u, v) row-index pairs.
        """
        total = 0.0
        for (u, v) in edges:
            total += self.D2[u, v]
        return total

    def cost_of_edges(self, edges):
        """
        (1/sigma) * sum_{(u,v) in edges} d_{uv}^2.  Always >= 0.

        `edges` is any iterable of (u, v) row-index pairs. Used only by the
        sigma-dependent loglik_ratio diagnostic.
        """
        return self.sum_sq_dist(edges) / self.sigma

    def seminorm_from_swap(self, removed, added):
        """
        K-spectral graph seminorm of the neighbor obtained from G* by removing
        `removed` and adding `added`:

            sqrt( sum_sq_dist(added) + sum_sq_dist(removed) )

        Both halves of the symmetric difference contribute positively.
        Nonnegative; sigma-independent.
        """
        return np.sqrt(self.sum_sq_dist(added) + self.sum_sq_dist(removed))

    def loglik_ratio_from_swap(self, removed, added):
        """
        Signed energy difference f(G) - f(G*) = cost(added) - cost(removed).

        Diagnostic only -- antisymmetric and can be negative; not a distance.
        """
        return self.cost_of_edges(added) - self.cost_of_edges(removed)

    def _symmetric_difference(self, exemplar_edges, graph_edges):
        def canon(edges):
            return {(min(u, v), max(u, v)) for (u, v) in edges}
        E_star = canon(exemplar_edges)
        E_g = canon(graph_edges)
        added = E_g - E_star
        removed = E_star - E_g
        return removed, added

    def seminorm(self, exemplar_edges, graph_edges):
        """
        General entry point for the K-spectral graph seminorm: weighted-L2
        distance between a graph and the exemplar, computed from their
        symmetric difference.

        Both arguments are iterables of (u, v) row-index pairs.
        """
        removed, added = self._symmetric_difference(exemplar_edges, graph_edges)
        return self.seminorm_from_swap(removed, added)

    def loglik_ratio(self, exemplar_edges, graph_edges):
        """General entry point for the signed log-likelihood-ratio diagnostic."""
        removed, added = self._symmetric_difference(exemplar_edges, graph_edges)
        return self.loglik_ratio_from_swap(removed, added)


if __name__ == "__main__":
    # Correctness checks against brute-force evaluation on a toy graph.
    import networkx as nx

    from spectralgraphembedding import SpectralGraphEmbedding

    G = nx.convert_node_labels_to_integers(nx.petersen_graph())
    sigma = 1.3
    embed = SpectralGraphEmbedding(normalized=True, k=3, doScale=True, doSparse=False)
    embed.fit(G)
    knorm = KSpectralNorm(embed, sigma)

    exemplar_edges = list(G.edges())
    non_edges = list(nx.non_edges(G))

    # (1) seminorm of G* to itself is exactly 0; loglik ratio is also 0
    assert abs(knorm.seminorm(exemplar_edges, exemplar_edges)) < 1e-12
    assert abs(knorm.loglik_ratio(exemplar_edges, exemplar_edges)) < 1e-12

    # (2) a single-edge swap: seminorm sums both halves under a sqrt, ratio differences them
    e_remove = exemplar_edges[0]
    e_add = non_edges[0]
    expected_seminorm = np.sqrt(knorm.D2[e_add] + knorm.D2[e_remove])
    expected_ratio = (knorm.D2[e_add] - knorm.D2[e_remove]) / sigma
    assert abs(knorm.seminorm_from_swap([e_remove], [e_add]) - expected_seminorm) < 1e-12
    assert abs(knorm.loglik_ratio_from_swap([e_remove], [e_add]) - expected_ratio) < 1e-12

    # (3) swap path agrees with the general symmetric-difference path
    neighbor_edges = [e for e in exemplar_edges if e != e_remove] + [e_add]
    assert abs(knorm.seminorm(exemplar_edges, neighbor_edges)
               - knorm.seminorm_from_swap([e_remove], [e_add])) < 1e-12

    # (4) seminorm is nonnegative; sigma * |loglik ratio| is dominated by seminorm^2
    rng = np.random.default_rng(0)
    for _ in range(200):
        k = rng.integers(1, 4)
        removed = [exemplar_edges[i] for i in rng.choice(len(exemplar_edges), k, replace=False)]
        added = [non_edges[i] for i in rng.choice(len(non_edges), k, replace=False)]
        s = knorm.seminorm_from_swap(removed, added)
        r = knorm.loglik_ratio_from_swap(removed, added)
        assert s >= -1e-12, "seminorm went negative"
        assert sigma * abs(r) <= s ** 2 + 1e-9, "sigma * |loglik ratio| exceeded seminorm^2"

    # (5) triangle inequality on a few random triples (seminorm property)
    def rand_graph_edges():
        H = nx.convert_node_labels_to_integers(
            nx.gnm_random_graph(G.number_of_nodes(), G.number_of_edges(), seed=int(rng.integers(10**9))))
        return list(H.edges())
    for _ in range(50):
        A, B, C = rand_graph_edges(), rand_graph_edges(), rand_graph_edges()
        dAC = knorm.seminorm(A, C)
        dAB = knorm.seminorm(A, B)
        dBC = knorm.seminorm(B, C)
        assert dAC <= dAB + dBC + 1e-9, "triangle inequality violated"

    print("KSpectralNorm self-check passed.")
    single = knorm.seminorm_from_swap([e_remove], [e_add])
    print(f"  single 1-swap seminorm (sigma={sigma}): {single:.6f}")
