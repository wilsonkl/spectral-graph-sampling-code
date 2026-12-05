"""
Edge-sampling helpers for the spectral graph sampler.

What survives here is what the current pipeline actually uses: build the
lower-triangle weight vector from an embedding, L1-normalize it, draw a graph
from it by systematic PPS, and restrict a graph to its largest connected
component.

The batch/CSV-era API that used to live alongside these (sample, getSampledEvals,
sampleFromGamma, rejectionSample, getSoftmaxVec, sampleGraphs, createPlot) was
removed along with its only callers -- py/experiments.py, py/graphZooTable.py and
py/convergence_testing.py -- which formed a closed loop nothing else imported.
That is also what pulled matplotlib, seaborn and pandas into this module, and
therefore into every process that imports it.
"""

import networkx as nx
import numpy as np

from systematic_pps import sample_systematic_pps


def getLowerTriangleVector(embedding, sigma, n):
    embed = embedding.getEmbedding()
    pairwise_distance = embedding.getPairwiseDistances()
    exped_pwd = np.exp(np.multiply(np.power(pairwise_distance, 2), -1/sigma))
    ## New way
    n = exped_pwd.shape[0]
    rows, cols = np.tril_indices(n, k=-1)
    flat = exped_pwd[rows, cols]
    ## Old way
    # lowerTriangleVector = []
    # for i in range(n):
    #     for j in range(n):
    #         if (i < j):
    #             lowerTriangleVector += [exped_pwd[i,j]]
    return flat

def getL1Vec(lowerTriangleVector):
    return lowerTriangleVector/np.linalg.norm(lowerTriangleVector, 1)

def sampleFromPPS(probVector, expected_edges, n, seed=None):
    # Draw a graph by systematic PPS: select m of the n(n-1)/2 candidate edges
    # with inclusion probabilities proportional to probVector. See
    # systematic_pps for the contract and py/validate_pps.py for its validation.
    includedEdges = sample_systematic_pps(probVector, expected_edges, seed=seed)
    includedEdges = np.array(includedEdges)

    # Decode flat lower-triangle indices (row-major over np.tril_indices(n, -1))
    # back to (row, col) edges. For flat index k, the row is r = i + 1 where
    # i = floor((sqrt(1 + 8k) - 1) / 2), and the column is k - r*(r-1)/2 =
    # k - i*(i+1)/2. (The offset must be i*(i+1)//2, not i*(i-1)//2.)
    i = np.floor((np.sqrt(1 + 8 * includedEdges) - 1) / 2).astype(int)
    j = includedEdges - (i * (i + 1) // 2)
    edges = list(zip(i + 1, j)) # lower triangular indexing, so add 1 to i
    # Old lines
    # k = 0
    # edges = []
    # for i in range(n):
    #     for j in range(n):
    #         if (i < j):
    #             if (k in includedEdges):
    #                 edges +=[(i,j)]
    #             k += 1
    sampledGraph = nx.Graph()
    sampledGraph.add_nodes_from(range(n))
    sampledGraph.add_edges_from(edges)
    return sampledGraph


def filterLargestComponent(G):
    return G.subgraph(max(nx.connected_components(G), key=len)).copy()
