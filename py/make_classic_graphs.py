#!/usr/bin/env python3
"""
Generate the classic small benchmark graphs that ship with networkx.

Run from the repo root:
    python py/make_classic_graphs.py

Produces in graphFiles/:
    karate.gml    — Zachary's karate club (34 nodes, 78 edges)

These are not downloads. networkx carries the graph data, so this script only
writes it out in the unweighted GML form the rest of the pipeline reads.

Why the weights are dropped
---------------------------
nx.karate_club_graph() returns the WEIGHTED version, with a 'weight' attribute
on every edge. Our sampler and all the spectral statistics treat exemplars as
unweighted, and networkx's Laplacian routines honour edge weights by default,
so leaving them on changes the spectrum: lambda_2 of the normalized Laplacian
and every other eigenvalue shift, by up to 0.11 across the spectrum. Stripping
the weights reproduces the unweighted karate spectrum exactly.
"""

import os

import networkx as nx

GRAPH_DIR = "graphFiles"


def _save(G, name):
    """Write graphFiles/<name>.gml unweighted and unlabelled, skipping if present."""
    os.makedirs(GRAPH_DIR, exist_ok=True)
    path = os.path.join(GRAPH_DIR, f"{name}.gml")
    if os.path.exists(path):
        print(f"  {name}.gml already exists, skipping")
        return
    # Rebuild from the edge set alone, so no node or edge attribute -- weights
    # included -- survives into the GML.
    clean = nx.Graph()
    clean.add_nodes_from(G.nodes())
    clean.add_edges_from(G.edges())
    clean.remove_edges_from(list(nx.selfloop_edges(clean)))
    nx.write_gml(clean, path)
    print(f"  wrote {path}  (n={clean.number_of_nodes()}, "
          f"m={clean.number_of_edges()})")


def karate():
    _save(nx.karate_club_graph(), "karate")


if __name__ == "__main__":
    for fn in [karate]:
        print(f"{fn.__name__}...")
        fn()
    print("Done.")
