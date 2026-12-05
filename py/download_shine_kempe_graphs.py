#!/usr/bin/env python3
"""
Download and convert Shine & Kempe (2019) real-world graphs to GML.

Run from the repo root:
    python py/download_shine_kempe_graphs.py

Produces in graphFiles/:
    Airport.gml   — US top-500 airport network (Opsahl 2002)
    Email.gml     — Email network, Univ. Rovira i Virgili (Arenas, KONECT)
    EuroRoad.gml  — European road network (Subelj & Bajec, KONECT)
    Health.gml    — Adolescent friendship network (Add Health, KONECT)
    Wiki.gml      — Wikipedia editorial-norms hyperlink network (Heaberlin & DeDeo)
    Grid_900.gml  — 30x30 square lattice, generated (not a download)

Downloads are cached in /tmp/sk_graph_downloads/ and skipped on re-run.
Output GMLs are skipped if they already exist.

Notes on choices made
---------------------
EuroRoad LCC is 1039 nodes, not the 1174 Shine & Kempe report. The KONECT edge
list has 1174 unique node IDs but the graph has 26 components; graphzoo takes
the LCC at load time, so the discrepancy is structural. Shine & Kempe may not
have taken the LCC for this graph.

Health uses the full combined KONECT moreno_health dataset (2539 nodes, all
schools) rather than a single add_health community. Individual communities from
Netzschleuder require authorization to download and the largest (comm1 per
graph-tool's collection) has only 71 nodes — far below Shine & Kempe's stated
500–2500 node range. The full KONECT dataset fits that range and represents the
same survey data.
"""

import io
import os
import ssl
import tarfile
import urllib.request
import zipfile

import networkx as nx

GRAPH_DIR = "graphFiles"
CACHE_DIR = "/tmp/sk_graph_downloads"


def _download(url, dest):
    if os.path.exists(dest):
        return
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, context=ctx) as r, open(dest, "wb") as f:
        f.write(r.read())
    print(f"  cached {os.path.basename(dest)}")


def _save(G, name):
    os.makedirs(GRAPH_DIR, exist_ok=True)
    path = os.path.join(GRAPH_DIR, f"{name}.gml")
    if os.path.exists(path):
        print(f"  {name}.gml already exists, skipping")
        return
    G = nx.to_undirected(G).copy()
    G.remove_edges_from(list(nx.selfloop_edges(G)))
    # Strip all edge/node attributes so GML stays clean
    clean = nx.Graph()
    clean.add_nodes_from(G.nodes())
    clean.add_edges_from(G.edges())
    nx.write_gml(clean, path)
    lcc = clean.subgraph(max(nx.connected_components(clean), key=len))
    print(f"  wrote {path}  (LCC: n={lcc.number_of_nodes()}, m={lcc.number_of_edges()})")


def _konect_edges(tar_path, inner_path):
    G = nx.Graph()
    with tarfile.open(tar_path, "r:bz2") as tf:
        raw = tf.extractfile(tf.getmember(inner_path))
        assert raw is not None
        for line in io.TextIOWrapper(raw):
            if line.startswith("%"):
                continue
            parts = line.split()
            if len(parts) >= 2:
                G.add_edge(int(parts[0]), int(parts[1]))
    return G


def airport():
    url = "http://opsahl.co.uk/tnet/datasets/USairport500.txt"
    cache = os.path.join(CACHE_DIR, "USairport500.txt")
    _download(url, cache)
    G = nx.Graph()
    with open(cache) as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2:
                G.add_edge(int(parts[0]), int(parts[1]))
    _save(G, "Airport")


def email():
    url = "https://downloads.skewed.de/mirror/konect.cc/files/download.tsv.arenas-email.tar.bz2"
    cache = os.path.join(CACHE_DIR, "arenas-email.tar.bz2")
    _download(url, cache)
    G = _konect_edges(cache, "arenas-email/out.arenas-email")
    _save(G, "Email")


def euroroad():
    url = "https://downloads.skewed.de/mirror/konect.cc/files/download.tsv.subelj_euroroad.tar.bz2"
    cache = os.path.join(CACHE_DIR, "subelj_euroroad.tar.bz2")
    _download(url, cache)
    G = _konect_edges(cache, "subelj_euroroad/out.subelj_euroroad_euroroad")
    _save(G, "EuroRoad")


def health():
    # Full Add Health adolescent friendship survey (all schools combined).
    # Directed nominations -> converted to undirected; LCC has 2539 nodes.
    url = "https://downloads.skewed.de/mirror/konect.cc/files/download.tsv.moreno_health.tar.bz2"
    cache = os.path.join(CACHE_DIR, "moreno_health.tar.bz2")
    _download(url, cache)
    G = nx.DiGraph()
    with tarfile.open(cache, "r:bz2") as tf:
        raw = tf.extractfile(tf.getmember("moreno_health/out.moreno_health_health"))
        assert raw is not None
        for line in io.TextIOWrapper(raw):
            if line.startswith("%"):
                continue
            parts = line.split()
            if len(parts) >= 2:
                G.add_edge(int(parts[0]), int(parts[1]))
    _save(G, "Health")


def wiki():
    url = "https://sites.santafe.edu/~simon/heaberlin_dedeo_norm_network.zip"
    cache = os.path.join(CACHE_DIR, "heaberlin_dedeo_norm_network.zip")
    _download(url, cache)
    G = nx.DiGraph()
    with zipfile.ZipFile(cache) as zf:
        with zf.open("links.csv") as f:
            next(f)  # skip header line
            for line in io.TextIOWrapper(f):
                parts = line.strip().split(",")
                if len(parts) >= 2:
                    try:
                        G.add_edge(int(parts[0]), int(parts[1]))
                    except ValueError:
                        continue
    _save(G, "Wiki")


def grid_900():
    """The 30x30 square lattice Shine & Kempe report as 'Grid 900'.

    Generated rather than downloaded: they describe 900 vertices and 1740
    edges, which is exactly nx.grid_2d_graph(30, 30). Node labels are the
    grid's (row, col) tuples, which GML cannot represent, so relabel to
    integers first; the graph is unweighted and unlabeled, so the relabeling
    is only cosmetic and leaves the spectrum untouched.
    """
    G = nx.convert_node_labels_to_integers(nx.grid_2d_graph(30, 30))
    _save(G, "Grid_900")


if __name__ == "__main__":
    os.makedirs(CACHE_DIR, exist_ok=True)
    for fn in [airport, email, euroroad, health, wiki, grid_900]:
        print(f"{fn.__name__}...")
        fn()
    print("Done.")
