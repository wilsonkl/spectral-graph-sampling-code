#!/usr/bin/env python3
"""
Obtain the Spectral Graph Forge evaluation graphs as GML.

SGF = Baldesi, Butts & Markopoulou, "Spectral Graph Forge: Graph Generation
Targeting Modularity", IEEE INFOCOM 2018 (arXiv:1801.01715).

Run from the repo root:
    python py/download_sgf_graphs.py

Produces in graphFiles/:
    Facebook.gml        — Facebook ego-network 107 (McAuley & Leskovec, SNAP)
    Girvan.gml          — Girvan-Newman benchmark, generated
    Lancichinetti.gml   — LFR benchmark, generated

Downloads and the compiled generator are cached in /tmp/sgf_graph_downloads/
and reused on re-run. Output GMLs are skipped if they already exist.

Only ONE of SGF's four evaluation datasets is a downloadable graph. Two are
synthetic benchmarks that must be generated, and one is restricted-access:

  Facebook       real, public       SNAP ego-Facebook
  Girvan         SYNTHETIC          Girvan-Newman benchmark
  Lancichinetti  SYNTHETIC          Lancichinetti-Fortunato-Radicchi benchmark
  Add Health     RESTRICTED         not obtainable; see below

Notes on choices made
---------------------
Generator provenance. The two benchmarks are produced by running the SGF
authors' own copy of Lancichinetti's `benchmark_2_1` package, fetched from
github.com/lucabaldesi/spectral_graph_forge and compiled here, rather than by
reimplementing the benchmarks with networkx. This keeps the graphs traceable to
the code the comparison actually used. networkx's LFR_benchmark_graph could not
reproduce these settings anyway: it requires the degree exponent tau1 > 1, and
the Girvan-Newman configuration uses exponent 1 (constant degree).

Benchmark parameters are taken verbatim from that repository's
benchmark_2_1/parameters.dat, which carries both configurations -- the
Girvan-Newman one commented out above the active LFR one:

    Girvan-Newman            Lancichinetti (LFR)
      128  nodes               1000  nodes
       16  average degree        15  average degree
       16  maximum degree        50  maximum degree
        1  degree exponent        2  degree exponent
        1  community exponent     1  community exponent
      0.2  mixing parameter     0.2  mixing parameter
       32  min community size    20  min community size
       32  max community size    50  max community size

These match the paper's prose ("128 nodes, communities of the same size and
essentially constant node degree"; "networks of 1000 nodes and geometrically
distributed node degrees and community sizes").

Reproducibility. The generator seeds itself from bench_seed.dat and increments
it after each run, which is how the authors' gen_nets.sh produces 10 distinct
realizations. We reset the seed to the repository's committed value (211254)
before each graph, so both outputs are deterministic. The paper evaluates over
10 realizations per benchmark; the table here has one row per dataset, so we
keep the first. Pass --realizations N to emit N of each instead.

Facebook ego-network choice. The paper uses all ten SNAP ego-networks ("10
different networks of size ranging from 52 to 1034 nodes"), which our measured
sizes reproduce exactly. One row needs one graph, so we take ego 107: it is the
largest (n=1034, matching the paper's upper bound), it is the only one already
fully connected (LCC = 1034, so no truncation at load time), and it sits inside
the 247-2539 node range spanned by the rest of the table. Pass --all-egos to
emit all ten as Facebook_ego<N>.gml.

Add Health is NOT produced. The paper uses the National Longitudinal Study of
Adolescent to Adult Health, first wave -- 16 networks, each a school or linked
pair. Those per-school networks require a data use agreement and cannot be
scripted; download_shine_kempe_graphs.py hit the same wall ("Individual
communities from Netzschleuder require authorization to download"). The public
stand-in is KONECT's combined moreno_health, which this repo ALREADY carries as
the `Health` row. Adding an `Add Health` row would therefore either duplicate
`Health` from one source under two names, or sit permanently blank. The
`Add Health` entry is therefore not carried in expt_common/datasets.py; see the
note at the top of that file.
"""

import argparse
import os
import shutil
import ssl
import subprocess
import sys
import tarfile
import tempfile
import urllib.request

import networkx as nx

GRAPH_DIR = "graphFiles"
CACHE_DIR = "/tmp/sgf_graph_downloads"

SNAP_FACEBOOK_URL = "https://snap.stanford.edu/data/facebook.tar.gz"
FACEBOOK_EGO = 107

# The SGF authors' vendored copy of Lancichinetti's benchmark_2_1 package.
SGF_RAW = ("https://raw.githubusercontent.com/lucabaldesi/"
           "spectral_graph_forge/master/benchmark_2_1")
BENCH_FILES = ["main.cpp", "makefile", "parameters.dat", "ReadMe.txt",
               "gpl.txt", "bench_seed.dat"]
BENCH_SEED = "211254"          # committed value in the SGF repository

# parameters.dat bodies, in the order the generator expects: nodes, average
# degree, max degree, degree exponent, community exponent, mixing parameter,
# min community size, max community size.
GIRVAN_PARAMS = ["128", "16", "16", "1", "1", "0.2", "32", "32"]
LFR_PARAMS = ["1000", "15", "50", "2", "1", "0.2", "20", "50"]


def _fetch(url, dest):
    if os.path.isfile(dest):
        return dest
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    ctx = ssl.create_default_context()
    with urllib.request.urlopen(url, context=ctx) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f)
    return dest


def _write_gml(G, name):
    """Relabel to 0..n-1 and write graphFiles/<name>.gml, skipping if present."""
    out = os.path.join(GRAPH_DIR, name + ".gml")
    if os.path.isfile(out):
        print(f"  {out} exists, skipping")
        return out
    os.makedirs(GRAPH_DIR, exist_ok=True)
    G = nx.convert_node_labels_to_integers(G, ordering="sorted")
    nx.write_gml(G, out)
    print(f"  wrote {out}  n={G.number_of_nodes()} m={G.number_of_edges()}")
    return out


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
# Facebook                                                                    #
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
def build_facebook(all_egos=False):
    print("Facebook (SNAP ego-Facebook, McAuley & Leskovec):")
    tgz = _fetch(SNAP_FACEBOOK_URL, os.path.join(CACHE_DIR, "facebook.tar.gz"))
    extract = os.path.join(CACHE_DIR, "facebook_extracted")
    if not os.path.isdir(extract):
        with tarfile.open(tgz) as t:
            # filter='data' is the 3.12+ safe default and becomes mandatory in
            # 3.14; guard so this still runs on older interpreters.
            try:
                t.extractall(extract, filter="data")
            except TypeError:
                t.extractall(extract)

    egos = []
    for entry in sorted(os.listdir(os.path.join(extract, "facebook"))):
        if entry.endswith(".edges"):
            egos.append(int(entry.split(".")[0]))

    targets = sorted(egos) if all_egos else [FACEBOOK_EGO]
    for ego in targets:
        path = os.path.join(extract, "facebook", f"{ego}.edges")
        G = nx.read_edgelist(path, nodetype=int)
        name = f"Facebook_ego{ego}" if all_egos else "Facebook"
        _write_gml(G, name)


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
# Girvan-Newman and LFR benchmarks                                            #
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
def _build_generator():
    """Fetch and compile the SGF authors' benchmark_2_1. Returns its directory."""
    src = os.path.join(CACHE_DIR, "benchmark_2_1")
    binary = os.path.join(src, "benchmark")
    if os.path.isfile(binary):
        return src
    os.makedirs(src, exist_ok=True)
    for f in BENCH_FILES:
        _fetch(f"{SGF_RAW}/{f}", os.path.join(src, f))
    # Single translation unit, standard headers only; the shipped makefile has
    # no optimisation flags, so invoke g++ directly.
    subprocess.run(["g++", "-O2", "-o", "benchmark", "main.cpp"],
                   cwd=src, check=True)
    print(f"  compiled generator at {binary}")
    return src


def _run_generator(src, params, realization):
    """Run the benchmark once from a reset seed; return the edge list path."""
    work = tempfile.mkdtemp(prefix="sgf_bench_")
    try:
        shutil.copy(os.path.join(src, "benchmark"), work)
        with open(os.path.join(work, "parameters.dat"), "w") as f:
            f.write("\n".join(params) + "\n")
        # Reset the seed so output is deterministic; the generator advances it
        # in place, so realization k re-runs k+1 times from the same start.
        with open(os.path.join(work, "bench_seed.dat"), "w") as f:
            f.write(BENCH_SEED + "\n")
        for _ in range(realization + 1):
            proc = subprocess.run(["./benchmark"], cwd=work,
                                  capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(f"benchmark failed:\n{proc.stdout}\n{proc.stderr}")
        last = proc.stdout.strip().splitlines()[-3:]
        for line in last:
            if line.strip():
                print(f"    {line.strip()}")
        edges = os.path.join(work, "network.dat")
        keep = os.path.join(CACHE_DIR, f"network_{realization}.dat")
        shutil.copy(edges, keep)
        return keep
    finally:
        shutil.rmtree(work, ignore_errors=True)


def build_benchmarks(realizations=1):
    src = _build_generator()
    for name, params in [("Girvan", GIRVAN_PARAMS),
                         ("Lancichinetti", LFR_PARAMS)]:
        print(f"{name} benchmark (generated):")
        for k in range(realizations):
            edges = _run_generator(src, params, k)
            G = nx.read_edgelist(edges, nodetype=int)
            out = name if realizations == 1 else f"{name}_{k}"
            _write_gml(G, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--all-egos", action="store_true",
                    help="emit all ten Facebook ego-networks")
    ap.add_argument("--realizations", type=int, default=1,
                    help="benchmark realizations per generator (paper uses 10)")
    args = ap.parse_args()

    if not os.path.isdir(GRAPH_DIR):
        sys.exit(f"run from the repo root ({GRAPH_DIR}/ not found)")

    build_facebook(all_egos=args.all_egos)
    build_benchmarks(realizations=args.realizations)
    print("\nAdd Health is deliberately not produced; see the module docstring.")


if __name__ == "__main__":
    main()
