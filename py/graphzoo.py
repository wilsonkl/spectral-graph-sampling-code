import os
import signal

import networkx as nx

_DIAMETER_TIMEOUT = 30
_ALG_CONN_TIMEOUT = 30

def _with_timeout(fn, timeout):
    def _handler(signum, frame):
        raise TimeoutError
    signal.signal(signal.SIGALRM, _handler)
    signal.alarm(timeout)
    try:
        return fn()
    except TimeoutError:
        return float('nan')
    finally:
        signal.alarm(0)

def _diameter_with_timeout(G):
    return _with_timeout(lambda: nx.diameter(G), _DIAMETER_TIMEOUT)

def _alg_conn_with_timeout(G):
    return _with_timeout(lambda: nx.algebraic_connectivity(G), _ALG_CONN_TIMEOUT)

def getAllGraphFilenames(graphDir='./graphFiles'):
    graphs = []
    for f in os.listdir(graphDir):
        f = os.path.join(graphDir, f)
        if f.endswith(".net") or f.endswith(".gml"):
            graphs.append(f)
    return graphs

def readOneGraph(filepath):
    G = nx.empty_graph()
    if filepath.endswith(".net"):
        G = nx.read_pajek(filepath)
    elif filepath.endswith(".gml"):
        G = nx.read_gml(filepath,None)
    G = nx.to_undirected(G)
    G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    G.name = os.path.basename(filepath)
    return G

def getAllGraphs():
    files = os.listdir("graphFiles")

    GraphZoo = []
    for f in files:
        if (f.startswith("CV")):
            continue
        G = nx.empty_graph()
        if f.endswith(".net"):
            G = nx.read_pajek("graphFiles/"+f)
        elif f.endswith(".gml"):
            G = nx.read_gml("graphFiles/"+f,None)
        G = nx.to_undirected(G)
        G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
        G.name = f
        GraphZoo.append(G)
    return GraphZoo


if __name__ == '__main__':
    files = sorted(getAllGraphFilenames())
    total = len(files)
    rows = []
    for i, filepath in enumerate(files, 1):
        # Load raw graph to count original components
        if filepath.endswith(".net"):
            raw = nx.to_undirected(nx.read_pajek(filepath))
        elif filepath.endswith(".gml"):
            raw = nx.to_undirected(nx.read_gml(filepath, None))
        else:
            continue
        name = os.path.basename(filepath)
        print(f'[{i}/{total}] {name}...', end='\r', flush=True)
        n_components = nx.number_connected_components(raw)

        G = raw.subgraph(max(nx.connected_components(raw), key=len)).copy()
        degrees = [d for _, d in nx.degree(G)]
        rows.append({
            'Graph':       name,
            'n':           G.number_of_nodes(),
            'm':           G.number_of_edges(),
            'components':  n_components,
            'diameter':    _diameter_with_timeout(G),
            'min_deg':     min(degrees),
            'avg_deg':     round(sum(degrees) / len(degrees), 2),
            'max_deg':     max(degrees),
            'clustering':  round(nx.average_clustering(G), 4),
            # algebraic connectivity uses standard (unnormalized) Laplacian
            'alg_conn':    round(_alg_conn_with_timeout(G), 6),
        })

    print(f'Done. {total} graphs loaded.          ')

    # Print aligned table
    cols = ['Graph', 'n', 'm', 'components', 'diameter',
            'min_deg', 'avg_deg', 'max_deg', 'clustering', 'alg_conn']
    widths = {c: max(len(c), max(len(str(r[c])) for r in rows)) for c in cols}
    header = '  '.join(c.ljust(widths[c]) for c in cols)
    sep    = '  '.join('-' * widths[c] for c in cols)
    print(header)
    print(sep)
    for r in rows:
        print('  '.join(str(r[c]).ljust(widths[c]) for c in cols))

