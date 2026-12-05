"""
Shared infrastructure for schema-driven resumable trial runners.

  load_graph(dataset_file)
      Load GML, LCC-restrict, relabel nodes 0..n-1.

  run_trial(trial, outfile, compute, label='trial_runner')
      Resume-check, error-handling, graph-load shell.
      compute(trial, G) -> dict  experiment-specific work; fields merged into output.

  collect_trials(outdir, glob_pattern, extract) -> dict
      Glob completed trial files, call extract(t) per file, return nested dict
      {dataset_name: {method_key: extracted_fields}}.

  run_all(schema_path, make_outfile, compute, aggregate, label='trial_runner')
      Load schema, run all trials (skipping completed ones), call aggregate().
"""

import glob
import json
import os
import re
import time
import traceback

import networkx as nx


def trial_slug(dataset_name, method_key):
    """
    Filename-safe identity for one trial: '<dataset>__<method_key>'.

    Output files are named by WHAT a trial is, not by where it sits in the
    schema. Index-based names (trial_000024_output.json) made every stored
    result depend on schema ordering: inserting a dataset or making a method
    runnable renumbered everything after it, so an existing output silently
    became the resume-check's answer for a DIFFERENT (dataset, method) pair.
    That hazard hit twice -- adding SKSG, then adding the SGF datasets -- and
    both times 30+ of 48 trials moved. Keying on identity removes it entirely:
    adding, removing or reordering datasets and methods can no longer disturb
    results that are already computed.

    The double underscore is the separator, and is what distinguishes trial
    outputs from the schema/results files sharing their directory.
    """
    ds = re.sub(r'[^a-z0-9]+', '_', dataset_name.lower()).strip('_')
    return f'{ds}__{method_key}'


def load_graph(dataset_file):
    """Load GML, LCC-restrict, relabel nodes to 0..n-1."""
    import graphzoo
    G = graphzoo.readOneGraph(dataset_file)
    G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    return nx.convert_node_labels_to_integers(G)


def run_trial(trial, outfile, compute, label='trial_runner'):
    """
    Resume-check and error-handling shell for one trial.

    Skips if outfile exists. Clears any prior _ERROR.txt, loads the graph,
    calls compute(trial, G), merges its return dict with base metadata, and
    writes outfile as JSON. Writes _ERROR.txt on failure.
    """
    index = trial['index']
    tag = f'{trial["dataset_name"]} / {trial["method_column"]}'

    if os.path.isfile(outfile):
        # Resume is keyed by trial index, but the index is just a position in
        # the schema: adding or reordering a method shifts every index after
        # it, so a stale output can end up standing in for a completely
        # different (dataset, method) pair. The file records what it actually
        # is, so verify rather than trust the filename -- silently skipping a
        # trial because an unrelated one occupied its index would corrupt the
        # table with no visible symptom.
        with open(outfile) as f:
            done = json.load(f)
        mismatch = [k for k in ('dataset_name', 'method_key')
                    if done.get(k) != trial[k]]
        if mismatch:
            raise RuntimeError(
                f'{outfile} holds '
                f'{done.get("dataset_name")!r}/{done.get("method_key")!r} but '
                f'trial {index} is {trial["dataset_name"]!r}/'
                f'{trial["method_key"]!r}. The schema changed after these '
                'outputs were written; re-index or move them aside before '
                'resuming.')
        print(f'[{label}] trial {index} already done, skipping.')
        return

    err_file = outfile.replace('.json', '_ERROR.txt')
    if os.path.isfile(err_file):
        os.remove(err_file)

    print(f'[{label}] trial {index} ({tag}): loading graph...')
    G = load_graph(trial['dataset_file'])
    n, m = G.number_of_nodes(), G.number_of_edges()
    print(f'[{label}] trial {index} ({tag}): n={n}, m={m}')

    base = {
        'index': index,
        'dataset_name': trial['dataset_name'],
        'method_key': trial['method_key'],
        'method_column': trial['method_column'],
        'kind': trial.get('kind'),
        'n': n,
        'm': m,
    }

    try:
        extra = compute(trial, G)
    except Exception:
        with open(err_file, 'w') as f:
            f.write(traceback.format_exc())
        print(f'[{label}] ERROR in trial {index} ({tag}). See {err_file}.')
        return

    base.update(extra)
    os.makedirs(os.path.dirname(outfile), exist_ok=True)
    with open(outfile, 'w') as f:
        json.dump(base, f, indent=2)


def collect_trials(outdir, glob_pattern, extract):
    """
    Glob completed trial files and organise results by dataset and method.

    Returns {dataset_name: {method_key: extract(trial_dict)}} without writing
    anything; callers decide what to do with the dict (write, merge, print).
    """
    results = {}
    for path in sorted(glob.glob(os.path.join(outdir, glob_pattern))):
        with open(path) as f:
            t = json.load(f)
        results.setdefault(t['dataset_name'], {})[t['method_key']] = extract(t)
    return results


def run_all(schema_path, make_outfile, compute, aggregate, label='trial_runner',
            trial_filter=None):
    """
    Load schema, run all trials (resumable), then aggregate.

    make_outfile(trial) -> str   path for this trial's output JSON
    compute(trial, G) -> dict    experiment-specific work (see run_trial)
    aggregate()                  writes the final results JSON; no args
    trial_filter(trial) -> bool  optional; run only trials it accepts

    trial_filter selects which trials this PROCESS runs, which matters when a
    method's timing depends on what else the process has imported: forking a
    worker pool costs in proportion to the parent's footprint, so a method that
    spawns pools must be able to run without its neighbours' heavy dependencies
    resident. Filtering never affects the aggregate -- aggregate() collects
    every completed trial file on disk, not just the ones this process ran.
    """
    assert os.path.isfile(schema_path), (
        f'Schema not found: {schema_path}. Run the schema-writer script first.')
    with open(schema_path) as f:
        schema = json.load(f)
    total = len(schema)
    if trial_filter is not None:
        schema = [t for t in schema if trial_filter(t)]
        print(f'[{label}] loaded {total} trials, {len(schema)} selected')
    else:
        print(f'[{label}] loaded {total} trials')
    t_start = time.time()
    for trial in schema:
        run_trial(trial, make_outfile(trial), compute, label=label)
    aggregate()
    print(f'[{label}] all trials took {time.time() - t_start:.1f}s total')
