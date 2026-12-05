"""
SKSGWrapper: fit/sample wrapper around SKSG (Shine & Kempe, "Generative Graph
Models based on Laplacian Spectra").

The reference implementation is MATLAB + C. Run setup first:
    bash extern/setup_scripts/setup_sksg.sh

Fit: nothing. spectralGen has no fit/sample split -- it re-runs the entire
     pipeline (configuration model, optional Stiefel-manifold optimization,
     fractional rounding, spectral-gap descent) from scratch for every graph it
     emits. fit() therefore just records the exemplar, and all cost is charged
     to sample(), mirroring how table3_runtime/run.py already treats SGF.
Sample: one MATLAB subprocess generates all n_samples graphs in a single batch,
     which amortizes the ~13 s interpreter startup over the whole draw.

TIMING: the wall-clock of the subprocess is NOT the method's runtime -- MATLAB
startup alone exceeds a small sample's generation cost. sksg_run.m measures the
generation loop internally with tic/toc and reports it; `last_gen_time_sec`
exposes that figure, and the timing table must use it rather than timing
sample() from Python.
"""

import json
import os
import shutil
import signal
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import networkx as nx
import numpy as np

_SKSG_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', 'SKSG'))


def _write_gml(G, path):
    """
    Write G as minimal GML for read_gml.m.

    Two constraints from the vendored reader, both of which bite silently:

    1. get_adjacency_matrix.m builds its index `dict` from the order node
       blocks appear in the FILE, then indexes rows by position in that list
       -- not by node id. Writing nodes in ascending order is what makes
       matrix row i correspond to vertex i. nx.write_gml's ordering is an
       implementation detail, so we emit the file ourselves.
    2. read_gml.m strips newlines and splits the whole file on spaces, so a
       label containing a space would corrupt the parse. Labels carry no
       information here, so they are omitted entirely.
    """
    nodes = sorted(G.nodes())
    if nodes != list(range(len(nodes))):
        raise ValueError(
            'SKSGWrapper expects a graph relabelled to 0..n-1 (got '
            f'{len(nodes)} nodes spanning {nodes[0]}..{nodes[-1]})')

    with open(path, 'w') as f:
        f.write('graph [\n')
        for v in nodes:
            f.write('  node [\n    id %d\n  ]\n' % v)
        for u, v in G.edges():
            f.write('  edge [\n    source %d\n    target %d\n  ]\n' % (u, v))
        f.write(']\n')


def _read_sample(csv_path, nodes_path):
    """
    Rebuild one sample graph, mapping rows back onto exemplar vertex ids.

    recordSpec deletes zero-degree vertices and renumbers before writing the
    CSV, so row i of the CSV is NOT vertex i. Our patch (see
    extern/setup_scripts/sksg_fixes.patch) emits the surviving original
    1-based indices alongside; without that mapping the returned graph would
    look plausible but have every vertex after the first deletion shifted,
    silently corrupting any statistic that depends on vertex correspondence.
    """
    A = np.loadtxt(csv_path, delimiter=',', ndmin=2)
    nodes = np.loadtxt(nodes_path, dtype=int, ndmin=1) - 1   # MATLAB 1-based

    if A.shape[0] != nodes.size:
        raise ValueError(
            f'{os.path.basename(csv_path)}: adjacency is {A.shape[0]} rows but '
            f'{nodes.size} surviving node indices were recorded')

    rows, cols = np.nonzero(np.triu(A, 1))
    H = nx.Graph()
    H.add_nodes_from(int(v) for v in nodes)
    H.add_edges_from(zip(nodes[rows].tolist(), nodes[cols].tolist()))
    return H


class SKSGWrapper:
    """SKSG with an explicit fit/sample split for the comparison tables."""

    def __init__(self, num_opt_steps: int = 100, opt_flag: int = 1,
                 matlab_bin: str = 'matlab',
                 sample_timeout_sec: float = 2 * 3600):
        """
        sample_timeout_sec is a flat per-sample wall-clock bar. A draw that has
        not produced a graph within it is killed and counted as a timeout.

        SKSG can enter a non-terminating state -- one Airport draw spun at 100%
        CPU for 15 h (and, before the leak fix, to 724 GB) while 99 siblings
        finished -- so some limit is required. A fixed bar is used rather than a
        per-dataset adaptive rule so that the number is stateable in one
        sentence and the reported counts mean the same thing on every row.
        """
        self.num_opt_steps = num_opt_steps
        self.opt_flag = opt_flag
        self.matlab_bin = matlab_bin
        self.sample_timeout_sec = sample_timeout_sec
        self._G = None
        self.last_gen_time_sec = None
        self.last_run_info = None

    def fit(self, G: nx.Graph, num_threads: int = 1) -> 'SKSGWrapper':
        """No-op beyond recording the exemplar; see module docstring."""
        if not os.path.isdir(_SKSG_DIR):
            raise RuntimeError(
                f'{_SKSG_DIR} not found -- run '
                'bash extern/setup_scripts/setup_sksg.sh first')
        self._G = G
        return self

    def _run_one(self, workdir, gml, warmup_gml, idx, seed, num_threads):
        """One MATLAB process generating exactly one sample.

        Returns (graph_or_None, info). A draw whose rounding LP is infeasible
        yields None rather than raising -- see SKSG_README.md section 8.
        """
        tag = f'{idx:04d}'
        outdir = os.path.join(workdir, f'out_{tag}')
        result_json = os.path.join(workdir, f'result_{tag}.json')
        os.makedirs(outdir, exist_ok=True)

        call = (f"sksg_run('{gml}','{warmup_gml}','{outdir}',"
                f"{int(self.num_opt_steps)},1,{int(self.opt_flag)},"
                f"{int(seed)},{int(num_threads)},'{result_json}')")
        # start_new_session so the whole MATLAB process group can be killed:
        # signalling only the parent leaves its children running, which is how
        # a runaway keeps burning a core after we think we stopped it.
        proc = subprocess.Popen(
            [self.matlab_bin, '-batch', call], cwd=_SKSG_DIR,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            start_new_session=True)

        started = time.time()
        try:
            out, err = proc.communicate(timeout=self.sample_timeout_sec)
        except subprocess.TimeoutExpired:
            # Kill the whole process group: signalling only the parent leaves
            # MATLAB's children running and still burning a core.
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            proc.communicate()
            shutil.rmtree(outdir, ignore_errors=True)
            elapsed = time.time() - started
            # A killed draw still CONSUMED this time, so it counts toward the
            # method's reported cost -- otherwise a dataset where nothing
            # finishes would report 0 s, which is the opposite of the truth.
            # The timing table marks any such cell '>' to say the real cost of
            # a full 100-sample draw is strictly greater than what is shown.
            # (Includes ~13 s of MATLAB startup, <0.2% of the bar.)
            return None, {
                'gen_time_sec': elapsed, 'sample_times_sec': [],
                'num_requested': 1, 'num_succeeded': 0, 'timed_out': True,
                'failure_messages': [
                    f'killed at the {self.sample_timeout_sec:.0f}s effort bar '
                    f'(ran {elapsed:.0f}s)']}

        proc.returncode = proc.poll()

        # A dead MATLAB must NOT fail the whole draw. It is one sample out of
        # n_samples, and the alternative loses every sibling that already
        # succeeded -- exactly what happened when a runaway sample was killed
        # 99/100 of the way through Email and took the other 99 with it.
        # Missing result.json means the process died (crash, kill, OOM) rather
        # than reporting a failure itself, so synthesise the same shape.
        if not os.path.isfile(result_json):
            reason = (f'MATLAB exited {proc.returncode} without writing a '
                      f'result: {((err or out) or "")[-300:].strip()}')
            shutil.rmtree(outdir, ignore_errors=True)
            return None, {'gen_time_sec': 0.0, 'sample_times_sec': [],
                          'num_requested': 1, 'num_succeeded': 0,
                          'failure_messages': [reason]}

        with open(result_json) as f:
            info = json.load(f)

        csv_path = os.path.join(outdir, 'specGen_1.csv')
        nodes_path = os.path.join(outdir, 'specGenNodes_1.txt')
        graph = None
        if os.path.isfile(csv_path) and os.path.isfile(nodes_path):
            try:
                graph = _read_sample(csv_path, nodes_path)
            except Exception as exc:                            # noqa: BLE001
                # Truncated/corrupt output from a process killed mid-write.
                info.setdefault('failure_messages', []).append(
                    f'unreadable sample: {exc}')
        # Free the dense CSV as we go: at n=2539 these are ~50 MB each and 100
        # of them would otherwise sit in the work dir for the whole run.
        shutil.rmtree(outdir, ignore_errors=True)
        return graph, info

    def sample(self, n_samples: int, seed: int = 0, num_threads: int = 1,
               num_procs: int = 1) -> list:
        """
        Draw up to n_samples graphs. Returns list of nx.Graph over exemplar ids.

        May return FEWER than n_samples: some configuration-model draws make
        SKSG's rounding LP infeasible (SKSG_README.md section 8). Check
        `last_run_info['num_succeeded']` / `num_requested`.

        num_procs > 1 runs the draw as a WORK QUEUE: num_procs concurrent
        MATLAB processes, each generating one sample at a time and pulling the
        next as it frees up. Static chunking was tried first and is a trap here
        -- per-sample cost varies by more than an order of magnitude (Airport
        drew a 1400 s sample against a 65 s mean), so a fixed k-sample chunk
        makes trial wall-clock k x the slowest draw. With a queue the tail costs
        one slow sample, not a whole chunk.

        This is pure scheduling: it changes neither the algorithm nor the
        reported timing, since `last_gen_time_sec` sums per-sample generation
        time measured inside MATLAB and so stays a serial-equivalent
        single-thread figure.
        """
        if self._G is None:
            raise RuntimeError('call fit() first')

        workdir = tempfile.mkdtemp(prefix='sksg_')
        try:
            gml = os.path.join(workdir, 'exemplar.gml')
            _write_gml(self._G, gml)
            # Tiny throwaway graph purely to pay the MEX load/JIT cost, which
            # is independent of graph size; warming up on the real exemplar
            # would cost a whole extra generation in every process.
            warmup_gml = os.path.join(workdir, 'warmup.gml')
            _write_gml(nx.convert_node_labels_to_integers(
                nx.gnm_random_graph(40, 120, seed=0)), warmup_gml)

            n_procs = max(1, min(num_procs, n_samples))
            # One task per sample, seeded independently so no two concurrent
            # workers share an RNG stream and any sample is reproducible alone.
            # ThreadPoolExecutor IS the queue: 100 tasks over n_procs workers,
            # each worker taking the next task when its MATLAB call returns.
            # Threads (not processes) are right here because every task blocks
            # in subprocess.run, which releases the GIL.
            with ThreadPoolExecutor(max_workers=n_procs) as pool:
                futures = [pool.submit(self._run_one, workdir, gml, warmup_gml,
                                       i, seed + i, num_threads)
                           for i in range(n_samples)]
                results = []
                for i, f in enumerate(futures):
                    try:
                        results.append(f.result())
                    except Exception as exc:                    # noqa: BLE001
                        # Belt and braces: _run_one already converts a dead
                        # MATLAB into a recorded failure, so reaching here means
                        # something unanticipated. Still must not discard the
                        # samples that did succeed.
                        results.append((None, {
                            'gen_time_sec': 0.0, 'sample_times_sec': [],
                            'num_requested': 1, 'num_succeeded': 0,
                            'failure_messages': [
                                f'sample {i} raised: {exc!r}']}))

            graphs = [g for g, _ in results if g is not None]
            infos = [info for _, info in results]
            times = [t for i in infos
                     for t in np.atleast_1d(i['sample_times_sec']).tolist()]
            self.last_run_info = {
                'num_requested': n_samples,
                'num_succeeded': len(graphs),
                'num_procs': n_procs,
                # Serial-equivalent: summing per-sample generation time keeps
                # this a single-thread figure regardless of the fan-out.
                'gen_time_sec': float(sum(i['gen_time_sec'] for i in infos)),
                'sample_times_sec': times,
                'slowest_sample_sec': float(max(times)) if times else 0.0,
                'num_timed_out': sum(1 for i in infos if i.get('timed_out')),
                'sample_timeout_sec': self.sample_timeout_sec,
                'failure_messages': [m for i in infos
                                     for m in i.get('failure_messages', [])],
            }
            self.last_gen_time_sec = self.last_run_info['gen_time_sec']
            return graphs
        finally:
            shutil.rmtree(workdir, ignore_errors=True)
