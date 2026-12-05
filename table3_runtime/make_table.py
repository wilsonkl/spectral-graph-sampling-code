#!/usr/bin/env python

"""
Render the timing table as LaTeX (table3_runtime/tex/table_timing.tex).

Reads experiments/table3_runtime/timing_results.json (produced by run.py).
Rows = datasets, columns = methods. Each cell = total time (fit + 100 samples)
formatted as seconds. Methods without non-trivial parallelization appear only
in the single-thread block.

Run from repo root:
    python table3_runtime/make_table.py
"""

import json
import os
import sys

# Scripts live in this table's directory but are run from the repo root. Put
# both the repo root (for the expt_common package) and this directory (for
# params) on sys.path, resolved from __file__ so it holds however the script is
# invoked. This must precede the local imports below, because params itself
# imports expt_common.
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import params as expt

outfile = './table3_runtime/tex/table_timing.tex'



def _bound(lower_bound):
    """'>' prefix marking a cell as a lower bound (SKSG only).

    A cell earns it when at least one draw was killed at the effort bar: the
    reported time includes what those draws consumed, but completing them would
    have cost strictly more, so the figure understates the true cost of a full
    100-sample draw.
    """
    return '$>$' if lower_bound else ''


def _fmt_time(seconds, lower_bound=False):
    """Format a time in seconds for the table. None -> empty cell."""
    if seconds is None:
        return ''
    return _bound(lower_bound) + f'{seconds:.1f}s'


def _two_sig(value):
    """Two significant figures: a decimal below 10, a whole number above.

    Keeps every cell in the column to at most four characters and stops the
    rendering from claiming precision the measurement does not have.
    """
    return f'{value:.1f}' if value < 10 else f'{value:.0f}'


def _fmt_time_hm(seconds, lower_bound=False):
    """Format a long duration in minutes or hours, whichever keeps it >= 1.

    SKSG's cells run from four minutes to eight days. Rendered in seconds at
    one decimal like every other column, they become seven-digit strings whose
    trailing tenth is meaningless -- wall clock on a multi-hour MATLAB pipeline
    does not reproduce to 0.1 s, and on the rows where most draws were killed
    at the effort bar the figure is a budget rather than a measurement. Minutes
    and hours at two significant figures state what was actually observed.
    """
    if seconds is None:
        return ''
    minutes = seconds / 60.0
    if minutes < 60.0:
        return _bound(lower_bound) + _two_sig(minutes) + 'm'
    return _bound(lower_bound) + _two_sig(minutes / 60.0) + 'h'


def _is_coarse_time(method):
    """True for SKSG, the one column rendered in minutes/hours.

    Mirrors Table 1's _is_shaded: a presentational choice keyed on the method
    kind, kept in the renderer rather than in params, which the schema writer
    and runner also read and which has no stake in how a cell is displayed.
    """
    return method.get('kind') == 'sksg'


def _method_header(m):
    """Column header: method name, plus a tilde-bound citation for prior work.

    Matches Table 1's header (table1_quality/make_table.py, writeHeader): the
    name carries the meaning and the cite is a pointer, so a reader never has to
    resolve a bare '[12]' against the bibliography to tell the columns apart.
    """
    if 'cite' in m:
        return m['column'] + r'~\cite{' + m['cite'] + '}'
    return m['column']


def _threads_label(num_threads):
    """Group header spanning one thread-count block of method columns."""
    return 'Single thread' if num_threads == 1 else f'{num_threads} threads'


def main():
    if not os.path.isfile(expt.timing_results_json):
        print(f'No timing results at {expt.timing_results_json}. '
              'Run table3_runtime/run.py first.')
        results = {}
    else:
        with open(expt.timing_results_json) as f:
            results = json.load(f)

    # Graph size stats (|V|, |E|) live alongside the comparisons table, matching
    # Table 1's presentation.
    if os.path.isfile(expt.graph_stats_json):
        with open(expt.graph_stats_json) as f:
            dataset_stats = json.load(f)
    else:
        dataset_stats = {}

    # Not a full methods x thread-counts grid: SKSG runs single-threaded only,
    # so the parallel block has one fewer column. Each block carries its own
    # method list, and every span/width below is derived from these lists so
    # the header cannot drift out of step with the cells.
    thread_counts = expt.TIMING_THREAD_COUNTS
    blocks = [(t, expt.timing_methods_for(t)) for t in thread_counts]
    n_cols = sum(len(ms) for _, ms in blocks)

    lines = []
    # dataset | |V| |E| | one runtime column per method, per thread-count block
    col_spec = 'l' + 'rr' + 'r' * n_cols
    # \resizebox to \textwidth so the table matches Table 1's width (see
    # table1_quality/make_table.py); the extra '}' is closed after \end{tabular}.
    lines.append(r'\resizebox{\textwidth}{!}{\begin{tabular}{' + col_spec + '}')
    lines.append(r'\toprule')

    # First header row: "Graph size" spanning |V|/|E| (as in Table 1), then one
    # spanning group per thread count.
    header1 = '& ' + r'\multicolumn{2}{c}{Graph size}'
    for t, ms in blocks:
        header1 += (r' & \multicolumn{' + str(len(ms)) + r'}{c}{'
                    + _threads_label(t) + '}')
    header1 += r' \\'
    # cmidrules under Graph size (cols 2-3) and under each thread-count block
    header1 += r'\cmidrule(lr){2-3}'
    start = 4
    for _t, ms in blocks:
        header1 += r'\cmidrule(lr){' + f'{start}-{start + len(ms) - 1}' + '}'
        start += len(ms)
    lines.append(header1)

    # Second header row: unit labels, then method names under each
    # thread-count block.
    header2 = r'Dataset & $|V|$ & $|E|$'
    for _t, ms in blocks:
        for m in ms:
            header2 += ' & ' + _method_header(m)
    header2 += r' \\'
    lines.append(header2)
    lines.append(r'\midrule')

    # (method, thread-count) for every cell, in column order.
    cells = [(m, t) for t, ms in blocks for m in ms]
    cell_keys = [expt.timing_result_key(m['key'], t) for m, t in cells]

    # Rows are grouped by dataset provenance (Shine & Kempe / SGF / computer
    # vision) with a \midrule between groups, matching Table 1's body. The rule
    # is emitted BEFORE each group after the first rather than after each group
    # but the last, so a group whose datasets all lack results contributes
    # nothing and cannot leave a stray separator behind.
    emitted = 0
    for group in expt.dataset_groupings:
        group_rows = []
        for name in group:
            dataset_results = results.get(name, {})
            if not any(mk in dataset_results for mk in cell_keys):
                continue
            row = r'\textsc{' + name.replace('_', '\\_') + '}'
            stats = dataset_stats.get(name, {})
            nV = stats.get('num_nodes')
            nE = stats.get('num_edges')
            row += ' & ' + ('' if nV is None else str(nV))
            row += ' & ' + ('' if nE is None else str(nE))
            for (method, _t), key in zip(cells, cell_keys):
                cell = dataset_results.get(key)
                fmt = _fmt_time_hm if _is_coarse_time(method) else _fmt_time
                row += ' & ' + fmt(
                    cell.get('total_time_sec') if cell else None,
                    lower_bound=bool(cell and cell.get('sksg_num_timed_out')))
            row += r' \\'
            group_rows.append(row)
        if not group_rows:
            continue
        if emitted:
            lines.append(r'\midrule')
        lines.extend(group_rows)
        emitted += 1

    lines.append(r'\bottomrule')
    lines.append(r'\end{tabular}}')  # extra } closes the \resizebox

    os.makedirs(os.path.dirname(outfile), exist_ok=True)
    with open(outfile, 'w') as f:
        f.write('\n'.join(lines) + '\n')

    print(f'Wrote timing table to {outfile}')


if __name__ == '__main__':
    main()
