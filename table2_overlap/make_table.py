#!/usr/bin/env python

"""
Render Table 2 (edge overlap) as LaTeX, from the reduced CSV.

Run from the repo root, after table2_overlap/reduce.py:

    python table2_overlap/make_table.py

Writes table2_overlap/tex/table_edge_overlap.tex.
"""

import csv
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
_T1 = os.path.join(_ROOT, 'table1_quality')
for _p in (_ROOT, _T1):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import params as expt  # table1_quality's params -- this table reuses its runs

IN_CSV = os.path.join(_HERE, 'data', 'edge_overlap.csv')
OUTFILE = os.path.join(_HERE, 'tex', 'table_edge_overlap.tex')

_INCLUDED_KINDS = {'ours', 'netgan'}


def _is_cell(method):
    return method['kind'] == 'netgan'


def ordered_methods():
    """CELL first, then Ours K=3/10/20 -- same order as Table 1."""
    methods = [m for m in expt.methods if m['kind'] in _INCLUDED_KINDS]
    cell = [m for m in methods if _is_cell(m)]
    rest = [m for m in methods if not _is_cell(m)]
    return cell + rest


def _fmt(value):
    if value is None or value == '':
        return '-'
    return format(float(value), '.2f')


def _header_label(method):
    name = method['column']
    if name in expt.cites:
        name += r'~\cite{' + expt.cites[name] + '}'
    return name


def main():
    if not os.path.isfile(IN_CSV):
        print(f'No reduced data at {IN_CSV}. Run table2_overlap/reduce.py first.')
        return 1

    with open(IN_CSV, newline='') as f:
        rows = {row['dataset']: row for row in csv.DictReader(f)}

    methods = ordered_methods()
    os.makedirs(os.path.dirname(OUTFILE), exist_ok=True)
    with open(OUTFILE, 'w') as f:
        colspec = 'l' + 'c' * len(methods)
        f.write(r'\begin{tabular}{' + colspec + '}\n')
        f.write('\\toprule\n')
        f.write('Dataset & ' + ' & '.join(_header_label(m) for m in methods)
                 + ' \\\\\n')
        f.write('\\midrule\n')
        for kGroup, grouping in enumerate(expt.dataset_groupings):
            for dataset in grouping:
                row = rows.get(dataset, {})
                cells = [_fmt(row.get(f"{m['key']}_mean")) for m in methods]
                f.write(r'\textsc{' + dataset.replace('_', '\\_') + '} & '
                         + ' & '.join(cells) + ' \\\\\n')
            if kGroup < len(expt.dataset_groupings) - 1:
                f.write('\\midrule\n')
        f.write('\\bottomrule\n')
        f.write('\\end{tabular}\n')
    print(f'Wrote {OUTFILE}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
