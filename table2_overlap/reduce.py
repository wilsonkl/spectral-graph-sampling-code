#!/usr/bin/env python

"""
Data reduction for Table 2 (edge overlap): pull the 'ours'/CELL cells out of
Table 1's results.json into a small, table-2-specific CSV.

Table 2 has no experiment of its own -- see README.md. This script only reads
table1_quality/results.json (produced by table1_quality/run.py, which must
have been rerun with the edge_overlap field populated for the ours_k*/netgan
cells) and extracts edge_overlap_mean/std for the methods this table covers.

Run from the repo root:

    python table2_overlap/reduce.py

Writes table2_overlap/data/edge_overlap.csv.
"""

import csv
import os
import sys
import json

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
_T1 = os.path.join(_ROOT, 'table1_quality')
for _p in (_ROOT, _T1):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import params as expt  # table1_quality's params -- this table reuses its runs

OUT_CSV = os.path.join(_HERE, 'data', 'edge_overlap.csv')

# Ours (K=3/10/20) and CELL only -- SKSG/SGF are out of scope, see README.md.
_INCLUDED_KINDS = {'ours', 'netgan'}
METHODS = [m for m in expt.methods if m['kind'] in _INCLUDED_KINDS]


def main():
    if not os.path.isfile(expt.results_json):
        print(f'No results.json at {expt.results_json}. '
              'Run table1_quality/run.py first.')
        return 1

    with open(expt.results_json) as f:
        results = json.load(f)

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    missing = []
    with open(OUT_CSV, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(
            ['dataset'] + [f"{m['key']}_mean" for m in METHODS]
            + [f"{m['key']}_std" for m in METHODS])
        for grouping in expt.dataset_groupings:
            for dataset in grouping:
                dataset_results = results.get(dataset, {})
                means, stds = [], []
                for m in METHODS:
                    cell = dataset_results.get(m['key'], {})
                    mean, std = cell.get('edge_overlap_mean'), cell.get('edge_overlap_std')
                    if mean is None:
                        missing.append(f"{dataset}/{m['key']}")
                    means.append(mean)
                    stds.append(std)
                writer.writerow([dataset] + means + stds)
    print(f'Wrote {OUT_CSV}')

    if missing:
        print(f'\nWarning: {len(missing)} cell(s) missing edge_overlap_mean '
              '(rerun table1_quality/run.py after clearing the stale '
              'ours_k*/netgan trial files -- see README.md): '
              + ', '.join(missing))
    return 0


if __name__ == '__main__':
    sys.exit(main())
