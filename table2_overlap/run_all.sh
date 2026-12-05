#!/usr/bin/env bash
# Table 2 (edge overlap), end to end. Run from the repo ROOT:
#     bash table2_overlap/run_all.sh
# This has no experiment of its own -- see README.md. It only reduces and
# renders cells already present in table1_quality/results.json, so run
# table1_quality/run.py first (after clearing the stale ours_k*/netgan trial
# files, per README.md) if those cells don't have edge_overlap yet.
set -e

echo "== reduce =="
python table2_overlap/reduce.py

echo "== render =="
python table2_overlap/make_table.py
