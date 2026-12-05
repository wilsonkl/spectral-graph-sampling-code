#!/usr/bin/env bash
# Figure 4 (grid-search temperature selection), end to end. Run from the
# repo ROOT:
#     bash figure4_gridsearch/run_all.sh
#
# Every stage is resumable: the schema refuses to overwrite, and a completed
# trial is skipped. Re-running a finished figure recomputes nothing.
set -e

echo "== schema (records the search config) =="
python figure4_gridsearch/make_schema.py

echo "== trial (runs the grid search itself; resumable) =="
python figure4_gridsearch/run.py

echo "== render =="
python figure4_gridsearch/viz.py
