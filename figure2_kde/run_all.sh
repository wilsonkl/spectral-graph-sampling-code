#!/usr/bin/env bash
# Figure 2 (eigenvalue KDE), end to end. Run from the repo ROOT:
#     bash figure2_kde/run_all.sh
#
# Every stage is resumable: the schema refuses to overwrite, and a completed
# trial is skipped. Re-running a finished figure recomputes nothing.
set -e

echo "== schema (selects the temperature) =="
python figure2_kde/make_schema.py

echo "== trial (resumable) =="
python figure2_kde/run.py

echo "== render =="
python figure2_kde/viz.py
