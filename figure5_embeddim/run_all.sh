#!/usr/bin/env bash
# Figure 5 (embedding dimension), end to end. Run from the repo ROOT:
#     bash figure5_embeddim/run_all.sh
#
# Every stage is resumable: the schema refuses to overwrite, and completed
# trials are skipped. Re-running a finished figure recomputes nothing.
#
# NOTE: like Figure 3, this measures no timings, so it is safe to run on a
# loaded machine.
set -e

echo "== schema (one trial per K, no computation) =="
python figure5_embeddim/make_schema.py

echo "== trials (resumable) =="
python figure5_embeddim/run.py

echo "== render =="
python figure5_embeddim/viz.py
