#!/usr/bin/env bash
# Figure 3 (temperature), end to end. Run from the repo ROOT:
#     bash figure3_temperature/run_all.sh
#
# Every stage is resumable: the schema refuses to overwrite, and completed
# trials are skipped. Re-running a finished figure recomputes nothing.
#
# NOTE: unlike Table 3 this measures no timings, so it is safe to run on a
# loaded machine.
set -e

echo "== schema (selects the temperature, then records every pane's sigma) =="
python figure3_temperature/make_schema.py

echo "== trials (resumable) =="
python figure3_temperature/run.py

echo "== render =="
python figure3_temperature/viz.py
