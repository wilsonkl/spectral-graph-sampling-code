#!/usr/bin/env bash
# Table 3 (runtime), end to end. Run from the repo ROOT:
#     bash table3_runtime/run_all.sh
# Every stage is resumable: graph stats merge, the schema refuses to overwrite,
# and completed trials are skipped. Re-running a finished experiment recomputes
# nothing.
#
# NOTE: timing trials measure wall-clock. Do not run this concurrently with
# other load on the machine, or the numbers are contaminated.
set -e

echo "== graph statistics (shared) =="
python expt_common/compute_graph_stats.py

echo "== schema =="
python table3_runtime/make_schema.py

echo "== trials (resumable) =="
python table3_runtime/run.py

echo "== render =="
python table3_runtime/make_table.py
