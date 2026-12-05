#!/usr/bin/env bash
# Table 1 (sample quality), end to end. Run from the repo ROOT:
#     bash table1_quality/run_all.sh
# Every stage is resumable: graph stats merge, the schema refuses to overwrite,
# and completed trials are skipped. Re-running a finished experiment recomputes
# nothing.
set -e

echo "== graph statistics (shared) =="
python expt_common/compute_graph_stats.py

echo "== schema =="
python table1_quality/make_schema.py

echo "== trials (resumable) =="
python table1_quality/run.py

echo "== render =="
python table1_quality/make_table.py
