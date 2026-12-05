"""
Shared experiment infrastructure for the comparison tables.

Table 1 (quality, ./table1_quality) and Table 3 (runtime, ./table3_runtime)
have fully disjoint experimental runs and disjoint output directories. Table 2
(edge overlap, ./table2_overlap) has no independent runs of its own -- it
reduces stats logged during Table 1's runs (see table2_overlap/README.md).
What Table 1 and Table 3 genuinely share lives here:

    datasets.py         which graphs the tables report on
    sampler_params.py   hyperparameters for samplers BOTH tables instantiate
    trial_runner.py     the schema/run/aggregate machinery
    compute_graph_stats.py  |V|, |E| and lambda_2, read by both tables

Everything table-specific -- method lists, per-cell statistics, output paths --
lives in that table's own params.py, so each table has exactly one file to
audit for its configuration.
"""
