"""
Configuration for Table 3: RUNTIME.

One cell per (dataset, method, thread-count): wall-clock to fit and draw
TIMING_NUM_SAMPLES graphs. Shared configuration (datasets, sampler
hyperparameters) comes from expt_common; everything here is specific to this
table.
"""

import os

from expt_common.datasets import (          # noqa: F401  (re-exported)
    datasets, dataset_groupings, graph_stats_json, experiments_root)
from expt_common.sampler_params import (    # noqa: F401  (re-exported)
    CELL_H, CELL_STEPS, CELL_LR, CELL_EO_LIMIT, CELL_EO_INVOKE_EVERY,
    SKSG_NUM_OPT_STEPS, SKSG_OPT_FLAG, SKSG_NUM_THREADS, SKSG_NUM_PROCS,
    SKSG_SAMPLE_TIMEOUT_SEC,
    sample_seed_base,
    sel_sigma_lo, sel_sigma_hi, sel_n_samples, sel_resolution, sel_seed)

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
# Timing table parameters          #
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
# Timing experiment: fit + draw 100 samples, once per thread count. Each thread
# count becomes a column block in Table 3 (single-thread vs. parallel runtime).
TIMING_THREAD_COUNTS = [1, 20]
TIMING_NUM_SAMPLES = 100
TIMING_K = 10           # 'ours' embedding dimension for the timing table


def timing_result_key(method_key, num_threads):
    """results.json key for one (method, thread-count) timing cell.

    A single method contributes one column per thread count, so the plain
    method key alone would collide across thread counts (collect_trials keys by
    method_key). Composite key keeps the two blocks distinct.
    """
    return f'{method_key}_t{num_threads}'


# Output locations for this table's experiment.
timing_expt_dir = os.path.join(experiments_root, 'table3_runtime')
timing_schema_json = os.path.join(timing_expt_dir, 'timing_schema.json')
timing_results_json = os.path.join(timing_expt_dir, 'timing_results.json')

# Methods column order for the timing table: CELL, SKSG, SGF, then ours, which
# is the order Table 1 presents them in (see table1_quality/make_table.py's
# ordered_methods -- prior work first, ours last). Keeping the two tables in the
# same order lets a reader carry a column position from one to the other.
#
# 'parallel' marks methods with non-trivial parallelization, i.e. those for
# which a multi-threaded cell reports something the single-thread cell does
# not:
#   ours  - fans sample generation across a worker pool
#   cell  - Adam training is multi-threaded (torch), and sampling fans out
#           across processes
#   sgf   - no parallelism of its own; nx.spectral_graph_forge is a serial
#           loop whose only threading is incidental BLAS inside eigh
#   sksg  - no fit phase and a serial MATLAB pipeline per draw
# Methods without it appear only in the single-thread block, so the table is
# not a full methods x thread-counts grid.
timing_methods = [
    {'column': 'CELL', 'key': 'cell',
     'kind': 'cell', 'cite': 'rendsburg_netgan_2020', 'runnable': True,
     'parallel': True},
    {'column': 'SKSG', 'key': 'sksg',
     'kind': 'sksg', 'cite': 'shine_generative_2019', 'runnable': True,
     'parallel': False},
    {'column': 'SGF', 'key': 'sgf',
     'kind': 'sgf', 'cite': 'baldesi_forge_2018', 'runnable': True,
     'parallel': False},
    {'column': 'Ours', 'key': 'ours',
     'kind': 'ours', 'runnable': True, 'parallel': True},
]

def timing_methods_for(num_threads):
    """Timing-table methods appearing in the block for num_threads.

    Every method appears in the single-thread block. Only methods flagged
    'parallel' appear in a multi-threaded block -- reporting a 20-thread cell
    for a serial method measures nothing but incidental BLAS noise and invites
    reading it as a parallel speedup. Both the schema writer and the table
    renderer go through this, so columns and trials cannot drift apart.
    """
    if num_threads == 1:   # the baseline block every method appears in
        return list(timing_methods)
    return [m for m in timing_methods if m.get('parallel')]
