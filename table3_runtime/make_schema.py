#!/usr/bin/env python

"""
Write timing_schema.json: one trial per (dataset, runnable-method) pair.

Each trial times fit + draw 100 samples at TIMING_NUM_THREADS threads.
SKSG (runnable=False) is excluded; its timings come from the MATLAB driver.

Run from repo root:
    python table3_runtime/make_schema.py
    python table3_runtime/run.py
"""

import os
import sys
import json

# Scripts live in this table's directory but are run from the repo root. Put
# both the repo root (for the expt_common package) and this directory (for
# params) on sys.path, resolved from __file__ so it holds however the script is
# invoked. This must precede the local imports below, because params itself
# imports expt_common.
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import params as expt


def main():
    if os.path.isfile(expt.timing_schema_json):
        print(f'Schema {expt.timing_schema_json} already exists. '
              'Refusing to overwrite.')
        return

    os.makedirs(expt.timing_expt_dir, exist_ok=True)

    present_datasets = [
        d for d in expt.datasets if os.path.isfile(d['Filename'])
    ]
    missing = [d['Name'] for d in expt.datasets
               if not os.path.isfile(d['Filename'])]
    if missing:
        print(f'Skipping {len(missing)} dataset(s) with no GML file: '
              + ', '.join(missing))

    skipped = [m['column'] for m in expt.timing_methods if not m['runnable']]
    if skipped:
        print(f'Skipping {len(skipped)} method(s) with no sampler: '
              + ', '.join(skipped))

    trials = []
    for dataset in present_datasets:
        for num_threads in expt.TIMING_THREAD_COUNTS:
            # Not a full methods x thread-counts grid: SKSG is single-thread
            # only, so it contributes no trial to the parallel block.
            runnable = [m for m in expt.timing_methods_for(num_threads)
                        if m['runnable']]
            for method in runnable:
                trials.append({
                    'index': len(trials),
                    'dataset_name': dataset['Name'],
                    'dataset_file': dataset['Filename'],
                    # composite key so the two thread-count blocks don't collide
                    'method_key': expt.timing_result_key(method['key'],
                                                         num_threads),
                    'method_column': method['column'],
                    'kind': method['kind'],
                    'num_threads': num_threads,
                    'num_samples': expt.TIMING_NUM_SAMPLES,
                    'timing_k': expt.TIMING_K,
                    'cell_h': expt.CELL_H,
                    'cell_steps': expt.CELL_STEPS,
                    'cell_lr': expt.CELL_LR,
                    'cell_eo_limit': expt.CELL_EO_LIMIT,
                    'cell_eo_invoke_every': expt.CELL_EO_INVOKE_EVERY,
                    'sksg_num_opt_steps': expt.SKSG_NUM_OPT_STEPS,
                    'sksg_opt_flag': expt.SKSG_OPT_FLAG,
                    'sksg_num_procs': expt.SKSG_NUM_PROCS,
                    'sksg_sample_timeout_sec': expt.SKSG_SAMPLE_TIMEOUT_SEC,
                    'experiment_outdir': expt.timing_expt_dir,
                    # temperature selection params (ours only)
                    'sel_sigma_lo': expt.sel_sigma_lo,
                    'sel_sigma_hi': expt.sel_sigma_hi,
                    'sel_n_samples': expt.sel_n_samples,
                    'sel_resolution': expt.sel_resolution,
                    'sel_seed': expt.sel_seed,
                })

    with open(expt.timing_schema_json, 'w') as f:
        json.dump(trials, f, indent=2)

    print(f'Wrote {len(trials)} trials to {expt.timing_schema_json}')
    # Not a datasets x threads x methods product: only methods flagged
    # 'parallel' get a multi-threaded block, so report each block's width
    # rather than a single method count.
    print(f'  {len(present_datasets)} datasets x [' + ', '.join(
        f'{t} thread{"s" if t != 1 else ""}: '
        f'{len([m for m in expt.timing_methods_for(t) if m["runnable"]])} methods'
        for t in expt.TIMING_THREAD_COUNTS) + ']')


if __name__ == '__main__':
    main()
