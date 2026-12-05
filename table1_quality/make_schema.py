#!/usr/bin/env python

"""
Write a single JSON file describing every trial in the comparisons-table
experiment. One trial is one (dataset, method) pair: the runner draws
NUM_SAMPLES graphs for that method and averages the two reported statistics
(spectral fidelity ||dLambda_3|| and sample diversity ||G||_{G*}) over them.

Only datasets whose GML file is present and methods marked runnable in
params.py produce trials; blank cells in the table correspond to the skipped
combinations. All four methods are implemented and runnable; a blank cell
means that dataset's GML was absent, or -- for SKSG -- that no draw cleared
the effort bar (see sampler_params.SKSG_SAMPLE_TIMEOUT_SEC).

Run from the repo root:
    python table1_quality/make_schema.py
    python table1_quality/run.py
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
    if os.path.isfile(expt.schema_json):
        print(f'Schema JSON ({expt.schema_json}) already exists. '
              'Refusing to overwrite, aborting without changes.')
        return

    os.makedirs(expt.expt_dir, exist_ok=True)

    # dataset display name -> file, restricted to files that actually exist.
    present_datasets = [
        info for info in expt.datasets if os.path.isfile(info['Filename'])
    ]
    missing = [info['Name'] for info in expt.datasets
               if not os.path.isfile(info['Filename'])]
    if missing:
        print(f'Skipping {len(missing)} dataset(s) with no GML file: '
              + ', '.join(missing))

    runnable_methods = [m for m in expt.methods if m['runnable']]
    skipped = [m['column'] for m in expt.methods if not m['runnable']]
    if skipped:
        print(f'Skipping {len(skipped)} method(s) with no sampler: '
              + ', '.join(skipped))

    trials = []
    for dataset in present_datasets:
        for method in runnable_methods:
            trial = {
                'index': len(trials),
                'dataset_name': dataset['Name'],
                'dataset_file': dataset['Filename'],
                'method_key': method['key'],
                'method_column': method['column'],
                'kind': method['kind'],
                # kind-specific params (None when not applicable)
                'embedding_dimension': method.get('embedding_dimension'),
                'sgf_level': method.get('sgf_level'),
                'cell_h': expt.CELL_H,
                'cell_steps': expt.CELL_STEPS,
                'cell_lr': expt.CELL_LR,
                'cell_eo_limit': expt.CELL_EO_LIMIT,
                'cell_eo_invoke_every': expt.CELL_EO_INVOKE_EVERY,
                'sksg_num_opt_steps': expt.SKSG_NUM_OPT_STEPS,
                'sksg_opt_flag': expt.SKSG_OPT_FLAG,
                'sksg_num_procs': expt.SKSG_NUM_PROCS,
                'sksg_sample_timeout_sec': expt.SKSG_SAMPLE_TIMEOUT_SEC,
                # shared conventions
                'first_k': expt.FIRST_K,
                'eval_embedding_k': expt.EVAL_EMBEDDING_K,
                'num_samples': expt.NUM_SAMPLES,
                'normalize_laplacian': expt.normalize_laplacian,
                'scale_by_evals': expt.scale_by_evals,
                'sparse_eig_solver': expt.sparse_eig_solver,
                'sample_seed_base': expt.sample_seed_base,
                # grid-search temperature selection (ours only; ignored otherwise)
                'sel_sigma_lo': expt.sel_sigma_lo,
                'sel_sigma_hi': expt.sel_sigma_hi,
                'sel_n_samples': expt.sel_n_samples,
                'sel_resolution': expt.sel_resolution,
                'sel_seed': expt.sel_seed,
                'experiment_outdir': expt.expt_dir,
            }
            trials.append(trial)

    with open(expt.schema_json, 'w') as f:
        json.dump(trials, f)

    print(f'wrote schema to {expt.schema_json}')
    print(f'the schema contains {len(trials)} trials '
          f'({len(present_datasets)} datasets x {len(runnable_methods)} methods)')


if __name__ == '__main__':
    main()
