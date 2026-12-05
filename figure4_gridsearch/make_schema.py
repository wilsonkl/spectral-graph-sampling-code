#!/usr/bin/env python

"""
Write schema.json for Figure 4: a single trial, the Email exemplar's
grid-search temperature selection at K=10.

Unlike Figure 2 and Figure 3's schema steps, this one does NOT run the
selection itself -- the grid search is the figure's whole subject, not a
cheap side computation to bake in before the expensive part. So the schema
just records the config (dataset, K, and the expt_common search knobs) and
run.py does the one thing there is to do: call the sampler's own
set_temperature and keep the full objective curve it produces.

Run from repo root:
    python figure4_gridsearch/make_schema.py
    python figure4_gridsearch/run.py
"""

import json
import os
import sys

sys.path.insert(0, './py/')

# Scripts live in this figure's directory but are run from the repo root. Put
# both the repo root (for the expt_common package) and this directory (for
# params) on sys.path, resolved from __file__ so it holds however the script
# is invoked. This must precede the local imports below, because params
# itself imports expt_common.
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import params as expt


def main():
    if os.path.isfile(expt.schema_json):
        print(f'Schema {expt.schema_json} already exists. Refusing to overwrite.')
        return

    os.makedirs(expt.expt_dir, exist_ok=True)
    path = expt.dataset_file()
    if not os.path.isfile(path):
        print(f'No GML for {expt.DATASET_NAME} at {path}')
        return

    trial = {
        'index': 0,
        'dataset_name': expt.DATASET_NAME,
        'dataset_file': path,
        'method_key': expt.METHOD_KEY,
        'method_column': expt.METHOD_KEY,
        'kind': expt.METHOD_KEY,
        'embedding_dimension': expt.K,
        'first_k': expt.FIRST_K,
        'experiment_outdir': expt.expt_dir,
        'sel_sigma_lo': expt.sel_sigma_lo,
        'sel_sigma_hi': expt.sel_sigma_hi,
        'sel_n_samples': expt.sel_n_samples,
        'sel_resolution': expt.sel_resolution,
        'sel_seed': expt.sel_seed,
    }

    with open(expt.schema_json, 'w') as f:
        json.dump([trial], f, indent=2)

    print(f'Wrote 1 trial to {expt.schema_json}')
    print(f'  {expt.DATASET_NAME}, K={expt.K}, FIRST_K={expt.FIRST_K}')
    print(f'  sigma in [{expt.sel_sigma_lo:.6g}, {expt.sel_sigma_hi:.6g}] '
          f'at {expt.sel_resolution} oct, {expt.sel_n_samples} draws/point, argmin')


if __name__ == '__main__':
    main()
