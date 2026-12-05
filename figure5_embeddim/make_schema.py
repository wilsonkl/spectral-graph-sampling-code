#!/usr/bin/env python

"""
Write schema.json for Figure 5: one trial per K.

Unlike Figure 3, this schema step does no computation: temperature is swept
across the same fixed range at every K (SWEEP_SIGMA_LO/HI in params.py,
copied verbatim from Figure 3's sweep pane), so there is no sampler call to
make and no per-pane number to resolve first. Each trial here differs from
its neighbours in exactly one field: embedding_dimension.

Run from repo root:
    python figure5_embeddim/make_schema.py
    python figure5_embeddim/run.py
"""

import json
import os
import sys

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

    trials = []
    for i, pane in enumerate(expt.panes):
        trial = {
            'index': len(trials),
            'dataset_name': expt.DATASET_NAME,
            'dataset_file': path,
            'method_key': pane['key'],
            'method_column': pane['key'],
            'kind': 'sweep',
            'embedding_dimension': pane['K'],
            'num_samples': expt.SWEEP_NUM_SAMPLES,
            'sample_seed_base': expt.sample_seed_base + i * expt.PANE_SEED_STRIDE,
            'experiment_outdir': expt.expt_dir,
            'temperature_lo': float(expt.SWEEP_SIGMA_LO),
            'temperature_hi': float(expt.SWEEP_SIGMA_HI),
            'temperature_seed': expt.SWEEP_SEED,
        }
        trials.append(trial)

    with open(expt.schema_json, 'w') as f:
        json.dump(trials, f, indent=2)

    print(f'\nWrote {len(trials)} trials to {expt.schema_json}')
    for t in trials:
        print(f'  {t["method_key"]:5s} K={t["embedding_dimension"]:<3d} '
              f'{t["num_samples"]:5d} draws  sigma log-uniform in '
              f'[{t["temperature_lo"]:.6g}, {t["temperature_hi"]:.6g}]')


if __name__ == '__main__':
    main()
