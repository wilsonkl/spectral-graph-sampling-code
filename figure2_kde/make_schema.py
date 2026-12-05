#!/usr/bin/env python

"""
Write schema.json for Figure 2: a single trial, the Email exemplar's WRS
eigenvalue KDE at K=10.

Like Figure 3's schema step, this does a little computation rather than none:
it runs the sampler's own auto temperature selection and bakes the result
into the schema, so the file states in plain numbers exactly what sigma the
figure was drawn at, and run.py has no choices left to make.

Run from repo root:
    python figure2_kde/make_schema.py
    python figure2_kde/run.py
"""

import json
import math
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
from expt_common.trial_runner import load_graph

from spectral_graph_sampler import SpectralGraphSampler


def main():
    if os.path.isfile(expt.schema_json):
        print(f'Schema {expt.schema_json} already exists. Refusing to overwrite.')
        return

    os.makedirs(expt.expt_dir, exist_ok=True)
    path = expt.dataset_file()
    if not os.path.isfile(path):
        print(f'No GML for {expt.DATASET_NAME} at {path}')
        return

    G = load_graph(path)
    n, m = G.number_of_nodes(), G.number_of_edges()
    print(f'Exemplar {expt.DATASET_NAME}: n={n}, m={m}, K={expt.K}')

    # The selected temperature, from the sampler itself -- same call, same
    # parameters the tables and Figure 3 use.
    print('Selecting temperature (this is the sampler\'s own auto mode)...')
    sampler = SpectralGraphSampler(num_threads=os.cpu_count() or 1)
    sampler.fit(G, expt.K, temperature='auto', seed=expt.sel_seed,
                sigma_lo=expt.sel_sigma_lo, sigma_hi=expt.sel_sigma_hi,
                n_samples=expt.sel_n_samples, resolution=expt.sel_resolution)
    sigma_auto = float(sampler.temperature)
    print(f'  sigma_auto = {sigma_auto:.6g}  (2^{math.log2(sigma_auto):.2f})')

    trial = {
        'index': 0,
        'dataset_name': expt.DATASET_NAME,
        'dataset_file': path,
        'method_key': expt.METHOD_KEY,
        'method_column': expt.METHOD_KEY,
        'kind': 'wrs',
        'embedding_dimension': expt.K,
        'num_samples': expt.NUM_SAMPLES,
        'sample_seed_base': expt.sample_seed_base,
        'experiment_outdir': expt.expt_dir,
        'temperature': sigma_auto,
        'sel_sigma_lo': expt.sel_sigma_lo,
        'sel_sigma_hi': expt.sel_sigma_hi,
    }

    with open(expt.schema_json, 'w') as f:
        json.dump([trial], f, indent=2)

    print(f'\nWrote 1 trial to {expt.schema_json}')
    print(f'  {trial["method_key"]:5s} {trial["num_samples"]:5d} draws  '
          f'sigma={trial["temperature"]:.6g}')


if __name__ == '__main__':
    main()
