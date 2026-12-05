#!/usr/bin/env python

"""
Write schema.json for Figure 3: one trial per pane.

Unlike the tables' schema writers, this one does a little computation: it runs
the sampler's auto temperature selection for the exemplar and bakes the result
into the schema, along with the cold/hot temperatures derived from it. That is
the point of having a schema step at all -- afterwards the file states, in
plain numbers, exactly which sigma each pane was drawn at, and run.py has no
hidden choices left to make. Re-reading the schema a year from now answers "what
was this figure actually showing?" without re-running anything.

Run from repo root:
    python figure3_temperature/make_schema.py
    python figure3_temperature/run.py
"""

import json
import math
import os
import sys

sys.path.insert(0, './py/')

# Scripts live in this figure's directory but are run from the repo root. Put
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
    # parameters the tables use. Cheap on this exemplar; the draws are what cost.
    print('Selecting temperature (this is the sampler\'s own auto mode)...')
    sampler = SpectralGraphSampler(num_threads=os.cpu_count() or 1)
    sampler.fit(G, expt.K, temperature='auto', seed=expt.sel_seed,
                sigma_lo=expt.sel_sigma_lo, sigma_hi=expt.sel_sigma_hi,
                n_samples=expt.sel_n_samples, resolution=expt.sel_resolution)
    sigma_auto = float(sampler.temperature)
    print(f'  sigma_auto = {sigma_auto:.6g}  (2^{math.log2(sigma_auto):.2f})')

    # Resolve each pane's sigma spec against the grid and the selection outcome,
    # so the schema records absolute numbers rather than instructions.
    resolved = {
        'grid_lo': expt.sel_sigma_lo,
        'selected': sigma_auto,
        'grid_hi': expt.sel_sigma_hi,
    }

    trials = []
    for i, pane in enumerate(expt.panes):
        n_draws = (expt.SWEEP_NUM_SAMPLES
                   if pane['kind'] == 'sweep' else expt.NUM_SAMPLES)
        trial = {
            'index': len(trials),
            'dataset_name': expt.DATASET_NAME,
            'dataset_file': path,
            'method_key': pane['key'],
            'method_column': pane['key'],
            'kind': pane['kind'],
            'pane_shaded': pane['shaded'],
            'embedding_dimension': expt.K,
            'num_samples': n_draws,
            'sample_seed_base': expt.sample_seed_base + i * expt.PANE_SEED_STRIDE,
            'experiment_outdir': expt.expt_dir,
            # Recorded on every pane so a reader can see where the grid ran and
            # where the selector landed, without cross-referencing another file.
            'sigma_auto': sigma_auto,
            'sel_sigma_lo': expt.sel_sigma_lo,
            'sel_sigma_hi': expt.sel_sigma_hi,
        }
        if pane['kind'] == 'ours':
            trial['temperature'] = float(resolved[pane['sigma']])
            trial['temperature_is_selected'] = (pane['sigma'] == 'selected')
            trial['octave_offset'] = float(
                math.log2(trial['temperature'] / sigma_auto))
        elif pane['kind'] == 'sweep':
            trial['temperature_lo'] = float(expt.SWEEP_SIGMA_LO)
            trial['temperature_hi'] = float(expt.SWEEP_SIGMA_HI)
            trial['temperature_seed'] = expt.SWEEP_SEED
        trials.append(trial)

    with open(expt.schema_json, 'w') as f:
        json.dump(trials, f, indent=2)

    print(f'\nWrote {len(trials)} trials to {expt.schema_json}')
    for t in trials:
        if t['kind'] == 'ours':
            flag = '  <- selected' if t['temperature_is_selected'] else ''
            print(f'  {t["method_key"]:5s} {t["num_samples"]:5d} draws  '
                  f'sigma={t["temperature"]:.6g} '
                  f'({t["octave_offset"]:+.1f} oct){flag}')
        elif t['kind'] == 'sweep':
            print(f'  {t["method_key"]:5s} {t["num_samples"]:5d} draws  '
                  f'sigma log-uniform in '
                  f'[{t["temperature_lo"]:.6g}, {t["temperature_hi"]:.6g}]')
        else:
            print(f'  {t["method_key"]:5s} {t["num_samples"]:5d} draws  '
                  f'G(n,m) reference')


if __name__ == '__main__':
    main()
