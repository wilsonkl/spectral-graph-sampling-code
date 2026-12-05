#!/usr/bin/env python

"""
Validate systematic_pps.sample_systematic_pps against its specification.

The sampler promises that element i is drawn with probability

    pi_i = min(1, <budget> * w_i / <total feasible weight>),   sum_i pi_i = k

with elements whose share would exceed 1 pinned to 1 and the remaining budget
redistributed among the rest. This checks that promise directly rather than
against a second implementation, in four layers:

  1. TARGETS    -- the inclusion probabilities the module computes are a valid
                   PPS solution: in (0, 1], summing to k, and proportional to
                   the weights among the uncapped elements. Checked without
                   drawing anything, so a wrong target cannot be masked by a
                   sampler that faithfully reproduces it.
  2. STRUCTURE  -- exact, per draw: the right number of indices, all distinct,
                   all in range, and zero-weight elements never selected.
  3. CERTAINTIES-- elements whose target is exactly 1 appear in EVERY draw.
                   Exact rather than statistical, so it is a sharp test of the
                   capping logic that the marginal check can only see blurred.
  4. MARGINALS  -- realized inclusion frequencies match the targets, judged by
                   z-score against the binomial standard error of the estimate
                   rather than a hand-picked absolute tolerance.

SENSITIVITY. Measured by injecting a known bias (swapping one non-certain
element for another on a fixed fraction of draws) and watching max|z| respond:
2.4 / 5.6 / 10.6 / 21.5 / 41.9 for swap rates of 1-in-20 / 8 / 4 / 2 / 1, with
the z_max=5 threshold tripping from 1-in-8 on. At the default 60k trials the
marginal check catches a bias above roughly 0.6 percentage points on an element
with pi ~ 0.1; 20k trials gives ~1.0pp and 200k gives ~0.33pp. Worth re-running
after any change to _inclusion_probs or to the permutation step.

This replaced a harness that compared the sampler against the implementation it
succeeded. That comparison had outlived its purpose: two of its three checks
existed only to justify the migration, and the third had come to compare the
sampler against itself -- both arms called sample_systematic_pps, so it printed
a passing KS table that tested nothing.

Run from the repo root:
    python py/validate_pps.py
    python py/validate_pps.py --trials 200000
"""

import argparse
import sys

sys.path.insert(0, './py')

import numpy as np

from systematic_pps import _inclusion_probs, sample_systematic_pps

_FAILURES = []


def check(name, ok, detail=''):
    print(f'  {"PASS" if ok else "FAIL"}  {name}' + (f'  -- {detail}' if detail else ''))
    if not ok:
        _FAILURES.append(name)


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
# Weight regimes to exercise        #
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
def regimes(rng):
    """(name, weights, k) covering the branches the sampler documents."""
    out = []

    w = rng.random(40) + 0.05
    out.append(('flat: no element can saturate', w, 8))

    # A few weights heavy enough that k*p >= 1: forces the capping loop.
    w = rng.random(40) + 0.05
    w[:3] *= 60.0
    out.append(('skewed: some certainties', w, 8))

    # Heavy enough that capping has to iterate -- pinning the first tier pushes
    # the next tier over 1 as the budget is redistributed.
    w = rng.random(30) + 0.01
    w[:5] *= 500.0
    w[5:9] *= 60.0
    out.append(('two-tier: capping must iterate', w, 10))

    # Most weights underflow to zero, as they do at very low temperature.
    w = np.zeros(50)
    w[:6] = rng.random(6) + 0.1
    out.append(('sparse support: mostly zero weights', w, 4))

    # Degenerate budget: every element must be taken.
    w = rng.random(12) + 0.05
    out.append(('k == N: everything is a certainty', w, 12))

    return out


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
# 1. The targets themselves         #
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
def check_targets(name, w, k):
    p = w / w.sum()
    pi = _inclusion_probs(p, k)

    check(f'[{name}] targets sum to k',
          np.isclose(pi.sum(), min(k, int((p > 0).sum())), atol=1e-9),
          f'sum={pi.sum():.9f} k={k}')
    check(f'[{name}] targets lie in [0, 1]',
          bool((pi >= -1e-12).all() and (pi <= 1 + 1e-12).all()),
          f'min={pi.min():.6f} max={pi.max():.6f}')
    check(f'[{name}] zero weights get zero probability',
          bool((pi[p == 0] == 0).all()) if (p == 0).any() else True)

    # Among uncapped elements with positive weight, pi must be proportional to
    # w -- that is what "probability proportional to size" means, and it is the
    # part capping must not disturb. Skipped in the underflow fallback, where
    # the module documents a uniform spread instead.
    free = (pi < 1 - 1e-12) & (p > 0)
    if free.sum() >= 2:
        ratio = pi[free] / p[free]
        spread = ratio.max() / ratio.min() - 1.0
        uniform_fallback = np.allclose(pi[free], pi[free][0]) and not np.allclose(
            p[free], p[free][0])
        check(f'[{name}] uncapped targets are proportional to weight',
              spread < 1e-9 or uniform_fallback,
              f'max/min ratio - 1 = {spread:.2e}'
              + ('  (uniform underflow fallback)' if uniform_fallback else ''))
    return pi


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
# 2/3. Structure and certainties    #
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
def check_structure(name, w, k, pi, draws=400):
    n = w.shape[0]
    support = int((w > 0).sum())
    expected = min(k, support)
    certain = np.flatnonzero(pi >= 1 - 1e-12)

    sizes, uniq, in_range, zero_hits, certain_missing = set(), True, True, 0, 0
    for s in range(draws):
        idx = np.asarray(sample_systematic_pps(w, k, seed=s))
        sizes.add(idx.shape[0])
        uniq &= idx.shape[0] == np.unique(idx).shape[0]
        in_range &= bool(((idx >= 0) & (idx < n)).all())
        zero_hits += int((w[idx] == 0).sum())
        if certain.size:
            certain_missing += int(len(set(certain.tolist()) - set(idx.tolist())) > 0)

    check(f'[{name}] draw size is min(k, support)',
          sizes == {expected}, f'sizes={sorted(sizes)} expected={expected}')
    check(f'[{name}] indices are distinct', uniq)
    check(f'[{name}] indices are in range', in_range)
    check(f'[{name}] zero-weight elements are never drawn',
          zero_hits == 0, f'{zero_hits} zero-weight selections')
    if certain.size:
        check(f'[{name}] certainties appear in every draw',
              certain_missing == 0,
              f'{certain_missing}/{draws} draws missed one of '
              f'{certain.size} certainties')


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
# 4. Realized marginals             #
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
def check_marginals(name, w, k, pi, trials, z_max=5.0):
    n = w.shape[0]
    counts = np.zeros(n)
    for t in range(trials):
        counts[np.asarray(sample_systematic_pps(w, k, seed=t))] += 1
    emp = counts / trials

    # Each trial is an independent Bernoulli(pi_i) for element i, so the
    # estimator's standard error is the binomial one. Judging by z rather than a
    # flat tolerance keeps the test equally strict for rare and common elements.
    se = np.sqrt(np.maximum(pi * (1 - pi), 0) / trials)
    moving = se > 0
    z = np.zeros(n)
    z[moving] = np.abs(emp[moving] - pi[moving]) / se[moving]
    worst = int(np.argmax(z)) if moving.any() else 0

    check(f'[{name}] realized marginals match targets',
          bool(z.max() <= z_max) if moving.any() else True,
          f'max|z|={z.max():.2f} at i={worst} '
          f'(pi={pi[worst]:.4f} emp={emp[worst]:.4f}, n={trials})')
    check(f'[{name}] deterministic marginals are exact',
          bool(np.all(emp[~moving] == pi[~moving])) if (~moving).any() else True)
    check(f'[{name}] expected draw size is preserved',
          np.isclose(emp.sum(), pi.sum(), atol=8 * se.sum() / np.sqrt(trials) + 1e-9),
          f'sum(emp)={emp.sum():.5f} sum(pi)={pi.sum():.5f}')


def check_reproducibility(w, k):
    a = np.asarray(sample_systematic_pps(w, k, seed=1234))
    b = np.asarray(sample_systematic_pps(w, k, seed=1234))
    check('same seed reproduces the same draw', np.array_equal(a, b))
    others = {tuple(np.asarray(sample_systematic_pps(w, k, seed=s)).tolist())
              for s in range(60)}
    check('different seeds give different draws', len(others) > 1,
          f'{len(others)} distinct draws over 60 seeds')
    rng = np.random.default_rng(7)
    c = np.asarray(sample_systematic_pps(w, k, rng=rng))
    check('an explicit rng is accepted', c.shape[0] == min(k, w.shape[0]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--trials', type=int, default=60000,
                    help='draws per regime for the marginal check')
    ap.add_argument('--draws', type=int, default=400,
                    help='draws per regime for the structural checks')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    print('systematic PPS specification validation\n')
    rng = np.random.default_rng(args.seed)
    cases = regimes(rng)

    for name, w, k in cases:
        print(f'-- {name}  (N={w.shape[0]}, k={k})')
        pi = check_targets(name, w, k)
        check_structure(name, w, k, pi, draws=args.draws)
        check_marginals(name, w, k, pi, trials=args.trials)
        print()

    print('-- reproducibility')
    check_reproducibility(cases[1][1], cases[1][2])
    print()

    if _FAILURES:
        print(f'FAILED: {len(_FAILURES)} check(s): ' + ', '.join(_FAILURES))
        return 1
    print('All checks passed.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
