"""
Weighted sampling without replacement by Madow systematic
probability-proportional-to-size (PPS) selection, vectorized.

Element i is included with probability

    pi_i = min(1, <budget> * w_i / <total feasible weight>),   sum_i pi_i = k

computed with pure-NumPy vector operations -- cumsum + searchsorted -- rather
than a Python loop over all N candidates. Elements whose share would exceed 1
are pinned to 1 and the remaining budget is redistributed among the rest, so the
marginals meet the contract above exactly rather than approximately.

Candidates are randomly permuted before systematic selection, which would
otherwise impose a fixed-stride artifact on whatever order it is handed.

py/validate_pps.py checks the realized marginals against this contract, and
records how large a deviation it can detect.
"""

import numpy as np


def _inclusion_probs(p, k):
    """
    pps inclusion probabilities with iterative capping: pi_i in (0, 1],
    sum_i pi_i == k. Elements whose share would exceed 1 are pinned to 1
    (certainties) and the remaining budget is redistributed among the rest.

    Precondition: p is a prob vector. sum(p) should equal 1. 
      This function will scale p to sum(pi) == k.
    """
    pi = k * p
    over = pi >= 1.0
    # Grow the certainty set until redistribution no longer pushes anyone >= 1.
    while True:
        n_over = int(over.sum())
        rem = k - n_over
        under = ~over
        n_under = int(under.sum())
        if rem <= 0 or n_under == 0:
            pi = np.where(over, 1.0, 0.0)
            break
        s = float(p[under].sum())
        if s <= 0.0:
            # At very low temperature the feasible weights underflow to 0; spread
            # the remaining budget uniformly among them (rem <= n_under always).
            pi = np.where(over, 1.0, rem / n_under)
            break
        # Zero the 'over' entries before dividing: np.where evaluates both
        # branches, and an 'over' element can have p ~ 1 while s is tiny at low
        # temperature, which would overflow rem*p/s in the (unused) branch.
        p_under = np.where(over, 0.0, p)
        pi = np.where(over, 1.0, rem * (p_under / s))
        new_over = pi >= 1.0
        if not np.any(new_over & under):
            break
        over = new_over | over
    return pi


def sample_systematic_pps(weights, k, seed=None, rng=None):
    """
    Sample k distinct indices from range(len(weights)) with pps marginals.

      weights - 1d array of non-negative relative weights (need not be normalized)
      k       - sample size
      seed    - optional int seed (ignored if `rng` is given)
      rng     - optional np.random.Generator (lets a caller reuse one stream)

    Returns a 1d int numpy array of length k (<= len(weights)) with unique entries.
    """
    if rng is None:
        rng = np.random.default_rng(seed)
    w = np.asarray(weights, dtype=np.float64)
    assert w.ndim == 1
    n = w.shape[0]
    if k >= n:
        return np.arange(n)

    p = w / w.sum()
    pi = _inclusion_probs(p, k)

    certain = np.flatnonzero(pi >= 1.0)
    kr = k - certain.size
    if kr <= 0:
        return certain

    cand = np.flatnonzero(pi < 1.0)
    # Random order avoids systematic sampling's fixed-stride co-occurrence
    # artifacts; marginals are order-invariant.
    perm = rng.permutation(cand.size)
    cand = cand[perm]
    cum = np.cumsum(pi[cand])

    # Madow systematic selection: one uniform offset, then unit-spaced points.
    # Since every pi < 1, no cell can contain two points -> k distinct indices.
    u = rng.random()
    points = u + np.arange(kr)
    idx = np.searchsorted(cum, points, side='right')
    idx = np.clip(idx, 0, cand.size - 1)
    chosen = cand[idx]

    return np.concatenate([certain, chosen])
