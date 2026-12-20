"""Probe time-reversal before expensive completion. No dense matrix required.

The callback maps a set of block probes to the flux-normalized outgoing
S @ probes, in a reciprocal gauge. A large residual falsifies the
corresponding identity. A small sample is not a uniform error guarantee.
"""

import numpy as np


def probe_vectors(sizes, count=4, seed=72051):
    rng = np.random.default_rng(seed)
    q = {}
    if count < 1:
        raise ValueError("use at least one incident probe")
    for k, n in sizes.items():
        phases = rng.integers(0, 4, (n, count))
        q[k] = np.asarray([1.0, 1j, -1.0, -1j])[phases]
    return q


def summarize(energy, change, variation):
    energy, change, variation = [np.asarray(v, float) for v in (energy, change, variation)]
    if not np.all(np.isfinite([energy, change, variation])) or energy.min() <= 0:
        raise ValueError("vanishing scattering or nonfinite response")
    return dict(
        count=int(len(change)),
        relative_pct=float(100 * np.sqrt(change.sum() / energy.sum())),
        per_probe_pct=(100 * np.sqrt(change / energy)).tolist(),
        signed_energy_pct=(100 * variation / energy).tolist(),
    )


def time_reversal_test(solve, sizes, count=4, seed=72051, multiplicity=None):
    """Two calls on count columns each. q -> Y, conj(Y) -> conj(q)."""
    weights = {} if multiplicity is None else multiplicity
    q = probe_vectors(sizes, count, seed)
    y = solve(q)
    z = solve({k: y[k].conj() for k in q})
    energy, change, variation = np.zeros((3, count))
    for k in q:
        if q[k].shape != y[k].shape or y[k].shape != z[k].shape:
            raise ValueError("unexpected response dimensions")
        w = weights.get(k, 1)
        energy += w * np.sum(abs(y[k] - q[k]) ** 2, axis=0)
        change += w * np.sum(abs(z[k] - q[k].conj()) ** 2, axis=0)
        variation += w * np.sum(abs(y[k]) ** 2 - abs(q[k]) ** 2, axis=0)
    return summarize(energy, change, variation)
