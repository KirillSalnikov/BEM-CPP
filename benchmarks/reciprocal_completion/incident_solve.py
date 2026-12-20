"""Time reversal in a real, orthonormal basis concentrated on the scatterer."""

from time import perf_counter

import numpy as np

from incident_modes import transform
from support_check import guarded


def modal_labels(tab, trans):
    """For a vertical parity doublet use the positive-m representative."""
    modes = {}
    for key, sign, u, p in trans:
        b = tab[key].copy()
        if u is not None:
            b = b[np.argmax(abs(u), axis=0)]
            b[:, 1] = abs(b[:, 1])
        modes[key, sign] = b
    return modes


def concentrated(
    solve,
    tab,
    trans,
    radii,
    *,
    lossless,
    reciprocal,
    tolerance=0.01,
    count=2,
    cut=0.1,
    seed=20731,
    model="cylinder",
    threshold=None,
    pack_checks=False,
    mu=0.0,
    adaptive=False,
    fit="average",
):
    """Only real basis rotations preserve both the unitary and symmetric gauge."""
    if model not in ("cylinder", "hex"):
        raise ValueError(model)
    if threshold is None:
        threshold = 0.03 if model == "cylinder" else 0.01
    if not (0 < threshold < 1 and np.isfinite(threshold)):
        raise ValueError("need 0 < surface cutoff < 1")
    start = perf_counter()
    labels = modal_labels(tab, trans)
    if not lossless or not reciprocal:
        return guarded(solve, labels, radii, lossless=lossless, reciprocal=reciprocal)
    if model == "cylinder":
        rotation, values = transform(labels, radii)
    else:
        from hex_modes import transform_hex

        rotation, values = transform_hex(tab, trans, radii, mu=mu)
    basis_s = perf_counter() - start

    def select(k, p):
        w = values[k]
        if p is None:
            return np.ones(len(w), bool)
        mask = w >= -p
        mask[0] = True
        return mask

    def rotated(q):
        y = solve({k: rotation[k] @ v for k, v in q.items()})
        return {k: rotation[k].T @ v for k, v in y.items()}

    y, info = guarded(
        rotated,
        labels,
        radii,
        lossless=lossless,
        reciprocal=reciprocal,
        selector=select,
        padding=(-threshold, -threshold / 3, -threshold / 30, None),
        count=count,
        seed=seed,
        tolerance=tolerance,
        cut=cut,
        pack_checks=pack_checks,
        adaptive=adaptive,
        fit=fit,
    )
    sol = {k: rotation[k] @ v @ rotation[k].T for k, v in y.items()}
    for attempts in info["sectors"].values():
        for a in attempts:
            value = a.pop("padding", None)
            a["threshold"] = -value if value is not None else None
    info.update(model=model, threshold=threshold, basis_s=basis_s, seconds=perf_counter() - start)
    return sol, info
