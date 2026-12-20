"""Check the C6h quadrature action independently of the BEM solver and MBS-fast."""

import os
import sys
from pathlib import Path

import numpy as np

from orbit_cache import OrbitCache

root = Path(os.environ.get("BEM_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(root / "scripts"))
from tmatrix_incident import regular_fields


def test():
    rng = np.random.default_rng(1284)
    x, y, z = rng.uniform(-0.7, 0.7, size=(3, 21))
    z[::4] = 0
    points = np.vstack(
        [
            np.column_stack(
                (x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a), sign * z)
            )
            for a in np.arange(6) * np.pi / 3
            for sign in (-1, 1)
        ]
    )
    points = np.vstack(
        [
            points,
            rng.uniform(-1, 1, size=(33, 3)),
            [[0, 0, 1.0], [0, 0, -1.0], [0, 0, 0.0], [2.0e-10, -1.0e-11, 1]],
        ]
    )
    rng.shuffle(points)
    fold = OrbitCache(points)
    assert len(fold.reps) < len(points) / 3
    assert np.sum(fold.count) == len(points)
    assert fold.error < 1.0e-13
    fields = np.zeros((8, 6 * len(fold.reps)), complex)
    full = np.zeros((len(points), 6), complex)
    test = np.empty_like(full)
    for l in (1, 2, 6, 12, 38):
        for m in range(-l, l + 1):
            if m % 6 > 3:
                continue
            for p in (0, 1):
                u = rng.normal() + 1j * rng.normal()
                v = regular_fields(points, (p, l, m), 20)
                r = regular_fields(fold.reps, (p, l, m), 20)
                assert abs(fold.norm2(r.ravel()) / np.vdot(v, v).real - 1) < 1.0e-11
                full += u * v
                fields[2 * (m % 6) + (l + m + p) % 2] += u * r.ravel()
    fold.expand(fields, test)
    err = np.linalg.norm(test - full) / np.linalg.norm(full)
    print("C6h nodes", len(fold.reps), "of", len(points), "relative error", err)
    assert err < 1e-11
    for bad in [np.empty((0, 3)), np.zeros((3, 4)), np.array([[1, np.nan, 1]])]:
        try:
            OrbitCache(bad)
        except ValueError:
            continue
        raise AssertionError("invalid point list accepted")


if __name__ == "__main__":
    test()
