"""Reconstruct Mueller polynomials from the Fourier/Gauss contraction."""

import json
from pathlib import Path
import numpy as np
from .cases import THETA


def interpolate(values, theta):
    """Barycentric interpolation in cos(theta) on a Chebyshev-Lobatto grid."""
    deg = values.shape[-1] - 1
    nodes = np.cos(np.linspace(0, np.pi, deg + 1))
    w = np.ones(deg + 1)
    w[1::2] *= -1.0
    w[[0, -1]] *= 0.5
    gap = np.cos(np.deg2rad(theta))[:, None] - nodes
    hit = np.abs(gap) < 5.0e-15
    a = w / np.where(hit, 1.0, gap)
    exact = np.any(hit, axis=1)
    a[exact] = hit[exact]
    a /= a.sum(axis=1, keepdims=True)
    return a @ values.T


def read(folder, theta=THETA):
    meta = json.loads((folder / "surface.json").read_text())
    l = meta["order"]
    values = np.fromfile(folder / "angular.bin", dtype=np.float64).reshape(8, 2 * l + 1)
    v = interpolate(values, theta) * (meta["wavelength"] / (2 * np.pi)) ** 2
    table = np.zeros((len(theta), 4, 4))
    table[:, [0, 0, 1, 1, 2, 2, 3, 3], [0, 1, 0, 1, 2, 3, 2, 3]] = v
    return table


def total_scattering(folder, meta):
    """Integrate M11 in cos(theta) independently of the T-matrix norm."""
    l = meta["order"]
    first = np.fromfile(folder / "angular.bin", dtype=np.float64, count=2 * l + 1)
    if first.size != 2 * l + 1:
        raise ValueError("truncated angular data")
    # Clenshaw-Curtis via an even extension. The constant and the final
    # coefficients in a DCT-I have half weight in a Chebyshev expansion.
    coefficients = np.fft.rfft(np.r_[first, first[-2:0:-1]]).real / (2 * l)
    coefficients[[0, -1]] *= 0.5
    even = np.arange(0, 2 * l + 1, 2)
    integral = np.sum(2 * coefficients[even] / (1.0 - even**2))
    return float(integral * meta["wavelength"] ** 2 / (2 * np.pi))


if __name__ == "__main__":
    import sys

    for run in sys.argv[1:]:
        path = Path(run)
        a = read(path)
        v = np.load(path / "mueller.npz")["matrix"]
        print(run, np.max(abs(a - v) / v[:, 0:1, 0:1], axis=0))
