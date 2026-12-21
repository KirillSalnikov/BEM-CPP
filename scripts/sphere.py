"""Independent homogeneous-sphere check using spherical Bessel functions."""

import numpy as np
from scipy.special import spherical_jn, spherical_yn

from .direct_so3 import mueller


def mie(ka, index, wavelength, theta):
    """Return Csca, Cext and the 16 Mueller elements per unit solid angle."""
    l = np.arange(1, int(np.ceil(ka + 5 * ka ** (1 / 3) + 12)) + 1)
    x = ka
    y = index * x

    def riccati(f, r):
        v = f(l, r)
        return r * v, v + r * f(l, r, derivative=True)

    u, du = riccati(spherical_jn, x)
    v, dv = riccati(spherical_yn, x)
    w, dw = u + 1j * v, du + 1j * dv
    h, dh = riccati(spherical_jn, y)
    a = (index * h * du - u * dh) / (index * h * dw - w * dh)
    b = (h * du - index * u * dh) / (h * dw - index * w * dh)
    scale = wavelength / (2 * np.pi)
    csca = 2 * np.pi * scale**2 * ((2 * l + 1) * (abs(a) ** 2 + abs(b) ** 2)).sum()
    cext = 2 * np.pi * scale**2 * ((2 * l + 1) * (a + b).real).sum()
    t = np.cos(np.deg2rad(theta))
    prev = np.zeros_like(t)
    curr = np.ones_like(t)
    j = np.zeros((len(t), 2, 2), complex)
    for n, an, bn in zip(l, a, b):
        tau = n * t * curr - (n + 1) * prev
        coef = 1j * scale * (2 * n + 1) / (n * (n + 1))
        j[:, 0, 0] += coef * (an * tau + bn * curr)
        j[:, 1, 1] += coef * (an * curr + bn * tau)
        prev, curr = curr, ((2 * n + 1) * t * curr - (n + 1) * prev) / n
    return csca, cext, mueller(j)
