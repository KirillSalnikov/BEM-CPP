"""Orthogonal regular-wave combinations selected without any scattered field.

Use the cylinder circumscribing a vertical hexagonal prism, not data from
the scattering solver. In each signed m and horizontal parity block the
two surface integrals become sums of two one-dimensional Gauss rules.
"""

import numpy as np
from scipy.linalg import eigh
from scipy.special import roots_legendre, sph_harm_y, spherical_jn


def coefficients(modes, radii, nodes=None):
    """Return real trace coordinates. Radius and height are in units of 1/k."""
    r, b = radii
    if not np.isfinite(r + b) or not r > b > 0:
        raise ValueError("bad cylinder")
    h = np.sqrt((r - b) * (r + b))
    L = max(int(a[:, 0].max()) for a in modes.values())
    if nodes is None:
        nodes = L + 6
    if nodes < 2:
        raise ValueError("insufficient nodes")
    t, w = roots_legendre(nodes)
    t = (t + 1) / 2
    w = w / 2
    rho = np.r_[np.full(nodes, b), b * t]
    z = np.r_[h * t, np.full(nodes, h)]
    # dS = b dz dphi on the barrel and rho d(rho) dphi on an end.
    # Both halves are included; cross terms of opposite h-parity vanish.
    weight = np.sqrt(4 * np.pi * np.r_[b * h * w, b * b * t * w])
    s = np.hypot(rho, z)
    c = z / s
    u = rho / s
    theta = np.arctan2(rho, z)
    a = np.arange(1, L + 1)
    j = spherical_jn(a[:, None], s)
    q = j / s
    jp = spherical_jn(a[:, None], s, derivative=True) + q

    # Regular M,N at phi=0 for m>=0. In the reciprocal gauge E_N=i N
    # the azimuthal component is imaginary and meridional components real.
    # Drop the common factor i on all azimuthal components. H_M=-i N,
    # H_N=M, with the same gauge on H. Signed-m phases cancel in Gram.
    def values(l, m):
        den = np.sqrt(l * (l + 1))
        y = sph_harm_y(l, m, theta, 0.0).real
        dy = m * c / u * y
        if m < l:
            dy += np.sqrt((l - m) * (l + m + 1)) * sph_harm_y(l, m + 1, theta, 0.0).real
        xt = -m * y / (den * u)
        xp = -dy / den

        def tr(ur, ut, up):
            # theta component projects to -sin(theta) on z, cos(theta) on rho.
            v = ur * c - ut * u
            v[nodes:] = (ur * u + ut * c)[nodes:]
            return np.r_[v * weight, up * weight]

        mag = tr(0.0, j[l - 1] * xt, j[l - 1] * xp)
        # N=(j/z+j') cross(rhat,X) + i*sqrt(l(l+1))*(j/z)*Y*rhat
        ele = tr(-den * q[l - 1] * y, jp[l - 1] * xp, jp[l - 1] * xt)
        return np.r_[mag, -ele], np.r_[ele, mag]

    label = {}

    def one(l, m, p):
        key = int(l), abs(int(m))
        if key not in label:
            label[key] = values(*key)
        if m >= 0:
            return label[key][p]
        # M(-m)=(−1)^m diag(-1,1)M(m); iN(-m) has opposite signs.
        v = label[key][p].copy()
        v.reshape(2, 2, -1)[0, 0] *= -1
        v.reshape(2, 2, -1)[1, 1] *= -1
        return v * ((-1.0) ** (int(m) + int(p)))

    return {key: np.stack([one(*z) for z in table]) for key, table in modes.items()}


def transform(modes, radii, nodes=None):
    vectors = coefficients(modes, radii, nodes)
    eig = {}
    rotation = {}
    for key, table in modes.items():
        n = len(table)
        g = np.zeros(n)
        u = np.zeros((n, n))
        # Cylinder preserves signed m. The ±m vertical parity basis gives
        # identical Gram products in either representative (+m or −m).
        m = table[:, 1]
        for j in np.unique(m):
            ids = np.flatnonzero(m == j)
            w = vectors[key][ids]
            gram = w @ w.T
            d, v = eigh(gram, check_finite=False)
            g[ids] = d
            u[np.ix_(ids, ids)] = v
        order = np.argsort(-g, kind="stable")
        eig[key] = g[order]
        rotation[key] = u[:, order]
    return rotation, eig
