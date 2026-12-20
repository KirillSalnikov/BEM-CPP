"""Concentration in tangential electric and magnetic fields on the exact hexagon."""

import numpy as np
from scipy.linalg import eigh
from scipy.special import roots_legendre, sph_harm_y, spherical_jn


def rule(radii, nodes, full=False, mu=0.0):
    r, b = radii
    h = np.sqrt((r - b) * (r + b))
    d = b * np.sqrt(0.75)
    t = b * 0.5
    # Cartesian coordinates in axes normal and tangent to a vertical face.
    u, a = roots_legendre(nodes[0])
    v, c = roots_legendre(nodes[1])
    u = (u + 1) * 0.5
    a = a * 0.5
    if not full:
        v = (v + 1) * 0.5
        c = c * 0.5
    W = ((12 if full else 24) * np.outer(a, c)).ravel()
    f, g = np.meshgrid(u, v, indexing="ij")
    f, g = f.ravel(), g.ravel()
    p = mu * h / d
    x = np.r_[d + 0 * f, d * f]
    y = np.r_[t * g, t * f * g]
    z = np.r_[h * f, h * (1 - mu + mu * f)]
    w = np.sqrt(np.r_[h * t * W, d * t * f * W * np.hypot(1.0, p)])
    return x, y, z, w, p


def directions(radii, nodes, full=False, mu=0.0):
    x, y, z, w, p = rule(radii, nodes, full, mu)
    u = np.pi / 6
    pos = np.column_stack((x * np.cos(u) - y * np.sin(u), x * np.sin(u) + y * np.cos(u), z))
    normal = np.zeros_like(pos)
    q = len(x) // 2
    normal[:q, :2] = [np.cos(u), np.sin(u)]
    normal[q:] = np.array([-p * np.cos(u), -p * np.sin(u), 1]) / np.hypot(1, p)
    return pos, normal, w


def hex_grams(tab, radii, nodes=None, mu=0.0):
    L = max(int(a[:, 0].max()) for a in tab.values())
    if nodes is None:
        r, b = radii
        nodes = (int(np.ceil(r)) + 8, int(np.ceil(0.5 * b)) + 8)
    x, y, z, w, p = rule(radii, nodes, mu=mu)
    phi = np.arctan2(y, x)
    ca = np.cos(phi)
    sa = np.sin(phi)
    rho = np.hypot(x, y)
    s = np.hypot(rho, z)
    co = z / s
    si = rho / s
    theta = np.arctan2(rho, z)
    n = len(x) // 2
    q = np.arange(1, L + 1)
    j = spherical_jn(q[:, None], s)
    f = j / s
    jp = spherical_jn(q[:, None], s, derivative=True) + f
    # Normalized associated Legendre functions. Store all positive orders
    # on this small grid. Negative orders follow from the Condon-Shortley phase.
    lab = {}
    phase = {int(m): np.exp(1j * m * (phi + np.pi / 6)) * w for m in range(-L, L + 1)}
    for m in range(L + 1):
        lab[m, m] = sph_harm_y(m, m, theta, 0.0).real.copy()
        if m < L:
            lab[m + 1, m] = np.sqrt(2 * m + 3) * co * lab[m, m]
        for ell in range(m + 2, L + 1):
            u = np.sqrt((4 * ell**2 - 1) / (ell**2 - m**2))
            v = np.sqrt(((ell - 1) ** 2 - m**2) / (4 * (ell - 1) ** 2 - 1))
            lab[ell, m] = u * (co * lab[ell - 1, m] - v * lab[ell - 2, m])

    # Mirror-related points contribute equal real parts in each sector.
    # Tangents are y,z on the barrel and y,(x+p*z)/sqrt(1+p^2) on a cap.
    def one(l, m, pol):
        l = int(l)
        m = int(m)
        t = abs(m)
        a = np.sqrt(l * (l + 1))
        v = lab[l, t]
        dy = t * co / si * v
        if t < l:
            dy += np.sqrt((l - t) * (l + t + 1)) * lab[l, t + 1]
        xt = -m * v / (a * si)
        xp = -1j * dy / a
        zph = phase[m] * ((-1) ** t if m < 0 else 1.0)

        def project(r, t, f):
            ec = r * si + t * co
            ey = sa * ec + ca * f
            ez = (r * co - t * si).astype(complex)
            ez[n:] = (ca[n:] * ec[n:] - sa[n:] * f[n:] + p * ez[n:]) / np.hypot(1, p)
            return np.r_[ey * zph, ez * zph]

        u = project(0.0, j[l - 1] * xt, j[l - 1] * xp)
        v = project(-a * f[l - 1] * v, -1j * jp[l - 1] * xp, 1j * jp[l - 1] * xt)
        return np.r_[u, -v] if pol == 0 else np.r_[v, u]

    grams = {}
    for key, mm in tab.items():
        field = np.asarray([one(*m) for m in mm])
        g = field.real.copy()
        gram = g @ g.T
        g = field.imag.copy()
        gram += g @ g.T
        grams[key] = gram
        del g, field
    return grams


def transform_hex(tab, tr, radii, nodes=None, mu=0.0):
    G = hex_grams(tab, radii, nodes, mu)
    eig = {}
    rotation = {}
    for k, j, u, p in tr:
        g = G[k] if u is None else u.T @ G[k] @ u
        val, vec = eigh(g, check_finite=False)
        eig[k, j] = val[::-1].copy()
        rotation[k, j] = vec[:, ::-1].copy()
    return rotation, eig
