"""Time reversal in a retained subspace with passive off-block recovery.

Inputs and outputs are in a reciprocal gauge. The last, weakly interacting
subspace R is selected before solving, using only physical geometry.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import svd

from completion import basis


def column_radii(x, ratio=0.7, cavity=0.0):
    """ka from equal material volume, D_v/H and two blind pyramids of 2h/H."""
    if not (x > 0 and ratio > 0 and 0 <= cavity <= 1):
        raise ValueError("invalid shape")
    r = x * (4 * np.pi / (3 * (3 * np.sqrt(3) / 8) * ratio**2 * (1 - cavity / 3))) ** (1 / 3) / 2
    return np.hypot(r, ratio * r), ratio * r


def support(modes, radii, padding):
    """Airy scale estimate, not a proof of small scattering. Include vector m±1."""
    l, m = modes[:, :2].T
    r, b = radii
    if padding is None:
        return np.ones(len(l), dtype=bool)
    return (l + 0.5 <= r + padding * r ** (1 / 3)) & (np.abs(m) - 1 <= b + padding * b ** (1 / 3))


def embed(mask):
    if mask.ndim != 1 or mask.dtype != np.dtype(bool) or not np.any(mask):
        raise ValueError("need a nonempty Boolean mode set")
    u, v = basis(int(mask.sum()))
    q = np.zeros((len(mask), u.shape[1]), complex)
    h = np.zeros((len(mask), v.shape[1]), complex)
    q[mask] = u
    h[mask] = v
    return q, h


@dataclass
class Plan:
    q: np.ndarray
    h: np.ndarray
    tail: np.ndarray
    a: np.ndarray
    b: np.ndarray
    c: np.ndarray
    jplus: np.ndarray
    add: np.ndarray
    norm: float
    measured: tuple


def prepare(q, h, tail, y, cut=0.1):
    """Factor H^H conj(Y), selecting only the unresolved singular vectors."""
    if y.shape != q.shape or cut <= 0 or cut > 1 or not np.isfinite(y).all():
        raise ValueError("invalid solve or cutoff")
    a = q.T @ y
    b = h.T @ y
    c = y[tail]
    u, w, vh = svd(b.conj(), full_matrices=False, check_finite=False)
    k = int((w >= cut).sum())
    inv = (vh[:k].conj().T / w[:k]) @ u[:, :k].conj().T
    return Plan(
        q,
        h,
        tail,
        a,
        b,
        c,
        inv,
        u[:, k:],
        float(w[-1]) if len(w) else 1.0,
        (u[:, :k], w[:k], vh[:k].conj().T),
    )


def finish(p, direct, model="identity", fit="average"):
    """Assume weak-weak block F = I. Reconstruct both cross blocks by reversal.

    model='truncate' is the ablation setting both off-diagonal blocks to zero.
    model='power' adds the real second-order term from norm conservation.
    """
    q, h, a, b, c = p.q, p.h, p.a, p.b, p.c
    n, m = h.shape
    if direct is None:
        direct = np.zeros((n, 0), complex)
    if direct.shape != (n, p.add.shape[1]) or not np.isfinite(direct).all():
        raise ValueError("expected the measured deficient singular directions")
    if model not in ("identity", "truncate", "power"):
        raise ValueError(model)
    if model == "truncate":
        c = 0 * c
    hi = p.tail
    f = np.eye(len(c), dtype=complex)
    e0 = direct[hi] @ p.add.conj().T
    c0 = c @ a.conj()
    e = e0 - (c0 + c.conj()) @ p.jplus
    if model == "power":
        # For F=I+small, the Hermitian part of F-I is minus half
        # the Gram matrix of radiation into active modes to first order.
        f -= 0.5 * (c.conj() @ c.T + e.conj() @ e.T).real
        e = e0 - (c0 + f @ c.conj()) @ p.jplus
    if model == "truncate":
        e *= 0
    if fit == "average":
        d = (h.T @ direct) @ p.add.conj().T - (b @ a.conj() + e.T @ c.conj()) @ p.jplus
    elif fit == "joint":
        # Joint symmetric least squares on well-conditioned modes.
        # D conj(B) = target, D^T = D. Columns with very small singular
        # values were directly measured and are also imposed on their rows.
        z, weight, right = p.measured
        target = -(b @ a.conj() + e.T @ c.conj())
        g = (z.T @ target @ right) * weight[None, :]
        s = weight**2
        d = z.conj() @ ((g + g.T) / (s[None, :] + s[:, None])) @ z.conj().T
        if p.add.shape[1]:
            d0 = h.T @ direct
            base = d0 @ p.add.conj().T
            cross = p.add.T @ d0
            d += base + base.T - p.add.conj() @ ((cross + cross.T) / 2) @ p.add.conj().T
    else:
        raise ValueError(fit)
    result = (q.conj() @ ((a + a.T) / 2) + h.conj() @ b) @ q.conj().T
    result += (q.conj() @ b.T + h.conj() @ ((d + d.T) / 2)) @ h.conj().T
    if len(c):
        result[hi, :] = c @ q.conj().T + e @ h.conj().T
        result[:, hi] = result[hi, :].T
        result[np.ix_(hi, hi)] = f
    return result
