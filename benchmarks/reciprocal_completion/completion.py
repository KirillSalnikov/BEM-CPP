"""Symmetric unitary completion from independent scattering solves.

Use only real-index, reciprocal scatterers. The supplied solver must implement
S = I+2T in a flux-normalized basis where S = S.T. The caller is responsible
for convergence of the modal cut and the underlying discretization.
No flux normalization, no Tikhonov tuning, and no reference solution are used.
"""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.linalg import svd


def basis(n, fixed=0):
    """First fixed vectors are queried directly. Pair remaining adjacent modes."""
    if not 0 <= fixed <= n or n < 1:
        raise ValueError("require n >= 1 and 0 <= fixed <= n")
    m = (n - fixed) // 2
    q = np.zeros((n, n - m), dtype=complex)
    h = np.zeros((n, m), dtype=complex)
    i = np.arange(m)
    a = fixed + 2 * i
    q[a, i] = h[a, i] = 2**-0.5
    q[a + 1, i] = 1j * 2**-0.5
    h[a + 1, i] = -1j * 2**-0.5
    j = np.r_[np.arange(fixed), np.arange(fixed + 2 * m, n)]
    q[j, m + np.arange(len(j))] = 1
    return q, h


@dataclass
class Extension:
    q: np.ndarray
    h: np.ndarray
    y: np.ndarray
    inferred: np.ndarray
    direct: np.ndarray
    min_singular: float
    deficient: int
    measured_flux_defect: float
    measured_reciprocity_defect: float


def prepare(q, h, y, cutoff):
    """Infer SH along well-observed singular directions of H^H conj(Y)."""
    if not (0 < cutoff <= 1):
        raise ValueError("singular cutoff must be in (0,1]")
    n, k = q.shape
    if y.shape != q.shape or not np.isfinite(y).all():
        raise ValueError("invalid scattering response")
    m = n - k
    a = q.T @ y
    leak = np.linalg.norm(y.conj().T @ y - np.eye(k)) / np.sqrt(k)
    nonrec = np.linalg.norm(a - a.T) / (2 * np.sqrt(k))
    if m == 0:
        return Extension(q, h, y, h, np.zeros((0, 0), complex), 1.0, 0, leak, nonrec)
    # S conj(SQ) = conj(Q); split conj(SQ) in the orthonormal basis [Q,H].
    j = (h.T @ y).conj()
    u, s, vh = svd(j, full_matrices=False, check_finite=False)
    r = int(np.sum(s >= cutoff))
    known = ((q.conj() - y @ a.conj()) @ vh[:r].conj().T) / s[:r]
    return Extension(
        q,
        h,
        y,
        known @ u[:, :r].conj().T,
        u[:, r:],
        float(s[-1]),
        m - r,
        float(leak),
        float(nonrec),
    )


def finish(ext, extra=None, *, anchor=True):
    """Copy the measured off-diagonal block by transpose in a congruent basis."""
    q, h, y = ext.q, ext.h, ext.y
    z = ext.inferred
    if ext.deficient:
        if extra is None or extra.shape != (len(y), ext.deficient) or not np.isfinite(extra).all():
            raise ValueError("missing or invalid extra scattering responses")
        z = z + extra @ ext.direct.conj().T
    if not anchor:
        return y @ q.conj().T + z @ h.conj().T
    # In W=[Q,H], the congruence W^T S W is symmetric, with first block
    # column [Q^T Y, H^T Y]. Only H^T S H needs time-reversal inference.
    a = q.T @ y
    b = h.T @ y
    c = h.T @ z
    left = q.conj() @ ((a + a.T) * 0.5) + h.conj() @ b
    right = q.conj() @ b.T + h.conj() @ ((c + c.T) * 0.5)
    return left @ q.conj().T + right @ h.conj().T


def reconstruct_symmetric_unitary(
    solve, sizes, singular_cutoff=0.1, fixed=None, *, lossless, reciprocal, anchor=True
):
    """Two calls at most. Keys label independent scattering sectors.

    solve({key: Q}) returns {key: S @ Q}. It may pack sectors of identical
    shapes together in one physical calculation. Never forms S until finish.
    """
    if not lossless or not reciprocal:
        raise ValueError("requires both reciprocity and an energy-conserving S")
    if not sizes:
        raise ValueError("no symmetry sectors")
    fixed = {} if fixed is None else fixed
    t0 = perf_counter()
    transforms = {k: basis(n, fixed.get(k, 0)) for k, n in sizes.items()}
    q = {k: w[0] for k, w in transforms.items()}
    before = perf_counter()
    y = solve(q)
    time_solver = perf_counter() - before
    e = {k: prepare(a, h, y[k], singular_cutoff) for k, (a, h) in transforms.items()}
    more = {k: a.h @ a.direct for k, a in e.items() if a.deficient}
    if more:
        before = perf_counter()
        extra = solve(more)
        time_solver += perf_counter() - before
    else:
        extra = {}
    sol = {k: finish(ext, extra.get(k), anchor=anchor) for k, ext in e.items()}
    meta = dict(
        full=int(sum(sizes.values())),
        first=int(sum(t.shape[1] for t in q.values())),
        extra=int(sum(t.shape[1] for t in more.values())),
        full_packed=int(max(sizes.values())),
        first_packed=int(max(t.shape[1] for t in q.values())),
        extra_packed=int(max((t.shape[1] for t in more.values()), default=0)),
        min_singular=min(a.min_singular for a in e.values()),
        max_flux=max(a.measured_flux_defect for a in e.values()),
        max_nonreciprocity=max(a.measured_reciprocity_defect for a in e.values()),
        solver_seconds=time_solver,
        seconds=perf_counter() - t0,
    )
    return sol, meta
