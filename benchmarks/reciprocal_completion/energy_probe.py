"""Independent, one-sided probability bound for an operator error.

For a fixed complex-linear map, independent circular Gaussian probes estimate
the squared Frobenius norm. A worst-rank Chernoff inequality gives an upper
bound. This bound is for an integrated angular error, not for backscatter.
Numerical errors in the action of the reference solver are not included.
"""

import numpy as np
from scipy.optimize import brentq


def upper_from_probes(power, error_energy, failure):
    p = len(error_energy)
    if not (p >= 1 and np.isfinite(power) and power > 0 and 0 < failure < 1):
        raise ValueError("invalid test specification")
    e = np.asarray(error_energy, float)
    if not np.all(np.isfinite(e)) or np.any(e < 0):
        raise ValueError("invalid probe energies")
    # For 0<t<1, P[mean(X) <= t E(X)] <= (t exp(1-t))**p.
    t = brentq(lambda z: p * (np.log(z) + 1 - z) - np.log(failure), 1e-300, 1.0)
    alpha = float(np.sqrt(e.mean() / (power * t)))
    rel = None if alpha >= 1 else alpha / (1 - alpha)
    return dict(
        p=p,
        failure=failure,
        t=float(t),
        power=float(power),
        energies=e.tolist(),
        alpha=alpha,
        relative_matrix_bound=rel,
        integral_bound=None if rel is None else rel * (2 + rel),
    )


def probe(solve, estimate, multiplicity, p=6, failure=0.01, seed=None):
    """Call only after fixing the final estimate. Do not select a model on these tests.

    Sectors are in the same flux basis, with S=I+2T; use multiplicity two
    for the D6h doublets. The result is independent of the overall T scaling.
    """
    if not estimate or p <= 0 or int(p) != p or set(estimate) != set(multiplicity):
        raise ValueError("invalid estimate or sector weights")
    if seed is None:
        seed = np.random.SeedSequence().entropy
    rng = np.random.default_rng(seed)
    q = {}
    power = 0.0
    for k, Y in estimate.items():
        w = multiplicity[k]
        if w <= 0 or Y.shape != (len(Y), len(Y)) or not np.isfinite(Y).all():
            raise ValueError("expected square blocks with positive weights")
        shape = (len(Y), p)
        q[k] = (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / np.sqrt(2.0)
        diff = Y.copy()
        diff[np.diag_indices(len(Y))] -= 1
        power += w * np.vdot(diff, diff).real
    ref = solve(q)
    gram = np.zeros((p, p), complex)
    for k, z in q.items():
        if ref[k].shape != z.shape:
            raise ValueError("response has wrong dimensions")
        diff = estimate[k] @ z - ref[k]
        gram += multiplicity[k] * diff.conj().T @ diff
    energy = gram.diagonal().real
    return dict(
        seed=int(seed),
        gram=upper_from_gram(power, gram, failure, split=3),
        **upper_from_probes(power, energy, failure),
    )


def upper_from_gram(power, gram, failure, split=3):
    """Fixed split, exact linear map, circular complex probes.

    If the largest squared singular value exceeds the error power / split,
    use the largest eigenvalue of the observed Gram matrix. Otherwise use a
    convex lower-tail (hinge) bound on its trace. Return the larger bound.
    Do not select split, the model or the number of probes from these data.
    """
    from scipy.special import gammainc, gammaincinv

    w = np.asarray(gram, complex)
    if w.ndim != 2 or len(w) == 0 or w.shape[1] != len(w) or not np.isfinite(w).all():
        raise ValueError("expected a finite nonempty square Gram")
    if not (
        np.isfinite(power)
        and power > 0
        and 1.0e-100 < failure < 1
        and split >= 1
        and int(split) == split
    ):
        raise ValueError("invalid confidence specification")
    p = len(w)
    k = p * split
    scale = max(np.linalg.norm(w), np.finfo(float).tiny)
    if np.linalg.norm(w - w.conj().T) > 1.0e-10 * scale:
        raise ValueError("Gram must be Hermitian")
    eigen = np.linalg.eigvalsh((w + w.conj().T) * 0.5)
    if eigen[0] < -1.0e-10 * scale:
        raise ValueError("Gram must be positive")
    q = float(gammaincinv(p, failure))
    t = float(gammainc(k + 1, gammaincinv(k, failure)) / failure)
    if not (q > 0 and 0 < t < 1):
        raise ArithmeticError("unstable tail quantile")
    mean = float(eigen.clip(0).sum() / p)
    bulk = mean / t
    peak = max(0.0, float(split * eigen[-1] / q))
    status = "broad" if bulk >= peak else "concentrated"
    alpha = float(np.sqrt(max(bulk, peak) / power))
    rel = None if alpha >= 1 else alpha / (1 - alpha)
    return dict(
        p=p,
        failure=failure,
        split=int(split),
        q=q,
        hinge=t,
        power=float(power),
        spectrum=eigen.tolist(),
        bulk=bulk,
        peak=peak,
        dominant_bound=status,
        alpha=alpha,
        relative_matrix_bound=rel,
        integral_bound=None if rel is None else rel * (2 + rel),
    )
