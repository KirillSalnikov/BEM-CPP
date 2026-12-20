"""Lossless reciprocity completion with a measured fallback, by symmetry sector.
A tolerance on complex scattered fields is not a bound on every Mueller angle.
"""

from time import perf_counter

import numpy as np

from completion import basis, finish, prepare
from tr_probe import probe_vectors


def ratio(a, b):
    return float(np.linalg.norm(a) / max(1.0e-14, float(np.linalg.norm(b))))


def checked(
    solve, sizes, *, lossless, reciprocal, tolerance, cut=0.1, count=2, seed=20731, adaptive=False
):
    """Use only the measured columns for invalid/failed sectors.

    A solve maps a dict of complex block probes to S@probe, not T@probe.
    Its input vectors need not be individual modes. Each key must be
    independent of all others. No exact solution is consulted.
    """
    if not sizes or any(n <= 0 for n in sizes.values()) or not 0 < tolerance < 1:
        raise ValueError("invalid sector dimensions or tolerance")
    if not 0 < cut <= 1 or count < 1 or int(count) != count:
        raise ValueError("invalid threshold or independent probe count")
    start = perf_counter()
    calls = []

    def query(q):
        if not q:
            return {}
        if any(not v.shape[1] for v in q.values()):
            raise ValueError("empty probe")
        t0 = perf_counter()
        r = solve(q)
        if set(r) != set(q) or any(
            r[k].shape != q[k].shape or not np.isfinite(r[k]).all() for k in q
        ):
            raise ValueError("bad scattering response")
        calls.append(
            dict(
                sectors=len(q),
                columns=sum(v.shape[1] for v in q.values()),
                packed=max(v.shape[1] for v in q.values()),
                seconds=perf_counter() - t0,
            )
        )
        return r

    review = {}
    results = {}

    def report():
        return dict(
            full=sum(sizes.values()),
            full_packed=max(sizes.values()),
            used=sum(c["columns"] for c in calls),
            used_packed=sum(c["packed"] for c in calls),
            steps=calls,
            sectors=review,
            seconds=perf_counter() - start,
        )

    if not lossless or not reciprocal:
        raw = query({k: np.eye(n, dtype=complex) for k, n in sizes.items()})
        for k in sizes:
            review[str(k)] = dict(choice="direct")
        return raw, report()
    basis0 = {k: basis(n) for k, n in sizes.items()}
    y = query({k: w[0] for k, w in basis0.items()})
    exts = {}
    supp = {}
    test = {}
    for k, (q, h) in basis0.items():
        rec = q.T @ y[k]
        change = y[k] - q
        flux = ratio(y[k].conj().T @ y[k] - np.eye(q.shape[1]), change)
        transpose = ratio(rec - rec.T, change)
        rec = review[str(k)] = dict(n=len(q), reciprocity=transpose, flux=flux, first=q.shape[1])
        if not h.shape[1]:
            results[k] = y[k]
            rec.update(choice="direct")
        elif max(flux, transpose) > tolerance or h.shape[1] <= count:
            # Even with no prior knowledge of the rest, these are necessary
            # tests; if they fail, measure just the complementary directions.
            supp[k] = h
            rec.update(choice="complete", extra=h.shape[1])
        else:
            tau = max(cut, min(1.0, max(flux, transpose) / tolerance)) if adaptive else cut
            rec.update(cutoff=tau)
            ext = prepare(q, h, y[k], tau)
            if h.shape[1] - ext.deficient <= count:
                supp[k] = h
                rec.update(choice="complete", extra=h.shape[1])
                continue
            exts[k] = ext
            if ext.deficient:
                supp[k] = h @ ext.direct
            test[k] = len(q)
            rec.update(extra=ext.deficient, minimum=ext.min_singular)
    aux = probe_vectors(test, count, seed)
    # Pack both the independent validation columns and deficient directions
    # in the same solve. If the check fails only the unseen directions remain.
    request = {}
    for k in set(supp) | set(aux):
        request[k] = np.hstack([w[k] for w in (supp, aux) if k in w])
    ans = query(request)
    missing = {}
    fixed = {}
    for k, v in ans.items():
        q, h = basis0[k]
        rec = review[str(k)]
        if k not in exts:
            results[k] = y[k] @ q.conj().T + v @ h.conj().T
            continue
        a = exts[k]
        cand = finish(a, v[:, : a.deficient])
        pred = cand @ aux[k]
        truth = v[:, a.deficient :]
        norms = np.linalg.norm(truth - aux[k], axis=0)
        err = np.linalg.norm(truth - pred, axis=0) / np.maximum(norms, 1e-14)
        rec.update(test=list(map(float, err)))
        if np.max(err) <= tolerance:
            rec.update(choice="inferred")
            results[k] = cand
        else:
            rem = np.linalg.qr(a.direct, mode="complete")[0][:, a.deficient :]
            missing[k] = h @ rem
            measured = np.hstack([y[k], v[:, : a.deficient]])
            inputs = np.hstack([q, h @ a.direct])
            fixed[k] = measured @ inputs.conj().T
            rec.update(choice="fallback", remainder=missing[k].shape[1])
    for k, z in query(missing).items():
        results[k] = fixed[k] + z @ missing[k].conj().T
    return results, report()
