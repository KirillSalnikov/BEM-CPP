"""Geometric active set + measured time reversal, with an independent check.

Assume nothing about phases outside the active set beyond a trial model
for the weak-weak block. Widen only failed sectors. Reuse measured columns.
"""

from time import perf_counter

import numpy as np

from checked_completion import ratio
from tr_probe import probe_vectors
from virtual_modes import embed, finish, prepare, support


def guarded(
    solve,
    modes,
    radii,
    *,
    lossless,
    reciprocal,
    tolerance=0.01,
    cut=0.1,
    count=2,
    seed=20731,
    padding=(1.0, None),
    pack_checks=False,
    selector=None,
    adaptive=False,
    fit="average",
):
    """Return a symmetric S approximation or direct completions.

    solve maps each request to S @ request in a symmetric gauge. modes[k] gives
    [l, m, polarization] for each coordinate of sector k, using |m| for mirror
    combinations. The final padding=None admits the full space. The reported
    tests are sampled field checks and do not certify every scattering angle.
    """
    tic = perf_counter()
    if not modes or not 0 < tolerance < 1 or not 0 < cut <= 1 or count < 1 or int(count) != count:
        raise ValueError("invalid sector, threshold or check count")
    if (
        not padding
        or padding[-1] is not None
        or any(x is None or not np.isfinite(x) for x in padding[:-1])
    ):
        raise ValueError("last extension must span the full sector")
    if any(b <= a for a, b in zip(padding[:-2], padding[1:-1])) or not (
        np.isfinite(radii).all() and min(radii) > 0
    ):
        raise ValueError("invalid support or non-increasing extension")
    sizes = {k: len(u) for k, u in modes.items()}
    for k, u in modes.items():
        if not sizes[k] or u.shape != (sizes[k], 3) or not np.isfinite(u).all():
            raise ValueError("expected nonempty sector mode table")
    calls = []
    archive = {str(k): [] for k in modes}

    def query(q):
        if not q:
            return {}
        if any(u.ndim != 2 or len(u) != sizes[k] or not u.shape[1] for k, u in q.items()):
            raise ValueError("invalid query dimension")
        start = perf_counter()
        ans = solve(q)
        if set(ans) != set(q) or any(
            ans[k].shape != u.shape or not np.isfinite(ans[k]).all() for k, u in q.items()
        ):
            raise ValueError("invalid response")
        calls.append(
            dict(
                sectors=len(q),
                columns=sum(u.shape[1] for u in q.values()),
                packed=max(u.shape[1] for u in q.values()),
                seconds=perf_counter() - start,
            )
        )
        return ans

    def report():
        return dict(
            full=sum(sizes.values()),
            full_packed=max(sizes.values()),
            used=sum(z["columns"] for z in calls),
            used_packed=sum(z["packed"] for z in calls),
            steps=calls,
            sectors=archive,
            seconds=perf_counter() - tic,
        )

    if not lossless or not reciprocal:
        raw = query({k: np.eye(n, dtype=complex) for k, n in sizes.items()})
        for k in sizes:
            archive[str(k)].append(dict(choice="direct"))
        return raw, report()
    # Q and H are nested bases. On a failed test we add the deficient
    # directions already measured to Q, without paying for them again.
    active = {k: np.zeros(n, bool) for k, n in sizes.items()}

    def empty():
        return {k: np.zeros((n, 0), complex) for k, n in sizes.items()}

    q, h, y = empty(), empty(), empty()
    result = {}
    fallback = {}
    pending = list(sizes)
    for it, pad in enumerate(padding):
        if not pending:
            break
        to_add = {}
        again = []
        for k in pending:
            mask = support(modes[k], radii, pad) if selector is None else selector(k, pad)
            if (
                mask.shape != (sizes[k],)
                or mask.dtype != np.dtype(bool)
                or np.any(active[k] & ~mask)
            ):
                raise ValueError("bad or non-nested active sets")
            diff = mask & ~active[k]
            if not np.any(diff):
                again.append(k)
                continue
            more, paired = embed(diff)
            to_add[k] = more
            h[k] = np.hstack((h[k], paired))
            active[k] = mask
        plan = {}
        send = {}
        check = {}
        # On CPU, all fields in a packet may share an operator read.
        # The independent checks are never input to the reconstruction.
        warm = {}
        if pack_checks:
            check = probe_vectors({k: sizes[k] for k in to_add}, count, seed + it)
            measured = query({k: np.hstack((u, check[k])) for k, u in to_add.items()})
            warm = {k: v[:, -count:] for k, v in measured.items()}
            response0 = {k: v[:, :-count] for k, v in measured.items()}
        else:
            response0 = query(to_add)
        for k, response in response0.items():
            q[k] = np.hstack((q[k], to_add[k]))
            y[k] = np.hstack((y[k], response))
            w = q[k]
            v = y[k]
            rec = w.T @ v
            skew = ratio(rec - rec.T, v - w)
            defect = ratio(v.conj().T @ v - np.eye(w.shape[1]), v - w)
            data = dict(
                padding=pad,
                n=sizes[k],
                known=w.shape[1],
                active=int(active[k].sum()),
                flux=defect,
                reciprocity=skew,
            )
            archive[str(k)].append(data)
            if max(skew, defect) > tolerance or sizes[k] - w.shape[1] <= count:
                fallback[k] = True
                data.update(choice="complete")
                continue
            # A deficient singular direction amplifies noise by 1/sigma.
            # Estimate the noise on observed columns only. This is a
            # screening heuristic. The independent field check still runs.
            tau = max(cut, min(1.0, max(skew, defect) / tolerance)) if adaptive else cut
            data.update(cutoff=tau)
            p = prepare(w, h[k], ~active[k], v, tau)
            data.update(extra=p.add.shape[1], minimum=p.norm)
            if sizes[k] - w.shape[1] - p.add.shape[1] <= count:
                fallback[k] = True
                data.update(choice="complete")
                continue
            plan[k] = p
        if not pack_checks:
            check = probe_vectors({k: sizes[k] for k in plan}, count, seed + it)
        for k, p in plan.items():
            if pack_checks:
                if p.add.shape[1]:
                    send[k] = p.h @ p.add
            else:
                send[k] = np.hstack((p.h @ p.add, check[k]))
        measured = query(send)
        if pack_checks:
            measured = {
                k: np.hstack((measured[k], warm[k])) if k in measured else warm[k] for k in plan
            }
        for k, response in measured.items():
            p = plan[k]
            num = p.add.shape[1]
            direct = response[:, :num]
            cand = finish(p, direct, model="power", fit=fit)
            ref = response[:, num:]
            err = np.linalg.norm(cand @ check[k] - ref, axis=0)
            err /= np.maximum(np.linalg.norm(ref - check[k], axis=0), 1e-14)
            rec = archive[str(k)][-1]
            rec.update(test=list(map(float, err)))
            if np.isfinite(err).all() and np.max(err) <= tolerance:
                result[k] = cand
                rec.update(choice="inferred")
                continue
            if num:
                unused = np.linalg.qr(p.add, mode="complete")[0][:, num:]
                q[k] = np.hstack((q[k], send[k][:, :num]))
                y[k] = np.hstack((y[k], direct))
                h[k] = h[k] @ unused
            if pad is None or np.all(active[k]):
                rec.update(choice="fallback")
                fallback[k] = True
            else:
                rec.update(choice="expand")
                again.append(k)
        pending = again
    if pending:
        raise RuntimeError("support expansion did not terminate")
    missing = {}
    for k in fallback:
        right = np.zeros((sizes[k], int((~active[k]).sum())), complex)
        right[~active[k]] = np.eye(right.shape[1])
        comp = np.hstack((h[k], right))
        result[k] = y[k] @ q[k].conj().T
        if comp.shape[1]:
            missing[k] = comp
    for k, a in query(missing).items():
        result[k] += a @ missing[k].conj().T
    if set(result) != set(modes):
        raise RuntimeError("missing sectors")
    return result, report()
