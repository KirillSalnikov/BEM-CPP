"""Unreleased CPU experiment. Compare the surface operator and sampled true residuals."""

import argparse
import os
import ctypes as ct
import json
from pathlib import Path
import resource
import sys
import tempfile
from time import perf_counter

import numpy as np
from scipy.fft import next_fast_len
from scipy.sparse.linalg import LinearOperator, gmres

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.mesh import load_mesh  # noqa: E402
from scripts.facets import patch_layout  # noqa: E402
from scripts.krylov import subdivide_patches  # noqa: E402


def stencil(x, w, band):
    # Minimize the integrated plane-wave interpolation error over [-band,band].
    if not np.isfinite(x).all() or x.max() >= 2**29:
        raise ValueError("invalid or oversized grid")
    first = np.floor(x).astype(np.int32)
    pos = (x - first)[..., None] + w // 2 - 1
    nodes = np.arange(w)
    gram = np.sinc((nodes[:, None] - nodes) * band / np.pi)
    rhs = np.sinc((pos - nodes) * band / np.pi)
    weights = np.linalg.solve(gram, rhs.reshape(-1, w).T).T.reshape(rhs.shape)
    return first, np.ascontiguousarray(weights)


def bind(single, cuda):
    lib = ct.CDLL(
        str(ROOT / "build" / ("pfft_cuda.so" if cuda else "pfftf.so" if single else "pfft.so")),
        mode=os.RTLD_LOCAL | os.RTLD_DEEPBIND,
    )
    p, i, d = ct.c_void_p, ct.c_int, ct.c_double
    lib.failure.restype = ct.c_char_p

    def check(code, fn, args):
        if code:
            raise RuntimeError(lib.failure().decode())

    lib.near_count.argtypes = [p, i, ct.c_char_p, d, d, i, p]
    lib.near_count.errcheck = check
    lib.sites.argtypes = [p, i, ct.c_char_p, i, p]
    lib.initialize_v2.argtypes = [
        p,
        p,
        i,
        ct.c_char_p,
        p,
        i,
        d,
        p,
        i,
        d,
        d,
        p,
        p,
        i,
        i,
        i,
        ct.c_size_t,
        p,
    ]
    for f in (lib.apply, lib.verify):
        f.argtypes = [p, p, p, i]
    for f in (lib.sites, lib.initialize_v2, lib.apply, lib.verify):
        f.errcheck = check
    if cuda:
        lib.radiate.argtypes = [p, ct.c_char_p, i, p, d, p, p]
        lib.radiate.errcheck = check
    lib.release.argtypes = [p]
    lib.release.restype = None
    return lib


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def trial(args, capture=None, *, body=None, run=None, paired=False):
    if paired and (not args.cuda or (run is None and not args.plan)):
        raise ValueError("paired operation requires the CUDA ray driver")
    cols = 2 if paired else 1
    if args.cuda:
        args.single = True
        args.block = args.block or 8
    if args.refine or args.compare_solve:
        args.solve = True
    h, w = args.step, args.order
    if not (
        h > 0
        and args.reach > 0
        and 1 <= args.quad <= 64
        and args.block >= 0
        and args.density > 0
        and args.max_grid_gib > 0
        and args.ka > 0
        and 4 <= w <= 24
        and w % 2 == 0
        and 0 < args.band < np.pi
        and args.cut > 0
        and args.threads > 0
        and args.loss >= 0
        and args.repeat > 0
        and args.check > 0
    ):
        raise ValueError("invalid grid, material or test settings")
    lib = bind(args.single, args.cuda)
    t0 = perf_counter()
    mesh = load_mesh(args.shape, args.ka) if body is None else body
    idx = np.array([1.465, args.loss])
    v = subdivide_patches(mesh.corners, args.density, 1.0, np.linalg.norm(idx), max_edge=args.span)
    v, n, layout, _ = patch_layout(v, args.density, 1.0, 6.0)
    v = np.ascontiguousarray(v, dtype=np.float64)
    pts = np.empty((n, 10))
    op = ct.c_void_p()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "layout"
        path.write_text(layout)
        src = (v.ctypes.data, 3 * len(v), bytes(path))
        lib.sites(*src, n, pts.ctypes.data)
        xyz = pts[:, :3]
        first, weights = stencil((xyz - xyz.min(axis=0)) / h, w, args.band)
        dims = np.array([next_fast_len(int(k) + w) for k in first.max(axis=0)], dtype=np.int32)
        cells = int(np.prod(2 * dims, dtype=object))
        block = min(args.block, 2 * int(dims[0]))
        out = dict(
            columns=cols,
            block=block,
            cuda=args.cuda,
            shape=Path(args.shape).name,
            ka=args.ka,
            density=args.density,
            q=args.quad,
            reach=args.reach,
            loss=args.loss,
            points=n,
            grid=(2 * dims).tolist(),
            order=w,
            step=h,
            cut=args.cut,
            band=args.band,
            single=args.single,
            threads=args.threads,
            repeat=args.repeat,
        )
        raw = np.zeros(3)
        octant = int(np.prod(dims + 1, dtype=object))
        buffer = cells // 4 + block * 4 * int(dims[1]) * int(dims[2]) if block else cells
        grid_gib = (6 * cols * buffer + 12 * octant) * (8 if args.single else 16) / 2**30
        allowed = cells < 2**31 and grid_gib <= args.max_grid_gib
        if args.plan:
            if paired and allowed:
                pairs = ct.c_size_t()
                lib.near_count(*src, args.cut, args.reach, args.threads, ct.byref(pairs))
                out["near_pairs"] = pairs.value
                out["near_device_gib"] = (100 * pairs.value + (n + 1) * 8 + n * 16 * 16) / 2**30
                allowed = grid_gib + out["near_device_gib"] <= args.max_grid_gib
            return dict(out, grid_estimate_gib=grid_gib, grid_allowed=allowed)
        if not allowed:
            raise MemoryError(f"grid too large: {cells} cells, {grid_gib:.3f} GiB")
        lib.initialize_v2(
            ct.byref(op),
            *src,
            idx.ctypes.data,
            args.quad,
            args.reach,
            dims.ctypes.data,
            w,
            h,
            args.cut,
            first.ctypes.data,
            weights.ctypes.data,
            args.threads,
            block,
            cols,
            int(args.max_grid_gib * 2**30),
            raw.ctypes.data,
        )
    try:
        out.update(
            device_gib=raw[2] / 2**30,
            setup_s=perf_counter() - t0,
            grid_gib=raw[0] / 2**30,
            local_gib=raw[1] / 2**30,
        )

        def apply(u, direct=False):
            u = np.ascontiguousarray(u, dtype=np.complex128)
            if u.size != 4 * n * cols:
                raise ValueError("wrong number of surface currents")
            y = np.empty_like(u)
            lib.apply(op, u.ctypes.data, y.ctypes.data, int(direct))
            return y

        rows = min(n, args.check)
        selected = (np.arange(rows) * n + n // 2) // rows

        def pick(u):
            return u.reshape(n, 4)[selected]

        def reference(u):
            u = np.ascontiguousarray(u, dtype=np.complex128)
            if u.size != 4 * n:
                raise ValueError("expected one current vector")
            y = np.empty((rows, 4), dtype=np.complex128)
            lib.verify(op, u.ctypes.data, y.ctypes.data, rows)
            return y

        if run is not None:
            return run(out, pts, lib, op, apply, reference, pick)
        d = np.array([0.48, 0.64, 0.60])
        e = np.array([-0.8, 0.6, 0.0])
        b = np.cross(d, e)
        a1, a2 = pts[:, 3:6], pts[:, 6:9]
        rhs = (
            np.exp(1j * (xyz @ d))[:, None] * np.column_stack((-a2 @ b, a1 @ b, a2 @ e, -a1 @ e))
        ).ravel()
        rng = np.random.default_rng(413)
        u = rng.normal(size=4 * n) + 1j * rng.normal(size=4 * n)
        r = reference(u)
        y = apply(u)
        times = []
        for _ in range(args.repeat):
            start = perf_counter()
            y = apply(u)
            times.append(perf_counter() - start)
        out.update(
            pfft_s=float(np.median(times)),
            checked_sites=rows,
            pfft_row_rel=rel(pick(y), r),
            wave_row_rel=rel(pick(apply(rhs)), reference(rhs)),
        )
        if capture is not None:
            capture.extend([y, apply(rhs)])
        if args.direct:
            times = []
            for _ in range(args.repeat):
                start = perf_counter()
                exact = apply(u, True)
                times.append(perf_counter() - start)
            out.update(
                direct_s=float(np.median(times)),
                direct_row_rel=rel(pick(exact), r),
                pfft_rel=rel(y, exact),
                wave_rel=rel(apply(rhs), apply(rhs, True)),
            )
        if args.solve:
            it = []

            def progress(history):
                def append(value):
                    history.append(value)
                    if args.progress and len(history) % 50 == 0:
                        print(
                            f"{len(history)} iterations, GMRES residual {value:.3e}",
                            file=sys.stderr,
                            flush=True,
                        )

                return append

            matrix = LinearOperator((4 * n, 4 * n), matvec=apply, dtype=np.complex128)
            start = perf_counter()
            sol, code = gmres(
                matrix,
                rhs,
                rtol=3e-6,
                restart=96,
                maxiter=8,
                callback=progress(it),
                callback_type="pr_norm",
            )
            out.update(
                gmres_s=perf_counter() - start,
                gmres_iterations=len(it),
                code=int(code),
                internal_residual=rel(apply(sol), rhs),
                original_row_residual=rel(reference(sol), pick(rhs)),
            )
            if args.direct or args.refine or args.compare_solve:
                start = perf_counter()
                residual = rhs - apply(sol, True)
                norm = np.linalg.norm(rhs)
                history = [float(np.linalg.norm(residual) / norm)]
                out["original_residual"] = history[0]
                if args.refine:
                    extra = []
                    for _ in range(3):
                        if history[-1] <= 3e-6:
                            break
                        update, status = gmres(
                            matrix,
                            residual,
                            rtol=min(0.1, 1e-6 / history[-1]),
                            restart=96,
                            maxiter=8,
                            callback=progress(extra),
                            callback_type="pr_norm",
                        )
                        if status:
                            raise RuntimeError(f"correction GMRES failed ({status})")
                        sol += update
                        residual = rhs - apply(sol, True)
                        history.append(float(np.linalg.norm(residual) / norm))
                    out.update(
                        corrected_s=out["gmres_s"] + (perf_counter() - start),
                        correction_iterations=len(extra),
                        residual_history=history,
                        corrected_row_residual=rel(reference(sol), pick(rhs)),
                        converged=bool(history[-1] <= 3e-6),
                    )
            if args.compare_solve:
                direct = LinearOperator(
                    matrix.shape, matvec=lambda x: apply(x, True), dtype=np.complex128
                )
                direct_it = []
                start = perf_counter()
                baseline, status = gmres(
                    direct,
                    rhs,
                    rtol=3e-6,
                    restart=96,
                    maxiter=8,
                    callback=direct_it.append,
                    callback_type="pr_norm",
                )
                elapsed = perf_counter() - start
                if status:
                    raise RuntimeError(f"direct GMRES failed ({status})")

                def intensity(currents):
                    # directions.hpp, one incident polarization, common scale cancels.
                    x, y, z, t = currents.reshape(n, 4).T
                    j = a1 * x[:, None] + a2 * y[:, None]
                    k = a1 * z[:, None] + a2 * t[:, None]
                    values = []
                    for angle in np.linspace(0, np.pi, 181):
                        det = d * np.cos(angle) + e * np.sin(angle)
                        pol = e * np.cos(angle) - d * np.sin(angle)
                        phase = pts[:, 9] * np.exp(-1j * (xyz @ det))
                        values.append(
                            abs(phase @ (j @ pol + k @ b)) ** 2 + abs(phase @ (j @ b - k @ pol)) ** 2
                        )
                    return np.array(values)

                out.update(
                    direct_gmres_s=elapsed,
                    direct_iterations=len(direct_it),
                    direct_residual=rel(apply(baseline, True), rhs),
                    solution_rel=rel(sol, baseline),
                    intensity_rel=rel(intensity(sol), intensity(baseline)),
                )
        out["peak_rss_gib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        return out
    finally:
        lib.release(op)


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shape", default="prism")
    for k, v in dict(
        quad=8,
        reach=4.7,
        span=36.0,
        block=0,
        ka=5.0,
        density=0.58,
        step=1.1,
        cut=16.0,
        band=2.2,
        loss=0.009653489,
        order=12,
        threads=4,
        repeat=3,
        check=64,
        max_grid_gib=4.0,
    ).items():
        p.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    for k in ["progress", "cuda", "direct", "solve", "single", "plan", "refine", "compare-solve"]:
        p.add_argument("--" + k, action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    print(json.dumps(trial(parse()), allow_nan=False))
