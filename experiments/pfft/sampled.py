"""Two incident polarizations per ray. Preserve the native Mueller projection."""

import ctypes as ct
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

from trial import parse, rel, trial
from scripts import facets, orientation


def parameters(body, opts, threads):
    a = parse(["--cuda", "--step", "1", "--order", "16", "--cut", "16", "--band", "2"])
    a.ka = body.report["ka"]
    a.shape = body.report["sha256"]
    a.threads = threads
    a.span = opts["max_patch_edge"]
    a.max_grid_gib = opts["gpu_arrays_gib"] - 0.8
    for name in ("density", "quad", "reach", "loss", "check"):
        setattr(a, name, opts[name])
    if opts["padding"] != 1 or opts["index"] != 1.465 or opts.get("edge", 6) != 6:
        raise ValueError("unvalidated surface profile")
    return a


def solve(body, opts, threads, report=print, *, paired=True):
    a = parameters(body, opts, threads)
    rays, rolls = orientation.grid(opts["rqmc"], opts["seed"], opts["sample_skip"])
    reps, nd, _ = opts["rqmc"]
    theta = opts["theta"]
    tol = opts["gmres_rtol"]
    restart = opts["gmres_restart"]

    def work(out, pts, lib, op, apply, reference, pick):
        n = len(pts)
        width = 8 * n if paired else 4 * n
        A = LinearOperator((width, width), matvec=apply, dtype=np.complex128)
        xyz, u, v = pts[:, :3], pts[:, 3:6], pts[:, 6:9]
        table = np.zeros((reps, len(theta), 4, 4))
        part = np.empty_like(table)
        peak = ct.c_size_t()
        extra = 0
        residuals = []
        sampled = []
        its = []
        start = perf_counter()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "directions"
            facets.save_grid(path, theta, rays, rolls, replicas=reps)
            for i, (beta, phi, psi, _) in enumerate(rays):
                d = np.array([np.cos(phi) * np.sin(beta), np.sin(phi) * np.sin(beta), np.cos(beta)])
                tangent = np.array([-np.sin(phi), np.cos(phi), 0.0])
                axis = np.cross(tangent, d) * np.cos(psi) + tangent * np.sin(psi)
                phase = np.exp(1j * (xyz @ d))[:, None]
                fields = np.empty((2, 4 * n), np.complex64)
                inputs = []
                for e in (axis, np.cross(d, axis)):
                    b = np.cross(d, e)
                    inputs.append((phase * np.column_stack((-v @ b, u @ b, v @ e, -u @ e))).ravel())
                batch = 2 if paired else 1
                for first in range(0, 2, batch):
                    rhs = np.array(inputs[first : first + batch])
                    norms = np.linalg.norm(rhs, axis=1)
                    x = np.zeros_like(rhs)
                    r = rhs
                    history = []
                    pair = fields[first : first + batch]
                    for step in range(4):
                        left = opts["gmres_limit"] - len(history)
                        if left <= 0:
                            raise RuntimeError("GMRES iteration limit")
                        # Global GMRES on the two columns. Normalize residuals separately
                        # so neither polarization dominates the correction.
                        lengths = np.linalg.norm(r, axis=1)
                        scales = np.maximum(lengths, norms * tol / 10)
                        target = tol if not step else min(0.1, tol / (3 * np.max(scales / norms)))
                        update, info = gmres(
                            A,
                            (r / scales[:, None]).ravel(),
                            rtol=target,
                            restart=restart,
                            maxiter=left,
                            callback=history.append,
                            callback_type="legacy",
                        )
                        if info:
                            raise RuntimeError("GMRES iteration limit")
                        x += update.reshape(batch, -1) * scales[:, None]
                        pair[:] = x
                        r = rhs - apply(pair, True)
                        err = np.linalg.norm(r, axis=1) / norms
                        if np.all(err <= tol):
                            break
                    if not np.all(err <= tol):
                        raise RuntimeError(f"GMRES residual {err}")
                    for j in range(batch):
                        row = rel(reference(pair[j]), pick(rhs[j]))
                        if not row <= 5e-5:
                            raise RuntimeError(f"FP64 residual exceeds tolerance {row}")
                        residuals.append(float(err[j]))
                        sampled.append(row)
                    its.append(len(history))
                lib.radiate(
                    op,
                    bytes(path),
                    i,
                    fields.ctypes.data,
                    opts["wavelength"],
                    part.ctypes.data,
                    ct.byref(peak),
                )
                extra = max(extra, peak.value)
                table += part
                report(
                    f"pFFT {i + 1}/{len(rays)} iter={its[-(2 // batch) :]} residual={max(residuals):.3g} elapsed={perf_counter() - start:.2f}s"
                )
        if not (np.isfinite(table).all() and (table[:, :, 0, 0] > 0).all()):
            raise RuntimeError("nonfinite GMRES radiation")
        out.update(
            gmres_residual=max(residuals),
            gmres_iterations=sum(its),
            residual_max=max(sampled),
            residual_sites=min(n, a.check),
            residual_columns=2 * len(rays),
            iterations_by_batch=its,
            paired=paired,
            gpu_array_bytes=round(out["device_gib"] * 2**30) + extra,
        )
        return table, np.rad2deg(rays[:, :3]).reshape(reps, nd, 3), out

    return trial(a, body=body, run=work, paired=paired)
