"""Benchmark the addatmatrix D6h transform using ADDA-CUDA's batched far field.

Optional dependency: addatmatrix (see docs/method-comparison.md). In this
experiment D6h is imposed on the illumination grid for the nominal prism.
A discrete Cartesian raster does not have exact sixfold rotational symmetry.
"""

import argparse
import json
import math
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .benchmark_adda_fixed import WAVE, operator_counts, voxelize


def axes(theta, phi):
    """Return the orthonormal frame (radial, theta, phi) in particle axes."""
    theta, phi = np.broadcast_arrays(theta, phi)
    c, s = np.cos(phi), np.sin(phi)
    a, b = np.cos(theta), np.sin(theta)
    return (
        np.stack([b * c, b * s, a], axis=-1),
        np.stack([a * c, a * s, -b], axis=-1),
        np.stack([-s, c, np.zeros_like(c)], axis=-1),
    )


def scattering_plane(illumination, grid):
    """Angles relative to the beam and local frame for ADDA's SetScatPlane."""
    u, x, y = axes(illumination.theta, illumination.phi)
    v, et, ep = axes(grid.T, grid.P)
    a, b = v @ x, v @ y
    radial = np.hypot(a, b)
    theta, phi = np.arctan2(radial, v @ u), np.arctan2(b, a)
    # At the two poles, fix the reference plane for input and output together.
    pole = radial < 1e-12
    phi[pole] = 0
    theta[pole] = np.where((v @ u)[pole] > 0, 0, np.pi)
    phi = np.mod(phi, math.tau)
    c, s = np.cos(phi), np.sin(phi)
    perp = s[..., None] * x - c[..., None] * y
    par = np.cross(v, perp)
    angles = np.rad2deg(np.stack([theta.ravel(), phi.ravel()], axis=-1))

    def convert(data):
        # Undo CalculateE.c's incident basis change. Project the scattered
        # vector onto (e_phi, -e_theta) as in addatmatrix.far_field.
        if data.shape != (phi.size, 10) or not np.isfinite(data).all():
            raise ValueError("invalid ADDA amplitude grid")
        s1, s2, s3, s4 = (data[:, 2::2] + 1j * data[:, 3::2]).T.reshape(4, *phi.shape)

        def components(p, q):
            field = p[..., None] * perp + q[..., None] * par
            return np.stack([(field * ep).sum(axis=-1), -(field * et).sum(axis=-1)])

        return components(s * s4 - c * s1, s * s2 - c * s3), components(
            c * s4 + s * s1, c * s2 + s * s3
        )

    return u, angles, convert


def fields(illumination, grid, *, args, log, check):
    """Both polarizations in one ADDA process, on the full outgoing GL grid."""
    u, angles, convert = scattering_plane(illumination, grid)
    with tempfile.TemporaryDirectory() as work:
        out, file = Path(work) / "out", Path(work) / "angles"
        header = f"global_type=pairs\nN={len(angles)}\npairs="
        np.savetxt(file, angles, header=header, comments="", fmt="%.15g")
        cmd = [
            *args,
            "-prop",
            *map(str, u),
            "-store_scat_grid",
            "-scat_grid_inp",
            str(file),
            "-scat_matr",
            "ampl",
            "-dir",
            str(out),
        ]
        compare = check and len(log) == 0
        if compare:
            cmd.append("-store_dip_pol")
        start = time.perf_counter()
        proc = subprocess.run(
            cmd,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env={**os.environ, "ADDA_CUDA_FARFIELD": "1"},
        )
        seconds = time.perf_counter() - start
        if proc.returncode:
            raise RuntimeError(f"ADDA failed for {u}\n{proc.stdout[-1600:]}")
        raw = (out / "log").read_text()
        residuals = [
            float(v) for v in re.findall(r"Final \(recalculated\) residual norm:\s*(\S+)", raw)
        ]
        if len(residuals) != 2 or not all(0 <= v <= 1e-5 for v in residuals):
            raise ValueError(f"unconfirmed ADDA residual for {u}: {residuals}")
        if "Far-field backend: CUDA" not in raw:
            raise ValueError("CUDA far-field path was not used")
        result = convert(np.loadtxt(out / "ampl_scatgrid", skiprows=1))
        if compare:
            from addatmatrix.far_field import convert_adda_output_to_far_field
            from addatmatrix.wrapper import AddaOutput

            info = AddaOutput.from_path(str(out))
            for pol, field in enumerate(result):
                ref = convert_adda_output_to_far_field(info, grid, pol, illumination.wavenumber)
                gap = np.max(abs(ref - field)) / np.max(abs(ref))
                print(f"Polarization {pol}, maximum difference / peak amplitude {gap:.3g}")
                if not gap < 2e-5:
                    raise ValueError("inconsistent polarization basis")
        log.append(
            {
                "theta": illumination.theta,
                "phi": illumination.phi,
                "seconds": seconds,
                "residual": max(residuals),
                **operator_counts(raw),
            }
        )
        if len(log) == 1 or len(log) % 5 == 0:
            print(f"{len(log)} directions complete", flush=True)
        return result


def projection_grid(order):
    """Minimal quadrature divisible by the D6h actions used in this experiment."""
    if order < 1:
        raise ValueError("the multipole order must be positive")
    return 2 * (order // 2 + 1), 12 * (order // 6 + 1)


def estimate(order):
    """Storage of individual dense arrays in the pinned complex128 transform."""
    nt, nphi = projection_grid(order)
    n = 2 * order * (order + 2)
    return {
        "nt": nt,
        "nphi": nphi,
        "incidences": nt * nphi // 24,
        "modes": n,
        "T_bytes": 16 * n * n,
        "one_transform_bytes": 16 * n * 2 * nt * nphi,
    }


def sample_indices(size, count):
    """One midpoint in each of count equal strata of the ordered input nodes."""
    if not 1 <= count <= size:
        raise ValueError(f"sample count must lie within 1..{size}")
    return ((2 * np.arange(count) + 1) * size) // (2 * count)


def count_products(args, nt, nphi, shape, check, out):
    """Probe the same GL rays as the full transform, keeping both polarizations."""
    from types import SimpleNamespace

    from addatmatrix.spatial import GaussLegendreGrid
    from addatmatrix.t_matrix import _get_phi_shift

    shift = _get_phi_shift(nphi, 6)
    beams = GaussLegendreGrid(
        nphi // 12, nt, upper_theta_limit=np.pi / 2, upper_phi_limit=np.pi / 6, phi_shift=shift
    )
    outgoing = GaussLegendreGrid(nphi, nt, phi_shift=shift)
    it, ip = [sample_indices(n, count) for n, count in zip(beams.T.shape, shape)]
    rows = []
    with out.open("x") as stream:
        for i in it:
            for j in ip:
                beam = SimpleNamespace(
                    theta=beams.T[i, j], phi=beams.P[i, j], wavenumber=math.tau / WAVE
                )
                fields(beam, outgoing, args=args, log=rows, check=check)
                stream.write(json.dumps(rows[-1]) + "\n")
                stream.flush()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ka", required=True, type=int)
    parser.add_argument("--L", required=True, type=int)
    parser.add_argument("--binary", type=Path)
    parser.add_argument(
        "--estimate-only", action="store_true", help="print counts and array sizes without running ADDA"
    )
    parser.add_argument(
        "--check-field", action="store_true", help="compare first incidence with dipoles"
    )
    parser.add_argument(
        "--operator-grid",
        nargs=2,
        type=int,
        metavar=("ROWS", "COLUMNS"),
        help="count products on a subset of the D6h input grid without building T",
    )
    parser.add_argument("--out", type=Path)
    opt = parser.parse_args()
    if opt.L < 1 or opt.ka < 1:
        parser.error("provide positive ka and positive L")
    sizes = estimate(opt.L)
    if opt.estimate_only:
        print(json.dumps(sizes, indent=2))
        return
    if not opt.binary or not opt.binary.is_file() or opt.out is None:
        parser.error("provide an ADDA-CUDA binary (--binary) and a new directory (--out)")
    nt, nphi, n = sizes["nt"], sizes["nphi"], sizes["modes"]
    if opt.operator_grid and not (
        1 <= opt.operator_grid[0] <= nt // 2 and 1 <= opt.operator_grid[1] <= nphi // 12
    ):
        parser.error(f"operator grid must fit the {nt // 2} by {nphi // 12} independent directions")
    print(f"{nt * nphi // 24} directions, dense matrix alone {16 * n * n / 2**30:.3g} GiB", flush=True)
    from addatmatrix import far_field
    from addatmatrix.t_matrix import t_matrix_gauss_legendre_theta_phi_refl as project

    opt.out.mkdir(exist_ok=False, parents=True)
    geo = opt.out / "column.dat"
    data = voxelize(geo, opt.ka, 20)
    k = math.tau / WAVE
    args = [
        str(opt.binary.resolve()),
        "-shape",
        "read",
        str(geo.resolve()),
        "-lambda",
        str(WAVE),
        "-eq_rad",
        str(opt.ka / k),
        "-m",
        "1.3116",
        "0",
        "-sym",
        "no",
        "-iter",
        "bcgs2",
        "-eps",
        "5",
        "-recalc_resid",
        "-maxiter",
        "5000",
        "-reliable_resid",
    ]
    if opt.operator_grid:
        rows = count_products(
            args, nt, nphi, opt.operator_grid, opt.check_field, opt.out / "products.jsonl"
        )
        print(
            f"{len(rows)} incidences, {np.mean([r['matvecs'] for r in rows]):.2f} products per incidence"
        )
        return
    log = []
    # Only replace the per-direction field provider. The grid, reflections,
    # rotations and both spherical transforms belong to addatmatrix.
    with patch.object(far_field, "get_far_fields_from_adda", fields):
        start = time.perf_counter()
        matrix = project(
            nphi,
            nt,
            k,
            opt.L,
            6,
            use_theta_reflection=True,
            use_phi_reflection=True,
            show_progress=False,
            n_processes=1,
            args=args,
            log=log,
            check=opt.check_field,
        )
        before_save = time.perf_counter()
        np.save(opt.out / "T.npy", matrix)
        wall = time.perf_counter() - start
    if matrix.shape != (n, n) or not np.isfinite(matrix).all() or len(log) != nt * nphi // 24:
        raise ValueError("incomplete ADDA T-matrix")
    power = np.linalg.norm(matrix) ** 2
    data.update(
        ka=opt.ka,
        lin=opt.L,
        nt=nt,
        nphi=nphi,
        n=len(log),
        cmd=args,
        wall_s=wall,
        solver_s=sum(a["seconds"] for a in log),
        write_s=wall - (before_save - start),
        residual=max(a["residual"] for a in log),
        energy=abs(power + np.trace(matrix).real) / power,
        csca=power * WAVE**2 / math.tau,
        matvecs_total=sum(a["matvecs"] for a in log),
        matvecs_per_incidence=sum(a["matvecs"] for a in log) / len(log),
        directions=log,
        check_field=opt.check_field,
    )
    (opt.out / "run.json").write_text(json.dumps(data, indent=2) + "\n")
    print(f"T-matrix written in {wall:.3f} s, maximum residual {data['residual']:.3g}")


if __name__ == "__main__":
    main()
