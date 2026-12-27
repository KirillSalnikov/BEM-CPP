"""Reproduce the ADDA side of the fixed D6h column timing comparison.

Run as python3 -m scripts.benchmark_adda_fixed --help. The geometry is a
cell-centre rasterization in the *particle* frame, not ADDA's solid prism.
"""

import argparse
import json
import math
import re
import shlex
import subprocess
import time
from pathlib import Path

import numpy as np

from .cases import ASPECT, WAVE
from .prism import column_width


MU = 0.8


def voxelize(filename, ka, dpl):
    """Write ADDA's three-column geometry, centred and ordered z, y, x."""
    if not (math.isfinite(ka) and math.isfinite(dpl) and ka > 0 and dpl > 0):
        raise ValueError("ka and dpl must be finite and positive")
    width = column_width(ka, ASPECT, MU) * dpl / math.tau
    height = width * ASPECT
    nx, ny, nz = (round(a) for a in (2 * width / math.sqrt(3), width, height))
    if min(nx, ny, nz) < 2:
        raise ValueError("too few dipoles to represent the column")
    x = np.abs(np.arange(nx) - (nx - 1) / 2)
    y = np.abs(np.arange(ny) - (ny - 1) / 2)[:, None]
    rho = np.maximum(2 * y, math.sqrt(3) * x + y) / width
    # At rho=0 the material ends at the hollow tip. At rho=1 it
    # reaches the outer rim. Mirror the two pits across z=0.
    half_length = 0.5 * height * (1 - MU + MU * rho)
    count = 0
    with Path(filename).open("w", encoding="ascii") as f:
        for iz in range(nz):
            iy, ix = np.nonzero((rho <= 1) & (abs(iz - (nz - 1) / 2) <= half_length))
            count += len(ix)
            f.writelines(f"{i} {j} {iz}\n" for i, j in zip(ix.tolist(), iy.tolist()))
    if not count:
        raise ValueError("no dipoles in the particle")
    # -eq_rad scales this discrete volume to the requested material volume.
    return dict(dipoles=count, dpl_actual=(6 * math.pi**2 * count) ** (1 / 3) / ka)


def prepare(directory, ka, dpl, ntheta=181, solver="bcgs2", eps=5):
    if ntheta < 2:
        raise ValueError("at least two scattering angles required")
    directory = Path(directory)
    directory.mkdir(exist_ok=True, parents=True)
    geometry = directory / "column.dat"
    grid = directory / "grid.dat"
    info = voxelize(geometry, ka, dpl)
    with grid.open("w", encoding="ascii") as stream:
        stream.write(f"global_type=pairs\nN={ntheta}\npairs=\n")
        for t in np.linspace(0, 180, ntheta):
            stream.write(f"{t:.12g} 0\n")
    beta, phi = map(math.radians, (60, 15))
    d = (math.sin(beta) * math.cos(phi), math.sin(beta) * math.sin(phi), math.cos(beta))
    # phi_scat = 0 selects d cos(theta) + e_beta sin(theta).
    # Using -ntheta alone also includes the other half of the circle.
    args = [
        "-shape", "read", str(geometry), "-lambda", str(WAVE),
        "-eq_rad", str(ka * WAVE / math.tau), "-m", "1.3116", "0",
        "-prop", *map(str, d), "-sym", "no", "-iter", solver, "-eps", str(eps),
        "-recalc_resid", "-store_scat_grid", "-scat_grid_inp", str(grid),
        "-scat_matr", "muel", "-dir", str(directory / "out"),
    ]
    return info, args


def mueller_grid(path, ntheta):
    """ADDA's scattering grid in BEM's I,Q,U,V convention and µm²/sr."""
    data = np.loadtxt(path, skiprows=1, ndmin=2)
    if (data.shape != (ntheta, 18) or not np.isfinite(data).all()
            or not np.all(data[:, 1] == 0) or not np.all(data[:, 2] > 0)
            or not np.allclose(data[:, 0], np.linspace(0, 180, ntheta), rtol=0, atol=0.0051)):
        raise ValueError("unexpected ADDA directions or Mueller elements")
    # ADDA uses k_sca × k_inc for perpendicular. Our right-handed basis
    # uses its negative, on both input and output. This flips U and V.
    signs = np.array([1., 1., -1., -1.])
    return data[:, 2:].reshape(-1, 4, 4) * np.outer(signs, signs) * (WAVE / math.tau) ** 2


def compare(bem, adda):
    """Return relative differences in percent for a fixed scattering plane."""
    if (bem.shape != adda.shape or bem.ndim != 3 or bem.shape[1:] != (4, 4)
            or bem.shape[0] < 3 or not (np.isfinite(bem).all() and np.isfinite(adda).all())
            or not (bem[:, 0, 0] > 0).all()):
        raise ValueError("expected finite corresponding Mueller grids with positive BEM M11")
    diff = np.abs(adda - bem)
    intensity = bem[:, 0, 0]
    theta = np.linspace(0, np.pi, len(bem))
    weight = np.sin(theta)
    weight[[0, -1]] = 0
    rel = 100 * diff / intensity[:, None, None]
    return dict(
        m11_forward_pct=rel[0, 0, 0],
        m11_back_pct=rel[-1, 0, 0],
        m11_slice_pct=100 * (weight @ diff[:, 0, 0]) / (weight @ intensity),
        median_pct=np.median(rel.max(axis=(1, 2))),
        max_pct=rel.max(),
    )


def reference(folder, ka, ntheta):
    """Refuse comparisons that differ in material, volume, hollows or plane."""
    meta = json.loads((folder / "summary.json").read_text())
    expected = dict(task="fixed", shape="sciice-column", ka=ka, aspect=ASPECT, index=1.3116,
                    loss=0., wavelength_um=WAVE, incident_deg=[60, 15, 0], cavity_mu=MU,
                    theta_count=ntheta)
    for k, v in expected.items():
        if meta.get(k) != v:
            raise ValueError(f"BEM {k} must be {v}, got {meta.get(k)}")
    with np.load(folder / "mueller.npz", allow_pickle=False) as data:
        if not np.allclose(data["theta_deg"], np.linspace(0, 180, ntheta), rtol=0, atol=1e-10):
            raise ValueError("unexpected BEM scattering angles")
        return data["mueller_um2_per_sr"]


def operator_counts(raw):
    """ADDA counts products for both polarizations, including residual checks."""

    def count(label):
        matches = re.findall(rf"^Total number of {label}:\s*(\d+)\s*$", raw, re.MULTILINE)
        if len(matches) != 1 or int(matches[0]) < 1:
            raise ValueError(f"missing or ambiguous ADDA count for {label}")
        return int(matches[0])

    return {"iterations": count("iterations"), "matvecs": count("matrix-vector products")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ka", required=True, type=float)
    parser.add_argument("--dpl", default=20, type=float)
    parser.add_argument("--ntheta", default=181, type=int)
    parser.add_argument("--solver", default="bcgs2")
    parser.add_argument("--eps", default=5, type=float)
    parser.add_argument("--adda", default="adda_single_slice")
    parser.add_argument("--maxiter", type=int, default=5000, help="ADDA iteration limit per polarization")
    parser.add_argument("--precon", help="optional ADDA-CUDA preconditioner, e.g. lanier_full")
    parser.add_argument("--reliable", action="store_true", help="also pass -reliable_resid")
    parser.add_argument("--compare", type=Path, help="directory of a matching ./bem solve --task fixed")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("-o", type=Path, required=True)
    a = parser.parse_args()
    if a.maxiter < 1:
        parser.error("--maxiter must be positive")
    if a.ntheta < 3 or not (math.isfinite(a.eps) and a.eps > 0):
        parser.error("--ntheta must be at least 3 and --eps must be positive")
    ref = reference(a.compare, a.ka, a.ntheta) if a.compare else None
    a.o.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    info, args = prepare(a.o, a.ka, a.dpl, a.ntheta, a.solver, a.eps)
    info["prepare_s"] = time.perf_counter() - start
    cmd = [a.adda, *args, "-maxiter", str(a.maxiter)]
    if a.precon:
        cmd += ["-precon", a.precon]
    if a.reliable:
        cmd += ["-reliable_resid"]
    info.update(ka=a.ka, ntheta=a.ntheta, command=cmd)
    print(shlex.join(cmd), flush=True)
    if not a.prepare_only:
        start = time.perf_counter()
        subprocess.run(cmd, check=True)
        info["wall_s"] = time.perf_counter() - start
        out = a.o / "out"
        prefix = "Final (recalculated) residual norm:"
        raw = (out / "log").read_text()
        norms = [float(t[len(prefix):]) for t in raw.splitlines()
                 if t.startswith(prefix)]
        if len(norms) != 2 or not all(0 <= v <= 10 ** -a.eps for v in norms):
            raise RuntimeError(f"unconfirmed physical residuals for both polarizations: {norms}")
        info["residuals"] = norms
        info.update(operator_counts(raw))
        matrix = mueller_grid(out / "mueller_scatgrid", a.ntheta)
        np.savez_compressed(a.o / "mueller.npz", theta_deg=np.linspace(0, 180, a.ntheta),
                            mueller_um2_per_sr=matrix)
        if ref is not None:
            info["vs_bem"] = compare(ref, matrix)
    (a.o / "measurement.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
