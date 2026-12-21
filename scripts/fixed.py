"""Plane-wave diffraction at a fixed orientation directly from Maxwell traces.

Use --incident BETA PHI to set the incident direction in the particle frame
and --roll PSI to rotate the scattering plane around it. Angles in degrees.
The returned Jones matrices map the two input polarizations to the parallel
and perpendicular electric far-field components, in microns. No T matrix.
"""

import argparse
import os
from pathlib import Path
import subprocess
import tempfile
import time
import warnings

import numpy as np

from .audit_surface import Traces
from .cases import ASPECT, THETA, WAVE
from .direct_so3 import mueller
from .prism import ROOT, PRESETS, parameters, write_json, build_if_needed


def evaluate(src, angles):
    """Use a right-handed polarization frame for both propagation directions."""
    a, b = src.e
    d = src.d[0]
    t = np.deg2rad(angles)[:, None]
    outgoing = np.cos(t) * d + np.sin(t) * a
    parallel = np.cos(t) * a - np.sin(t) * d
    onto = np.stack((parallel, np.broadcast_to(b, parallel.shape)), axis=1)
    j = (src.wave / (2 * np.pi)) * (onto @ src.far(outgoing))
    return dict(theta_deg=angles, direction=outgoing, basis=onto, jones=j, mueller=mueller(j))


def support(points, ka, aspect):
    """Largest signed distance to one of the eight supporting planes (in 1/k0)."""
    width = ka * (8 * np.pi / (3 * np.sqrt(3) * aspect)) ** (1 / 3)
    x, y, z = np.abs(points.T)
    side = np.maximum(y, 0.5 * (np.sqrt(3) * x + y))
    return np.maximum(side - 0.5 * width, z - 0.5 * aspect * width)


def fields(src, xyz_um):
    """Total electric and scaled magnetic fields, away from the boundary.

    Direct potential quadrature has no near-interface correction. The
    additional null-field residual is a diagnostic at each requested point.
    """
    r = xyz_um * (2 * np.pi / src.wave)
    depth = support(r, src.meta["ka"], src.meta["aspect"])
    if np.any(np.abs(depth) < 1e-11 * max(1.0, src.meta["ka"])):
        raise ValueError("the field formula excludes points on the interface")
    if np.any(np.abs(depth) < 2 * src.meta["step"]):
        warnings.warn(
            "Near-interface quadrature may be inaccurate. Refine the grid and check residuals."
        )
    inside = depth < 0
    inc = src.incident(r)
    plus = src.potentials(r, 1.0, batch=4)
    minus = src.potentials(r, src.m, batch=4)
    result = dict(xyz_um=xyz_um, inside=inside)
    for name, f0, out, interior in zip(("E", "h"), inc, plus, minus):
        result[name] = np.where(inside[:, None, None], -interior, f0 + out)
        null = np.where(inside[:, None, None], f0 + out, interior)
        result["null_" + name] = np.linalg.norm(null, axis=1)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ka", type=float, required=True)
    parser.add_argument("--aspect", type=float, default=ASPECT)
    parser.add_argument("--index", type=float, default=1.3116)
    parser.add_argument("--wavelength", type=float, default=WAVE)
    parser.add_argument("--preset", choices=list(PRESETS), default="fast")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--incident", type=float, nargs=2, metavar=("BETA", "PHI"), default=[0.0, 0.0])
    parser.add_argument("--roll", type=float, default=0.0, help="scattering plane azimuth in degrees")
    parser.add_argument("--angles", type=float, nargs="+", help="scattering angles, default 0:0.1:180")
    parser.add_argument("--points", type=Path, help="CSV without header, x,y,z in microns, off-surface")
    parser.add_argument("--threads", "-j", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--out", "-o", type=Path, required=True)
    parser.add_argument("--paired-assembly", action="store_true", help="fast GPU matrix assembly")
    parser.add_argument("--fp64", action="store_true")
    for field, dtype in (("step", float), ("edge", float), ("near", float), ("margin", int)):
        parser.add_argument("--" + field, type=dtype)
    args = parser.parse_args()
    angles = np.asarray(args.angles) if args.angles else THETA
    positive = [args.ka, args.aspect, args.index, args.wavelength, args.threads]
    if not np.all(np.isfinite([*positive, *args.incident, args.roll])) or min(positive) <= 0:
        parser.error("positive finite size, aspect, wavelength, index and thread count required")
    if not 0 <= args.incident[0] <= 180 or not np.all((0 <= angles) & (angles <= 180)):
        parser.error("polar angles must lie between 0 and 180 degrees")
    if args.paired_assembly and (args.fp64 or args.device != "cuda"):
        parser.error("--paired-assembly requires FP32 on CUDA")
    if args.out.exists():
        parser.error("choose a new output directory")
    if args.points:
        xyz = np.loadtxt(args.points, delimiter=",", ndmin=2)
        if xyz.shape[1] != 3 or not xyz.size or not np.isfinite(xyz).all():
            parser.error("points must be finite x,y,z triples")
    p = parameters(args.ka, args.aspect, args.index, args.preset)
    for k in ("step", "edge", "near", "margin"):
        if getattr(args, k) is not None:
            p[k] = getattr(args, k)
    if not np.isfinite([p["step"], p["near"], p["edge"]]).all():
        parser.error("finite grid parameters required")
    binary = ROOT / "build" / ("fixed" if args.device == "cpu" else "fixed_cuda")
    build_if_needed(binary, "gauss")
    params = [
        args.ka,
        args.index,
        args.aspect,
        args.wavelength,
        p["step"],
        p["edge"],
        p["near"],
        p["margin"],
        *args.incident,
        args.roll,
        args.threads,
        64 if args.fp64 else 32,
        int(args.paired_assembly),
    ]
    n = str(args.threads)
    env = dict(os.environ, OPENBLAS_NUM_THREADS=n, MKL_NUM_THREADS=n, OMP_NUM_THREADS=n)
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="prism-fixed-") as work:
        subprocess.run([binary, *map(str, params), work], env=env, check=True)
        a = Traces(Path(work))
    result = evaluate(a, angles)
    if args.points:
        result.update(fields(a, xyz))
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ArithmeticError("nonfinite plane-wave response")
    # Optical theorem, with outgoing field E ~ exp(ik0 r) J / r.
    forward = evaluate(a, np.array([0.0]))["jones"][0]
    ext = 2 * a.wave * forward.diagonal().imag
    info = dict(
        a.meta,
        incident_deg=args.incident,
        roll_deg=args.roll,
        incident=a.d[0].tolist(),
        polarization=a.e.tolist(),
        cext_um2=ext.tolist(),
        samples=len(angles),
    )
    if args.points:
        info.update(
            target_count=len(xyz),
            max_null_E=float(result["null_E"].max()),
            max_null_h=float(result["null_h"].max()),
        )
    args.out.mkdir(parents=True)
    np.savez_compressed(args.out / "fields.npz", **result)
    header = ",".join(["theta_deg", *(f"M{i + 1}{j + 1}" for i in range(4) for j in range(4))])
    data = np.column_stack((angles, result["mueller"].reshape(-1, 16)))
    np.savetxt(args.out / "mueller.csv", data, delimiter=",", header=header, comments="")
    info["wall_s"] = time.perf_counter() - start
    write_json(args.out / "summary.json", info)
    print(f"{info['points']} nodes, {len(angles)} directions, Cext {ext} um², {info['wall_s']:.3f} s")


if __name__ == "__main__":
    main()
