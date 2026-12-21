"""Independent Mie and archived ADDA comparisons, no retained T matrices."""

import argparse
import json
from pathlib import Path
import numpy as np

from . import facets
from .mesh import load_mesh
from .sphere import mie

ADDA = facets.ROOT / "results/greek/adda.npz"
PROFILES = {
    "p0": dict(degree=0, quad=8, reach=1.1),
    "p1": dict(degree=1, quad=8, reach=1.1),
    "p2": dict(degree=2, quad=8, reach=1.1),
    "p2q": dict(degree=2, quad=13, reach=1.45),
    "s1": dict(density=0.75, padding=1.0, quad=5, reach=1.2),
    "s2": dict(density=1.10, padding=1.32, quad=6, reach=1.8),
    "s3": dict(density=1.30, padding=1.72, quad=7, reach=2.2),
    "r1": dict(degree=0, quad=9, reach=1.15, ref=1),
    "r1p1": dict(degree=1, quad=10, reach=1.15, ref=1),
}


def errors(result, reference):
    y = result.matrix
    d = 100 * abs(y - reference) / reference[:, :1, :1]
    t, i, j = map(int, np.unravel_index(d.argmax(), d.shape))
    m = reference[-1]
    return dict(
        max_percent=float(d[t, i, j]),
        element=f"M{i + 1}{j + 1}",
        angle_deg=float(result.theta[t]),
        m11_max_percent=float(d[:, 0, 0].max()),
        m11_back_percent=float(100 * (y[-1, 0, 0] / m[0, 0] - 1)),
        ldr_reference=float((m[0, 0] - m[1, 1]) / (m[0, 0] + m[1, 1])),
        per_element_percent=d.max(axis=0).tolist(),
    )


def check_greek(ka, profile, **settings):
    with np.load(ADDA) as data:
        i = np.flatnonzero(data["ka"] == ka)
        if len(i) != 1:
            raise ValueError(f"ADDA available for {data['ka']}")
        ref = data["mueller_um2_per_sr"][i[0]]
        theta = data["theta_deg"]
    options = PROFILES[profile].copy()
    mesh = load_mesh("greek", ka, ref=options.pop("ref", 0))
    result = facets.solve(
        mesh, index=1.6, loss=0.002, wavelength=1.064, theta=theta, **settings, **options
    )
    result.report.update(ka=ka, profile=profile, adda=errors(result, ref))
    return result


def check_sphere(ka=1.0, ref=1, **settings):
    mesh = load_mesh("sphere", ka, ref=ref)
    index = 1.5 + 0.01j
    wave = 0.532
    result = facets.solve(
        mesh, index=index.real, loss=index.imag, wavelength=wave, degree=2, **settings
    )
    csca, cext, m = mie(ka, index, wave, result.theta)
    result.report.update(
        ka=ka,
        mie=dict(
            errors(result, m),
            csca_reference=float(csca),
            cext_reference=float(cext),
            csca_percent=100 * (result.report["csca"] / csca - 1),
            cext_percent=100 * (result.report["cext"] / cext - 1),
        ),
    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shape", choices=("greek", "sphere"), required=True)
    p.add_argument("--ka", type=float, nargs="+")
    p.add_argument("--profile", choices=list(PROFILES), nargs="+", default=["p1", "p2"])
    p.add_argument("--ref", type=int, nargs="+", default=[0, 1])
    p.add_argument("--angles", type=int, default=1801)
    p.add_argument("--threads", "-j", type=int, default=2)
    p.add_argument("--check", type=int, default=16)
    p.add_argument("--fp64", action="store_true")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--out", type=Path)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    settings = dict(
        threads=args.threads, device=args.device, bits=64 if args.fp64 else 32, check=args.check
    )
    if args.shape == "greek":
        cases = [(x, profile) for x in args.ka or [1.1, 3.03, 5.23] for profile in args.profile]
    else:
        cases = [(x, ref) for x in args.ka or [1.0] for ref in args.ref]
        if args.angles < 2:
            p.error("need at least two scattering angles")
        settings["theta"] = np.linspace(0, 180, args.angles)
    for x, grid in cases:
        tag = f"{args.shape}_{x:g}_{grid}_{args.device}_{settings['bits']}"
        if args.out:
            folder = args.out / tag
            if (folder / "summary.json").exists() and args.resume:
                continue
            if folder.exists() and any(folder.iterdir()):
                p.error(f"choose a new output directory, {folder} exists")
        print(tag, flush=True)
        result = (
            check_greek(x, grid, **settings)
            if args.shape == "greek"
            else check_sphere(x, grid, **settings)
        )
        if args.out:
            facets.save(result, folder, csv=False)
        stats = result.report
        key = "adda" if args.shape == "greek" else "mie"
        print(
            json.dumps(
                {
                    k: stats[k]
                    for k in (
                        "ka",
                        "points",
                        "csca",
                        "cext",
                        "reciprocity",
                        "residual_max",
                        "wall_s",
                        "ldr",
                    )
                }
                | {k: v for k, v in stats[key].items() if k != "per_element_percent"},
                allow_nan=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
