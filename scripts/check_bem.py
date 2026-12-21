"""Reproduce the five BEM-CPP GitHub reference comparisons on the same angles."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from .cases import THETA, ROW, COL
from .mean_surface import mean, error

ROOT = Path(__file__).resolve().parents[1]
BEM_VERSION = "09e575eb5a38fc55bd00bfb55b738a812b869f54"
BEM_DIR = Path("data/external/scice_2025/BEM_extension_20261109")


def read_bem(bem_root, x):
    original = bem_root / BEM_DIR / f"BEM_ka{x}_Mueller.npz"
    with np.load(original) as f:
        if (
            float(f["ka"]) != x
            or float(f["ri"]) != 1.3116
            or not np.isclose(float(f["D_vertices_over_H"]), 0.7)
            or float(f["wavelength_um"]) != 0.532
            or bool(f["interpolated"])
            or not np.allclose(f["theta_deg"], THETA)
        ):
            raise ValueError(f"mismatched BEM table: {original}")
        ref = f["mueller_um2_per_sr"][:, ROW, COL]
        return ref, dict(
            bem_ref=int(f["ref"]),
            bem_L=int(f["T_order"]),
            sha256=hashlib.sha256(original.read_bytes()).hexdigest(),
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bem", type=Path)
    cli.add_argument("--work", type=Path, default=Path(".work/check_bem"))
    cli.add_argument("--threads", type=int, default=1)
    cli.add_argument("--step", type=float, default=1.65)
    cli.add_argument("--out", type=Path, default=Path("results/surface/bem.json"))
    args = cli.parse_args()
    version = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=args.bem, text=True).strip()
    if version != BEM_VERSION:
        print("BEM commit differs from original comparison", version, flush=True)
    records = []
    for x in (20, 25, 30, 35, 40):
        ref, source = read_bem(args.bem, x)
        args.work.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=args.work, prefix=f"k{x}-") as temp:
            folder = Path(temp)
            cmd = [
                ROOT / "build/prism",
                "--ka",
                str(x),
                "--step",
                str(args.step),
                "--edge",
                "8",
                "--near",
                "11",
                "--margin",
                "12",
                "--threads",
                str(args.threads),
                "--reciprocal",
                "--lmax",
                str(source["bem_L"]),
                "--out",
                folder,
            ]
            with (folder / "solver.log").open("w") as stream:
                subprocess.run(cmd, stdout=stream, check=True)
            a, summary = mean(folder, threads=args.threads)
            surf = json.loads((folder / "surface.json").read_text())
        delta = error(a, ref)
        records.append(
            dict(
                ka=x,
                **source,
                points=surf["points"],
                calculation=summary,
                surface_seconds=surf["total_s"],
                difference=delta,
            )
        )
        print(
            x,
            "max six, M11(180), LDR %",
            *(round(100 * delta[k], 6) for k in ["max_over_m11", "m11_180_rel", "ldr_rel"]),
            flush=True,
        )
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(
        json.dumps(dict(commit=version, step=args.step, cases=records), indent=2, allow_nan=False)
        + "\n"
    )


if __name__ == "__main__":
    main()
