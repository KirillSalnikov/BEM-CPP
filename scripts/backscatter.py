"""Independent backscatter integral over plane-wave directions.

This path forms neither a T matrix nor spherical waves. The rotation
about the beam is averaged in closed form. The output is a small JSON.
"""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from .cases import ASPECT, WAVE, ldr
from .prism import ROOT, PRESETS, parameters, write_json
from .facets import available, GIB


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ka", type=float, required=True)
    parser.add_argument("--aspect", type=float, default=ASPECT)
    parser.add_argument("--cavity-mu", type=float, default=0.0)
    parser.add_argument("--index", type=float, default=1.3116)
    parser.add_argument("--wavelength", type=float, default=WAVE)
    parser.add_argument("--preset", choices=list(PRESETS), default="fast")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--polar", type=int, help="positive Gauss nodes in cos(beta)")
    grid = parser.add_mutually_exclusive_group()
    grid.add_argument("--azimuth", type=int, help="midpoints in a 30-degree wedge")
    grid.add_argument(
        "--azimuth-tail",
        type=float,
        default=0.0,
        help="adapt the azimuth grid per polar ring by a bound on each exponential alias",
    )
    parser.add_argument("--paired-assembly", action="store_true", help="paired CUDA assembly")
    parser.add_argument("--gpu-weights", action="store_true", help="GPU near quadrature")
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--threads", "-j", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--out", "-o", type=Path)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--memory-gib", type=float)
    parser.add_argument("--reference", type=Path, help="Mueller CSV to compare at 180 degrees")
    for field, dtype in (("step", float), ("edge", float), ("near", float), ("margin", int)):
        parser.add_argument("--" + field, type=dtype)
    args = parser.parse_args(argv)
    if not args.plan and args.out is None:
        parser.error("--out is required for a solve")
    if not args.plan and args.out.exists():
        parser.error(f"choose a new output file, {args.out} exists")
    if (args.paired_assembly or args.gpu_weights) and args.device != "cuda":
        parser.error("GPU assembly requires --device cuda")
    if not 0 <= args.azimuth_tail < 1:
        parser.error("azimuth tail must be in [0,1)")
    if min(args.ka, args.aspect, args.index, args.wavelength) <= 0 or args.index == 1:
        parser.error("positive size, aspect, wavelength and index with nonzero contrast required")
    p = parameters(args.ka, args.aspect, args.index, args.preset, args.cavity_mu)
    for field in ("step", "edge", "near", "margin"):
        if getattr(args, field) is not None:
            p[field] = getattr(args, field)
    nz = args.polar if args.polar is not None else p["lmax"] + 12
    na = args.azimuth if args.azimuth is not None else math.ceil(p["mmax"] / 3) + 6
    name = "backscatter" if args.device == "cpu" or args.plan else "backscatter_cuda"
    path = ROOT / "build" / name
    if not path.is_file():
        subprocess.run(["make", str(path.relative_to(ROOT))], cwd=ROOT, check=True, stdout=sys.stderr)
    args_list = [
        args.ka,
        args.index,
        args.aspect,
        args.wavelength,
        p["step"],
        p["edge"],
        p["near"],
        p["margin"],
        nz,
        na,
        args.batch,
        args.threads,
        args.out,
        args.azimuth_tail,
        int(args.paired_assembly)
        + 2 * int(args.gpu_weights)
        + 4 * int(args.plan and args.device == "cuda"),
        args.cavity_mu,
    ]
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS=str(args.threads),
        MKL_NUM_THREADS=str(args.threads),
        OMP_NUM_THREADS=str(args.threads),
    )
    limits = args_list.copy()
    limits[12] = "--plan-json"
    sizes = json.loads(subprocess.check_output([path, *map(str, limits)], env=env))
    peak = 1.1 * sizes["array_bytes"] / GIB + 0.16
    free = available()
    budget = (
        args.memory_gib
        if args.memory_gib is not None
        else (0.78 * free / GIB if free is not None else None)
    )
    if free is not None:
        budget = min(free / GIB, budget)
    sizes.update(
        approx_ram_gib=peak, host_budget_gib=budget, gpu_min_gib=sizes["gpu_solver_bytes_min"] / GIB
    )
    if args.plan:
        return dict(
            method="d6h",
            task="backscatter",
            cavity_mu=args.cavity_mu,
            device=args.device,
            polar=nz,
            azimuth=None if args.azimuth_tail else na,
            azimuth_tail=args.azimuth_tail,
            batch=args.batch,
            resources=sizes,
            grid=p,
            paired_assembly=args.paired_assembly,
            gpu_weights=args.gpu_weights,
        )
    if budget is not None and peak > budget:
        raise MemoryError(
            f"backscatter requires approximately {peak:.2f} GiB host RAM, budget {budget:.2f} GiB"
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    subprocess.run([path, *map(str, args_list)], env=env, check=True)
    elapsed = time.perf_counter() - start
    result = json.loads(args.out.read_text())
    result["wall_s"] = elapsed
    result["resources"] = sizes
    if args.reference:
        table = np.loadtxt(args.reference, delimiter=",", skiprows=1)
        if table.shape[1] != 7 or not np.isclose(table[-1, 0], 180.0):
            parser.error("expected a six-element reference ending at 180 degrees")
        result["difference"] = dict(
            m11_rel=float(result["M11"] / table[-1, 1] - 1),
            m22_over_m11=float((result["M22"] - table[-1, 3]) / table[-1, 1]),
            m44_over_m11=float((result["M44"] - table[-1, 6]) / table[-1, 1]),
            ldr_rel=float(result["ldr_180"] / ldr(table[:, 1:]) - 1),
        )
    write_json(args.out, result)
    print(f"{sizes['rays']} incidence directions, both polarizations, {elapsed:.3f} s")


if __name__ == "__main__":
    plan = main()
    if plan:
        print(json.dumps(plan, indent=2))
