"""Compare a higher-order IITM calculation one symmetry block at a time.

The unmodified GitHub GPU solver writes a single complete block to a private
temporary directory. The script compares it with the surface block, saves
only its radiating degree prefix for the SO(3) contraction, and drops the
large block before the next solve. All T data are temporary. Logs, Mueller
tables and the convergence report are small persistent files.
"""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

from .blocks import block_error, load
from .cases import ASPECT, THETA, WAVE, ldr
from .mean_surface import error
from .prism import ROOT, write_json, parameters, build_if_needed
from .sector import selected, gpu_environment


def prefix(source, dest, order):
    """The native format is column-major with a contiguous prefix by degree."""
    _, ell, _, a = load(source)
    if order > ell[-1]:
        raise ValueError(f"{order} exceeds the internal order in {source}")
    keep = int(np.searchsorted(ell, order, side="right"))
    with source.open("rb") as f:
        header = f.readline().split()
        completed = f.readline()
    header[4] = str(order).encode()
    header[-1] = str(keep).encode()
    with dest.open("wb") as f:
        f.write(b" ".join(header) + b"\n" + completed)
        for j in range(0, keep, 64):
            np.ascontiguousarray(a[:keep, j : min(j + 64, keep)].T).tofile(f)


def measure(args, root):
    output = args.output.resolve()
    repo = args.iitm.resolve()
    dest = root / "field"
    dest.mkdir()
    surface = root / "surface"
    label = f"s{args.sector}p{args.parity}" if args.sector is not None else None
    t = time.perf_counter()
    if label is not None:
        # A row study does not need the other seven irreps, a full T matrix
        # or an orientation average on the surface side either.
        exe = ROOT / ("build/prism_cuda" if args.device == "cuda" else "build/prism")
        build_if_needed(exe, "gauss")
        opts = parameters(args.ka, ASPECT, 1.3116, args.preset)
        command = [str(exe), "--reciprocal", "--block", str(2 * args.sector + args.parity)]
        for key, value in opts.items():
            command.extend(["--" + key, str(value)])
    else:
        command = [
            sys.executable,
            str(ROOT / "prism"),
            "--device",
            args.device,
            "--preset",
            args.preset,
        ]
    if args.bem_control:
        from .report import read

        cases, curves = read()
        key = f"bem{args.ka:g}"
        if key not in cases or cases[key]["params"]["L"] != args.contract:
            raise ValueError("specify an archived BEM size and its T order")
        bem = curves[key]
        command += [
            "--step",
            "1.65",
            "--edge",
            "8",
            "--near",
            "11",
            "--margin",
            "12",
            "--lmax",
            str(args.contract),
            "--mmax",
            str(args.contract),
            "--engine",
            "mstm",
        ]
    command.extend(["--ka", str(args.ka), "--threads", str(args.threads), "--out", str(surface)])
    with (output / "surface.log").open("w") as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
    if label is None:
        reference = np.loadtxt(surface / "mueller.csv", delimiter=",", skiprows=1)[:, 1:]
        shutil.copyfile(surface / "mueller.csv", output / "surface.csv")
    shutil.copyfile(surface / "surface.json", output / "surface.json")
    env = gpu_environment(args.threads, args.nr, args.tol)
    if args.device == "cpu":
        env = {k: v for k, v in os.environ.items() if not k.startswith("IITM_")}
        env.update(
            OPENBLAS_NUM_THREADS=str(args.threads),
            OMP_NUM_THREADS=str(args.threads),
            OMP_WAIT_POLICY="PASSIVE",
            IITM_FAST_LAYERS="1",
            IITM_LAYER_RULE="radial",
            IITM_CHECKPOINT_EVERY=str(args.nr),
        )
    data = dict(
        ka=args.ka,
        order=args.order,
        nr=args.nr,
        nt=args.nt,
        contract=args.contract,
        tol=args.tol,
        grid=args.grid,
        device=args.device,
        bem_control=args.bem_control,
        threads=args.threads,
        preset=args.preset,
        blocks=[],
        surface_ldr=ldr(reference) if label is None else None,
    )
    for s in (1, 0, 2, 3):
        for h in range(2):
            key = f"s{s}p{h}"
            if label and label != key:
                continue
            name = key + ".bin"
            with tempfile.TemporaryDirectory(dir=root) as run:
                print(key, "start", flush=True)
                cmd = [
                    repo / f"build/iitm_hex_{args.device}",
                    str(args.ka),
                    "1.3116",
                    str(ASPECT),
                    str(args.order),
                    str(args.nr),
                    str(args.nt),
                    str(s),
                    str(h),
                    args.device,
                    run,
                    str(args.nr),
                    args.grid,
                ]
                stamp = time.perf_counter()
                with (output / (key + ".log")).open("w") as log:
                    subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, check=True)
                seconds = time.perf_counter() - stamp
                file = Path(run) / name
                info = block_error(surface / name, file)
                info.update(
                    solve_s=seconds,
                    multiplicity=2 if s in (1, 2) else 1,
                    rows=selected(surface / name, file),
                    file_bytes=file.stat().st_size,
                )
                data["blocks"].append(info)
                if label is None:
                    prefix(file, dest / name, args.contract)
                if not args.attribute:
                    (surface / name).unlink()
                print(
                    key,
                    "relative common and full error",
                    info["common_error"],
                    info["full_error"],
                    flush=True,
                )
                write_json(output / "comparison.json", data)
    weights = np.array([b["norm_square"] * b["multiplicity"] for b in data["blocks"]])
    for metric in ("full_error", "tail"):
        data[metric] = float(np.sqrt(weights @ [b[metric] ** 2 for b in data["blocks"]] / sum(weights)))
    if not label:
        # Keep the same native averaging code as the accelerated IITM baseline.
        sys.path.insert(0, str(repo / "scripts"))
        from average import average

        diag = {}
        csca = average(dest, WAVE, repo / "build/compact_so3", args.threads, THETA, diag)
        calc = np.loadtxt(dest / "mueller.csv", delimiter=",", skiprows=1)[:, 1:]
        data.update(
            csca=float(csca), iitm_ldr=ldr(calc), difference=error(reference, calc), optics=diag
        )
        if args.bem_control:
            data.update(
                bem_ldr=ldr(bem), iitm_vs_bem=error(calc, bem), surface_vs_bem=error(reference, bem)
            )
        for name in ("mueller.csv", "mueller.npz"):
            shutil.copyfile(dest / name, output / name)
        if args.attribute:
            from .attribution import measure as attribute

            print("attributing signed differences", args.attribute, flush=True)
            info = attribute(surface, dest, output, args.contract, args.attribute, args.threads)
            data["attribution_closure"] = info["closure"]
    data["elapsed_s"] = time.perf_counter() - t
    write_json(output / "comparison.json", data)
    print("Frobenius", data["full_error"], "angular", data.get("difference"), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("iitm", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scratch", type=Path, help="temporary parent directory, e.g. /dev/shm")
    parser.add_argument("--ka", type=float, default=80.0)
    parser.add_argument("--order", type=int, required=True)
    parser.add_argument("--nr", type=int, required=True)
    parser.add_argument("--nt", type=int, required=True)
    parser.add_argument("--contract", type=int, default=119)
    parser.add_argument("--preset", choices=["fast", "standard", "fine"], default="fast")
    parser.add_argument(
        "--tol", type=float, default=0.001, help="0 disables layer series, ID and growth"
    )
    parser.add_argument("--grid", default="dispersion", choices=["dispersion", "midpoint", "fitted"])
    parser.add_argument("--threads", "-j", type=int, default=8)
    parser.add_argument("--sector", type=int, choices=range(4))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument(
        "--bem-control", action="store_true", help="use the grid and order of a stored BEM comparison"
    )
    parser.add_argument("--parity", type=int, choices=(0, 1), default=0)
    parser.add_argument(
        "--attribute",
        type=float,
        nargs="+",
        help="split M11/M22/M44 changes at these angles by T indices",
    )
    args = parser.parse_args()
    if args.device == "cpu":
        args.tol = 0.0
    if args.bem_control and args.sector is not None:
        parser.error("BEM controls require all sectors")
    if not (3 <= args.contract <= args.order):
        parser.error("contract must be between 3 and order")
    if args.attribute and (
        args.sector is not None
        or (
            not args.bem_control
            and args.contract != parameters(args.ka, ASPECT, 1.3116, args.preset)["lmax"]
        )
        or args.contract > 184
    ):
        parser.error("attribution requires all sectors and the same retained order, at most 184")
    args.output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=args.scratch, prefix="prism-order-") as name:
        measure(args, Path(name))


if __name__ == "__main__":
    main()
