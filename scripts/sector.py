"""Measure convergence on selected sectors of the accelerated GitHub IITM.

The CPU implementation used for cross-checks is in scripts/order_study.py.
The CUDA environment follows experiments/radial_series/compare.py.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import tempfile

import numpy as np
from .blocks import block_cavity, block_error, load
from .cases import ASPECT


def selected(left, right, levels=(1, 10, 30, 60, 80, 90, 100, 110, 115)):
    """Rows for each requested degree, and the most discrepant row per degree."""
    u, ell, mm, a = load(left)
    v, _, _, b = load(right, expected_mu=block_cavity(left))
    if u != v:
        raise ValueError(f"{u} != {v}")
    n = min(len(a), len(b))
    result = []
    for l in levels:
        which = np.flatnonzero(ell[:n] == l)
        if not len(which):
            continue
        x = a[which, :n]
        y = b[which, :n]
        z = abs(x - y) ** 2
        j = z.sum(axis=1).argmax()
        far = np.argmax(z[j])
        i = which[j]

        def pair(c):
            return [float(c.real), float(c.imag)]

        result.append(
            dict(
                l=int(l),
                count=int(len(which)),
                azimuth=int(mm[i]),
                pol=int((l + mm[i] + u[4]) % 2),
                reference_norm=float(np.linalg.norm(y)),
                relative=float(np.linalg.norm(x - y) / np.linalg.norm(y)),
                peak_input_l=int(ell[far]),
                peak_input_m=int(mm[far]),
                peak_left=pair(x[j, far]),
                peak_right=pair(y[j, far]),
            )
        )
    return result


def gpu_environment(threads, nr, tol):
    if not 0 <= tol <= 0.01:
        raise ValueError("use an IITM layer tolerance between 0 and 0.01")
    env = {k: v for k, v in os.environ.items() if not k.startswith("IITM_")}
    env.update(
        OMP_NUM_THREADS=str(threads),
        OPENBLAS_NUM_THREADS=str(threads),
        OMP_WAIT_POLICY="PASSIVE",
        IITM_FAST_LAYERS="1",
        IITM_PHASE_FIT="0",
        IITM_CONTACT_MIX="0.0",
        IITM_LAYER_RULE="radial",
        IITM_CHECKPOINT_EVERY=str(nr),
        IITM_RADIAL_SERIES=str(tol),
        IITM_RADIAL_METHOD="spectral",
        IITM_RADIAL_LOG="1",
        IITM_CUDA_CHART="1",
        IITM_CHART_ID_INNER="1",
        IITM_CHART_ID="1e-07",
        IITM_CHART_CONCENTRATION="1e-06",
        IITM_CHART_LOG="1",
        IITM_CHART_GROWTH="1",
        IITM_CHART_REQUIRED="1",
        IITM_CUDA_TF32_PRODUCTS="0",
        IITM_RADIAL_NOPIVOT="1",
        IITM_UNSPLIT_ORTHO="8",
    )
    if tol == 0:
        # Full projectors and ordinary layer LU, preserving the physical
        # discretization and the same CUDA code for the angular integrals.
        env.update(
            IITM_RADIAL_METHOD="neumann",
            IITM_CHART_ID_INNER="0",
            IITM_CHART_ID="0",
            IITM_CHART_CONCENTRATION="0",
            IITM_CHART_GROWTH="0",
            IITM_RADIAL_NOPIVOT="0",
            IITM_UNSPLIT_ORTHO="0",
        )
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("iitm", type=Path)
    parser.add_argument("surface", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--cuda", action="store_true", help="compute missing blocks on CUDA")
    parser.add_argument("--ka", type=float, default=80.0)
    parser.add_argument("--sector", type=int, choices=range(4), default=0)
    parser.add_argument("--parity", type=int, choices=(0, 1), default=0)
    parser.add_argument(
        "--grid", action="append", nargs=3, type=int, required=True, metavar=("L", "NR", "NT")
    )
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--tol", type=float, default=0.001)
    args = parser.parse_args()
    args.work.mkdir(exist_ok=True, parents=True)
    label = f"s{args.sector}p{args.parity}"
    name = label + ".bin"
    params, _, _, _ = load(args.surface / name)
    if params != (args.ka, complex(1.3116), ASPECT, args.sector, args.parity):
        raise ValueError("unexpected material, size or sector")
    for l, nr, nt in args.grid:
        prefix = f"k{args.ka:g}_{label}_L{l}_r{nr}_t{nt}_dispersion"
        dest = args.work / prefix
        dest.mkdir(exist_ok=True, parents=True)
        timing = dest / "cost.json"
        with tempfile.TemporaryDirectory(dir=args.work, prefix="sector-") as tmp:
            # Never remove an existing block supplied by the caller.
            source = dest if (dest / name).is_file() else Path(tmp)
            if not (dest / name).is_file() and args.cuda:
                env = gpu_environment(args.threads, nr, args.tol)
                cmd = [
                    args.iitm / "build/iitm_hex_cuda",
                    str(args.ka),
                    "1.3116",
                    str(ASPECT),
                    str(l),
                    str(nr),
                    str(nt),
                    str(args.sector),
                    str(args.parity),
                    "cuda",
                    source,
                    str(nr),
                    "dispersion",
                ]
                print(prefix, "start", flush=True)
                t0 = time.perf_counter()
                with (dest / "cli.log").open("w") as stream:
                    subprocess.run(cmd, check=True, env=env, stdout=stream, stderr=subprocess.STDOUT)
                timing.write_text(
                    json.dumps(
                        dict(elapsed_s=time.perf_counter() - t0, threads=args.threads, tol=args.tol),
                        indent=2,
                    )
                    + "\n"
                )
            info = block_error(args.surface / name, source / name)
            result = dict(
                ka=args.ka,
                sector=label,
                grid=[l, nr, nt],
                rule="dispersion",
                source=str(args.surface),
                **info,
                rows=selected(args.surface / name, source / name),
            )
            if timing.is_file():
                result.update(json.loads(timing.read_text()))
            (args.work / (prefix + ".json")).write_text(
                json.dumps(result, indent=2, allow_nan=False) + "\n"
            )
            print(
                prefix, "Frobenius %", 100 * info["common_error"], 100 * info["full_error"], flush=True
            )


if __name__ == "__main__":
    main()
