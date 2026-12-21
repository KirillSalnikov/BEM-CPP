"""Time the published accelerated IITM and the surface solver on the same GPU.

Each solve gets a new directory. No previous results are reused. The two
file-producing solvers alternate starting order. A third, separate column
measures the surface contraction without writing eight binary T blocks.
"""

import argparse
from contextlib import nullcontext
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np
from .mean_surface import error, ldr
from .blocks import compare
from .sector import selected

ROOT = Path(__file__).resolve().parents[1]


def gpu():
    return subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,name,driver_version,memory.used,utilization.gpu,power.draw,temperature.gpu",
            "--format=csv",
        ],
        text=True,
    ).strip()


def binary_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(folder):
    a = np.loadtxt(folder / "mueller.csv", delimiter=",", skiprows=1)
    if a.shape != (1801, 7) or not np.allclose(a[:, 0], np.arange(1801) * 0.1):
        raise ValueError(f"wrong angular grid in {folder}")
    return a[:, 1:]


def measure(label, k, cycle, where, args, scratch):
    folder = scratch / f"{label}{k}_{cycle}"
    result = execute(label, k, cycle, where, args, folder)
    if not args.keep_t:
        dest = where / folder.name
        dest.mkdir()
        for p in folder.iterdir():
            if p.is_file() and p.suffix in (".log", ".json", ".csv", ".npz"):
                shutil.copyfile(p, dest / p.name)
    return result


def execute(label, k, cycle, where, args, folder):
    order = {80: 147, 100: 184}.get(k, args.order)
    if label == "iitm":
        command = [
            sys.executable,
            "-m",
            "scripts.iitm_fast",
            str(args.iitm),
            str(folder),
            "--keep-t",  # private until the first pair has been compared
            "--ka",
            str(k),
            "--threads",
            str(args.threads),
        ]
        if k not in (80, 100):
            command.extend(["--order", str(args.order), "--nr", str(args.nr), "--nt", str(args.nt)])
        if args.same_order:
            command.extend(["--contract", str(order)])
        elif args.fixed_contract:
            command.extend(["--contract", str({80: 119, 100: 148}[k])])
    else:
        command = [
            sys.executable,
            str(ROOT / "prism"),
            "--device",
            "cuda",
            "--ka",
            str(k),
            "--threads",
            str(args.threads),
            "--preset",
            args.preset,
            "--out",
            str(folder),
        ]
        if args.same_order:
            command.extend(["--lmax", str(order), "--mmax", str(order)])
        if label == "angular":
            command.append("--discard-t")
        if args.paired_assembly:
            command.append("--paired-assembly")
        elif args.mixed_assembly:
            command.append("--mixed-assembly")
        if args.gpu_weights:
            command.append("--gpu-weights")
    snapshot = gpu()
    stamp = dt.datetime.now(dt.timezone.utc).isoformat()
    print(stamp, folder.name, "start", flush=True)
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_WAIT_POLICY="PASSIVE",
    )
    with (where / (folder.name + ".log")).open("w") as stream:
        t = time.perf_counter()
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True, env=env, cwd=ROOT)
        elapsed = time.perf_counter() - t
    if label == "iitm":
        info = json.loads((folder / "timing.json").read_text())
        wall, avg, build = info["total_s"], info["average_s"], info["solve_s"]
    else:
        info = json.loads((folder / "summary.json").read_text())
        wall, avg = info["wall_s"], info["so3_s"]
        build = wall - avg
    tbytes = sum(p.stat().st_size for p in folder.glob("s?p?.bin"))
    if (tbytes > 0) != (label != "angular"):
        raise ValueError(f"unexpected disk output in {folder}")
    print(f"{label} wall {wall:.3f} s, process {elapsed:.3f} s, {tbytes} bytes", flush=True)
    result = dict(
        case=folder.name,
        solver=label,
        ka=k,
        run=cycle,
        command=command,
        start_utc=stamp,
        before=snapshot,
        after=gpu(),
        elapsed_s=elapsed,
        wall_s=wall,
        build_s=build,
        mean_s=avg,
        t_bytes=tbytes,
        ldr=ldr(read_csv(folder)),
        csca=info.get("Csca", info.get("csca")),
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("iitm", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ka", type=int, nargs="+", default=[80, 100])
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument(
        "--keep-t", action="store_true", help="retain the benchmark T blocks after timing"
    )
    parser.add_argument("--scratch", type=Path, help="temporary parent for both solvers, e.g. /dev/shm")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--same-order",
        action="store_true",
        help="store and average all modes through L in both solvers",
    )
    modes.add_argument(
        "--fixed-contract",
        action="store_true",
        help="skip the published automatic order selection, use q=119/148",
    )
    parser.add_argument("--mixed-assembly", action="store_true")
    parser.add_argument("--paired-assembly", action="store_true")
    parser.add_argument("--gpu-weights", action="store_true")
    parser.add_argument(
        "--cross-average",
        action="store_true",
        help="after each timing, also run the Gauss average on those same IITM blocks",
    )
    parser.add_argument("--preset", choices=["fast", "standard", "fine"], default="fast")
    parser.add_argument("--order", type=int)
    parser.add_argument("--nr", type=int)
    parser.add_argument("--nt", type=int)
    args = parser.parse_args()
    args.iitm = args.iitm.resolve()
    out = args.output.resolve()
    if any(k not in (80, 100) for k in args.ka) and not (
        len(args.ka) == 1 and args.order and args.nr and args.nt
    ):
        parser.error("for other sizes, use one ka and specify order, nr, nt")
    if args.fixed_contract and any(k not in (80, 100) for k in args.ka):
        parser.error("fixed contraction applies to ka=80/100")
    if len(set(args.ka)) != len(args.ka):
        parser.error("sizes must be distinct")
    if args.repeat < 1 or args.threads < 1:
        parser.error("repeat and threads must be positive")
    if args.scratch and args.keep_t:
        parser.error("--scratch is only for temporary runs")
    hardware = dict(
        gpu=gpu(),
        cpu=platform.processor(),
        platform=platform.platform(),
        cores=sorted(os.sched_getaffinity(0)),
        threads=args.threads,
        preset=args.preset,
        mixed_assembly=args.mixed_assembly or args.paired_assembly,
        paired_assembly=args.paired_assembly,
        gpu_weights=args.gpu_weights,
        same_order=args.same_order,
        fixed_contract=args.fixed_contract,
        cross_average=args.cross_average,
        scratch=str(args.scratch or "output filesystem"),
    )
    if not hardware["cpu"] and Path("/proc/cpuinfo").exists():
        hardware["cpu"] = next(
            (
                line.split(":", 1)[1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            "",
        )
    names = [
        ROOT / "build/prism_cuda",
        args.iitm / "build/iitm_hex_cuda",
        args.iitm / "build/compact_so3",
    ]
    if args.cross_average:
        from .average_t import process
        from .prism import build_if_needed

        executable = ROOT / "build/post_cuda"
        build_if_needed(executable, "gauss")
        names.append(executable)
    hardware["sha256"] = {p.name: binary_hash(p) for p in names}
    out.mkdir(parents=True, exist_ok=False)
    data = {"machine": hardware, "timings": [], "pairs": [], "medians": {}, "cross": []}

    def update():
        (out / "measurements.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")

    update()
    for cycle in range(1, args.repeat + 1):
        for k in args.ka if cycle % 2 else args.ka[::-1]:
            solvers = ["surface", "iitm"] if cycle % 2 else ["iitm", "surface"]
            refs = {}
            # Retain exactly one pair through the untimed comparison.
            # The context removes even partial blocks if a solve fails.
            temp = (
                nullcontext(out)
                if args.keep_t
                else tempfile.TemporaryDirectory(prefix="prism-timing-", dir=args.scratch or out)
            )
            with temp as work:
                scratch = Path(work)
                for name in [*solvers, "angular"]:
                    result = measure(name, k, cycle, out, args, scratch)
                    refs[name] = read_csv(out / result["case"])
                    data["timings"].append(result)
                    update()
                if args.cross_average:
                    case = f"iitm{k}_{cycle}"
                    info = json.loads((out / case / "timing.json").read_text())
                    report = process(
                        scratch / case,
                        out / f"gauss{k}_{cycle}",
                        device="cuda",
                        threads=args.threads,
                        contract=info["contract"],
                        reference=out / case / "mueller.csv",
                    )
                    data["cross"].append(
                        dict(
                            ka=k,
                            run=cycle,
                            native_average_s=info["average_s"],
                            iitm_solve_s=info["solve_s"],
                            iitm_solve_plus_gauss_s=info["solve_s"] + report["wall_s"],
                            **report,
                        )
                    )
                    print(
                        case,
                        "Gauss postprocessor",
                        report["wall_s"],
                        "s, max/M11",
                        report["difference"]["max_over_m11"],
                        flush=True,
                    )
                    update()
                if cycle == 1:
                    a, b = [scratch / f"{name}{k}_{cycle}" for name in ("surface", "iitm")]
                    comparison = compare(a, b)
                    for block in comparison["blocks"]:
                        path = block["block"] + ".bin"
                        block["rows"] = selected(a / path, b / path)
                    (out / f"blocks{k}.json").write_text(
                        json.dumps(comparison, indent=2, allow_nan=False) + "\n"
                    )
            data["pairs"].append(
                dict(
                    ka=k,
                    run=cycle,
                    surface_vs_iitm=error(refs["surface"], refs["iitm"]),
                    angular_vs_surface=error(refs["angular"], refs["surface"]),
                )
            )

            def times(label, key):
                return [
                    item[key] for item in data["timings"] if item["solver"] == label and item["ka"] == k
                ]

            d = {
                label: {
                    key: statistics.median(times(label, key))
                    for key in ["wall_s", "elapsed_s", "build_s", "mean_s"]
                }
                for label in ("iitm", "surface", "angular")
            }
            d["speedup"] = d["iitm"]["wall_s"] / d["surface"]["wall_s"]
            d["process_speedup"] = d["iitm"]["elapsed_s"] / d["surface"]["elapsed_s"]
            data["medians"][k] = d
            print(k, "median ratio", d["speedup"], flush=True)
            update()


if __name__ == "__main__":
    main()
