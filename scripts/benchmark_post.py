"""Time host and GPU angular packing on exactly the same IITM files.

This script computes the official accelerated solution once per size.
All its T blocks are private and removed after the last postprocessing run.
The reported postprocessing times exclude the construction of the T blocks.
"""

import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
import time

import numpy as np

from .prism import ROOT, build_if_needed, write_json
from .average_t import process
from .mean_surface import error


def study(out, iitm, ka, scratch=None, repeat=3, threads=8, also_full=False):
    order = {80: 119, 100: 148}[ka]
    with tempfile.TemporaryDirectory(dir=scratch, prefix="prism-post-") as tmp:
        src = Path(tmp) / "iitm"
        cmd = [
            sys.executable,
            "-m",
            "scripts.iitm_fast",
            str(iitm.resolve()),
            str(src.resolve()),
            "--ka",
            str(ka),
            "--contract",
            str(order),
            "--threads",
            str(threads),
            "--keep-t",
        ]
        with (out / f"ka{ka}.log").open("w") as stream:
            subprocess.run(cmd, check=True, stdout=stream, stderr=subprocess.STDOUT, cwd=ROOT)
        result = json.loads((src / "timing.json").read_text())
        orders = [order, result["L"]] if also_full else [order]
        for retained in orders:
            yield measure_order(src, out, iitm, ka, retained, result, repeat, threads)


def measure_order(src, out, iitm, ka, retained, result, repeat, threads):
    sys.path.insert(0, str(iitm.resolve() / "experiments" / "radial_order"))
    from average_order import average_order

    data = dict(
        ka=ka,
        contract=retained,
        order=result["L"],
        iitm_solve_s=result["solve_s"],
        input_bytes=sum(p.stat().st_size for p in src.glob("s?p?.bin")),
        native=[],
        runs=[],
    )
    reference = src / "mueller.csv"
    # Run the original function in-process like IITM's measure(). One native
    # contraction was already timed with the solve. Rotate all three paths.
    orders = [
        ["native", "host", "device"],
        ["device", "native", "host"],
        ["host", "device", "native"],
    ]
    for cycle in range(1, repeat + 1):
        tables = {}
        for packing in orders[(cycle - 1) % len(orders)]:
            if packing == "native":
                if cycle == 1 and result["contract"] == retained:
                    elapsed = result["average_s"]
                else:
                    target = src.parent / f"native_{retained}_{cycle}"
                    start = time.perf_counter()
                    average_order(
                        src,
                        target,
                        retained,
                        0.532,
                        threads,
                        np.linspace(0.0, 180.0, 1801),
                        record_optics=True,
                    )
                    elapsed = time.perf_counter() - start
                    if cycle == 1:
                        reference = target / "mueller.csv"
                    else:
                        np.testing.assert_allclose(
                            np.loadtxt(target / "mueller.csv", delimiter=",", skiprows=1),
                            np.loadtxt(reference, delimiter=",", skiprows=1),
                            rtol=2e-10,
                            atol=1e-10,
                        )
                data["native"].append(elapsed)
                print(ka, retained, cycle, packing, elapsed, flush=True)
                continue
            folder = out / f"k{ka}_l{retained}_{cycle}_{packing}"
            info = process(
                src,
                folder,
                contract=retained,
                device="cuda",
                packing=packing,
                threads=threads,
                reference=reference,
            )
            if (
                info["gpu_pack"] != (packing == "device")
                or not info["difference"]["max_over_m11"] <= 5e-6
            ):
                raise ArithmeticError("wrong packing mode or inconsistent angular result")
            data["runs"].append(dict(cycle=cycle, packing=packing, **info))
            tables[packing] = np.loadtxt(folder / "mueller.csv", delimiter=",", skiprows=1)[:, 1:]
            print(
                ka,
                retained,
                cycle,
                packing,
                info["wall_s"],
                info["difference"]["max_over_m11"],
                flush=True,
            )
        data["runs"][-1]["device_vs_host"] = error(tables["device"], tables["host"])
        if not data["runs"][-1]["device_vs_host"]["max_over_m11"] <= 1e-6:
            raise ArithmeticError("inconsistent results on the same files")
    data["iitm_average_s"] = median(data["native"])
    data["medians"] = {
        name: {
            key: median(r[key] for r in data["runs"] if r["packing"] == name)
            for key in ["wall_s", "pack_s", "read_s", "angular_s"]
        }
        for name in ("host", "device")
    }
    print(ka, retained, data["medians"], flush=True)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("iitm", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--ka", nargs="+", type=int, choices=[80, 100], default=[80, 100])
    parser.add_argument("--threads", "-j", type=int, default=8)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument(
        "--also-full", action="store_true", help="repeat with all degrees on the same T"
    )
    args = parser.parse_args()
    if args.repeat < 1 or args.threads < 1 or len(args.ka) != len(set(args.ka)):
        parser.error("positive threads and repeat and distinct sizes are required")
    build_if_needed(ROOT / "build/post_cuda", "gauss")
    args.out.mkdir(exist_ok=False, parents=True)
    records = []
    for ka in args.ka:
        for data in study(
            args.out, args.iitm, ka, args.scratch, args.repeat, args.threads, args.also_full
        ):
            records.append(data)
            write_json(args.out / "post_timings.json", records)


if __name__ == "__main__":
    main()
