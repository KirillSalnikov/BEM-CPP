"""Compare reading whole T blocks and pinned column panels on CUDA.

The input T blocks are read-only. Either supply a trusted Mueller CSV
for each cutoff or use the first whole-block pass as the control.
"""

import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np

from .prism import write_json
from .average_t import process
from .mean_surface import error


def study(source, out, order, repeat, threads, reference=None, mmax=None):
    records = []
    baseline = None
    for cycle in range(1, repeat + 1):
        orderings = ["device", "panels"]
        if cycle % 2 == 0:
            orderings.reverse()
        for packing in orderings:
            path = out / f"l{order}_r{cycle}_{packing}"
            info = process(
                source,
                path,
                contract=order,
                mmax=mmax,
                packing=packing,
                threads=threads,
                device="cuda",
                reference=reference,
            )
            info.update(packing=packing, cycle=cycle)
            current = np.loadtxt(path / "mueller.csv", delimiter=",", skiprows=1)[:, 1:]
            if not info["gpu_pack"] or (packing == "panels") != info["panel_pack"]:
                raise ValueError("wrong packing mode")
            if info["panel_pack"] and info["input_buffer_bytes"] > 32 * 2**20:
                raise ValueError("unexpected panel size")
            if baseline is None:
                baseline = (current, info)
            info["vs_whole"] = error(current, baseline[0])
            if not info["vs_whole"]["max_over_m11"] <= 2e-7:
                raise ArithmeticError("inconsistent angular coefficients")
            if reference and not info["difference"]["max_over_m11"] <= 5e-6:
                raise ArithmeticError("reference mismatch")
            for key in ["csca", "cext", "column_defect"]:
                np.testing.assert_allclose(info[key], baseline[1][key], atol=2e-12, rtol=2e-12)
            records.append(info)
            print(order, cycle, packing, info["wall_s"], info["vs_whole"]["max_over_m11"], flush=True)
    medians = {
        name: {
            key: median(r[key] for r in records if r["packing"] == name)
            for key in ["wall_s", "read_s", "pack_s", "angular_s", "input_buffer_bytes"]
        }
        for name in orderings
    }
    return dict(order=order, mmax=mmax, repeat=repeat, medians=medians, runs=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--orders", type=int, nargs="+", required=True)
    parser.add_argument("--mmax", type=int)
    parser.add_argument("--references", type=Path, nargs="+")
    parser.add_argument("-j", "--threads", type=int, default=8)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    if args.repeat < 1 or args.threads < 1 or len(args.orders) != len(set(args.orders)):
        parser.error("use positive counts and unique orders")
    references = args.references or [None] * len(args.orders)
    if len(references) != len(args.orders):
        parser.error("provide a reference at every retained order")
    args.out.mkdir(parents=True)
    data = []
    for order, reference in zip(args.orders, references):
        data.append(
            study(args.source, args.out, order, args.repeat, args.threads, reference, args.mmax)
        )
        print(json.dumps(data[-1]["medians"]), flush=True)
        write_json(args.out / "packing.json", data)


if __name__ == "__main__":
    main()
