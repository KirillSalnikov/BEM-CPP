"""Alternate CUDA runs which differ in one setting at a time.

The direct, Schur and four-way paths use the same GPU panel size. The
ordinary unpanelled solver already keeps the input on the GPU. Use a
separate output directory for each study. No T files are produced.
Use --alternative gpu --method direct --gpu-tile 0 --paired-assembly
to compare CPU and CUDA product quadrature without changing the solve.
"""

import argparse
from pathlib import Path
from statistics import median

import numpy as np

from .mean_surface import error
from .prism import ROOT, build_if_needed, write_json
from .scaling import GPU, measure


def control(alternative):
    return {"gpu": "cpu", "pinned": "pageable"}.get(alternative, "stream")


def aggregate(rows, alternative="resident"):
    original = control(alternative)
    results = []
    for key in dict.fromkeys((r["ka"], r["method"]) for r in rows):
        pair = [r for r in rows if (r["ka"], r["method"]) == key]
        item = dict(ka=key[0], method=key[1], repeat=len(pair) // 2)
        for a, b in zip(pair[::2], pair[1::2]):
            if a["run"] != b["run"] or {a["storage"], b["storage"]} != {original, alternative}:
                raise ValueError(f"mismatched pair at {key}")
        for name in (original, alternative):
            tests = [r for r in pair if r["storage"] == name]
            if len(tests) != item["repeat"]:
                raise ValueError(f"incomplete pairs {key}")
            item[name] = {
                metric: median(r[metric] for r in tests)
                for metric in [
                    "wall_s",
                    "elapsed_s",
                    "total_s",
                    "assembly_s",
                    "solve_s",
                    "geometry_uploads",
                    "geometry_transfer_bytes",
                    "rss_bytes",
                    "gpu_peak_bytes",
                ]
            }
            if alternative in ("gpu", "pinned", "grouped"):
                for metric in (
                    "near_s",
                    "projection_s",
                    "pack_s",
                    "angular_s",
                    "lu_transfer_to_gpu_bytes",
                    "lu_transfer_from_gpu_bytes",
                    "product_plan_s",
                    "product_integrate_s",
                    "product_upload_bytes",
                    "product_download_bytes",
                ):
                    item[name][metric] = median(r.get(metric, 0) for r in tests)
        item["max_over_m11"] = max(r["max_over_m11"] for r in pair)
        for field in ("wall_s", "assembly_s"):
            item[field[:-2] + "_speedup"] = item[original][field] / item[alternative][field]
        item["paired_speedups"] = [
            a["wall_s"] / b["wall_s"] if a["storage"] == original else b["wall_s"] / a["wall_s"]
            for a, b in zip(pair[::2], pair[1::2])
        ]
        results.append(item)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--ka", type=int, nargs="+", required=True)
    parser.add_argument("--preset", default="fast")
    parser.add_argument("--threads", "-j", type=int, default=8)
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--gpu-tile", type=int, default=2048)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--pinned-transfer", action="store_true")
    parser.add_argument(
        "--alternative", choices=["resident", "grouped", "gpu", "pinned"], default="resident"
    )
    parser.add_argument("--paired-assembly", action="store_true")
    parser.add_argument("--method", choices=["direct", "schur", "block"], nargs="+", default=["block"])
    parser.add_argument("--interval", type=float, default=0.1)
    parser.set_defaults(
        device="cuda",
        mixed_assembly=True,
        lu_scratch=None,
        lu_cache_gib=None,
        memory_gib=None,
        schur=False,
        azimuth_batch=None,
        step=None,
        batch=None,
        residual_sites=None,
    )
    args = parser.parse_args()
    if min(*args.ka, args.threads, args.repeat, args.interval) <= 0 or args.gpu_tile < 0:
        parser.error("parameters must be positive")
    if not args.gpu_tile and args.alternative != "gpu":
        parser.error("a tiled control is required for storage measurements")
    if (args.alternative in ("grouped", "pinned") or args.pinned_transfer) and args.method != ["block"]:
        parser.error("grouped weights and pinned transfers require the four-way solver")
    if args.paired_assembly and args.method != ["direct"]:
        parser.error("paired assembly requires the direct solver")
    args.mixed_assembly = not args.paired_assembly
    build_if_needed(ROOT / "build" / "prism_cuda", "gauss")
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    gpu = GPU(args.gpu_index)
    try:
        for ka in args.ka:
            for method in args.method:
                args.block_lu = method == "block"
                args.schur_stream = method == "schur"
                for rep in range(1, args.repeat + 1):
                    modes = [control(args.alternative), args.alternative]
                    if rep % 2 == 0:
                        modes.reverse()
                    for storage in modes:
                        args.gpu_weights = storage == "gpu"
                        if args.alternative == "pinned":
                            args.pinned_transfer = storage == "pinned"
                        args.weight_storage = (
                            storage if args.alternative in ("grouped", "resident") else "auto"
                        )
                        folder = args.out / f"{method}-{storage}-{rep}"
                        folder.mkdir(exist_ok=True)
                        record = measure(folder, ka, gpu, args)
                        if record["exit_code"]:
                            raise RuntimeError(f"CUDA run failed in {folder}")
                        if args.weight_storage != "auto" and bool(record["geometry_resident"]) != (
                            storage == "resident"
                        ):
                            raise RuntimeError("unexpected storage mode")
                        if args.weight_storage != "auto" and bool(record["geometry_grouped"]) != (
                            storage == "grouped"
                        ):
                            raise RuntimeError("unexpected source grouping")
                        if (
                            bool(record.get("gpu_weights")) != args.gpu_weights
                            or bool(record.get("lu_pinned_bytes")) != args.pinned_transfer
                        ):
                            raise RuntimeError("unexpected CUDA mode")
                        data = np.loadtxt(folder / f"k{ka}" / "mueller.csv", delimiter=",", skiprows=1)
                        if storage == modes[0]:
                            baseline = data[:, 1:]
                            shape = record["points"], record["order"], record["max_m"]
                        elif shape != (record["points"], record["order"], record["max_m"]):
                            raise RuntimeError("inconsistent angular or surface grid")
                        diff = error(data[:, 1:], baseline)["max_over_m11"]
                        if diff > 2.0e-5:
                            raise ArithmeticError(f"weights altered the result by {diff}")
                        record.update(method=method, storage=storage, run=rep, max_over_m11=diff)
                        rows.append(record)
                        print(method, storage, "assembly", record["assembly_s"], "s", flush=True)
                    summary = aggregate(rows, args.alternative)
                    write_json(args.out / "storage.json", dict(timings=rows, medians=summary))
                    print(ka, summary[-1], flush=True)
    finally:
        gpu.close()


if __name__ == "__main__":
    main()
