"""Repeat matched calculations on a CPU and the same CPU plus CUDA.

Run the public v2 CLI from an already built source tree. CUDA uses the
default paired assembly and near quadrature. Both dense solves use FP32.
The T is consumed in memory and plane-wave traces are temporary.
"""

import argparse
import csv
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
import time

import numpy as np

from .prism import ROOT, write_json
from .benchmark_direct import SETTINGS


def launch(output, ka, task, device, cycle, threads, gpu_weights=True, shape="sciice-column"):
    label = f"k{ka:g}_{task}_{device}_{threads}_{cycle}"
    path = output / label
    out = path
    common = ["--ka", str(ka), "-j", str(threads), "--device", device, "--out", str(out)]
    common.extend(["--shape", shape])
    if shape == "greek":
        common.extend(["--degree", "2", "--index", "1.6+0.002i", "--wavelength", "1.064"])
    if device == "cuda":
        if shape != "greek":
            common.append("--paired-assembly")
        common.append("--gpu-weights" if gpu_weights else "--no-gpu-weights")
    if task == "t":
        opts = ["--task", "analytic-average"]
        if shape != "greek":
            opts.extend(["--engine", "gauss"])
    elif task == "fixed":
        opts = ["--task", "fixed", "--incident", "52", "35", "--roll", "22"]
    else:
        n = SETTINGS[ka][2]
        opts = [
            "--task",
            "backscatter",
            "--polar",
            str(n),
            "--azimuth-tail",
            "1e-10",
            "--batch",
            "1024",
        ]
    args = [sys.executable, str(ROOT / "bem"), "solve"] + opts + common
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        OMP_WAIT_POLICY="PASSIVE",
    )
    cmd = ["/usr/bin/time", "-o", str(path.with_name(path.name + ".rss")), "-f", "%M"] + args
    print(label, flush=True)
    with path.with_name(path.name + ".log").open("w") as log:
        begin = time.perf_counter()
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, env=env)
        process_s = time.perf_counter() - begin
    rss = int(path.with_name(path.name + ".rss").read_text().strip()) * 1024
    meta = json.loads((out / "summary.json").read_text())
    if task == "back":
        values = np.array([[meta[t] for t in ("M11", "M22", "M44")]])
    else:
        values = np.loadtxt(out / "mueller.csv", delimiter=",", skiprows=1)[:, 1:]
    aux = json.loads((path / "surface.json").read_text()) if task == "t" and shape != "greek" else meta
    if not np.isfinite(values).all() or np.any(values[:, 0] <= 0):
        raise ValueError(f"{label} bad output")
    if any(path.glob("s?p?.bin*")) or (path / "tmatrix.bin").exists():
        raise ValueError("unexpected T files")
    fields = (
        "near_s",
        "assembly_s",
        "waves_s",
        "solve_s",
        "projection_s",
        "angular_s",
        "pack_s",
        "total_s",
        "gpu_weights",
        "paired_assembly",
        "directions",
        "points",
        "order",
        "max_m",
        "bits",
        "initial_s",
        "currents_s",
        "radiation_s",
        "gpu_array_bytes",
        "rays",
        "factor_s",
        "average_s",
        "so3_s",
        "gpu_waves",
        "residual_max",
        "degree",
        "near_samples",
    )
    record = dict(
        label=label,
        ka=ka,
        task=task,
        device=device,
        threads=threads,
        cycle=cycle,
        angles=len(values),
        process_s=process_s,
        wall_s=meta["wall_s"],
        rss_bytes=rss,
        ldr=meta.get("ldr"),
        m11_last=values[-1, 0],
        **{k: aux[k] for k in fields if k in aux},
    )
    print(f"{label} {process_s:.3f}s RSS {rss / 2**30:.3f} GiB", flush=True)
    return record, values


def aggregate(rows):
    for k in sorted({(x["ka"], x["task"], x["device"], x["threads"]) for x in rows}):
        ka, task, device, threads = k
        items = [r for r in rows if (r["ka"], r["task"], r["device"], r["threads"]) == k]
        times = [r["process_s"] for r in items]
        yield dict(
            ka=ka,
            task=task,
            device=device,
            threads=threads,
            repeats=len(items),
            angles=items[0]["angles"],
            directions=items[0].get("directions"),
            min_s=min(times),
            max_s=max(times),
            process_s=median(times),
            wall_s=median(r["wall_s"] for r in items),
            rss_max_gib=max(r["rss_bytes"] for r in items) / 2**30,
            max_over_m11=max(r["max_over_m11"] for r in items),
        )


def save(output, report):
    report["medians"] = list(aggregate(report["runs"]))
    write_json(output / "platforms.json", report)
    with (output / "platforms.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=report["medians"][0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(report["medians"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--shape", choices=("sciice-column", "greek"), default="sciice-column")
    parser.add_argument("--ka", nargs="+", type=float)
    parser.add_argument("--task", nargs="+", choices=("fixed", "t", "back"))
    parser.add_argument("--device", nargs="+", choices=("cpu", "cuda"), default=["cpu", "cuda"])
    parser.add_argument("--threads", "-j", type=int, nargs="+", default=[8])
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--cpu-weights", action="store_true")
    args = parser.parse_args()
    greek = args.shape == "greek"
    if args.ka is None:
        args.ka = [5.23] if greek else [80, 100]
    if args.task is None:
        args.task = ["fixed", "t"] if greek else ["fixed", "t", "back"]
    if greek and "back" in args.task:
        parser.error("back requires a regular prism")
    if args.repeat < 1 or min(args.threads) < 1 or len(set(args.threads)) != len(args.threads):
        parser.error("use positive distinct thread counts and positive repeat count")
    if "back" in args.task and set(args.ka) - SETTINGS.keys():
        parser.error("no calibrated backscatter grid for one of the requested sizes")
    if not Path("/usr/bin/time").is_file():
        parser.error("install GNU time before measuring")
    for device in args.device:
        for task in args.task:
            base = {"fixed": "fixed", "t": "prism", "back": "backscatter"}[task]
            if greek:
                base = "facets"
            exe = ROOT / "build" / (base + ("_cuda" if device == "cuda" else ""))
            if not exe.is_file():
                parser.error(f"build {exe.name} before measuring")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    report = dict(
        interface="bem solve",
        shape=args.shape,
        version=(ROOT / "VERSION").read_text().strip(),
        architecture=platform.machine(),
        kernel=platform.release(),
        affinity=sorted(os.sched_getaffinity(0)),
        gpu_weights=not args.cpu_weights,
        runs=[],
    )
    for ka in args.ka:
        for task in args.task:
            ref = None
            options = [(d, n) for d in args.device for n in args.threads]
            for cycle in range(1, args.repeat + 1):
                for device, count in options if cycle % 2 else options[::-1]:
                    row, vals = launch(
                        out, ka, task, device, cycle, count, not args.cpu_weights, args.shape
                    )
                    if ref is None:
                        ref = vals
                        first = row["label"]
                    diff = np.abs(vals - ref) / ref[:, :1]
                    row.update(reference=first, max_over_m11=float(diff.max()))
                    report["runs"].append(row)
                    save(out, report)


if __name__ == "__main__":
    main()
