"""Compare orientation quadrature with and without T blocks at backscatter.

All paths use the same surface grid, raw currents and two polarizations.
Only the block path computes the other 1800 angles. There are no T files.
"""

import argparse
import csv
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
import time

import numpy as np

from .prism import ROOT, build_if_needed, write_json

# Extended ranges reduce angular truncation well below the surface error.
SETTINGS = {8: (30, 30, 30, 9), 80: (133, 91, 132, 32), 100: (165, 110, 168, 40)}
VARIANTS = ("blocks", "uniform", "rings")


def evaluate(out, ka, cycle, name, args):
    degree, cutoff, polar, azi = SETTINGS[ka]
    gpu = args.device == "cuda"
    base = ["--ka", str(ka), "--device", args.device, "-j", str(args.threads)]
    if gpu:
        base.append("--paired-assembly")
    path = out / f"k{ka}_{cycle}_{name}"
    if name == "blocks":
        opts = [
            str(ROOT / "prism"),
            *base,
            "--raw",
            "--discard-t",
            "--lmax",
            str(degree),
            "--mmax",
            str(cutoff),
            "--out",
            str(path),
        ]
    else:
        grid = ["--azimuth", str(azi)] if name == "uniform" else ["--azimuth-tail", str(args.tail)]
        opts = [
            "-m",
            "scripts.backscatter",
            *base,
            "--polar",
            str(polar),
            *grid,
            "--batch",
            str(args.batch),
            "--out",
            str(path.with_suffix(".json")),
        ]
    with path.with_suffix(".log").open("w") as log:
        begin = time.perf_counter()
        subprocess.run(
            [sys.executable, *opts], stdout=log, stderr=subprocess.STDOUT, check=True, cwd=ROOT
        )
        elapsed = time.perf_counter() - begin
    if name == "blocks":
        info = json.loads((path / "summary.json").read_text())
        stats = json.loads((path / "surface.json").read_text())
        if list(path.glob("s?p?.bin*")) or stats["reciprocity_projection"]:
            raise ValueError("unexpected T files or reciprocity correction")
        row = np.loadtxt(path / "mueller.csv", delimiter=",", skiprows=1)[-1]
        if row[0] != 180:
            raise ValueError("missing backscattering angle")
        result = dict(
            ka=ka,
            points=stats["points"],
            L=degree,
            M=cutoff,
            M11=row[1],
            M22=row[3],
            M44=row[6],
            ldr_180=info["ldr_180"],
            wall_s=info["wall_s"],
            average_s=info["so3_s"],
        )
    else:
        result = json.loads(path.with_suffix(".json").read_text())
    result.update(run=cycle, name=name, process_s=elapsed)
    print(ka, cycle, name, result["wall_s"], result["ldr_180"], flush=True)
    return result


def compare(rows):
    if len({r["points"] for r in rows}) != 1:
        raise ValueError("different surface meshes")
    baseline = next(r for r in rows if r["name"] == "blocks")
    uniform = next(r for r in rows if r["name"] == "uniform")
    for record in rows:
        for key, reference in [("vs_blocks", baseline), ("vs_uniform", uniform)]:
            record[key] = (
                max(abs(record[k] - reference[k]) for k in ("M11", "M22", "M44")) / reference["M11"]
            )
            record[key + "_ldr"] = record["ldr_180"] / reference["ldr_180"] - 1
        if not (record["vs_blocks"] < 5e-6 and abs(record["vs_blocks_ldr"]) < 5e-6):
            raise ArithmeticError("T-free and block averages disagree at 180 degrees")


def aggregate(rows):
    for ka in sorted({r["ka"] for r in rows}):
        all_rows = [r for r in rows if r["ka"] == ka]
        block = median(r["wall_s"] for r in all_rows if r["name"] == "blocks")
        for name in VARIANTS:
            chosen = [r for r in all_rows if r["name"] == name]
            if len(chosen) * 3 != len(all_rows):
                raise ValueError("unbalanced sampling")
            wall = median(r["wall_s"] for r in chosen)
            item = chosen[0]
            yield dict(
                ka=ka,
                name=name,
                points=item["points"],
                runs=len(chosen),
                directions=item.get("directions"),
                angles=1801 if name == "blocks" else 1,
                wall_s=wall,
                process_s=median(r["process_s"] for r in chosen),
                relative_time=wall / block,
                min_s=min(r["wall_s"] for r in chosen),
                max_s=max(r["wall_s"] for r in chosen),
                ldr_180=item["ldr_180"],
                max_over_m11=max(r["vs_blocks"] for r in chosen),
                ldr_rel=max(abs(r["vs_blocks_ldr"]) for r in chosen),
                vs_uniform=max(r["vs_uniform"] for r in chosen),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--ka", nargs="+", type=int, choices=SETTINGS, default=[80, 100])
    parser.add_argument("--threads", "-j", type=int, default=8)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--tail", type=float, default=1e-10)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    if not (1 <= args.batch <= 2048 and args.repeat > 0 and args.threads > 0 and 0 < args.tail < 1):
        parser.error("invalid size or tolerance")
    if len(args.ka) != len(set(args.ka)):
        parser.error("distinct sizes are required")
    suffix = "_cuda" if args.device == "cuda" else ""
    build_if_needed(ROOT / f"build/prism{suffix}", "gauss")
    exe = f"build/backscatter{suffix}"
    if not (ROOT / exe).is_file():
        subprocess.run(["make", exe], cwd=ROOT, check=True)
    out = args.out.resolve()
    out.mkdir(parents=True)
    rows = []
    for ka in args.ka:
        for cycle in range(1, args.repeat + 1):
            order = (cycle - 1) % 3
            current = [
                evaluate(out, ka, cycle, name, args) for name in VARIANTS[order:] + VARIANTS[:order]
            ]
            compare(current)
            rows.extend(current)
            write_json(out / "directions.json", rows)
            summary = list(aggregate(rows))
            with (out / "directions.csv").open("w", newline="") as f:
                table = csv.DictWriter(f, fieldnames=summary[0].keys(), lineterminator="\n")
                table.writeheader()
                table.writerows(summary)


if __name__ == "__main__":
    main()
