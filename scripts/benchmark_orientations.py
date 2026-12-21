"""Matched fixed, direct numerical SO(3), T, and T reuse timings."""

import argparse
import json
import os
from pathlib import Path
import tempfile
import time
import subprocess
import numpy as np

from . import facets
from .bem_cli import load_angles


def one(base, stage, cmd):
    out = base / stage
    start = time.monotonic()
    p = subprocess.run(
        [facets.ROOT / "bem", *map(str, cmd), "--out", out],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    elapsed = time.monotonic() - start
    if p.returncode:
        raise RuntimeError(p.stdout[-900:])
    r = json.loads((out / "summary.json").read_text())
    row = dict(stage=stage, process_s=elapsed, wall_s=r["wall_s"], device=r["device"])
    for k in (
        "points",
        "threads",
        "order",
        "max_m",
        "euler",
        "folded",
        "orientations",
        "quadrature_orientations",
        "rays",
        "rolls",
        "batches",
        "theta_count",
        "radiation_samples",
        "currents_s",
        "radiation_s",
        "assembly_s",
        "solve_s",
        "so3_s",
        "projection_s",
        "m11_back",
        "ldr",
        "gpu_weights",
        "bits",
    ):
        if k in r:
            row[k] = r[k]
    print(stage, f"{elapsed:.4f}s", flush=True)
    return row


def difference(a, b):
    t, m = load_angles(a)
    h, r = load_angles(b)
    np.testing.assert_array_equal(t, h)
    diff = 100 * abs(m - r) / r[:, :1, :1]
    k, i, j = map(int, np.unravel_index(diff.argmax(), diff.shape))
    return dict(percent=float(diff[k, i, j]), element=f"M{i + 1}{j + 1}", theta_deg=float(t[k]))


def orientations(euler):
    """Unfolded Haar quadrature on one C6 period, exported as incidence angles."""
    rays, rolls = facets.grid(None, euler)
    return np.asarray(
        [
            [*np.rad2deg([beta, phi / 6, psi]), weight / len(rolls)]
            for beta, phi, _, weight in rays
            for psi in rolls
        ]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ka", type=float, default=2.0)
    parser.add_argument("--order", type=int, default=16)
    parser.add_argument("--mmax", type=int, help="cap |m|, default L")
    parser.add_argument("--angles", type=int, default=1801)
    grid = parser.add_mutually_exclusive_group()
    grid.add_argument("--euler", type=int, nargs=3, default=[5, 11, 18])
    grid.add_argument("--auto-euler", action="store_true", help="use the production SO(3) grid")
    parser.add_argument("--scratch", type=Path, help="directory for transient T blocks")
    parser.add_argument("--stream", action="store_true", help="also time T without writing files")
    parser.add_argument("--project-grid", action="store_true", help="project all quadrature rays via T")
    parser.add_argument("--project-batch", action="store_true", help="project 16 oblique beams via T")
    parser.add_argument("--threads", "-j", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--full-direct", action="store_true", help="also run one full radiation pass")
    a = parser.parse_args()
    if a.out.exists():
        parser.error("choose a new output file")
    if a.repeat < 1:
        parser.error("--repeat must be positive")
    if a.project_grid and (a.auto_euler or np.prod(a.euler) > 5000):
        parser.error("--project-grid is a small explicit-grid control")
    if a.mmax is None:
        a.mmax = a.order
    if not 1 <= a.mmax <= a.order:
        parser.error("need 1 <= mmax <= order")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    options = ["-j", a.threads, "--ntheta", a.angles]
    solve = ["solve", "--ka", a.ka, "--device", a.device, *options]
    beam = ["--incident", 52, 35, "--roll", 22]
    direct = [*solve, "--task", "numeric-average"]
    if not a.auto_euler:
        direct.extend(["--euler", *a.euler])
    average = [*solve, "--task", "analytic-average", "--L", a.order, "--mmax", a.mmax, "--raw"]
    for i in range(a.repeat):
        with tempfile.TemporaryDirectory(prefix="bem-orientation-", dir=a.scratch) as directory:
            base = Path(directory)
            calls = [
                ("fixed", [*solve, "--task", "fixed", *beam]),
                ("numeric", direct),
                ("analytic", [*average, "--save-t"]),
            ]
            if a.stream:
                calls.append(("stream", average))
            if i % 2:
                calls.reverse()
            calls.append(("reuse", ["project", base / "analytic", *beam, *options]))
            for name, grid in (("beams", (4, 4, 1)), ("quadrature", a.euler)):
                if (name == "beams" and a.project_batch) or (name == "quadrature" and a.project_grid):
                    path = base / f"{name}.txt"
                    np.savetxt(path, orientations(grid), fmt="%.17g")
                    calls.append(
                        (name, ["project", base / "analytic", "--incident-file", path, *options])
                    )
            if i == 0 and a.full_direct:
                calls.append(("full", [*direct, "--direct-angles", "--full-orbit"]))
            records = {stage: one(base, stage, cmd) for stage, cmd in calls}
            records["numeric"]["vs_t"] = difference(base / "numeric", base / "analytic")
            records["fixed"]["vs_t"] = difference(base / "fixed", base / "reuse")
            if a.stream:
                records["stream"]["vs_t"] = difference(base / "stream", base / "analytic")
            if "full" in records:
                records["full"]["vs_interpolated"] = difference(base / "full", base / "numeric")
            if a.project_grid:
                records["quadrature"]["vs_t"] = difference(base / "quadrature", base / "analytic")
                records["quadrature"]["vs_direct"] = difference(base / "quadrature", base / "numeric")
            for row in records.values():
                row.update(repeat=i + 1)
                rows.append(row)
    summary = {}
    for task in sorted({r["stage"] for r in rows}):
        sel = [r for r in rows if r["stage"] == task]
        summary[task] = {k: float(np.median([r[k] for r in sel])) for k in ("process_s", "wall_s")}
        for comparison in ("vs_interpolated", "vs_t", "vs_direct"):
            if comparison in sel[0]:
                summary[task][comparison] = max(r[comparison]["percent"] for r in sel)
    payload = dict(
        ka=a.ka,
        order=a.order,
        mmax=a.mmax,
        version=(facets.ROOT / "VERSION").read_text().strip(),
        device=a.device,
        affinity=sorted(os.sched_getaffinity(0)),
        angles=a.angles,
        euler=records["numeric"]["euler"],
        threads=a.threads,
        repeat=a.repeat,
        summary=summary,
        runs=rows,
    )
    a.out.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
