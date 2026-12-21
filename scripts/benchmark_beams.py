"""Run 16 independent incident frames, one shared LU and one T on the same frames."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
import tempfile

import numpy as np

from . import facets
from .benchmark_orientations import one, difference, orientations


def member_errors(folder, names):
    errors = []
    for i, index in enumerate(names):
        a = folder / "members" / f"{i:05d}"
        b = folder.parent / index
        rec = difference(a, b)
        with np.load(a / "mueller.npz") as got, np.load(b / "mueller.npz") as ref:
            j = ref["jones_um"]
            rec["relative_jones_norm"] = float(np.linalg.norm(j - got["jones_um"]) / np.linalg.norm(j))
        errors.append(rec)
    return errors


def measure(a, temp, repeat):
    root = Path(temp)
    table = root / "beams.txt"
    rays = orientations((4, 4, 1))
    np.savetxt(table, rays, fmt="%.17g")
    options = ["-j", a.threads]
    solve = ["solve", "--ka", a.ka, "--device", a.device, *options]
    many = ["--incident-file", table, "--keep-members"]
    fixed = [*solve, "--task", "fixed"]
    build = [*solve, "--task", "tmatrix", "--raw", "--L", a.order, "--mmax", a.mmax]
    project = ["project", root / "build", *options, *many]
    names = [f"view{i:02d}" for i in range(len(rays))]
    separate = [
        (name, [*fixed, "--incident", beta, phi, "--roll", psi])
        for name, (beta, phi, psi, _) in zip(names, rays)
    ]
    systems = [separate, [("shared", fixed + many)], [("build", build), ("project", project)]]
    calls = {}
    for group in systems[:: 1 if repeat % 2 == 0 else -1]:
        for label, args in group:
            calls[label] = one(root, label, args)
            if label != "build" and calls[label]["theta_count"] != 1801:
                raise ValueError("the direct and projected fields must have 1801 angles")
    errors = {label: member_errors(root / label, names) for label in ("shared", "project")}
    for label in errors:
        if len(errors[label]) != 16:
            raise ValueError("incomplete set of output fields")
    return dict(
        repeat=repeat + 1,
        calls=calls,
        errors=errors,
        mean_error=difference(root / "project", root / "shared"),
        independent_s=sum(calls[k]["process_s"] for k in names),
        shared_s=calls["shared"]["process_s"],
        build_s=calls["build"]["process_s"],
        project_s=calls["project"]["process_s"],
        total_t_s=calls["build"]["process_s"] + calls["project"]["process_s"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ka", type=float, default=2.0)
    parser.add_argument("--order", type=int, default=16)
    parser.add_argument("--mmax", type=int)
    parser.add_argument("--scratch", type=Path, help="directory for transient T blocks")
    parser.add_argument("--threads", "-j", type=int, default=8)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--repeat", type=int, default=3)
    a = parser.parse_args()
    if a.mmax is None:
        a.mmax = a.order
    if a.out.exists() or a.repeat < 1 or not 1 <= a.mmax <= a.order:
        parser.error("choose a new path, a positive repeat count and 1 <= mmax <= order")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    runs = []
    for i in range(a.repeat):
        with tempfile.TemporaryDirectory(prefix="bem-beams-", dir=a.scratch) as root:
            runs.append(measure(a, root, i))
    medians = {k: median(r[k] for r in runs) for k in runs[0] if k.endswith("_s")}
    peaks = {
        key: {
            metric: max(e[metric] for r in runs for e in r["errors"][key])
            for metric in ("percent", "relative_jones_norm")
        }
        for key in ("shared", "project")
    }
    payload = dict(
        ka=a.ka,
        order=a.order,
        mmax=a.mmax,
        device=a.device,
        threads=a.threads,
        affinity=sorted(os.sched_getaffinity(0)),
        angles=1801,
        repeat=a.repeat,
        version=(facets.ROOT / "VERSION").read_text().strip(),
        beams=orientations((4, 4, 1)).tolist(),
        medians=medians,
        peaks=peaks,
        runs=runs,
    )
    a.out.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(medians, peaks)


if __name__ == "__main__":
    main()
