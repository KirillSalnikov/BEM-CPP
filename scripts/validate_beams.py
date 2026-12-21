"""Compare angular minima, FP32 arithmetic and spatial refinement on identical beams."""

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from .benchmark_orientations import one, orientations
from .bem_cli import load_angles


def metrics(trial, reference):
    t, a = load_angles(trial)
    r, b = load_angles(reference)
    np.testing.assert_array_equal(t, r)
    with np.load(trial / "mueller.npz") as x, np.load(reference / "mueller.npz") as y:
        q = x["jones_um"]
        j = y["jones_um"]
    intensity = b[:, 0, 0]
    if not np.all(intensity > 0):
        raise ValueError("the reference has a nonpositive M11")
    norm = np.linalg.norm(j)
    delta = abs(a - b)
    relative = 100.0 * delta / intensity[:, None, None]
    k, i, h = map(int, np.unravel_index(relative.argmax(), relative.shape))
    return dict(
        percent=float(relative[k, i, h]),
        element=f"M{i + 1}{h + 1}",
        theta_deg=float(t[k]),
        absolute=float(delta[k, i, h]),
        m11=float(intensity[k]),
        m11_peak=float(intensity.max()),
        m11_median=float(np.median(intensity)),
        percent_of_peak=float(100.0 * delta.max() / intensity.max()),
        median_percent=float(np.median(relative.max(axis=(1, 2)))),
        p99_percent=float(np.percentile(relative.max(axis=(1, 2)), 99.0)),
        relative_jones_norm=float(np.linalg.norm(j - q) / norm),
    )


def compare(root, key, ref, size):
    def member(name, index):
        return root / name / "members" / f"{index:05d}"

    return [metrics(member(key, n), member(ref, n)) for n in range(size)]


def validate(record, root):
    ka, device = record["ka"], record["device"]
    rays = np.asarray(record["beams"])
    np.testing.assert_allclose(rays, orientations((4, 4, 1)), atol=1e-14)
    table = root / "beams.txt"
    np.savetxt(table, rays, fmt="%.17g")
    threads = ["-j", record["threads"]]
    solve = ["solve", "--ka", ka, "--device", device, *threads]
    many = ["--incident-file", table, "--keep-members"]
    fixed = [*solve, "--task", "fixed"]
    batch = [*fixed, *many]
    build = [*solve, "--task", "tmatrix", "--raw", "--L", record["order"], "--mmax", record["mmax"]]
    project = ["project", root / "build", *threads, *many]

    calls = {}
    for key, command in (
        ("shared", batch),
        ("fp64", [*batch, "--fp64"]),
        ("standard", [*batch, "--preset", "standard"]),
        ("fine", [*batch, "--preset", "fine"]),
        ("build", build),
        ("project", project),
    ):
        calls[key] = one(root, key, command)
    if not calls["fp64"]["points"] == calls["shared"]["points"] == calls["build"]["points"]:
        raise ValueError("surface discretisations do not match")
    pairs = [
        ("shared", "fp64"),
        ("project", "fp64"),
        ("project", "shared"),
        ("shared", "fine"),
        ("standard", "fine"),
    ]
    errors = {f"{k}_vs_{ref}": compare(root, k, ref, len(rays)) for k, ref in pairs}
    # Recompute the worst directions of the original independent run, including
    # their reference solves. Do not mix the fields of different processes.
    singles = set()
    for run in record["runs"]:
        for rows in run["errors"].values():
            singles.add(max(range(len(rays)), key=lambda n: rows[n]["percent"]))
    checks = []
    for n in sorted(singles):
        beta, phi, roll, weight = rays[n]
        name = f"single{n:02d}"
        calls[name] = one(root, name, [*fixed, "--incident", beta, phi, "--roll", roll])
        check = {"beam": n}
        for key in ("shared", "project", "fp64", "fine"):
            check[key] = metrics(root / key / "members" / f"{n:05d}", root / name)
        checks.append(check)
    return dict(
        ka=ka,
        order=record["order"],
        mmax=record["mmax"],
        device=device,
        beams=rays.tolist(),
        calls=calls,
        errors=errors,
        selected_vs_single=checks,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scratch", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output file")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = json.loads(args.benchmark.read_text())
    with tempfile.TemporaryDirectory(prefix="bem-check-beams-", dir=args.scratch) as root:
        checked = validate(report, Path(root))
    args.out.write_text(json.dumps(checked, indent=2, allow_nan=False) + "\n")
    for pair, values in checked["errors"].items():
        n = max(range(len(values)), key=lambda i: values[i]["percent"])
        peak = values[n]
        print(pair, n, peak["element"], peak["theta_deg"], peak["percent"])


if __name__ == "__main__":
    main()
