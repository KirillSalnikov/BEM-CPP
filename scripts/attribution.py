"""Exact signed changes in selected Mueller elements grouped by T indices.

The angular problem is quadratic. Its derivative at the midpoint in the
direction of the difference gives the entire finite change, including the
interference between groups. All inputs are read-only.
"""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from .blocks import block_cavity, load
from .cases import THETA, WAVE
from .prism import ROOT, available, write_json

ELEMENTS = ("M11", "M22", "M44")


def work_bytes(order, targets, threads, batch):
    n, e = order + 1, 2 * order + 1
    matrix = slab = 0
    for v in range(order // 3 + 1):
        for t in range(6 * v - order, order + 1):
            count = 4 * (n - max(1, abs(t)))
            matrix += count * (n - max(1, abs(t - 6 * v)))
            slab += 2 * count
    return 8 * (
        matrix * (2 + 2 * targets) + batch * slab * (1 + 2 * targets) + min(threads, batch) * n * e * e
    ) + (256 << 20)


def read_table(path):
    groups = {}
    with path.open() as stream:
        for record in csv.DictReader(stream):
            name, code = record.pop("group"), int(record.pop("bin"))
            groups.setdefault(name, {})[code] = {k: float(v) for k, v in record.items()}
    for part in groups.values():
        np.testing.assert_allclose(
            np.asarray([list(r.values()) for r in part.values()]).sum(axis=0),
            list(groups["total"][0].values()),
            rtol=2e-10,
            atol=1e-10,
        )
    return groups


def measure(left, right, out, order, angles, threads=8, batch=8, wavelength=WAVE, check_curves=True):
    if not (3 <= order <= 184 and 1 <= threads <= 128 and 1 <= batch <= 64 and 1 <= len(angles) <= 4):
        raise ValueError("invalid mode, thread, chunk or target count")
    if len(set(angles)) != len(angles) or not all(0 <= a <= 180 for a in angles):
        raise ValueError("distinct angles in [0,180] required")
    if not (np.isfinite(wavelength) and wavelength > 0):
        raise ValueError("positive wavelength required")
    free = available()
    peak = work_bytes(order, len(angles), threads, batch)
    if free and peak > free * 0.8:
        raise MemoryError(f"angular gradient requires roughly {peak / 2**30:.1f} GiB")
    mu = block_cavity(left / "s0p0.bin")
    physical = None
    for s in range(4):
        for p in (0, 1):
            for folder in (left, right):
                key, ell, _, mat = load(folder / f"s{s}p{p}.bin", expected_mu=mu)
                if physical is None:
                    physical = key[:3]
                if key != (*physical, s, p) or ell[-1] < order:
                    raise ValueError("mismatched T matrices or insufficient input order")
                del mat
    exe = ROOT / "build/attribution"
    if not exe.is_file():
        subprocess.run(["make", "build/attribution"], cwd=ROOT, check=True)
    stats = dict(
        ka=physical[0],
        cavity_mu=mu,
        order=order,
        angles=list(angles),
        wavelength=wavelength,
        threads=threads,
        batch=batch,
        estimated_bytes=peak,
    )
    target = out / "attribution.csv"
    if target.exists():
        raise FileExistsError(target)
    out.mkdir(exist_ok=True, parents=True)
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    start = time.perf_counter()
    subprocess.run(
        [
            exe,
            left,
            right,
            target,
            str(order),
            str(wavelength),
            str(threads),
            str(batch),
            *map(str, angles),
        ],
        env=env,
        check=True,
    )
    stats["time_s"] = time.perf_counter() - start
    table = read_table(target)
    total = table["total"][0]
    stats["common_t_relative"] = (total["squared_diff"] / total["norm_b"]) ** 0.5
    stats["total"] = total
    if check_curves:
        index = np.asarray([round(a * 10) for a in angles])
        np.testing.assert_allclose(THETA[index], angles, atol=1e-9)
        x, y = [
            np.loadtxt(folder / "mueller.csv", delimiter=",", skiprows=1)[index][:, [1, 3, 6]]
            for folder in (left, right)
        ]
        predicted = np.array([[total[f"{k}_{j}"] for k in ELEMENTS] for j in range(len(angles))])
        closure = abs((x - y) - predicted) / y[:, 0:1]
        stats.update(
            left=x.tolist(),
            right=y.tolist(),
            difference=(x - y).tolist(),
            predicted=predicted.tolist(),
            closure=float(closure.max()),
        )
        if not stats["closure"] < 5e-6:
            raise ArithmeticError(f"inconsistent Mueller difference, {stats['closure']}")
    write_json(out / "attribution.json", stats)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--order", type=int, required=True)
    parser.add_argument("--angles", type=float, nargs="+", default=[180.0])
    parser.add_argument("--threads", "-j", type=int, default=8)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--wavelength", type=float, default=WAVE)
    parser.add_argument("--no-curves", action="store_false", dest="check_curves")
    print(json.dumps(measure(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()
