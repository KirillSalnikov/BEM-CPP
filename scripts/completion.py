"""Replay a guarded time-reversal completion on full raw prism T blocks.

Method reference: BEM-CPP, benchmarks/reciprocal_completion/README.md
at ef29de596d4a0ac7560d5ed6601a4227c5c03c2e. Independent implementation for
the prism's own signed spherical basis. This is a feasibility study, not a
speed measurement. It needs all the reference columns. Only small summaries
and angular tables survive outside the private temporary directory.
"""

import argparse
import os
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
from scipy.linalg import svd

from .average_t import process
from .blocks import load
from .prism import ROOT, write_json


def mirrored(ell, m, sector, parity, mmax):
    """Sparse maps from an independent mirror sector into a full T block."""
    valid = abs(m) <= mmax
    if sector in (1, 2):
        ids = np.flatnonzero(valid)
        yield 0, ids, [(ids, np.ones(len(ids)))]
        return
    sign = 2 * ((ell + m + parity) % 2) - 1
    for mirror in (1, -1):
        ids = np.flatnonzero(valid & ((m > 0) | ((m == 0) & (sign == mirror))))
        if len(ids) == 0:
            continue
        w = np.where(m[ids] == 0, 1.0, np.sqrt(0.5))
        v = np.where(m[ids] == 0, 0.0, sign[ids] * mirror * np.sqrt(0.5))
        yield mirror, ids, [(ids, w), (ids - m[ids] // 3, v)]


def restrict(t, mapping):
    n = len(mapping[0][0])
    x = np.zeros((n, n), dtype=np.complex128)
    for i, a in mapping:
        for j, b in mapping:
            x += t[np.ix_(i, j)] * a[:, None] * b
    return x


def expand(dst, x, mapping):
    for i, a in mapping:
        for j, b in mapping:
            dst[np.ix_(i, j)] += x * a[:, None] * b


def norm2(x):
    return float(np.vdot(x, x).real)


def replay(t, orders, cutoffs, outputs):
    """Evaluate T error over a set of singular-value guards.

    With D_ll = i^l, S = I + 2 D* T D is symmetric unitary for ideal
    reciprocal lossless scattering. Q pairs even and odd channels with
    a relative phase i. H contains the complementary -i pairs.
    """
    n = len(t)
    h, r = n // 2, n - n // 2
    a = np.arange(0, 2 * h, 2)
    b = a + 1
    f = np.sqrt(0.5)
    phase = np.array([1.0, 1j, -1.0, -1j])[orders % 4]
    x = t * phase.conj()[:, None] * phase
    power = norm2(x)
    s = 2 * x
    s.flat[:: n + 1] += 1
    y = np.empty((n, r), dtype=complex)
    y[:, :h] = (s[:, a] + 1j * s[:, b]) * f
    if n % 2:
        y[:, -1] = s[:, -1]
    # Only Y = S Q is needed up to the guarded solve.
    c = ((y[a] - 1j * y[b]) * f).conj()
    d = np.empty((r, r), dtype=complex)
    d[:h] = ((y[a] + 1j * y[b]) * f).conj()
    if n % 2:
        d[-1] = y[-1].conj()
    z = -(y @ d)
    z[a, a // 2] += f
    z[b, a // 2] -= 1j * f
    if n % 2:
        z[-1, -1] += 1
    left, sigma, vh = svd(c, full_matrices=False, check_finite=True)
    rhs = z @ vh.conj().T
    # Ground truth S H and its image on the singular directions. Only
    # rejected directions would require extra solves in a forward solver.
    v = (s[:, a] - 1j * s[:, b]) * f
    true = v @ left
    defect = rhs - true * sigma
    col_err = np.sum(abs(defect) ** 2, axis=0)
    stats = dict(
        modes=n,
        first_inputs=r,
        t_norm2=power,
        reciprocity_rel=np.sqrt(norm2(x - x.T) / power) if power else 0.0,
        reversal_rel=np.sqrt(norm2(z - v @ c) / r),
        sigma_min=float(sigma.min(initial=1.0)),
        guards=[],
    )
    projected = (x + x.T) * 0.5
    results = {None: projected * phase[:, None] * phase.conj()}
    for cut in cutoffs:
        good = int(np.count_nonzero(sigma >= cut))
        err = 0.25 * np.sum(col_err[:good] / sigma[:good] ** 2)
        report = dict(cut=cut, inputs=n - good, error_norm2=float(err))
        if cut in outputs:
            # S H is reconstructed from Y and only the rejected directions.
            corrected = rhs[:, :good] / sigma[:good] @ left[:, :good].conj().T
            if good < h:
                corrected += true[:, good:] @ left[:, good:].conj().T
            new = np.empty_like(s)
            new[:, a] = f * (y[:, :h] + corrected)
            new[:, b] = 1j * f * (corrected - y[:, :h])
            if n % 2:
                new[:, -1] = y[:, -1]
            new.flat[:: n + 1] -= 1
            new *= 0.5
            np.testing.assert_allclose(norm2(new - x), err, rtol=1e-8, atol=1e-18 * n)
            new = (new + new.T) * 0.5
            report["projected_error_norm2"] = norm2(new - projected)
            results[cut] = new * phase[:, None] * phase.conj()
        stats["guards"].append(report)
    stats["projected_norm2"] = norm2(projected)
    return stats, results


def analyze(src, folders, cutoffs):
    meta = json.loads((src / "surface.json").read_text())
    if meta["reciprocity_projection"]:
        raise ValueError("the reference must be the full raw T matrix")
    records = []
    for path in sorted(src.glob("s?p?.bin")):
        (_, _, _, sector, parity), ell, m, t = load(path)
        with path.open("rb") as f:
            header = f.readline() + f.readline()
        dst = {cut: np.zeros_like(np.asarray(t), order="F") for cut in folders}
        t_norm2 = 0.0
        for mirror, ids, mapping in mirrored(ell, m, sector, parity, meta["max_m"]):
            trial = restrict(t, mapping)
            rec, matrices = replay(trial, ell[ids], cutoffs, folders)
            t_norm2 += rec["t_norm2"]
            for cut, item in matrices.items():
                expand(dst[cut], item, mapping)
            rec.update(sector=sector, parity=parity, mirror=mirror, weight=2 if sector in (1, 2) else 1)
            records.append(rec)
            del matrices, item, trial
        np.testing.assert_allclose(norm2(t), t_norm2, rtol=1e-10)
        for cut, folder in folders.items():
            with (folder / path.name).open("wb") as stream:
                stream.write(header)
                dst[cut].T.tofile(stream)
        print(path.stem, "tested", flush=True)
        del t, dst
    if len(records) != 12:
        raise ValueError("the study requires all twelve systems")
    return records, meta


def summary(records, cutoffs):
    full = sum(r["modes"] for r in records)
    power = sum(r["t_norm2"] * r["weight"] for r in records)
    projected = sum(r["projected_norm2"] * r["weight"] for r in records)
    results = []
    for j, cut in enumerate(cutoffs):
        qty = sum(r["guards"][j]["inputs"] for r in records)
        sq = sum(r["guards"][j]["error_norm2"] * r["weight"] for r in records)
        d = dict(
            cut=cut, inputs=qty, total=full, saved_fraction=1 - qty / full, t_error=np.sqrt(sq / power)
        )
        if "projected_error_norm2" in records[0]["guards"][j]:
            proj = sum(r["guards"][j]["projected_error_norm2"] * r["weight"] for r in records)
            d["projected_t_error"] = np.sqrt(proj / projected)
        results.append(d)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--ka", type=float, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--threads", "-j", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--cut", type=float, nargs="+", default=[0.1, 0.3])
    args = parser.parse_args()
    if not 0 < args.ka <= 100 or not all(0 < c < 2 for c in args.cut):
        parser.error("this experiment is for 0 < ka <= 100 with positive cutoffs below 2")
    cuts = sorted(set([1e-12, 0.001, 0.01, 0.03, 0.1, 0.25, 0.5, 0.75, *args.cut]))
    args.out.mkdir(exist_ok=False, parents=True)
    with tempfile.TemporaryDirectory(dir=args.scratch, prefix="prism-completion-") as tmp:
        base = Path(tmp)
        src = base / "raw"
        cmd = [
            sys.executable,
            str(ROOT / "prism"),
            "--ka",
            str(args.ka),
            "--out",
            str(src),
            "--raw",
            "--device",
            args.device,
            "-j",
            str(args.threads),
        ]
        if args.device == "cuda":
            cmd.append("--paired-assembly")
        else:
            cmd.extend(["--low-memory", "--azimuth-batch", "8"])
        subprocess.run(cmd, check=True)
        folders = {None: base / "control", **{c: base / f"guard{c}" for c in args.cut}}
        for d in folders.values():
            d.mkdir()
        t = time.perf_counter()
        records, meta = analyze(src, folders, cuts)
        result = dict(
            ka=args.ka,
            device=args.device,
            L=meta["order"],
            M=meta["max_m"],
            replay_s=time.perf_counter() - t,
            systems=records,
            guards=summary(records, cuts),
        )
        for cut, folder in folders.items():
            target = args.out / ("control" if cut is None else f"guard{cut}")
            report = process(
                folder,
                target,
                device=args.device,
                threads=args.threads,
                mmax=meta["max_m"],
                groups=0 if args.device == "cuda" else 8,
                reference=None if cut is None else args.out / "control" / "mueller.csv",
            )
            if cut is None:
                result["direct"] = dict(ldr=report["ldr_180"], csca=report["csca"])
            else:
                next(e for e in result["guards"] if e["cut"] == cut).update(
                    difference=report["difference"], csca=report["csca"], ldr=report["ldr_180"]
                )
            print(target, report.get("difference"), flush=True)
        write_json(args.out / "study.json", result)


if __name__ == "__main__":
    main()
