"""Orientation averages from the native Gauss or the IITM/MSTM contraction."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
from .cases import THETA, ROW, COL, ELEMENTS, ldr, changes, RESULTS

SO3 = Path(__file__).resolve().parents[1] / "build" / "compact_so3"


def mean(folder, binary=SO3, threads=1, theta=THETA, skip_zeros=True, batch=0):
    t = time.perf_counter()
    meta = json.loads((folder / "surface.json").read_text())
    if meta["block"] != -1:
        raise ValueError("averaging requires all sectors")
    order = meta["order"]
    env = dict(
        os.environ,
        OMP_NUM_THREADS=str(threads),
        OPENBLAS_NUM_THREADS="1",
        GOTO_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    env.pop("IITM_SO3_BATCH", None)
    if batch:
        env["IITM_SO3_BATCH"] = str(batch)
    with tempfile.TemporaryDirectory(dir=folder) as d:
        path = Path(d)
        np.deg2rad(theta).tofile(path / "theta.bin")
        angular = [
            binary,
            str(order),
            str(len(theta)),
            folder,
            path / "theta.bin",
            path / "data.bin",
            "6",
            "iitm-d6h-pairs",
            path / "checks.txt",
        ]
        if skip_zeros and meta.get("max_m", order) < order and binary.resolve() == SO3.resolve():
            angular.append(str(meta["max_m"]))
        subprocess.run(angular, env=env, check=True)
        a = np.fromfile(path / "data.bin", dtype=np.float64).reshape(-1, 4, 4).transpose(0, 2, 1)
        power, ext, defect, _ = np.loadtxt(path / "checks.txt")
    w = meta["wavelength"]
    a *= 0.5 * (w / (2 * np.pi)) ** 2
    scale = w**2 / (2 * np.pi)
    return store(folder, theta, a, power * scale, ext * scale, defect, threads, "mstm", t)


def gauss_mean(folder, theta=THETA):
    from .quadrature import read, total_scattering

    start = time.perf_counter()
    meta = json.loads((folder / "surface.json").read_text())
    if not meta.get("angular_batch") or meta["block"] != -1:
        raise ValueError("solver did not produce the full Gauss average")
    start -= meta["pack_s"] + meta["angular_s"]
    integrated = total_scattering(folder, meta)
    if not np.isclose(integrated, meta["csca"], rtol=3e-5, atol=1.0e-14):
        raise ArithmeticError("angular average is inconsistent with the T-matrix power")
    return store(
        folder,
        theta,
        read(folder, theta),
        meta["csca"],
        meta["cext"],
        meta["column_defect"],
        meta["threads"],
        "gauss",
        start,
        integrated,
    )


def store(folder, theta, a, power, ext, defect, threads, engine, start, integrated=None):
    m = a[:, ROW, COL]
    if not np.isfinite(a).all() or m[:, 0].min() < -1e-14:
        raise ArithmeticError(folder)
    np.savez_compressed(folder / "mueller.npz", theta=theta, matrix=a)
    np.savetxt(
        folder / "mueller.csv",
        np.column_stack((theta, m)),
        delimiter=",",
        comments="",
        header="theta_deg," + ",".join(ELEMENTS),
    )
    info = dict(
        csca=float(power),
        cext=float(ext),
        column_defect=float(defect),
        balance=float(abs(power / ext - 1)) if ext else None,
        ldr_180=ldr(m) if theta[-1] == 180.0 and m[-1, 0] > 0 else None,
        engine=engine,
        so3_s=time.perf_counter() - start,
        threads=threads,
        count=len(m),
    )
    if integrated is not None:
        info["csca_integral"] = integrated
        info["integral_rel"] = float(integrated / power - 1) if power else None
    (folder / "mean.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    return m, info


def error(m, ref):
    if not np.isfinite(ref).all() or np.min(ref[:, 0]) <= 0:
        raise ValueError("finite reference with positive M11 required")
    normalized = changes(m, ref)
    loc = np.unravel_index(normalized.argmax(), normalized.shape)
    ratio = float(ldr(m) / ldr(ref) - 1) if m[-1, 0] > 0 and ldr(ref) != 0 else None
    return dict(
        max_over_m11=float(normalized[loc]),
        component=ELEMENTS[loc[1]],
        theta_deg=float(THETA[loc[0]]),
        ldr_rel=ratio,
        m11_180_rel=float(m[-1, 0] / ref[-1, 0] - 1),
        per_component=normalized.max(axis=0).tolist(),
    )


def auto_reference(binary, x):
    if x == 80:
        path = binary.resolve().parents[1] / "examples" / "sciice-ka80" / "iitm.csv"
        if not path.exists():
            path = RESULTS / "reference" / "iitm_ka80.csv"
        if path.exists():
            return np.loadtxt(path, delimiter=",", skiprows=1)[:, 1:]
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="+")
    parser.add_argument("--binary", type=Path, default=SO3)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--ref", type=Path)
    args = parser.parse_args()
    for folder in args.folder:
        m, info = mean(folder, args.binary, args.threads)
        surf = json.loads((folder / "surface.json").read_text())
        ref = (
            np.loadtxt(args.ref, delimiter=",", skiprows=1)[:, 1:]
            if args.ref
            else auto_reference(args.binary, surf["ka"])
        )
        print(
            folder,
            "N",
            surf["unknowns"],
            "t",
            round(surf["total_s"] + info["so3_s"], 3),
            "Csca",
            info["csca"],
            "bal%",
            round(info["balance"] * 100, 5) if info["balance"] is not None else "n/a",
            "LDR",
            info["ldr_180"],
            flush=True,
        )
        if ref is not None:
            err = error(m, ref)
            print(
                "  max%",
                round(err["max_over_m11"] * 100, 5),
                err["component"],
                round(err["theta_deg"], 1),
                "LDR%",
                round(err["ldr_rel"] * 100, 4),
                "back%",
                round(err["m11_180_rel"] * 100, 4),
                flush=True,
            )


if __name__ == "__main__":
    main()
