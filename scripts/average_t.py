"""Gauss/Fourier SO(3) average of existing IITMHEX or prism T blocks.

The eight source files are opened read-only. A degree prefix or a smaller
azimuthal cutoff can be selected in memory, without writing another T matrix.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from .cases import THETA, WAVE
from .mean_surface import gauss_mean, error
from .prism import ROOT, available, build_if_needed, polar_batch, write_json


def process(
    source,
    out,
    *,
    device="cpu",
    threads=4,
    contract=None,
    mmax=None,
    batch=None,
    groups=0,
    wavelength=None,
    reference=None,
    packing="auto",
    theta=THETA,
):
    if out.exists():
        raise ValueError(f"choose a new output directory, {out} exists")
    if packing not in ("auto", "host", "device", "panels") or (
        packing in {"device", "panels"} and device != "cuda"
    ):
        raise ValueError("device packing requires CUDA")
    with (source / "s0p0.bin").open("rb") as f:
        magic, x, index, aspect, full, *_ = f.readline(512).decode().split()
    if magic != "IITMPLN1" and not magic.startswith("IITMHEX"):
        raise ValueError("expected IITMHEX or prism sector files")
    source_info = {}
    if magic == "IITMPLN1" and (source / "surface.json").is_file():
        source_info = json.loads((source / "surface.json").read_text())
    if wavelength is None:
        wavelength = source_info.get("wavelength", WAVE)
    full = int(full)
    order = full if contract is None else contract
    if mmax is None:
        mmax = min(order, source_info.get("max_m", order))
    if not (3 <= order <= full <= 440 and 1 <= mmax <= order):
        raise ValueError("inconsistent degree or azimuthal cutoff")
    if batch is None:
        batch = polar_batch(order, mmax)
    if not (0 < batch <= 64 and 0 <= groups <= 512 and 1 <= threads <= 1024):
        raise ValueError("invalid batch or thread count")
    if not (wavelength > 0 and np.isfinite(wavelength)):
        raise ValueError("expected a positive wavelength")
    # Auto may fall back to a host table. Explicit GPU paths keep the
    # coefficients on the card. The pinned panel holds at most 32 MiB.
    v = mmax // 3 + 1
    n = ((order + 8) // 8) * 8
    coeff = 16 * v * (2 * mmax + 1 - 3 * (v - 1)) * n * n
    block = 16 * ((order * (order + 2) + 5) // 6) ** 2
    free = available()
    host = {"panels": min(block, 32 << 20), "device": block}.get(packing, coeff + block)
    if free and host > 0.9 * free:
        raise MemoryError("not enough host memory for these angular coefficients")
    binary = ROOT / "build" / ("post_cuda" if device == "cuda" else "post")
    build_if_needed(binary, "gauss")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS=str(threads))
    out.mkdir(parents=True)
    start = time.perf_counter()
    with (out / "solver.log").open("w") as log:
        subprocess.run(
            [binary, source, out, *map(str, (order, mmax, batch, threads, groups)), packing],
            env=env,
            check=True,
            stdout=log,
        )
    raw = json.loads((out / "post.json").read_text())
    scale = wavelength**2 / (2 * np.pi)
    meta = dict(
        raw,
        source_format=magic,
        source_order=full,
        order=order,
        max_m=mmax,
        block=-1,
        device=device,
        ka=float(x),
        index=index,
        aspect=float(aspect),
        wavelength=wavelength,
        threads=threads,
        csca=scale * raw["power"],
        cext=scale * raw["extinction"],
    )
    write_json(out / "surface.json", meta)
    csv, summary = gauss_mean(out, theta=theta)
    summary.update(
        wall_s=time.perf_counter() - start,
        source_format=magic,
        source_order=full,
        contract=order,
        max_m=mmax,
        pack_s=raw["pack_s"],
        read_s=raw["read_s"],
        gpu_pack=bool(raw["gpu_pack"]),
        panel_pack=bool(raw.get("panel_pack")),
        input_buffer_bytes=raw.get("input_buffer_bytes"),
        angular_s=raw["angular_s"],
    )
    if reference is not None:
        ref = np.loadtxt(reference, delimiter=",", skiprows=1)
        if ref.shape != (len(THETA), 7) or not np.allclose(ref[:, 0], THETA):
            raise ValueError("expected an 1801-angle reference with six Mueller elements")
        summary.update(difference=error(csv, ref[:, 1:]))
    write_json(out / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--contract", type=int, help="maximum degree to retain")
    parser.add_argument("--mmax", type=int, help="maximum absolute azimuthal order")
    parser.add_argument("--wavelength", type=float, help="in microns, default from metadata or 0.532")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--packing", choices=["auto", "host", "device", "panels"], default="auto")
    parser.add_argument("--threads", "-j", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--batch", type=int)
    parser.add_argument("--azimuth-batch", dest="groups", type=int, default=0)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    print(json.dumps(process(**vars(args)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
