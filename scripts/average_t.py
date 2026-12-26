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

from .blocks import column_cavity
from .cases import THETA, WAVE
from .mean_surface import gauss_mean, error
from .prism import NATIVE_MAX_DEGREE, ROOT, available, build_if_needed, polar_batch, write_json


def band_work(order, mmax, batch, groups):
    """Expanded coefficients and work arrays for the leading Fourier band."""
    n = 8 * ((order + 8) // 8)
    k = 8 * ((2 * order + 8) // 8)
    e = 8 * ((2 * mmax + 8) // 8)
    batch = min(batch, order + 1)
    p = groups * (2 * mmax + 1 - 3 * (groups - 1))
    tmp = max(2 * p * n, 8 * groups * k * n, 8 * groups * e * n)
    response = max(8 * p * n, 8 * groups * k * n, 8 * groups * k * k)
    return 16 * n * n * p + 4 * (batch * (n * k * e + tmp + response) + 2 * k * k * n) + (
        8 * (batch * groups * k * 8 + 8 * k + 4 * (k + n) + 2 * n * k) + 4 * p
    )


def storage_plan(order, mmax, batch, groups, device, packing, free, reciprocal=False, host_cap=0):
    """Peak host arrays for native sectors, including compact CPU slice expansion."""
    v = mmax // 3 + 1
    n = 8 * ((order + 8) // 8)
    block = 16 * ((order * (order + 2) + 5) // 6) ** 2
    panel = min(block, 32 << 20)
    budget = int(.90 * free) if free else None
    groups = min(groups, v)

    def pairs(g):
        return g * (2 * mmax + 1 - 3 * (g - 1))

    if packing in ("device", "panels"):
        host = block if packing == "device" else panel
    else:
        dense = 16 * n * n * pairs(v)
        cuda = device == "cuda"
        host = max(dense + block, 0 if cuda else band_work(order, mmax, batch, v))
        # A nonzero upper bound also enables compact storage on a host
        # fallback. CUDA may choose a narrower slice from the live VRAM.
        if host_cap or groups or (budget is not None and host > budget) or dense > (2 << 30):
            groups = groups or v
            degree = [order + 1 - max(1, m) for m in range(mmax + 1)]
            peak = current = 0
            for j in range(v):
                part = 16 * sum(
                    degree[abs(t)] * degree[abs(t - 6 * j)]
                    for t in range(6 * j - mmax, mmax + 1)
                    if not reciprocal or t >= 3 * j
                )
                if host_cap and part > host_cap:
                    raise MemoryError("not enough memory for one Fourier character")
                if host_cap and current + part > host_cap:
                    current = 0
                current += part
                peak = max(peak, current)
            packed = peak + 8 * (pairs(v) + 1)
            if cuda:
                # The automatic resident path can still stage a full
                # sector when the GPU is larger than host RAM.
                host = max(block if packing == "auto" else 0, packed + panel)
            else:
                while True:
                    host = packed + max(panel, band_work(order, mmax, batch, groups))
                    if groups == 1 or budget is None or host <= budget:
                        break
                    groups -= 1
    if budget is not None and host > budget:
        raise MemoryError(f"angular average needs approximately {host / 2**30:.2f} GiB host RAM")
    return groups, host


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
    mu = column_cavity(magic)
    source_info = {}
    if (magic == "IITMPLN1" or mu) and (source / "surface.json").is_file():
        source_info = json.loads((source / "surface.json").read_text())
        if not np.isclose(source_info.get("cavity_mu", mu), mu, atol=0, rtol=2e-15):
            raise ValueError("inconsistent cavity parameter in surface.json")
    if wavelength is None:
        wavelength = source_info.get("wavelength", WAVE)
    full = int(full)
    order = full if contract is None else contract
    if mmax is None:
        mmax = min(order, source_info.get("max_m", order))
    if not (3 <= order <= full <= NATIVE_MAX_DEGREE and 1 <= mmax <= order):
        raise ValueError("inconsistent degree or azimuthal cutoff")
    if batch is None:
        batch = polar_batch(order, mmax)
    if not (0 < batch <= 64 and 0 <= groups <= 512 and 1 <= threads <= 1024):
        raise ValueError("invalid batch or thread count")
    if not (wavelength > 0 and np.isfinite(wavelength)):
        raise ValueError("expected a positive wavelength")
    # Omit reflected/transposed coefficients only if the BEM writer explicitly
    # states that it projected this stored sector set onto the reciprocal part.
    reciprocal = source_info.get("reciprocity_projection", 0) == 1
    free = available()
    host_cap = 0
    try:
        groups, host = storage_plan(order, mmax, batch, groups, device, packing, free, reciprocal)
    except MemoryError:
        if not free or packing not in ("auto", "host"):
            raise
        # Rereading the original sectors avoids a second copy on disk.
        # CPU evaluation must leave room for the expanded contraction.
        packing = "host"
        input_panel = min(32 << 20, 16 * ((order * (order + 2) + 5) // 6) ** 2)
        v = mmax // 3 + 1
        indices = 8 * (1 + v * (2 * mmax + 1 - 3 * (v - 1)))
        workspace = 0 if device == "cuda" else band_work(order, mmax, batch, 1)
        host_cap = min(int((.85 if device == "cuda" else .45) * free),
                       int(.90 * free) - max(input_panel, workspace) - indices)
        if host_cap < 1:
            raise
        groups, host = storage_plan(order, mmax, batch, groups, device, packing, free, reciprocal, host_cap)
    binary = ROOT / "build" / ("post_cuda" if device == "cuda" else "post")
    build_if_needed(binary, "gauss")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS=str(threads))
    out.mkdir(parents=True)
    start = time.perf_counter()
    with (out / "solver.log").open("w") as log:
        subprocess.run(
            [binary, source, out, *map(str, (order, mmax, batch, threads, groups)), packing,
             *(["--reciprocal"] if reciprocal else []),
             *(["--angular-host-bytes", str(host_cap)] if host_cap else [])],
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
        cavity_mu=mu,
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
        cavity_mu=mu,
        max_m=mmax,
        pack_s=raw["pack_s"],
        read_s=raw["read_s"],
        gpu_pack=bool(raw["gpu_pack"]),
        panel_pack=bool(raw.get("panel_pack")),
        compact_angular=bool(raw.get("compact_angular")),
        reciprocal_storage=bool(raw.get("reciprocal_storage")),
        host_coefficient_bytes=raw.get("host_coefficient_bytes"),
        host_bands=raw.get("host_bands", 1),
        host_array_estimate_bytes=host,
        azimuth_batch=raw["azimuth_batch"],
        angular_batch=raw["angular_batch"],
        angular_passes=raw.get("angular_passes"),
        angular_bytes=raw.get("angular_bytes"),
        parallel_read_bytes=raw.get("parallel_read_bytes", 0),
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
