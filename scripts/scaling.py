"""Measure complete no-T runs, sampled GPU use and native peak RSS on Linux.

Requires GNU time. The CUDA path uses the NVML library from the driver,
sampling total device memory and board power. Use a single idle GPU.
"""

import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .prism import ROOT, write_json, PRESETS, build_if_needed


class GPU:
    def __init__(self, number=0):
        self.lib = ct.CDLL("libnvidia-ml.so.1")
        self.device = ct.c_void_p()
        self.call("nvmlInit_v2")
        self.call("nvmlDeviceGetHandleByIndex_v2", number, ct.byref(self.device))
        self.buffer = (ct.c_ulonglong * 3)()
        self.power = ct.c_uint()

    def call(self, name, *args):
        status = getattr(self.lib, name)(*args)
        if status:
            raise RuntimeError(f"{name} returned {status}")

    def sample(self):
        self.call("nvmlDeviceGetMemoryInfo", self.device, ct.byref(self.buffer))
        status = self.lib.nvmlDeviceGetPowerUsage(self.device, ct.byref(self.power))
        return self.buffer[2], self.power.value * 0.001 if status == 0 else None

    def close(self):
        self.call("nvmlShutdown")


def measure(base, ka, gpu, args):
    folder = base / f"k{ka:g}"
    if folder.exists():
        raise FileExistsError(folder)
    cmd = [
        sys.executable,
        str(ROOT / "prism"),
        "--ka",
        str(ka),
        "--device",
        args.device,
        "--threads",
        str(args.threads),
        "--preset",
        args.preset,
        "--discard-t",
        "--out",
        str(folder),
    ]
    if args.paired_assembly:
        cmd.append("--paired-assembly")
    if args.mixed_assembly:
        cmd.append("--mixed-assembly")
    if getattr(args, "gpu_weights", False):
        cmd.append("--gpu-weights")
    if args.schur:
        cmd.append("--schur")
    if args.schur_stream:
        cmd.append("--schur-stream")
    if args.block_lu:
        cmd.append("--block-lu")
    if args.pinned_transfer:
        cmd.append("--pinned-transfer")
    if args.lu_scratch is not None:
        cmd.extend(["--lu-scratch", str(args.lu_scratch)])
    if args.lu_cache_gib is not None:
        cmd.extend(["--lu-cache-gib", str(args.lu_cache_gib)])
    if args.memory_gib is not None:
        cmd.extend(["--memory-gib", str(args.memory_gib)])
    if args.gpu_tile:
        cmd.extend(["--gpu-tile", str(args.gpu_tile)])
    if args.weight_storage != "auto":
        cmd.extend(["--weight-storage", args.weight_storage])
    if args.residual_sites:
        cmd.extend(["--residual-sites", args.residual_sites])
    if args.azimuth_batch:
        cmd.extend(["--azimuth-batch", str(args.azimuth_batch)])
    if args.step:
        cmd.extend(["--step", str(args.step)])
    if args.batch:
        cmd.extend(["--batch", str(args.batch)])
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_WAIT_POLICY="PASSIVE",
        LC_NUMERIC="C",
    )
    log = folder.with_suffix(".log") if ka == int(ka) else Path(str(folder) + ".log")
    usage = Path(str(folder) + ".usage")
    command = ["/usr/bin/time", "-o", str(usage), "-f", "%M %U %S %e", *cmd]
    print(folder.name, "start", flush=True)
    stats = dict(ka=ka, preset=args.preset, device=args.device, threads=args.threads)
    with log.open("w") as stream:
        samples = []
        if gpu:
            samples.append((time.monotonic(), *gpu.sample()))
        with subprocess.Popen(command, env=env, stdout=stream, stderr=subprocess.STDOUT) as proc:
            if gpu:
                while True:
                    try:
                        proc.wait(timeout=args.interval)
                        break
                    except subprocess.TimeoutExpired:
                        samples.append((time.monotonic(), *gpu.sample()))
            code = proc.wait()
    if gpu:
        samples.append((time.monotonic(), *gpu.sample()))
        stats.update(
            gpu_total_bytes=gpu.buffer[0],
            gpu_baseline_bytes=samples[0][1],
            gpu_peak_bytes=max(s[1] for s in samples),
            observations=len(samples),
            interval_s=args.interval,
        )
        stats["gpu_additional_bytes"] = stats["gpu_peak_bytes"] - stats["gpu_baseline_bytes"]
        if all(s[2] is not None for s in samples):
            joules = sum((b[0] - a[0]) * 0.5 * (b[2] + a[2]) for a, b in zip(samples, samples[1:]))
            stats.update(board_energy_j=joules, board_max_w=max(s[2] for s in samples))
    rss, user, system, elapsed = map(float, usage.read_text().splitlines()[-1].split())
    stats.update(
        rss_bytes=int(rss) * 1024, user_s=user, system_s=system, elapsed_s=elapsed, exit_code=code
    )
    if code:
        stats["failure"] = log.read_text().splitlines()[-6:]
        print(folder.name, "failed", stats["failure"][:2], flush=True)
        return stats
    if list(folder.glob("s?p?.bin*")) or (folder / "traces.bin").exists():
        raise ValueError(f"unexpected T or current files in {folder}")
    meta = json.loads((folder / "surface.json").read_text())
    summary = json.loads((folder / "summary.json").read_text())
    for name in (
        "points",
        "unknowns",
        "step",
        "order",
        "max_m",
        "largest_block",
        "mixed_assembly",
        "paired_assembly",
        "schur",
        "schur_stream",
        "block_lu",
        "block_staged_bytes",
        "block_spill_bytes",
        "block_written_bytes",
        "block_read_bytes",
        "lu_pinned_bytes",
        "lu_transfer_to_gpu_bytes",
        "lu_transfer_from_gpu_bytes",
        "compact_angular",
        "reciprocal_storage",
        "host_coefficient_bytes",
        "reduced_weights",
        "geometry_resident",
        "gpu_weights",
        "direct_weights",
        "product_images",
        "product_rows",
        "product_samples",
        "product_batches",
        "product_peak_bytes",
        "product_upload_bytes",
        "product_download_bytes",
        "product_plan_s",
        "product_integrate_s",
        "product_finish_s",
        "geometry_grouped",
        "geometry_uploads",
        "geometry_transfer_bytes",
        "residual_sites",
        "residual_max",
        "residual_s",
        "host_reduced",
        "max_schur_cross",
        "gpu_tile",
        "min_tile",
        "gpu_pack",
        "gpu_array_bytes",
        "near_bytes",
        "angular_bytes",
        "angular_batch",
        "azimuth_batch",
        "initial_s",
        "near_s",
        "assembly_s",
        "waves_s",
        "solve_s",
        "projection_s",
        "pack_s",
        "angular_s",
        "total_s",
        "diagnostics_s",
    ):
        if name in meta:
            stats[name] = meta[name]
    for name in ("wall_s", "balance", "csca", "cext", "ldr_180", "integral_rel"):
        stats[name] = summary[name]
    stats["factor_rows"] = meta.get(
        "factor_rows", meta["largest_block"] // (2 if meta.get("schur") else 1)
    )
    stats["lu_bytes"] = (meta["bits"] // 4) * stats["factor_rows"] ** 2
    stats["output_bytes"] = sum(x.stat().st_size for x in folder.iterdir() if x.is_file())
    print(
        folder.name,
        f"{stats['wall_s']:.3f}s RSS {rss / 2**20:.3f} GiB GPU {stats.get('gpu_peak_bytes', 0) / 2**30:.3f} GiB",
        flush=True,
    )
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--ka", type=float, nargs="+", required=True)
    parser.add_argument("--preset", choices=list(PRESETS), default="fast")
    parser.add_argument("--threads", "-j", type=int, default=8)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--gpu-index", type=int, default=0, help="physical NVML index for monitoring")
    parser.add_argument("--paired-assembly", action="store_true")
    parser.add_argument("--mixed-assembly", action="store_true")
    parser.add_argument("--gpu-weights", action="store_true")
    parser.add_argument("--schur", action="store_true")
    parser.add_argument("--schur-stream", action="store_true")
    parser.add_argument("--block-lu", action="store_true")
    parser.add_argument("--pinned-transfer", action="store_true")
    parser.add_argument("--lu-scratch", type=Path)
    parser.add_argument("--lu-cache-gib", type=float)
    parser.add_argument("--memory-gib", type=float)
    parser.add_argument("--gpu-tile", type=int)
    parser.add_argument("--residual-sites")
    parser.add_argument(
        "--weight-storage", choices=["auto", "stream", "resident", "grouped"], default="auto"
    )
    parser.add_argument("--azimuth-batch", type=int)
    parser.add_argument("--step", type=float)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--interval", type=float, default=0.1)
    args = parser.parse_args()
    if not (args.interval > 0 and args.threads > 0 and min(args.ka) > 0):
        parser.error("interval, ka and threads must be positive")
    if len({f"{x:g}" for x in args.ka}) != len(args.ka):
        parser.error("sizes must be distinct")
    binary = ROOT / "build" / ("prism_cuda" if args.device == "cuda" else "prism")
    build_if_needed(binary, "gauss")
    gpu = GPU(args.gpu_index) if args.device == "cuda" else None
    try:
        args.out.mkdir(parents=True, exist_ok=False)
        runs = []
        for k in args.ka:
            runs.append(measure(args.out, k, gpu, args))
            write_json(args.out / "scaling.json", runs)
        if any(s["exit_code"] for s in runs):
            raise SystemExit(1)
    finally:
        if gpu:
            gpu.close()


if __name__ == "__main__":
    main()
