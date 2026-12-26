"""Check unprojected T blocks and surface currents against ordinary CUDA LU.

Temporary files exist only within a private directory. The high-order small
case exercises right sides wider than a block row and non-multiple panels.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from .prism import ROOT, write_json
from .audit_surface import Traces
from .blocks import compare
from .mean_surface import error


def check(
    output, ka, scratch=None, threads=8, fp64=False, high=False, grouped=False, gpu_weights=False
):
    if output.exists():
        raise FileExistsError(output)
    if not 0 < ka <= 100:
        raise ValueError("intended for small cross checks through ka=100")
    cmd = [
        sys.executable,
        str(ROOT / "prism"),
        "--device",
        "cuda",
        "--ka",
        str(ka),
        "--threads",
        str(threads),
        "--raw",
        "--probes",
        "3",
        "--engine",
        "gauss",
        "--fp64" if fp64 else "--mixed-assembly",
    ]
    if high:
        if ka > 12:
            raise ValueError("high-mode test is for a small particle")
        cmd.extend(["--lmax", "53", "--mmax", "52"])
    stats = []
    with tempfile.TemporaryDirectory(dir=scratch, prefix="prism-lu-check-") as tmp:
        base = Path(tmp)
        width = "17" if high else "512"
        for name, options in [
            ("direct", []),
            *([("quadrature", [])] if gpu_weights else []),
            ("panels", ["--gpu-tile", width]),
            ("schur", ["--schur", "--gpu-tile", width]),
            ("stream", ["--schur-stream", "--gpu-tile", width]),
            ("block", ["--block-lu", "--gpu-tile", width]),
            (
                "spill",
                ["--block-lu", "--gpu-tile", width, "--lu-scratch", tmp, "--lu-cache-gib", "0.00031"],
            ),
        ]:
            folder = base / name
            if name == "spill":
                # Intentionally exercise host/file staging even on a large GPU.
                options.extend(["--lu-vram-gib", "0"])
            test_groups = grouped and name in ("block", "spill")
            if test_groups:
                options.extend(["--weight-storage", "grouped", "--pinned-transfer"])
            if gpu_weights and name != "direct":
                options.append("--gpu-weights")
            subprocess.run([*cmd, *options, "--out", folder], check=True)
            traces = Traces(folder)
            data = np.column_stack([traces.j.reshape(-1), traces.b.reshape(-1)])
            angular = np.loadtxt(folder / "mueller.csv", delimiter=",", skiprows=1)[:, 1:]
            if name == "direct":
                current = data
                standard = angular
                continue
            detail = compare(folder, base / "direct")
            meta = json.loads((folder / "surface.json").read_text())
            delta = error(angular, standard)
            diff = dict(
                name=name,
                ka=ka,
                L=meta["order"],
                M=meta["max_m"],
                bits=meta["bits"],
                block=meta["largest_block"],
                factor=meta["factor_rows"],
                tile=meta["min_tile"],
                time_s=meta["total_s"],
                max_cross=meta["max_schur_cross"],
                spill_bytes=meta["block_spill_bytes"],
                geometry_grouped=meta["geometry_grouped"],
                gpu_weights=meta["gpu_weights"],
                direct_weights=meta["direct_weights"],
                geometry_transfer_bytes=meta["geometry_transfer_bytes"],
                lu_pinned_bytes=meta["lu_pinned_bytes"],
                lu_transfer_to_gpu_bytes=meta["lu_transfer_to_gpu_bytes"],
                lu_transfer_from_gpu_bytes=meta["lu_transfer_from_gpu_bytes"],
                t_error=detail["relative_frobenius"],
                block_errors=[b["full_error"] for b in detail["blocks"]],
                current_error=float(np.linalg.norm(data - current) / np.linalg.norm(current)),
                max_over_m11=delta["max_over_m11"],
            )
            print(json.dumps(diff, allow_nan=False), flush=True)
            stats.append(diff)
            tol = 2.0e-10 if fp64 else 2.0e-4
            if max(diff["t_error"], diff["current_error"]) > tol or diff["max_over_m11"] > 2e-4:
                raise ArithmeticError(f"CUDA {name} differs from LU")
            if name == "spill" and (not diff["spill_bytes"] or list(base.glob("prism-lu-*"))):
                raise ArithmeticError("expected anonymous factor files")
            if test_groups and not (
                diff["geometry_grouped"] and diff["lu_pinned_bytes"]
                and (diff["lu_transfer_to_gpu_bytes"] or meta["lu_cached_upper_tiles"])
                and diff["lu_transfer_from_gpu_bytes"]
            ):
                raise ArithmeticError("grouped weights or pinned transfers not exercised")
            for file in list(folder.glob("s?p?.bin")) + [folder / "traces.bin"]:
                file.unlink()
    write_json(output, stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ka", type=float, default=8)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--fp64", action="store_true")
    parser.add_argument("--high", action="store_true")
    parser.add_argument(
        "--gpu-weights",
        action="store_true",
        help="also compare FP64 CUDA quadrature with fresh CPU tables",
    )
    parser.add_argument(
        "--grouped",
        action="store_true",
        help="exercise grouped weights and a pinned window in both block solves",
    )
    parser.add_argument("--threads", "-j", type=int, default=8)
    check(**vars(parser.parse_args()))
