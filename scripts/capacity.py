"""Size dense prism calculations without a CUDA installation or a test solve.

Examples
--------
python3 -m scripts.capacity --ka 80 160 200 220 240 300
python3 -m scripts.capacity --preset fast standard fine --range 80 301 --csv plans.csv

Bytes describe arrays, without a GPU context, allocator overhead or OS caches.
The ordinary and streamed Schur tests use *free* VRAM after initialization.
A pass of these necessary tests is not a guarantee of success. All estimates
use no T files, the native Gauss integration and a nonabsorbing prism.
"""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess

from .prism import BINARY, PRESETS, parameters, polar_batch, build_if_needed, GIB
from .cases import ASPECT

MIB = 2**20


def plan(ka, preset="fast", index=1.3116, aspect=ASPECT, threads=8, fp64=False, full_weights=False):
    for v in (ka, aspect, index):
        if not (math.isfinite(v) and v > 0):
            raise ValueError("ka, aspect and index must be finite and positive")
    if threads < 1:
        raise ValueError("need at least one thread")
    p = parameters(ka, aspect, index, preset)
    if p["lmax"] > 440 or ka > 500:
        raise ValueError(f"{preset} ka={ka:g} requires L={p['lmax']} (limits L<=440 and ka<=500)")
    p.update(ka=ka, aspect=aspect, index=index, threads=threads)
    cmd = [BINARY, "--plan-json", "--skip-t-files", "--low-memory", "--reciprocal"]
    if fp64:
        cmd.append("--fp64")
    cmd.extend(["--angular-batch", str(polar_batch(p["lmax"], p["mmax"]))])
    for key, value in p.items():
        cmd.extend(["--" + key, str(value)])
    build_if_needed(BINARY, "gauss")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    info = json.loads(subprocess.check_output(cmd, env=env))
    n = info["largest_block"]
    m = n // 2
    q = info["max_rhs"]
    b = 16 if fp64 else 8
    wave = info["wave_input_bytes"]
    # One LU plus a pair of one-column wave panels, pivots not included.
    # Schur projection keeps two half-sized currents concurrently.
    direct = b * (n * n + 2 * n + q) + wave + 128 * MIB
    stream = max(
        b * 2 * m**2 + 128 * MIB,
        b * max(m**2 + m * q, 2 * m * q) + wave + 256 * MIB,
    ) + b * max(2 * m, m + q)
    reduced = not (fp64 or full_weights) and 0.8 <= index <= 2 and abs(index - 1) >= 0.02
    near = info["near_bytes"] // (2 if reduced else 1)

    def weights(size):
        return size + min(size, 128 * MIB)

    base = (
        info["tiled_host_base_bytes"]
        - weights(info["near_bytes"])
        + weights(near)
        + info["compact_bytes"]
    )
    host = base + b * q**2
    d = 4 * ((n // 8 + 1) // 2)
    tiles = b * d * (9 * d + 4 * q)
    floor = b * d * (3 * d + 1) + wave + 384 * MIB
    return dict(
        preset=preset,
        ka=ka,
        bits=64 if fp64 else 32,
        reduced_weights=int(reduced),
        aspect=aspect,
        index=index,
        threads=threads,
        step=p["step"],
        points=info["points"],
        unknowns=info["unknowns"],
        L=info["order"],
        M=info["max_m"],
        n=n,
        q=q,
        matrix_gib=b * n**2 / GIB,
        two_quarters_gib=2 * b * m**2 / GIB,
        t_payload_gib=info["t_payload_bytes"] / GIB,
        near_gib=near / GIB,
        coefficients_gib=info["compact_bytes"] / GIB,
        direct_floor_gib=direct / GIB,
        stream_floor_gib=stream / GIB,
        block_floor_gib=floor / GIB,
        tiled_ram_gib=host / GIB,
        stream_ram_gib=(host + info["schur_stage_bytes"]) / GIB,
        block_ram_gib=(base + max(tiles, b * (4 * d * q + q * q))) / GIB,
        block_spill_gib=tiles / GIB,
        spill_ram_gib=(host + 32 * MIB) / GIB,
        lu_tflop=40 / 3 * n**3 / 1e12,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sizes = parser.add_mutually_exclusive_group()
    sizes.add_argument("--ka", nargs="+", type=float)
    sizes.add_argument("--range", nargs=2, type=int, metavar=("FROM", "TO"), help="inclusive integers")
    parser.add_argument("--preset", nargs="+", default=["fast"], choices=PRESETS)
    parser.add_argument("--aspect", type=float, default=ASPECT)
    parser.add_argument("--index", type=float, default=1.3116)
    parser.add_argument("--threads", "-j", type=int, default=8)
    parser.add_argument("--fp64", action="store_true")
    parser.add_argument(
        "--full-weights", action="store_true", help="double workspace for ordinary kernel assembly"
    )
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--free-gib", type=float, help="free GPU memory after CUDA initialization")
    args = parser.parse_args()
    values = args.ka or [80, 100, 120, 140, 160, 180, 190, 200, 220, 230, 240, 260, 280, 300]
    if args.range:
        start, stop = args.range
        if not 1 <= start <= stop <= 500:
            parser.error("range must be within 1..500")
        values = range(start, stop + 1)
    if args.free_gib is not None and not 0 < args.free_gib < math.inf:
        parser.error("invalid free memory")
    rows = []
    for preset in args.preset:
        for ka in values:
            if args.range and parameters(ka, args.aspect, args.index, preset)["lmax"] > 440:
                break
            try:
                row = plan(
                    ka, preset, args.index, args.aspect, args.threads, args.fp64, args.full_weights
                )
            except ValueError as exc:
                parser.error(str(exc))
            if args.free_gib:
                row["direct_fits_floor"] = int(row["direct_floor_gib"] <= args.free_gib)
                row["stream_fits_floor"] = int(row["stream_floor_gib"] <= args.free_gib)
                row["block_fits_floor"] = int(row["block_floor_gib"] <= args.free_gib)
            rows.append(row)
    if not rows:
        parser.error("no valid sizes")
    if args.csv:
        with args.csv.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(f"{len(rows)} plans written to {args.csv}")
        return
    print("GiB, estimates for panel mode. T column gives optional complex128 output.")
    print(
        "preset       ka       sites       n   L    LU   2/4   host  Schur-host 4-block-host  spill     T"
        + ("   fits-floor" if args.free_gib else "")
    )
    for d in rows:
        extra = ""
        if args.free_gib:
            extra = "   " + (
                "direct"
                if d["direct_fits_floor"]
                else "Schur"
                if d["stream_fits_floor"]
                else "block"
                if d["block_fits_floor"]
                else "none"
            )
        print(
            f"{d['preset']:<9} {d['ka']:6g} {d['points']:10d} {d['n']:7d} {d['L']:3d}"
            f" {d['matrix_gib']:5.2f} {d['two_quarters_gib']:5.2f} {d['tiled_ram_gib']:6.2f}"
            f" {d['stream_ram_gib']:11.2f} {d['block_ram_gib']:12.2f} {d['block_spill_gib']:6.2f} {d['t_payload_gib']:6.2f}{extra}"
        )


if __name__ == "__main__":
    main()
