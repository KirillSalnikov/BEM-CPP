"""Validate one ka=200 mirror block against the published staged IITM plan.

The native solver and its own promotion/validation routines are imported
from the given IITM checkout. Only a single irrep is evaluated, without
angular contraction. All the intermediate matrices are temporary.
"""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

from .blocks import block_error, load
from .cases import ASPECT
from .prism import ROOT, build_if_needed, parameters, write_json
from .sector import gpu_environment, selected

GIB = 2**30


def unitarity(path, count=4):
    """Probe S^H S-I on an untruncated file. S=I+2T up to a unitary basis change."""
    _, _, _, t = load(path)
    n = len(t)
    rng = np.random.default_rng(20261221)
    probes = np.array([1.0, -1.0, 1j, -1j])[rng.integers(0, 4, size=(n, count))]
    y = probes.copy()
    # Avoid a contiguous copy of a potentially many-GiB, unaligned memmap.
    for i in range(0, n, 128):
        s = slice(i, i + 128)
        y += 2 * (t[:, s] @ probes[s])
    difference = y - probes
    norm = np.linalg.norm(difference, axis=0)
    for i in range(0, n, 128):
        s = slice(i, i + 128)
        difference[s] += 2 * (t[:, s].T @ y.conj()).conj()
    d = np.linalg.norm(difference, axis=0)
    return dict(
        sample_count=count,
        relative_to_incident=(d / np.sqrt(n)).tolist(),
        relative_to_scattered=[float(x / y) if y > 0 else None for x, y in zip(d, norm)],
    )


def measure(repo, output, root, threads, preset, gpu_weights=False, sector=3):
    binary = ROOT / "build" / "prism_cuda"
    build_if_needed(binary, "gauss")
    source = repo / "experiments" / "radial_order"
    sys.path.insert(0, str(source))
    from staged_column import promote, saved_layer

    plan = json.loads((source / "ka200.json").read_text())
    ka, index, aspect = (plan[k] for k in ("ka", "index", "aspect"))
    stages = plan["stages"]
    if (ka, index, aspect, plan["nr"], plan["nt"], plan["radial_grid"], stages) != (
        200,
        1.3116,
        ASPECT,
        1200,
        1920,
        "midpoint",
        [[300, 120], [340, 750], [368, 1200]],
    ):
        raise ValueError("the ka=200 staged plan differs from the tested plan")
    if shutil.disk_usage(root).free < 18 * GIB:
        raise OSError("the two temporary IITM blocks need 18 GiB of free space")
    filename = f"s{sector}p0.bin"
    surface = root / "surface"
    cmd = [
        binary,
        "--ka",
        ka,
        "--index",
        index,
        "--aspect",
        aspect,
        "--threads",
        threads,
        "--block",
        2 * sector,
        "--out",
        surface,
        "--reciprocal",
        "--paired-assembly",
        "--residual-sites",
        64,
    ]
    if gpu_weights:
        cmd.append("--gpu-weights")
    for option, value in parameters(ka, aspect, index, preset).items():
        cmd.extend(["--" + option, value])
    started = time.perf_counter()
    with (output / "surface.log").open("x") as stream:
        subprocess.run(list(map(str, cmd)), stdout=stream, stderr=subprocess.STDOUT, check=True)
    surface_time = time.perf_counter() - started
    meta = json.loads((surface / "surface.json").read_text())
    if not (meta["block"] == 2 * sector and 0 <= meta["residual_max"] < 2e-5):
        raise ArithmeticError("wrong sector or invalid surface residual")
    for name in ("surface.json", "residual.json"):
        shutil.copyfile(surface / name, output / name)
    # Keep a thin surface result while the IITM blocks are promoted.
    stats = dict(
        ka=ka,
        order=stages[-1][0],
        nr=plan["nr"],
        nt=plan["nt"],
        rule=plan["radial_grid"],
        sector=sector,
        parity=0,
        plan=plan,
        threads=threads,
        preset=preset,
        stages=[],
        surface_s=surface_time,
        surface_residual=meta["residual_max"],
        surface_ldr=None,
        surface_points=meta["points"],
        surface_L=meta["order"],
    )
    print(filename, "surface", surface_time, meta["residual_max"], flush=True)
    prior = None
    start = 0
    for order, stop in stages:
        t = time.perf_counter()
        env = gpu_environment(threads, plan["nr"], 0.001)
        # Match the published replay200.py 'id' settings, including defaults.
        for key in ("IITM_PHASE_FIT", "IITM_CONTACT_MIX"):
            env.pop(key, None)
        seed = None
        if prior:
            seed = root / f"promoted_{order}.bin"
            promote(prior, seed, order, start, sector)
            if saved_layer(seed, plan, order, sector, 0, start) != start:
                raise ArithmeticError("wrong promoted block")
            prior.unlink()
            env["IITM_BENCH_SEED"] = str(seed)
        folder = root / f"L{order}"
        folder.mkdir()
        promoted = time.perf_counter() - t
        cmd = [
            repo / "build/iitm_hex_cuda",
            ka,
            index,
            aspect,
            order,
            plan["nr"],
            plan["nt"],
            sector,
            0,
            "cuda",
            folder,
            stop,
            plan["radial_grid"],
        ]
        logfile = output / f"L{order}.log"
        t = time.perf_counter()
        with logfile.open("x") as log:
            subprocess.run(
                list(map(str, cmd)), env=env, stdout=log, stderr=subprocess.STDOUT, check=True
            )
        elapsed = time.perf_counter() - t
        prior = folder / filename
        if saved_layer(prior, plan, order, sector, 0, stop) != stop:
            raise ArithmeticError("stage did not complete")
        if seed:
            seed.unlink()
        log = logfile.read_text()
        item = dict(
            order=order,
            first=start + 1,
            last=stop,
            time_s=elapsed,
            promotion_s=promoted,
            interpolations=log.count("angular id n="),
            retries=log.count("retrying"),
            output_bytes=prior.stat().st_size,
        )
        stats["stages"].append(item)
        write_json(output / "stages.json", stats)
        print(item, flush=True)
        start = stop
    info = block_error(surface / filename, prior)
    info.update(
        solve_s=sum(r["time_s"] for r in stats["stages"]),
        multiplicity=1,
        rows=selected(
            surface / filename, prior, levels=(3, 10, 30, 60, 100, 150, 180, 200, 225, 250, 270, 285)
        ),
    )
    stats.update(
        blocks=[info],
        full_error=info["full_error"],
        tail=info["tail"],
        surface_unitarity=unitarity(surface / filename),
        iitm_unitarity=unitarity(prior),
        elapsed_s=time.perf_counter() - started,
    )
    write_json(output / "comparison.json", stats)
    print("relative common and full error", info["common_error"], info["full_error"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("iitm", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--threads", "-j", type=int, default=8)
    parser.add_argument("--preset", choices=["fast", "standard"], default="fast")
    parser.add_argument("--sector", choices=(0, 3), type=int, default=3)
    parser.add_argument("--gpu-weights", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=args.scratch, prefix="prism-staged-") as name:
        measure(
            args.iitm.resolve(),
            args.output.resolve(),
            Path(name).resolve(),
            args.threads,
            args.preset,
            args.gpu_weights,
            args.sector,
        )


if __name__ == "__main__":
    main()
