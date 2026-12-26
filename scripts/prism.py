"""Full-wave scattering by a homogeneous nonmagnetic regular hexagonal prism."""

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

from .cases import ASPECT, WAVE
from .mean_surface import mean, gauss_mean, error, SO3

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "build" / "prism"
GIB = 2**30
NATIVE_MAX_DEGREE = 624
# Maximum centre spacing in k0^-1 units at m=1.3116, mapping parameter,
# correction radius, quadrature margin and angular transition widths.
PRESETS = {
    "fast": (2.30, 6, 9, 10, 0.72, 2.35),
    "standard": (2.14, 7, 10, 11, 2.35, 3.5),
    "fine": (1.90, 8, 12, 12, 3.5, 4.5),
}


def column_width(x, aspect, cavity_mu=0.0):
    """Width across flats in k0 units at fixed material volume."""
    if not 0 <= cavity_mu < 1:
        raise ValueError("--cavity-mu must be in [0,1)")
    return x * (8 * math.pi / (3 * math.sqrt(3) * aspect * (1 - cavity_mu / 3))) ** (1 / 3)


def parameters(x, aspect, index, preset, cavity_mu=0.0):
    step, edge, near, margin, l_tail, m_tail = PRESETS[preset]
    width = column_width(x, aspect, cavity_mu)
    radius = width / math.sqrt(3)
    outer = math.hypot(radius, 0.5 * width * aspect)
    if x < 60:
        step *= min(1.0, 0.6 + x / 130)
        l_tail = max(3.2, l_tail)
        m_tail = max(3.6, m_tail)
    step *= 1.3116 / max(index, 1.0)
    order = max(6, math.ceil(outer + l_tail * outer ** (1 / 3)))
    mmax = min(order, max(3, math.ceil(radius + m_tail * radius ** (1 / 3))))
    return dict(step=step, edge=edge, near=near, margin=margin, lmax=order, mmax=mmax)


def angular_bytes(order, mmax, threads, batch=0):
    """Dominant live arrays of the paired D6h contraction."""
    l = order
    v = l // 3
    dm = 16 * l * l * 8 * (2 * l + 3)
    panel = 2 * 16 * l * 4 * (2 * l + 3) * 32
    offsets = 8 * (2 * l + 1) * (2 * v + 1) * l
    auxiliary = 16 * l * 4 * 32 * threads + 16 * (l * (l + 2) // 6 + 2) * (l // 3 + 40)
    # For each nonnegative v/6 and t there are l-max(1,|t|)+1
    # outgoing degrees and l-max(1,|t-v|)+1 incident degrees.
    group = [
        sum(
            (l + 1 - max(1, abs(t))) * (l + 1 - max(1, abs(t - 6 * i)))
            for t in range(6 * i - mmax, mmax + 1)
        )
        for i in range(mmax // 3 + 1)
    ]
    if not batch:
        batch = 8 if l > 300 else len(group)
    packed = 2 * 16 * max(sum(group[i : i + batch]) for i in range(0, len(group), batch))
    return dm + panel + packed + offsets + auxiliary


def polar_batch(order, mmax):
    """Keep offsets within the 32-bit angular kernels even for high orders."""
    n = 8 * ((order + 8) // 8)
    k = 8 * ((2 * order + 8) // 8)
    e = 8 * ((2 * mmax + 8) // 8)
    # At high orders the native integrator splits the Fourier characters
    # before dispatch. One polar node always fits the checked native limit.
    return max(1, min(8, (2**31 - 1) // max(n * k * e, 8 * k * k * (mmax // 3 + 1))))


def available():
    from .facets import available as available_ram

    return available_ram()


def build_if_needed(binary, engine):
    targets = [binary] + ([SO3] if engine == "mstm" else [])
    if any(not f.is_file() for f in targets):
        subprocess.run(
            ["make", *(str(f.relative_to(ROOT)) for f in targets)],
            cwd=ROOT,
            check=True,
            stdout=sys.stderr,
        )


def lu_options(blocked, bits, vram_gib=None, gemm=None):
    """Options shared by spherical and plane-wave CUDA block solves."""
    if not blocked and (vram_gib is not None or gemm is not None):
        raise ValueError("--lu-vram-gib and --lu-gemm require --block-lu")
    options = []
    if vram_gib is not None:
        if type(vram_gib) not in (int, float) or not 0 <= vram_gib < 2**30:
            raise ValueError("--lu-vram-gib must be a nonnegative, finite cache limit")
        options.extend(["--lu-vram-bytes", str(int(vram_gib * GIB))])
    if gemm is not None:
        if gemm not in ("auto", "standard", "3m") or (gemm == "3m" and bits != 32):
            raise ValueError("--lu-gemm requires auto, standard or 3m (FP32 only)")
        options.extend(["--lu-gemm", gemm])
    return options


def lu_report(meta):
    return {k: v for k, v in meta.items() if k.startswith(("lu_", "block_"))}


def make_plan(args):
    opts = parameters(args.ka, args.aspect, args.index, args.preset, args.cavity_mu)
    for k in list(opts):
        if getattr(args, k) is not None:
            opts[k] = getattr(args, k)
    if args.mmax is None:
        opts["mmax"] = min(opts["mmax"], opts["lmax"])
    opts.update(
        ka=args.ka,
        aspect=args.aspect,
        index=args.index,
        wavelength=args.wavelength,
        threads=args.threads,
        probes=args.probes,
        cap=args.cap,
        cavity_mu=args.cavity_mu,
        base=args.base,
    )
    cmd = [str(BINARY if args.device == "cpu" else BINARY.with_name("prism_cuda"))]
    for key, value in opts.items():
        cmd.extend(["--" + key.replace("_", "-"), str(value)])
    if args.host_assembly or args.check_assembly:
        if args.device != "cuda":
            raise ValueError("assembly options require --device cuda")
        cmd.append("--host-assembly" if args.host_assembly else "--check-assembly")
    if args.gpu_weights:
        if args.device != "cuda" or args.host_assembly:
            raise ValueError("--gpu-weights requires CUDA device assembly")
        cmd.append("--gpu-weights")
    if args.gpu_tile is not None:
        if (
            args.device != "cuda"
            or args.host_assembly
            or args.check_assembly
            or not 1 <= args.gpu_tile <= 65535
        ):
            raise ValueError(
                "--gpu-tile requires CUDA device assembly and a positive width up to 65535"
            )
        cmd.extend(["--gpu-tile", str(args.gpu_tile)])
    if args.weight_storage != "auto":
        if args.device != "cuda" or args.host_assembly or args.check_assembly:
            raise ValueError("--weight-storage needs CUDA device assembly")
        if args.weight_storage == "grouped" and not args.block_lu:
            raise ValueError("grouped weights require --block-lu")
        cmd.extend(["--weight-storage", args.weight_storage])
    if args.residual_sites:
        cmd.extend(["--residual-sites", str(args.residual_sites)])
    if args.mixed_assembly or args.paired_assembly:
        if args.device != "cuda" or args.fp64 or args.host_assembly:
            raise ValueError("mixed assembly requires CUDA with single precision")
        cmd.append("--paired-assembly" if args.paired_assembly else "--mixed-assembly")
    if args.block_lu and (args.schur or args.schur_stream):
        raise ValueError("choose either --block-lu or --schur")
    if args.schur or args.schur_stream or args.block_lu:
        if args.device != "cuda" or args.host_assembly or args.check_assembly or args.paired_assembly:
            raise ValueError("block elimination needs plain or mixed CUDA assembly")
        cmd.append(
            "--block-lu" if args.block_lu else "--schur-stream" if args.schur_stream else "--schur"
        )
    cmd.extend(lu_options(args.block_lu, 64 if args.fp64 else 32, args.lu_vram_gib, args.lu_gemm))
    if args.economy_gpu_gib is not None:
        if not (0 < args.economy_gpu_gib < 2**30 and args.block_lu and args.mixed_assembly
                and args.low_memory and args.gpu_weights and args.lu_scratch is not None
                and args.weight_storage == "stream" and args.engine in ("gauss", "none")
                and not (args.fp64 or args.probes)):
            raise ValueError("T economy needs FP32 CUDA mixed block LU, low memory, streamed GPU "
                             "weights, scratch and either Gauss averaging or T output")
        cmd.extend(["--economy-gpu-bytes", str(int(args.economy_gpu_gib * GIB))])
    if args.lu_scratch is not None:
        if not args.block_lu or not args.lu_scratch.is_dir():
            raise ValueError("--lu-scratch requires --block-lu and an existing directory")
        cmd.extend(["--lu-scratch", str(args.lu_scratch.resolve())])
    if args.pinned_transfer:
        if not args.block_lu:
            raise ValueError("--pinned-transfer needs --block-lu")
        cmd.append("--pinned-transfer")
    if args.lu_cache_gib is not None:
        if args.lu_scratch is None or not 0 <= args.lu_cache_gib < 2**30:
            raise ValueError("--lu-cache-gib needs a nonnegative size and --lu-scratch")
        cmd.extend(["--lu-cache-bytes", str(int(args.lu_cache_gib * GIB))])
    if not args.raw:
        cmd.append("--reciprocal")
    if args.fp64:
        cmd.append("--fp64")
    if args.low_memory:
        cmd.append("--low-memory")
    gauss = args.engine == "gauss"
    if args.azimuth_batch is not None:
        if not gauss or not 1 <= args.azimuth_batch <= 512:
            raise ValueError("--azimuth-batch needs Gauss averaging and a width between 1 and 512")
        cmd.extend(["--azimuth-batch", str(args.azimuth_batch)])
    if gauss:
        cmd.extend(["--angular-batch", str(args.batch or polar_batch(opts["lmax"], opts["mmax"]))])
        if args.discard_t and not args.audit:
            cmd.append("--skip-t-files")
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS=str(args.threads),
        OMP_NUM_THREADS=str(args.threads),
        MKL_NUM_THREADS=str(args.threads),
        GOTO_NUM_THREADS=str(args.threads),
        OMP_DYNAMIC="FALSE",
    )
    nbytes = available()
    budget = (
        args.memory_gib * GIB if args.memory_gib else (0.78 * nbytes if nbytes is not None else None)
    )
    if nbytes is not None:
        budget = min(nbytes, budget)
    if args.economy_gpu_gib is not None and gauss:
        # The compact coefficients are read back only after the LU stage.
        # Reserve headroom for the remaining mesh, diagnostics and panels.
        cap = int(.90 * budget) if budget else 32 * GIB
        if "--skip-t-files" not in cmd:
            cmd.extend(["--angular-host-bytes", str(max(1, cap))])
    emulate = args.device == "cuda" and getattr(args, "plan", False)
    if getattr(args, "plan", False):
        build_if_needed(BINARY, "none")
    while True:
        planner = [str(BINARY), "--plan-cuda", *cmd[1:]] if emulate else [*cmd, "--plan-json"]
        plan = json.loads(subprocess.check_output(planner, env=env))
        if (args.economy_gpu_gib is not None and gauss and getattr(args, "allow_replay", False)
                and "--skip-t-files" in cmd and budget and plan["array_bytes"] + 256 * 2**20 > budget):
            # The output request is unchanged. Release the LU storage before
            # replaying independent Fourier bands. run() removes the sectors
            # even on a failed solve when --discard-t was requested.
            cmd.remove("--skip-t-files")
            cmd.extend(["--angular-host-bytes", str(max(1, cap))])
            continue
        if (args.economy_gpu_gib is not None and args.lu_cache_gib is None
                and "--lu-cache-bytes" not in cmd and budget):
            # Start with a zero-cache bound. Spend only the remaining space
            # and leave one GiB for Python, BLAS and driver allocations.
            # Deferred averaging releases the factor cache before the first
            # band. Its memory can also serve as a cache during the solve.
            live = plan["lu_solve_host_bytes"] if plan.get("lu_deferred_average") else plan["array_bytes"]
            spare = max(0, int(budget) - live - GIB)
            cmd.extend(["--lu-cache-bytes", str(min(32 * GIB, spare))])
            continue
        if budget is None or plan["array_bytes"] + 256 * 2**20 <= budget:
            break
        if "--low-memory" not in cmd:
            cmd.append("--low-memory")
        elif gauss and args.device == "cpu" and not args.batch:
            pos = cmd.index("--angular-batch") + 1
            if cmd[pos] == "1":
                break
            cmd[pos] = str(int(cmd[pos]) // 2)
        else:
            break
    if gauss:
        batch = int(cmd[cmd.index("--angular-batch") + 1])
        so3 = plan["angular_bytes"]
        peak = plan["array_bytes"]
    elif args.engine == "none":
        batch, so3, peak = 0, 0, plan["array_bytes"]
    else:
        for batch in [args.batch] if args.batch else (0, 12, 6, 3, 1):
            so3 = angular_bytes(plan["order"], plan["max_m"], args.threads, batch)
            if not budget or so3 + 256 * 2**20 <= budget:
                break
        peak = max(plan["array_bytes"], so3)
    plan.update(
        angular_bytes=so3,
        estimated_peak_gib=(peak + 256 * 2**20) / GIB,
        engine=args.engine,
        so3_batch=batch,
        budget_gib=budget / GIB if budget is not None else None,
        low_memory="--low-memory" in cmd,
        parameters=opts,
    )
    return cmd, env, plan


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def disk_plan(folder, scratch, plan):
    """Same disk accounting in a dry run and before the first allocation."""
    location = next(p for p in (folder.resolve(), *folder.resolve().parents) if p.is_dir())
    temporary = plan.get("block_scratch_bytes", 0) + plan.get("lu_weight_scratch_bytes", 0)
    shared = not temporary or scratch.stat().st_dev == location.stat().st_dev
    files = plan["file_bytes"]
    peak = plan.get("lu_shared_peak_bytes", temporary + files) if shared and temporary else files
    available = shutil.disk_usage(location).free
    budget = shutil.disk_usage(scratch).free if temporary and not shared else available
    return dict(
        same_volume=shared, output_free_gib=available / GIB, output_peak_gib=peak / GIB,
        scratch_free_gib=budget / GIB, scratch_peak_gib=temporary / GIB,
        fits=available >= files + (16 << 20) and (
            not temporary or budget >= (peak if shared else temporary) + (256 << 20)
        ),
    )


def run(args):
    if args.engine == "auto":
        args.engine = "mstm" if args.fp64 else "gauss"
    if not args.plan:
        build_if_needed(BINARY if args.device == "cpu" else BINARY.with_name("prism_cuda"), args.engine)
    cmd, env, plan = make_plan(args)
    if args.plan:
        print(json.dumps(plan, indent=2, allow_nan=False))
        return
    folder = args.out if args.out else Path(f"prism_ka{args.ka:g}_{args.preset}")
    if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
        raise ValueError(f"output must be new or empty: {folder}")
    if plan["budget_gib"] is not None and plan["estimated_peak_gib"] > plan["budget_gib"]:
        raise MemoryError(
            f"estimated peak {plan['estimated_peak_gib']:.2f} GiB, "
            f"budget {plan['budget_gib']:.2f} GiB. See --plan and --memory-gib."
        )
    disk = plan["disk"] = disk_plan(folder, args.lu_scratch, plan)
    if not disk["fits"]:
        raise OSError("Недостаточно места для блоков LU и T-матрицы. Проверьте ./bem plan --brief "
                      "и выберите тома для -o и --lu-scratch")
    folder.mkdir(exist_ok=True, parents=True)
    write_json(folder / "plan.json", plan)
    try:
        return solve(args, cmd, env, plan, folder)
    finally:
        # A failed check or an interrupted MSTM run must not leave GiB of
        # matrices behind. Only touch this run's known temporary names.
        if args.discard_t and "--skip-t-files" not in cmd:
            for s in range(4):
                for h in range(2):
                    for suffix in (".bin", ".bin.tmp"):
                        (folder / f"s{s}p{h}{suffix}").unlink(missing_ok=True)
            if args.audit:
                (folder / "traces.bin").unlink(missing_ok=True)


def solve(args, cmd, env, plan, folder):
    cmd.extend(["--out", str(folder)])
    print(
        f"ka={args.ka:g}  {plan['points']} sites  {plan['largest_block']} rows  "
        f"L={plan['order']}  |m|<={plan['max_m']}  estimate {plan['estimated_peak_gib']:.2f} GiB",
        flush=True,
    )
    start = time.perf_counter()
    with (folder / "solver.log").open("w") as stream:
        subprocess.run(cmd, env=env, check=True, stdout=stream)
    setup = time.perf_counter() - start
    if args.engine == "none":
        data = json.loads((folder / "surface.json").read_text())
        summary = {k: data[k] for k in ("csca", "cext", "column_defect", "threads")}
        summary.update(engine="none", so3_s=0.0, ldr_180=None)
    elif args.engine == "gauss":
        a, summary = (
            gauss_mean(folder, theta=args.theta) if hasattr(args, "theta") else gauss_mean(folder)
        )
    else:
        extra = {"theta": args.theta} if hasattr(args, "theta") else {}
        a, summary = mean(folder, threads=args.threads, batch=plan["so3_batch"], **extra)
    wall = time.perf_counter() - start
    summary.update(wall_s=wall, solver_wall_s=setup, command=cmd, keep_t=not args.discard_t)
    if args.residual_sites:
        residual = json.loads((folder / "residual.json").read_text())
        summary.update(residual_max=residual["max_relative"], residual_sites=residual["sites"])
        if args.residual_limit is not None:
            summary["residual_passed"] = summary["residual_max"] <= args.residual_limit
    if args.reference:
        table = np.loadtxt(args.reference, delimiter=",", skiprows=1)
        if table.shape != (1801, 7) or not np.allclose(table[:, 0], np.linspace(0, 180, 1801)):
            raise ValueError("the reference must contain theta_deg and six columns on 0:0.1:180")
        summary.update(reference=str(args.reference), difference=error(a, table[:, 1:]))
    write_json(folder / "summary.json", summary)
    if args.residual_sites:
        print(
            f"maximum phase-coded residual {summary['residual_max']:.5g}, {summary['residual_sites']} sites"
        )
        if not summary.get("residual_passed", True):
            raise ArithmeticError("phase-coded FP64 residual exceeds the requested limit")
    print(
        f"{folder}  Csca={summary['csca']:.10g}  Cext={summary['cext']:.10g}  "
        f"LDR={summary['ldr_180']}  wall={wall:.3f}s",
        flush=True,
    )
    if args.audit:
        from .audit_surface import verify
        from threadpoolctl import threadpool_limits

        with threadpool_limits(args.threads):
            report = verify(folder, targets=192, angles=1024, mode_check=12)
        write_json(folder / "audit.json", report)
        print(
            f"RMS interior E={report['inside_e']['rms']:.4g}  "
            f"exterior H={report['outside_h']['rms']:.4g}",
            flush=True,
        )
    return folder


def site_count(value):
    if value == "all":
        return 2**31 - 1
    result = int(value)
    if not 0 <= result <= 2**31 - 1:
        raise argparse.ArgumentTypeError("expected an integer site count or all")
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ka", type=float, required=True, help="k0 times equal-volume radius")
    parser.add_argument("--aspect", type=float, default=ASPECT, help="height / width across flat sides")
    parser.add_argument(
        "--cavity-mu", type=float, default=0.0, help="two end pits, depth = mu*height/2, 0 <= mu < 1"
    )
    parser.add_argument("--index", type=float, default=1.3116, help="real relative refractive index")
    parser.add_argument(
        "--wavelength", type=float, default=WAVE, help="wavelength in the ambient medium, microns"
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--gpu-tile", type=int, help="CUDA mode panel width for low VRAM, e.g. 1024")
    parser.add_argument(
        "--gpu-weights",
        action="store_true",
        help="integrate near-panel product quadrature in FP64 on CUDA",
    )
    parser.add_argument(
        "--residual-sites",
        type=site_count,
        default=0,
        metavar="COUNT|all",
        help="CPU FP64 check of two phase combinations of actual solutions at representative sites",
    )
    parser.add_argument(
        "--residual-limit", type=float, help="fail if a checked relative residual exceeds this limit"
    )
    parser.add_argument(
        "--weight-storage",
        choices=["auto", "stream", "resident", "grouped"],
        default="auto",
        help="CUDA storage of immutable geometry and product weights across sectors",
    )
    parser.add_argument(
        "--block-lu", action="store_true", help="use CUDA block rows with local pivoting"
    )
    parser.add_argument("--economy-gpu-gib", type=float, help="adapt CUDA T slabs and bound array storage in GiB")
    parser.add_argument(
        "--pinned-transfer", action="store_true", help="use one 32 MiB page-locked buffer for block LU"
    )
    parser.add_argument(
        "--lu-vram-gib", type=float, help="cap optional device cache in GiB (0 disables it)"
    )
    parser.add_argument(
        "--lu-gemm", choices=("auto", "standard", "3m"), help="complex block updates (3m is FP32 only)"
    )
    parser.add_argument(
        "--lu-scratch",
        type=Path,
        help="allow --block-lu to stage factors on this filesystem in anonymous temporary files",
    )
    parser.add_argument(
        "--lu-cache-gib",
        type=float,
        help="with --lu-scratch keep this many GiB of factors in RAM (default 0)",
    )
    parser.add_argument(
        "--schur",
        action="store_true",
        help="use two smaller pivoted LU solves and host storage in large CUDA sectors",
    )
    parser.add_argument(
        "--schur-stream",
        action="store_true",
        help="force Schur elimination with a second half of right-hand sides in host RAM",
    )
    parser.add_argument(
        "--paired-assembly",
        action="store_true",
        help="share mixed precision CUDA samples across reflection partners",
    )
    parser.add_argument(
        "--azimuth-batch", type=int, help="maximum number of azimuthal Fourier groups per pass"
    )
    parser.add_argument(
        "--mixed-assembly",
        action="store_true",
        help="use single-precision CUDA products after double phase reduction",
    )
    parser.add_argument(
        "--engine",
        choices=["auto", "gauss", "mstm", "none"],
        default="auto",
        help="orientation average, default gauss (mstm with --fp64)",
    )
    parser.add_argument(
        "--batch", type=int, help="polar nodes (gauss) or azimuth groups (mstm) per batch"
    )
    assembly = parser.add_mutually_exclusive_group()
    assembly.add_argument(
        "--host-assembly", action="store_true", help="assemble CUDA inputs on the CPU"
    )
    assembly.add_argument(
        "--check-assembly", action="store_true", help="compare CUDA and CPU matrices before solve"
    )
    parser.add_argument("--preset", choices=list(PRESETS), default="fast")
    parser.add_argument("--threads", "-j", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--out", "-o", type=Path)
    parser.add_argument(
        "--plan", action="store_true", help="show estimated memory and sizes, skip the solve"
    )
    parser.add_argument(
        "--memory-gib", type=float, help="estimated array budget, default 78%% of MemAvailable"
    )
    parser.add_argument("--low-memory", action="store_true", help="assemble z parities separately")
    parser.add_argument("--fp64", action="store_true", help="double precision dense solve")
    parser.add_argument("--raw", action="store_true", help="omit reciprocity projection")
    parser.add_argument("--reference", type=Path, help="compare all 1801 rows with a Mueller CSV")
    parser.add_argument(
        "--discard-t", action="store_true", help="keep only observables, skip disk I/O where possible"
    )
    parser.add_argument(
        "--probes", type=int, default=0, help="additional directions for direct plane-wave tests"
    )
    parser.add_argument(
        "--audit", action="store_true", help="check null fields and compare T with currents (SciPy)"
    )
    group = parser.add_argument_group("override individual discretization settings")
    for key, t in [
        ("step", float),
        ("edge", float),
        ("near", float),
        ("margin", int),
        ("lmax", int),
        ("mmax", int),
    ]:
        group.add_argument("--" + key, type=t)
    group.add_argument("--base", type=int, default=6)
    group.add_argument("--cap", type=float, default=1.0)
    args = parser.parse_args(argv)
    if args.engine == "none" and (args.discard_t or args.reference or args.batch):
        parser.error("--engine none saves T only, omit --discard-t, --reference and --batch")
    if args.batch is not None and not 1 <= args.batch <= 64:
        parser.error("--batch must be in [1,64]")
    if not 0 <= args.cavity_mu < 1:
        parser.error("--cavity-mu must be in [0,1)")
    if args.audit and not args.probes:
        args.probes = 8
    if args.residual_limit is not None and not (
        args.residual_sites and 0 < args.residual_limit < math.inf
    ):
        parser.error("--residual-limit needs --residual-sites and a positive finite tolerance")
    for name in ("ka", "index", "aspect", "threads", "wavelength", "memory_gib"):
        v = getattr(args, name)
        if v is not None and not (v > 0 and math.isfinite(v)):
            parser.error(f"{name} must be positive and finite")
    return args


def main(argv=None):
    parser = argparse.ArgumentParser(prog="prism")
    try:
        return run(parse_args(argv))
    except (ValueError, OSError, ArithmeticError, MemoryError, subprocess.CalledProcessError) as e:
        parser.exit(1, f"prism: {e}\n")


if __name__ == "__main__":
    main()
