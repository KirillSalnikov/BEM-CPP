"""Fixed-orientation Müller profiles and numerical Euler-angle averaging."""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time
from typing import Any, Iterable, NoReturn


from bem_cli import ROOT, VERSION
CONFIG_NAME = "effective_config.json"


@dataclass(frozen=True)
class Profile:
    name: str
    purpose: str
    tolerance: float
    fmm_digits: int
    quadrature: int
    duffy_order: int
    ntheta: int
    maximum_iterations: int
    gmres_restart: int
    max_leaf: int
    points_per_wavelength: float
    minimum_refinement: int
    mixed_precision: bool
    compact_caches: bool
    sequential_currents: bool
    solver_policy: str
    two_meshes: bool
    orientation_minimum_level: int
    orientation_maximum_level: int
    orientation_m11_tolerance: float
    orientation_integral_tolerance: float
    orientation_component_tolerance: float
    orientation_recycle_rank: int


PROFILES = {
    "preview": Profile(
        name="preview",
        purpose=(
            "Validated ka=80 prism preview with about 0.4% physical error; "
            "not a residual-converged publication result."
        ),
        tolerance=3.0e-2,
        fmm_digits=5,
        quadrature=7,
        duffy_order=4,
        ntheta=181,
        maximum_iterations=3,
        gmres_restart=100,
        max_leaf=32,
        points_per_wavelength=3.0,
        minimum_refinement=6,
        mixed_precision=True,
        compact_caches=False,
        sequential_currents=False,
        solver_policy="adaptive_pfft",
        two_meshes=False,
        orientation_minimum_level=1,
        orientation_maximum_level=1,
        orientation_m11_tolerance=1.0,
        orientation_integral_tolerance=1.0,
        orientation_component_tolerance=1.0,
        orientation_recycle_rank=0,
    ),
    "fast": Profile(
        name="fast",
        purpose=(
            "Universal adaptive calculation with observable-stability gates "
            "and an automatic fallback to the standard 1e-5 residual."
        ),
        tolerance=1.0e-5,
        fmm_digits=5,
        quadrature=7,
        duffy_order=4,
        ntheta=181,
        maximum_iterations=500,
        gmres_restart=100,
        max_leaf=32,
        points_per_wavelength=8.0,
        minimum_refinement=2,
        mixed_precision=True,
        compact_caches=True,
        sequential_currents=True,
        solver_policy="adaptive_pfft",
        two_meshes=False,
        orientation_minimum_level=1,
        orientation_maximum_level=1,
        orientation_m11_tolerance=1.0,
        orientation_integral_tolerance=1.0,
        orientation_component_tolerance=1.0,
        orientation_recycle_rank=0,
    ),
    "quick": Profile(
        name="quick",
        purpose="Exploratory calculation; not suitable for publication.",
        tolerance=1.0e-3,
        fmm_digits=4,
        quadrature=4,
        duffy_order=3,
        ntheta=181,
        maximum_iterations=200,
        gmres_restart=50,
        max_leaf=64,
        points_per_wavelength=4.0,
        minimum_refinement=2,
        mixed_precision=True,
        compact_caches=False,
        sequential_currents=False,
        solver_policy="fmm_mbj",
        two_meshes=False,
        orientation_minimum_level=1,
        orientation_maximum_level=3,
        orientation_m11_tolerance=5.0e-2,
        orientation_integral_tolerance=5.0e-2,
        orientation_component_tolerance=2.5e-1,
        orientation_recycle_rank=8,
    ),
    "standard": Profile(
        name="standard",
        purpose="Normal mixed-precision calculation with a 1e-5 residual target.",
        tolerance=1.0e-5,
        fmm_digits=5,
        quadrature=7,
        duffy_order=4,
        ntheta=181,
        maximum_iterations=500,
        gmres_restart=100,
        max_leaf=32,
        points_per_wavelength=8.0,
        minimum_refinement=2,
        mixed_precision=True,
        compact_caches=True,
        sequential_currents=False,
        solver_policy="adaptive_pfft",
        two_meshes=False,
        orientation_minimum_level=2,
        orientation_maximum_level=4,
        orientation_m11_tolerance=1.0e-2,
        orientation_integral_tolerance=1.0e-2,
        orientation_component_tolerance=1.0e-1,
        orientation_recycle_rank=8,
    ),
    "memory": Profile(
        name="memory",
        purpose=(
            "Standard accuracy with lower GPU memory use and at most a "
            "moderate runtime penalty."
        ),
        tolerance=1.0e-5,
        fmm_digits=5,
        quadrature=7,
        duffy_order=4,
        ntheta=181,
        maximum_iterations=500,
        gmres_restart=100,
        max_leaf=32,
        points_per_wavelength=8.0,
        minimum_refinement=2,
        mixed_precision=True,
        compact_caches=True,
        sequential_currents=True,
        solver_policy="adaptive_pfft",
        two_meshes=False,
        orientation_minimum_level=2,
        orientation_maximum_level=4,
        orientation_m11_tolerance=1.0e-2,
        orientation_integral_tolerance=1.0e-2,
        orientation_component_tolerance=1.0e-1,
        orientation_recycle_rank=8,
    ),
    "strict": Profile(
        name="strict",
        purpose="FP64 control on two successive surface refinements.",
        tolerance=1.0e-6,
        fmm_digits=5,
        quadrature=13,
        duffy_order=6,
        ntheta=181,
        maximum_iterations=800,
        gmres_restart=100,
        max_leaf=32,
        points_per_wavelength=8.0,
        minimum_refinement=2,
        mixed_precision=False,
        compact_caches=False,
        sequential_currents=False,
        solver_policy="adaptive_pfft",
        two_meshes=True,
        orientation_minimum_level=2,
        orientation_maximum_level=5,
        orientation_m11_tolerance=2.0e-3,
        orientation_integral_tolerance=2.0e-3,
        orientation_component_tolerance=2.0e-2,
        orientation_recycle_rank=0,
    ),
}


QUALITY_ALIASES = {
    "physical-fast": "fast",
}


FAST_RESIDUAL_LEVELS = (
    4.0e-3, 1.0e-3, 3.0e-4, 1.0e-4, 3.0e-5, 1.0e-5,
)
FAST_OBSERVABLE_RELATIVE_TOLERANCE = 1.0e-3
FAST_REQUIRED_CONSECUTIVE_STABLE_LEVELS = 2
FAST_MINIMUM_RESIDUAL_REDUCTION_FACTOR = 1.25


def fail(message: str, code: int = 2) -> NoReturn:
    print(f"bem: {message}", file=sys.stderr)
    raise SystemExit(code)


def number_slug(value: float) -> str:
    return f"{value:g}".replace("-", "m").replace(".", "p")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def default_output(args: argparse.Namespace) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = (
        f"{args.shape}_ka{number_slug(args.ka)}_"
        f"m{number_slug(args.ri)}_{args.quality}_{stamp}"
    )
    return ROOT / "runs" / name


def base_edge_scale(args: argparse.Namespace) -> float:
    if args.shape == "prism":
        return max(2.0 * math.sin(math.pi / args.sides), args.aspect)
    if args.shape == "cube":
        return 1.0
    return 1.0


def shortest_wavelength_factor(args: argparse.Namespace) -> float:
    return max(1.0, abs(args.ri))


def automatic_refinement(args: argparse.Namespace, profile: Profile) -> int:
    if args.ref is not None:
        if args.ref < 0:
            fail("--ref must be non-negative")
        return args.ref
    if args.shape == "obj":
        fail("automatic refinement is unsafe for OBJ meshes; specify --ref")
    points_per_wavelength = (
        args.points_per_wavelength
        if args.points_per_wavelength is not None
        else profile.points_per_wavelength
    )
    if points_per_wavelength <= 0.0:
        fail("--points-per-wavelength must be positive")
    required = (
        points_per_wavelength
        * args.ka
        * base_edge_scale(args)
        * shortest_wavelength_factor(args)
        / (4.0 * math.pi)
    )
    return max(profile.minimum_refinement, int(math.ceil(math.log2(max(1.0, required)))))


def obj_triangle_count(path: Path) -> int:
    try:
        with path.open(encoding="utf-8", errors="ignore") as stream:
            return sum(1 for line in stream if line.startswith("f "))
    except OSError as error:
        fail(f"cannot read OBJ mesh {path}: {error}")


def estimate_dofs(args: argparse.Namespace, refinement: int) -> int:
    scale = 4 ** refinement
    if args.shape == "sphere":
        return 160 * scale + 8
    if args.shape == "obj":
        triangles = obj_triangle_count(Path(args.obj))
        return max(1, 6 * triangles * scale)
    if args.shape == "cube":
        return 72 * scale
    sides = args.sides
    segment_count = 1 << refinement
    circumradius = (
        1.0 / (2.0 * math.cos(math.pi / sides))
        if sides % 2 == 0
        else 1.0 / (1.0 + math.cos(math.pi / sides))
    )
    side_length = 2.0 * circumradius * math.sin(math.pi / sides)
    height_segments = max(
        segment_count,
        int(math.ceil(args.aspect * segment_count / side_length)),
    )
    triangles = (
        2 * sides * segment_count * (height_segments + segment_count)
    )
    return 6 * triangles


def estimate_memory_gib(profile: Profile, dofs: int, pfft_fgmres: bool) -> float:
    if profile.name == "preview":
        # Measured ka=80/ref=6 peak with one interior FP32 phase table.
        return 22.7
    if profile.name == "memory" and not pfft_fgmres:
        # Minimal batch3 measurements on the release machine:
        # Peak increments: ref6/0.806M DOFs 5140 MiB; ref7/3.226M 16290 MiB.
        # This envelope is slightly conservative at both measured points.
        return 1.5 + dofs * (5 * 1024) / (1024.0 ** 3)
    # Conservative empirical envelope from the 24 GiB release-machine runs.
    if profile.sequential_currents and pfft_fgmres:
        # Sequential electric/magnetic FMM actions avoid both mixed and
        # strict paired-current workspaces.
        return 1.25 + dofs * (14 * 1024) / (1024.0 ** 3)
    if profile.compact_caches and pfft_fgmres:
        # The phase and flattened near-source caches accounted for about
        # 5.6 GiB of an 18.2 GiB ka=60/ref=6 measurement.
        return 1.5 + dofs * (18 * 1024) / (1024.0 ** 3)
    bytes_per_dof = 28 * 1024 if pfft_fgmres else (
        26 * 1024 if not profile.mixed_precision else 20 * 1024
    )
    fixed_gib = 2.0 if pfft_fgmres else 1.0
    return fixed_gib + dofs * bytes_per_dof / (1024.0 ** 3)


def gpu_memory_status_gib(index: int) -> tuple[float, float] | None:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return None
    process = subprocess.run(
        [
            executable,
            f"--id={index}",
            "--query-gpu=memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if process.returncode != 0:
        return None
    try:
        values = process.stdout.splitlines()[0].split(",")
        return float(values[0].strip()) / 1024.0, float(values[1].strip()) / 1024.0
    except (IndexError, ValueError):
        return None


def binary_for(args: argparse.Namespace, profile: Profile) -> tuple[Path, str]:
    if args.binary:
        return Path(args.binary).expanduser().resolve(), ""
    if profile.mixed_precision:
        return ROOT / "bin" / "muller_nodal_fmm_demo_fp32", "muller-fp32"
    return ROOT / "bin" / "muller_nodal_fmm_demo", "bin/muller_nodal_fmm_demo"


def shape_arguments(args: argparse.Namespace) -> list[str]:
    if args.shape == "prism":
        if args.sides < 3:
            fail("--sides must be at least 3")
        if args.aspect <= 0.0:
            fail("--aspect must be positive")
        return ["--shape", "prism", "--sides", str(args.sides), "--aspect", str(args.aspect)]
    if args.shape == "cube":
        return ["--shape", "cube"]
    if args.shape == "sphere":
        return ["--shape", "sphere"]
    obj = Path(args.obj).expanduser().resolve() if args.obj else None
    if not obj or not obj.is_file():
        fail("--shape obj requires an existing --obj FILE")
    return ["--shape", "obj", "--obj", str(obj)]


def operator_cache_directory(
    args: argparse.Namespace,
    refinement: int,
    edge_mode: str,
    quadrature: int,
    duffy_order: int,
) -> Path:
    """Return a shared cache path for one physical discretized operator."""
    shape: dict[str, Any] = {"kind": args.shape}
    if args.shape == "prism":
        shape.update({"sides": args.sides, "aspect": float(args.aspect).hex()})
    elif args.shape == "obj":
        obj = Path(args.obj).expanduser().resolve()
        digest = hashlib.sha256()
        with obj.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        shape["content_sha256"] = digest.hexdigest()

    identity = {
        "cache_schema": 2,
        "formulation": "muller_p2",
        "shape": shape,
        "refinement": refinement,
        "ka": float(args.ka).hex(),
        "relative_refractive_index": float(args.ri).hex(),
        "edge_mode": edge_mode,
        "quadrature": quadrature,
        "duffy_order": duffy_order,
    }
    encoded = json.dumps(
        identity, sort_keys=True, separators=(",", ":")
    ).encode("ascii")
    key = hashlib.sha256(encoded).hexdigest()
    root = Path(
        os.environ.get("BEM_CACHE_DIR", Path.home() / ".cache" / "bem-cpp")
    ).expanduser().resolve()
    return root / "operators" / "v2" / key


def use_pfft_fgmres(
    args: argparse.Namespace, profile: Profile, dofs: int | None = None,
) -> bool:
    if args.solver == "fmm":
        return False
    if args.solver == "pfft":
        return True
    if profile.name == "memory" and dofs is not None and dofs >= 2_000_000:
        # The minimal three-component FMM workspace is measured at 16290 MiB
        # for the 3.23M-unknown ref7 prism.  The pFFT/banded path needs extra
        # workspaces and is therefore not the safe automatic choice here.
        return False
    return profile.solver_policy == "adaptive_pfft" and args.ka >= 10.0


def solver_label(value: str) -> str:
    return "FMM+pFFT-FGMRES" if value == "fmm_pfft_fgmres" else "FMM+MBJ"


def solver_arguments(
    pfft_fgmres: bool,
    mbj_nodes: int,
    mbj_overlap: int,
    pfft_inner_tolerance: float,
    pfft_inner_iterations: str,
    pfft_outer_restart: int,
    pfft_order: int,
    pfft_correction_radius: float,
    pfft_grid_safety: float,
) -> list[str]:
    arguments = [
        "--mbj-only",
        "--mbj-nodes", str(mbj_nodes),
        "--mbj-overlap", str(mbj_overlap),
    ]
    if pfft_fgmres:
        arguments += [
            "--pfft-fgmres",
            "--pfft-inner-tol", f"{pfft_inner_tolerance:g}",
            "--pfft-inner-iters", pfft_inner_iterations,
            "--pfft-outer-restart", str(pfft_outer_restart),
            "--pfft-order", str(pfft_order),
            "--pfft-correction-radius", f"{pfft_correction_radius:g}",
            "--pfft-grid-safety", f"{pfft_grid_safety:g}",
        ]
    return arguments


def effective_max_leaf(args: argparse.Namespace, profile: Profile) -> int:
    if args.max_leaf is not None:
        return args.max_leaf
    # Shallow trees avoid unstable mixed-precision translations on small cases.
    if profile.mixed_precision and args.ka < 5.0:
        return 128
    return profile.max_leaf


def selected(args: argparse.Namespace, name: str, default: Any) -> Any:
    value = getattr(args, name, None)
    return default if value is None else value


def default_maximum_iterations(args: argparse.Namespace, profile: Profile) -> int:
    if profile.name == "quick" and abs(args.ri) >= 2.5:
        return max(profile.maximum_iterations, 400)
    return profile.maximum_iterations


def default_mbj_nodes(
    args: argparse.Namespace, profile: Profile, dofs: int | None = None,
) -> int:
    if profile.name == "memory" and dofs is not None and dofs >= 2_000_000:
        # ref7: MBJ12 uses 2.39 GiB of host RAM and loads from cache in <1 s.
        # MBJ50 would be about four times larger and much slower to assemble.
        return 12
    if profile.name in {"fast", "standard", "memory"} and abs(args.ri) >= 2.5:
        return 100
    return 50


def default_pfft_inner_tolerance(dofs: int) -> float:
    return 8.0e-2 if dofs >= 500_000 else 4.0e-2


def default_orientation_maximum_level(
    args: argparse.Namespace, profile: Profile,
) -> int:
    if abs(args.ri) >= 2.0:
        if profile.name == "quick":
            return max(profile.orientation_maximum_level, 4)
        if profile.name in {"standard", "memory"}:
            return max(profile.orientation_maximum_level, 5)
    return profile.orientation_maximum_level


def orientation_parameters(
    args: argparse.Namespace,
    profile: Profile,
    output: Path,
    pfft_fgmres: bool,
    force_host_gmres: bool = False,
) -> tuple[list[str], dict[str, Any]]:
    adaptive_override = any(
        value is not None
        for value in (
            args.adaptive_levels,
            args.adaptive_m11_tolerance,
            args.adaptive_integral_tolerance,
            args.adaptive_component_tolerance,
        )
    )
    fixed_requested = args.fixed_grid or args.beta is not None or args.gamma is not None
    if adaptive_override and fixed_requested:
        fail("adaptive averaging controls cannot be combined with --fixed-grid/--beta/--gamma")
    adaptive = adaptive_override or not fixed_requested

    alpha = selected(args, "alpha", 8)
    if alpha < 1:
        fail("--alpha must be positive")
    symmetry = args.symmetry_order
    if symmetry is None:
        symmetry = args.sides if args.shape == "prism" else (
            4 if args.shape == "cube" else 1
        )
    if symmetry < 1:
        fail("--symmetry-order must be positive")

    warm_angle = selected(args, "orient_warm_max_angle", 25.0)
    recycle_rank = selected(
        args, "orient_recycle_rank", profile.orientation_recycle_rank
    )
    if warm_angle <= 0.0:
        fail("--orient-warm-max-angle must be positive")
    if recycle_rank < 0 or recycle_rank > 128:
        fail("--orient-recycle-rank must be in [0,128]")

    arguments: list[str]
    details: dict[str, Any]
    if adaptive:
        levels = args.adaptive_levels or (
            profile.orientation_minimum_level,
            default_orientation_maximum_level(args, profile),
        )
        minimum_level, maximum_level = levels
        if minimum_level < 1 or maximum_level <= minimum_level or maximum_level > 15:
            fail("--adaptive-levels requires 1 <= MIN < MAX <= 15")
        m11_tolerance = selected(
            args, "adaptive_m11_tolerance", profile.orientation_m11_tolerance
        )
        integral_tolerance = selected(
            args,
            "adaptive_integral_tolerance",
            profile.orientation_integral_tolerance,
        )
        component_tolerance = selected(
            args,
            "adaptive_component_tolerance",
            profile.orientation_component_tolerance,
        )
        if min(m11_tolerance, integral_tolerance, component_tolerance) < 0.0:
            fail("adaptive averaging tolerances must be non-negative")
        beta_nodes = (1 << maximum_level) + 1
        gamma_nodes = 1 << maximum_level
        maximum_base_orientations = beta_nodes * gamma_nodes
        parts = output / "orientation_parts"
        arguments = [
            "--orient-average", str(alpha), str(beta_nodes), str(gamma_nodes),
            "--orient-adaptive", str(minimum_level), str(maximum_level),
            "--orient-adaptive-m11-tol", f"{m11_tolerance:g}",
            "--orient-adaptive-integral-tol", f"{integral_tolerance:g}",
            "--orient-adaptive-component-tol", f"{component_tolerance:g}",
            "--orient-parts-dir", str(parts),
        ]
        dihedral_symmetry = (
            args.shape in ("cube", "prism") and alpha % 2 == 0
        )
        if dihedral_symmetry:
            arguments.append("--orient-dihedral-symmetry")
        maximum_solved_base_orientations = (
            (maximum_base_orientations + 2) // 2
            if dihedral_symmetry else maximum_base_orientations
        )
        details = {
            "mode": "adaptive",
            "alpha": alpha,
            "minimum_level": minimum_level,
            "maximum_level": maximum_level,
            "maximum_beta_nodes": beta_nodes,
            "maximum_gamma_nodes": gamma_nodes,
            "maximum_base_orientations": maximum_base_orientations,
            "maximum_solved_base_orientations": (
                maximum_solved_base_orientations
            ),
            "m11_tolerance": m11_tolerance,
            "integral_tolerance": integral_tolerance,
            "component_tolerance": component_tolerance,
            "parts_directory": str(parts),
            "dihedral_symmetry_reuse": dihedral_symmetry,
        }
    else:
        beta = selected(args, "beta", 8)
        gamma = selected(args, "gamma", 4)
        if beta < 1 or gamma < 1:
            fail("--beta and --gamma must be positive")
        arguments = ["--orient-average", str(alpha), str(beta), str(gamma)]
        details = {
            "mode": "fixed",
            "alpha": alpha,
            "beta": beta,
            "gamma": gamma,
            "base_orientations": beta * gamma,
            "dihedral_symmetry_reuse": False,
        }

    arguments += [
        "--orient-symmetry-order", str(symmetry),
        "--orient-warm-max-angle", f"{warm_angle:g}",
        "--orient-recycle-rank", str(recycle_rank),
    ]
    if args.orient_zero_start:
        arguments.append("--orient-zero-start")
    paired = selected(
        args, "orient_paired_gpu_gmres",
        not pfft_fgmres and not force_host_gmres,
    )
    if force_host_gmres and paired:
        fail("GMRES deflation requires host GMRES during orientation averaging")
    if pfft_fgmres and paired:
        fail("paired GPU GMRES is incompatible with pFFT-FGMRES averaging")
    arguments.append(
        "--orient-paired-gpu-gmres"
        if paired else "--no-orient-paired-gpu-gmres"
    )
    details.update(
        {
            "symmetry_order": symmetry,
            "warm_start": not args.orient_zero_start,
            "warm_start_max_angle_degrees": warm_angle,
            "recycle_rank": recycle_rank,
            "paired_gpu_gmres": paired,
        }
    )
    return arguments, details


def make_single_plan(
    args: argparse.Namespace,
    profile: Profile,
    output: Path,
    refinement: int,
    kind: str,
) -> dict[str, Any]:
    output = output.resolve()
    binary, build_target = binary_for(args, profile)
    edge_mode = "smooth" if args.shape == "sphere" else "hdiv"
    max_leaf = effective_max_leaf(args, profile)
    dofs = estimate_dofs(args, refinement)
    pfft_fgmres = use_pfft_fgmres(args, profile, dofs)
    tolerance = selected(args, "tolerance", profile.tolerance)
    quadrature = selected(args, "quadrature", profile.quadrature)
    duffy_order = selected(args, "duffy_order", profile.duffy_order)
    fmm_digits = selected(args, "fmm_digits", profile.fmm_digits)
    fmm_near_radius = selected(args, "fmm_near_radius", 3)
    maximum_iterations = selected(
        args, "maximum_iterations", default_maximum_iterations(args, profile)
    )
    gmres_restart = selected(args, "gmres_restart", profile.gmres_restart)
    gmres_deflation_rank = selected(args, "gmres_deflation_rank", 0)
    if gmres_deflation_rank < 0 or gmres_deflation_rank > 32:
        fail("--gmres-deflation-rank must be in [0,32]")
    if gmres_deflation_rank and gmres_restart <= gmres_deflation_rank + 1:
        fail("--gmres-restart must exceed GMRES deflation rank by at least 2")
    if gmres_deflation_rank and pfft_fgmres:
        if args.solver == "auto":
            pfft_fgmres = False
        else:
            fail(
                "GMRES deflation is currently available only with the "
                "FMM+MBJ solver"
            )
    ntheta = selected(args, "ntheta", profile.ntheta)
    mbj_nodes = selected(
        args, "mbj_nodes", default_mbj_nodes(args, profile, dofs)
    )
    mbj_overlap = selected(args, "mbj_overlap", 0)
    pfft_inner_tolerance = selected(
        args,
        "pfft_inner_tolerance",
        0.12 if profile.name == "preview" else default_pfft_inner_tolerance(dofs),
    )
    pfft_inner_iterations = selected(args, "pfft_inner_iterations", "auto")
    pfft_outer_restart = selected(
        args, "pfft_outer_restart", 3 if profile.name == "preview" else 40
    )
    pfft_order = selected(args, "pfft_order", 2)
    pfft_correction_radius = selected(args, "pfft_correction_radius", 0.0)
    pfft_grid_safety = selected(args, "pfft_grid_safety", 1.0)
    points_per_wavelength = selected(
        args, "points_per_wavelength", profile.points_per_wavelength
    )
    exterior_points_per_wavelength = None
    interior_points_per_wavelength = None
    shortest_points_per_wavelength = None
    if args.shape != "obj":
        exterior_points_per_wavelength = (
            4.0 * math.pi * (1 << refinement)
            / (args.ka * base_edge_scale(args))
        )
        interior_points_per_wavelength = exterior_points_per_wavelength / abs(args.ri)
        shortest_points_per_wavelength = (
            exterior_points_per_wavelength / shortest_wavelength_factor(args)
        )
    result = output / "result.json"
    cache_directory = operator_cache_directory(
        args, refinement, edge_mode, quadrature, duffy_order
    )
    command = [str(binary)]
    command += shape_arguments(args)
    command += [
        "--ref", str(refinement),
        "--ka", f"{args.ka:g}",
        "--ri", f"{args.ri:g}",
        "--edge-mode", edge_mode,
        "--quad", str(quadrature),
        "--duffy-order", str(duffy_order),
        "--digits", str(fmm_digits),
        "--max-leaf", str(max_leaf),
        "--fmm-near-radius", str(fmm_near_radius),
        "--tol", f"{tolerance:.1e}",
        "--max-iters", str(maximum_iterations),
        "--gmres-restart", str(gmres_restart),
    ]
    command += solver_arguments(
        pfft_fgmres,
        mbj_nodes,
        mbj_overlap,
        pfft_inner_tolerance,
        str(pfft_inner_iterations),
        pfft_outer_restart,
        pfft_order,
        pfft_correction_radius,
        pfft_grid_safety,
    )
    gmres_deflation_file: Path | None = None
    if gmres_deflation_rank:
        gmres_deflation_file = (
            Path(args.gmres_deflation_file).expanduser().resolve()
            if args.gmres_deflation_file
            else output / "gmres_deflation.bin"
        )
        command += [
            "--gmres-deflation-rank", str(gmres_deflation_rank),
            "--gmres-deflation-file", str(gmres_deflation_file),
        ]
    if profile.name == "preview":
        command += ["--trust-final-projected-residual"]
    command += [
        "--fmm-near-fp32" if profile.mixed_precision else "--fmm-near-fp64",
        "--near-correction-cache", str(cache_directory / "operator.near"),
        "--mbj-cache", str(
            cache_directory / f"mbj_n{mbj_nodes}_o{mbj_overlap}.cache"
        ),
        "--physical-check",
        "--ntheta", str(ntheta),
        "--no-dense-validation",
        "--iteration-log", str(output / "iterations.csv"),
    ]
    if profile.name == "preview":
        command += ["--no-checkpoint"]
    else:
        command += ["--checkpoint", str(output / "checkpoint")]

    prism_polarization_symmetry_candidate = (
        kind == "run"
        and args.shape == "prism"
        and profile.name != "strict"
        and not args.independent_polarizations
    )
    if prism_polarization_symmetry_candidate:
        command += [
            "--cyclic-polarization",
            "--cyclic-exact-geometry",
        ]

    orientation: dict[str, Any] | None = None
    if kind == "average":
        orientation_arguments, orientation = orientation_parameters(
            args, profile, output, pfft_fgmres,
            force_host_gmres=gmres_deflation_rank > 0,
        )
        orientation.update({
            "operator_setup_reused": True,
            "operator_setup_count": 1,
            "resume_granularity": "completed_base_orientation",
        })
        command += orientation_arguments

    command += ["--out", str(result)]
    memory = estimate_memory_gib(profile, dofs, pfft_fgmres)
    strict_residual_refinement = (
        profile.mixed_precision and tolerance <= 1.0e-5
    )
    safe_sequential_currents = (
        profile.sequential_currents
        or (kind == "run" and strict_residual_refinement)
    )
    runtime_environment: dict[str, str] = {}
    if kind == "average":
        runtime_environment["BEM_MULLER_GPU_ASSEMBLY"] = "1"
    if strict_residual_refinement:
        runtime_environment["BEM_MIXED_ITERATIVE_REFINEMENT"] = "1"
        # A mixed Krylov operator is corrected against an FP64 residual after
        # each restart. Sequential current actions avoid the inaccurate fused
        # current kernel while retaining the fast FP32 L2P stage.
        runtime_environment["BEM_FMM_L2P_FP32"] = (
            "1" if kind == "run" and safe_sequential_currents else "0"
        )
    if profile.compact_caches:
        runtime_environment["BEM_FMM_PHASE_CACHE"] = "0"
        runtime_environment["BEM_FMM_FLAT_NEAR_SOURCES"] = "0"
    if profile.name == "preview":
        runtime_environment.update({
            "BEM_MIXED_ITERATIVE_REFINEMENT": "0",
            "BEM_FMM_L2P_FP32": "1",
            "BEM_FMM_PHASE_CACHE": "1",
            "BEM_FMM_PHASE_CACHE_RESERVE_MB": "512",
            "BEM_FMM_L2P_WARP_PER_TARGET": "1",
            "BEM_FMM_L2P_PHASE_CACHE_FP16": "1",
            "BEM_FMM_L2P_PHASE_CACHE_FP16_MB": "1024",
            "BEM_FMM_FLAT_NEAR_SOURCES": "0",
            "BEM_FMM_INTERIOR_FIRST": "1",
        })
    elif profile.name == "quick":
        runtime_environment.update({
            "BEM_FMM_L2P_PHASE_CACHE_FP16": "1",
            "BEM_FMM_L2P_PHASE_CACHE_FP16_MB": "1024",
        })
    if strict_residual_refinement and dofs >= 700_000 and args.ka >= 100.0:
        runtime_environment["BEM_FMM_STRICT_PAIR_WORKSPACE"] = "0"
    runtime_environment["BEM_FMM_PAIR_CURRENTS"] = (
        "0" if safe_sequential_currents else "1"
    )
    return {
        "schema_version": 1,
        "wrapper_version": VERSION,
        "created_at_utc": utc_now(),
        "kind": kind,
        "quality": profile.name,
        "profile": asdict(profile),
        "effective_parameters": {
            "max_leaf": max_leaf,
            "near_precision": "fp32" if profile.mixed_precision else "fp64",
            "solver": "fmm_pfft_fgmres" if pfft_fgmres else "fmm_mbj",
            "tolerance": tolerance,
            "quadrature": quadrature,
            "duffy_order": duffy_order,
            "fmm_digits": fmm_digits,
            "fmm_near_radius": fmm_near_radius,
            "maximum_iterations": maximum_iterations,
            "gmres_restart": gmres_restart,
            "gmres_deflation_rank": gmres_deflation_rank,
            "gmres_deflation_file": (
                str(gmres_deflation_file)
                if gmres_deflation_file is not None else None
            ),
            "gmres_deflation_storage_gib": (
                2.0 * dofs * gmres_deflation_rank * 16.0 / (1024.0 ** 3)
            ),
            "ntheta": ntheta,
            "mbj_nodes": mbj_nodes,
            "mbj_overlap": mbj_overlap,
            "pfft_inner_tolerance": pfft_inner_tolerance,
            "pfft_inner_tolerance_selection": (
                "explicit"
                if args.pfft_inner_tolerance is not None
                else "automatic_by_system_size"
            ),
            "pfft_inner_iterations": pfft_inner_iterations,
            "pfft_outer_restart": pfft_outer_restart,
            "pfft_order": pfft_order,
            "pfft_correction_radius": pfft_correction_radius,
            "pfft_grid_safety": pfft_grid_safety,
            "strict_residual_refinement": strict_residual_refinement,
            "final_residual_verification": (
                "projected_residual_only"
                if profile.name == "preview"
                else "operator_residual"
            ),
            "krylov_operator_policy": (
                "mixed_fmm_with_fp64_restart_residual"
                if strict_residual_refinement
                else "profile_operator"
            ),
            "polarization_mode": (
                "verified_prism_symmetry_with_correction"
                if prism_polarization_symmetry_candidate
                else "independent"
            ),
            "l2p_precision": (
                "fp32_krylov_fp64_restart_residual"
                if strict_residual_refinement and kind == "run"
                and safe_sequential_currents
                else ("fp64" if strict_residual_refinement
                else ("fp32" if profile.mixed_precision else "fp64")
                )
            ),
            "memory_policy": (
                "sequential_currents_and_recompute_caches"
                if safe_sequential_currents else (
                    "recompute_phases_and_direct_near_lists"
                    if profile.compact_caches else "performance_caches"
                )
            ),
            "automatic_high_contrast_adjustments": {
                "extended_iterations": (
                    args.maximum_iterations is None
                    and maximum_iterations > profile.maximum_iterations
                ),
                "extended_angular_levels": (
                    kind == "average"
                    and args.adaptive_levels is None
                    and profile.name in {"quick", "standard", "memory"}
                    and abs(args.ri) >= 2.0
                ),
                "larger_mbj_blocks": (
                    args.mbj_nodes is None
                    and mbj_nodes > 50
                ),
            },
            "orientation": orientation,
        },
        "inputs": {
            "shape": args.shape,
            "ka": args.ka,
            "relative_refractive_index": args.ri,
            "refinement": refinement,
            "refinement_selection": "explicit" if args.ref is not None else "automatic",
            "target_points_per_exterior_wavelength": (
                points_per_wavelength * shortest_wavelength_factor(args)
            ),
            "target_points_per_shortest_wavelength": points_per_wavelength,
            "estimated_points_per_exterior_wavelength": exterior_points_per_wavelength,
            "estimated_points_per_interior_wavelength": interior_points_per_wavelength,
            "estimated_points_per_shortest_wavelength": shortest_points_per_wavelength,
            "shortest_wavelength_refractive_factor": shortest_wavelength_factor(args),
            "sides": args.sides if args.shape == "prism" else None,
            "aspect": args.aspect if args.shape == "prism" else None,
            "obj": str(Path(args.obj).expanduser().resolve()) if args.obj else None,
        },
        "estimate": {
            "system_dofs": dofs,
            "gpu_memory_gib": round(memory, 2),
            "checkpoint_disk_gib": round(
                dofs * (32 if kind == "average" else 16) /
                (1024.0 ** 3),
                3,
            ),
            "note": "conservative estimate; setup-only reports actual allocation",
        },
        "runtime": {
            "binary": str(binary),
            "build_target": build_target,
            "threads": args.threads,
            "gpu": args.gpu,
            "cxx": args.cxx,
            "cuda_home": args.cuda_home,
            "environment": runtime_environment,
        },
        "output_directory": str(output),
        "cache_directory": str(cache_directory),
        "cache_policy": "shared_content_addressed_operator_v2",
        "result_path": str(result),
        "command": command,
    }


def replace_command_option(
    command: list[str], option: str, value: str,
) -> None:
    index = command.index(option)
    command[index + 1] = value


def remove_command_option(
    command: list[str], option: str, takes_value: bool = False,
) -> None:
    if option not in command:
        return
    index = command.index(option)
    del command[index:index + (2 if takes_value else 1)]


def automatic_banded_settings(
    args: argparse.Namespace,
    profile: Profile,
    refinement: int,
    dofs: int,
) -> dict[str, Any]:
    """Choose a conservative banded-FMM hierarchy from mesh resolution.

    Surface refinement increases the number of unknowns by roughly four per
    level.  Moving the split one octree level deeper at the same time keeps the
    coarse occupancy in the same range.  Electrically dense meshes use one
    shallower split and larger leaves to limit translation/setup memory.
    """
    electrical_density = (
        args.ka * shortest_wavelength_factor(args) / float(1 << refinement)
    )
    dense_frequency = electrical_density >= 2.0 or dofs >= 2_000_000
    split_depth = max(
        2,
        min(6, refinement - (3 if dense_frequency else 2)),
    )
    # A one-level shallower octree contains roughly eight times more source
    # quadrature points per leaf.  These values reproduce the measured
    # ref6 split-4 (512/256) and split-3 (4096/512) controls and continue that
    # occupancy law to adjacent refinements.
    coarse_max_leaf = max(64, int(512 * (8.0 ** (4 - split_depth))))
    middle_max_leaf = max(64, int(256 * (2.0 ** (4 - split_depth))))
    stage1_tolerance = min(
        8.0e-2,
        max(3.0e-2, 2.0e-2 * shortest_wavelength_factor(args)),
    )
    return {
        "selection": "automatic_by_mesh_and_electrical_density",
        "electrical_density": electrical_density,
        "stage1_tolerance": stage1_tolerance,
        "stage2_maximum_iterations": default_maximum_iterations(args, profile),
        "pfft_grid_safety": 1.0 if dense_frequency else 0.8,
        "banded_split_depth": split_depth,
        "banded_coarse_max_leaf": coarse_max_leaf,
        "banded_middle_max_leaf": middle_max_leaf,
        "banded_coarse_order_reference_depth": (
            None if dense_frequency else max(1, split_depth - 1)
        ),
    }


def two_stage_settings(
    args: argparse.Namespace,
    profile: Profile,
    refinement: int,
) -> dict[str, Any]:
    return automatic_banded_settings(
        args, profile, refinement, estimate_dofs(args, refinement)
    )


def make_two_stage_plan(
    args: argparse.Namespace,
    profile: Profile,
    output: Path,
    refinement: int,
) -> dict[str, Any]:
    output = output.resolve()
    checkpoint = output / "checkpoint"
    settings = two_stage_settings(
        args, profile, refinement
    )
    target_tolerance = selected(args, "tolerance", profile.tolerance)
    final_maximum_iterations = selected(
        args,
        "maximum_iterations",
        default_maximum_iterations(args, profile),
    )
    dofs = estimate_dofs(args, refinement)
    mbj_nodes = selected(
        args, "mbj_nodes", default_mbj_nodes(args, profile, dofs)
    )
    mbj_overlap = selected(args, "mbj_overlap", 0)
    cache_directory = operator_cache_directory(
        args,
        refinement,
        "smooth" if args.shape == "sphere" else "hdiv",
        selected(args, "quadrature", profile.quadrature),
        selected(args, "duffy_order", profile.duffy_order),
    )

    stage1_args = argparse.Namespace(**vars(args))
    stage1_args.solver = "pfft"
    stage1_args.tolerance = float(settings["stage1_tolerance"])
    stage1_args.fmm_digits = max(5, selected(args, "fmm_digits", profile.fmm_digits))
    stage1_args.maximum_iterations = 3
    stage1_args.max_leaf = 256
    stage1_args.pfft_inner_tolerance = 0.12
    stage1_args.pfft_inner_iterations = "auto"
    stage1_args.pfft_outer_restart = 3
    stage1_args.pfft_order = 2
    stage1_args.pfft_correction_radius = 0.0
    stage1_args.pfft_grid_safety = float(settings["pfft_grid_safety"])
    stage1 = make_single_plan(
        stage1_args, profile, output / "stage1_preview", refinement, "run"
    )
    stage1["kind"] = "two_stage_preview"
    stage1["cache_directory"] = str(cache_directory)
    stage1["effective_parameters"].update({
        "stage": "up_to_three_step_preview",
        "final_residual_verification": "projected_residual_only",
        "physical_output": False,
    })
    stage1_command = stage1["command"]
    replace_command_option(
        stage1_command, "--near-correction-cache",
        str(cache_directory / "operator.near"),
    )
    replace_command_option(
        stage1_command, "--mbj-cache",
        str(cache_directory / f"mbj_n{mbj_nodes}_o{mbj_overlap}.cache"),
    )
    replace_command_option(stage1_command, "--checkpoint", str(checkpoint))
    remove_command_option(stage1_command, "--physical-check")
    remove_command_option(stage1_command, "--ntheta", takes_value=True)
    remove_command_option(stage1_command, "--cyclic-polarization")
    remove_command_option(stage1_command, "--cyclic-exact-geometry")
    stage1_command.insert(
        stage1_command.index("--out"), "--trust-final-projected-residual"
    )
    stage1["runtime"]["environment"].update({
        "BEM_MIXED_ITERATIVE_REFINEMENT": "1",
        "BEM_FMM_PAIR_CURRENTS": "0",
        "BEM_MULLER_GPU_ASSEMBLY": "0",
    })
    two_stage_memory = (
        1.25
        + stage1["estimate"]["system_dofs"] * (14 * 1024) / (1024.0 ** 3)
    )
    stage1["estimate"]["gpu_memory_gib"] = round(two_stage_memory, 2)
    stage1["effective_parameters"]["memory_policy"] = (
        "sequential_currents_two_stage"
    )
    if args.ka >= 100.0:
        stage1["runtime"]["environment"].update({
            "BEM_FMM_L2P_PHASE_CACHE_FP16": "1",
            "BEM_FMM_L2P_PHASE_CACHE_FP16_MB": "1024",
            "BEM_FMM_STRICT_PAIR_WORKSPACE": "0",
        })

    stage2_args = argparse.Namespace(**vars(args))
    stage2_args.solver = "pfft"
    stage2_args.tolerance = target_tolerance
    stage2_args.fmm_digits = max(5, selected(args, "fmm_digits", profile.fmm_digits))
    stage2_args.maximum_iterations = final_maximum_iterations
    stage2_args.max_leaf = 256
    stage2_args.pfft_inner_tolerance = 2.0e-2
    stage2_args.pfft_inner_iterations = "48"
    stage2_args.pfft_outer_restart = 40
    stage2_args.pfft_order = 2
    stage2_args.pfft_correction_radius = 0.0
    stage2_args.pfft_grid_safety = float(settings["pfft_grid_safety"])
    stage2 = make_single_plan(
        stage2_args, profile, output / "final", refinement, "run"
    )
    stage2["kind"] = "two_stage_exact"
    stage2["cache_directory"] = str(cache_directory)
    stage2_command = stage2["command"]
    stage2["effective_parameters"].update({
        "stage": "exact_banded_fmm_corrections",
        "final_residual_verification": "exact_banded_fmm_operator_residual",
        "physical_output": True,
        "validated_residual_target": target_tolerance,
        "polarization_mode": (
            "verified_regular_prism_symmetry_with_correction"
            if "--cyclic-polarization" in stage2_command
            else "independent"
        ),
    })
    replace_command_option(
        stage2_command, "--near-correction-cache",
        str(cache_directory / "operator.near"),
    )
    replace_command_option(
        stage2_command, "--mbj-cache",
        str(cache_directory / f"mbj_n{mbj_nodes}_o{mbj_overlap}.cache"),
    )
    replace_command_option(stage2_command, "--checkpoint", str(checkpoint))
    out_index = stage2_command.index("--out")
    migration_options = ["--allow-checkpoint-migration"]
    stage2_command[out_index:out_index] = migration_options
    stage2["runtime"]["environment"].update({
        "BEM_MIXED_ITERATIVE_REFINEMENT": "1",
        "BEM_FMM_BANDED_SPLIT_DEPTH": str(settings["banded_split_depth"]),
        "BEM_FMM_BANDED_COARSE_MAX_LEAF": str(
            settings["banded_coarse_max_leaf"]
        ),
        "BEM_FMM_BANDED_MIDDLE_MAX_LEAF": str(
            settings["banded_middle_max_leaf"]
        ),
        "BEM_FMM_PAIR_CURRENTS": "0",
        "BEM_MULLER_GPU_ASSEMBLY": "0",
        "BEM_FMM_STRICT_PAIR_WORKSPACE": "0",
    })
    stage2["estimate"]["gpu_memory_gib"] = round(two_stage_memory, 2)
    stage2["effective_parameters"]["memory_policy"] = (
        "sequential_currents_two_stage"
    )
    order_reference_depth = settings["banded_coarse_order_reference_depth"]
    if order_reference_depth is not None:
        stage2["runtime"]["environment"][
            "BEM_FMM_BANDED_COARSE_ORDER_REFERENCE_DEPTH"
        ] = str(order_reference_depth)
    if args.ka >= 100.0 and target_tolerance > 1.0e-5:
        stage2["runtime"]["environment"].update({
            "BEM_FMM_L2P_PHASE_CACHE_FP16": "1",
            "BEM_FMM_L2P_PHASE_CACHE_FP16_MB": "1024",
        })

    envelope = {
        "selection": settings["selection"],
        "shape": args.shape,
        "sides": args.sides if args.shape == "prism" else None,
        "aspect": args.aspect if args.shape == "prism" else None,
        "ka": args.ka,
        "relative_refractive_index": args.ri,
        "refinement": refinement,
        "electrical_density": settings["electrical_density"],
        "theta_samples": stage2["effective_parameters"]["ntheta"],
        "maximum_exact_operator_residual": target_tolerance,
        "operator": "adaptive banded FMM",
        "banded_parameters": {
            "split_depth": settings["banded_split_depth"],
            "coarse_max_leaf": settings["banded_coarse_max_leaf"],
            "middle_max_leaf": settings["banded_middle_max_leaf"],
            "coarse_order_reference_depth": settings[
                "banded_coarse_order_reference_depth"
            ],
            "pfft_grid_safety": settings["pfft_grid_safety"],
        },
    }
    return {
        "schema_version": 1,
        "wrapper_version": VERSION,
        "created_at_utc": utc_now(),
        "kind": "profile_two_stage_suite",
        "calculation_kind": "run",
        "quality": profile.name,
        "output_directory": str(output),
        "cache_directory": str(cache_directory),
        "checkpoint_prefix": str(checkpoint),
        "result_path": stage2["result_path"],
        "children": [stage1, stage2],
        "validation_envelope": envelope,
    }


def fast_uses_pfft_preview(
    args: argparse.Namespace, refinement: int,
) -> bool:
    if args.solver == "fmm":
        return False
    if args.solver == "pfft":
        return True
    return (
        args.ka >= 60.0
        and refinement >= 4
        and estimate_dofs(args, refinement) >= 100_000
    )


def residual_level_slug(tolerance: float) -> str:
    return f"{tolerance:.0e}".replace("e-0", "e-").replace(".", "p")


def make_adaptive_fast_plan(
    args: argparse.Namespace,
    profile: Profile,
    output: Path,
    refinement: int,
) -> dict[str, Any]:
    """Build a residual ladder with observable gates and a standard fallback."""
    if fast_uses_pfft_preview(args, refinement):
        base = make_two_stage_plan(
            args, profile, output, refinement
        )
        preview = base["children"][0]
        exact_template = base["children"][1]
        envelope = dict(base["validation_envelope"])
        checkpoint_prefix = base["checkpoint_prefix"]
        cache_directory = base["cache_directory"]
    else:
        preview = None
        exact_args = argparse.Namespace(**vars(args))
        exact_args.solver = "fmm"
        exact_args.tolerance = profile.tolerance
        exact_template = make_single_plan(
            exact_args,
            profile,
            output / "exact_template",
            refinement,
            "run",
        )
        checkpoint_prefix = str(output / "checkpoint")
        replace_command_option(
            exact_template["command"], "--checkpoint", checkpoint_prefix
        )
        out_index = exact_template["command"].index("--out")
        exact_template["command"].insert(
            out_index, "--allow-checkpoint-migration"
        )
        cache_directory = exact_template["cache_directory"]
        envelope = {
            "selection": "automatic_direct_fmm",
            "shape": args.shape,
            "sides": args.sides if args.shape == "prism" else None,
            "aspect": args.aspect if args.shape == "prism" else None,
            "ka": args.ka,
            "relative_refractive_index": args.ri,
            "refinement": refinement,
            "electrical_density": (
                args.ka * shortest_wavelength_factor(args)
                / float(1 << refinement)
            ),
            "theta_samples": exact_template["effective_parameters"]["ntheta"],
            "operator": "direct FMM",
        }

    exact_stages: list[dict[str, Any]] = []
    for level_index, tolerance in enumerate(FAST_RESIDUAL_LEVELS):
        stage = copy.deepcopy(exact_template)
        slug = residual_level_slug(tolerance)
        stage_output = (output / f"exact_{slug}").resolve()
        stage_result = stage_output / "result.json"
        stage["kind"] = "adaptive_fast_level"
        stage["output_directory"] = str(stage_output)
        stage["result_path"] = str(stage_result)
        stage["effective_parameters"].update({
            "stage": "adaptive_exact_operator_level",
            "adaptive_level_index": level_index,
            "tolerance": tolerance,
            "validated_residual_target": tolerance,
            "final_residual_verification": "exact_fmm_operator_residual",
            "physical_output": True,
        })
        replace_command_option(stage["command"], "--tol", f"{tolerance:.1e}")
        replace_command_option(
            stage["command"],
            "--iteration-log",
            str(stage_output / "iterations.csv"),
        )
        replace_command_option(
            stage["command"], "--checkpoint", checkpoint_prefix
        )
        replace_command_option(stage["command"], "--out", str(stage_result))
        exact_stages.append(stage)

    children = ([preview] if preview is not None else []) + exact_stages
    envelope.update({
        "maximum_exact_operator_residual": profile.tolerance,
        "adaptive_residual_levels": list(FAST_RESIDUAL_LEVELS),
        "observable_relative_tolerance": (
            FAST_OBSERVABLE_RELATIVE_TOLERANCE
        ),
        "required_consecutive_stable_levels": (
            FAST_REQUIRED_CONSECUTIVE_STABLE_LEVELS
        ),
        "minimum_residual_reduction_factor": (
            FAST_MINIMUM_RESIDUAL_REDUCTION_FACTOR
        ),
        "minimum_early_stop_residual": 1.0e-3,
        "fallback": "standard_1e-5",
        "pfft_preview": preview is not None,
    })
    return {
        "schema_version": 1,
        "wrapper_version": VERSION,
        "created_at_utc": utc_now(),
        "kind": "adaptive_fast_suite",
        "calculation_kind": "run",
        "quality": profile.name,
        "output_directory": str(output.resolve()),
        "cache_directory": cache_directory,
        "checkpoint_prefix": checkpoint_prefix,
        "result_path": str((output / "result.json").resolve()),
        "children": children,
        "preview_stage_count": 1 if preview is not None else 0,
        "validation_envelope": envelope,
    }


def make_inprocess_adaptive_fast_plan(
    args: argparse.Namespace,
    profile: Profile,
    output: Path,
    refinement: int,
) -> dict[str, Any]:
    """Build one resident-operator run for the adaptive residual ladder."""
    dofs = estimate_dofs(args, refinement)
    large_pfft = (
        args.solver != "fmm"
        and args.ka >= 60.0
        and refinement >= 4
        and dofs >= 100_000
    )
    if large_pfft:
        staged = make_two_stage_plan(args, profile, output, refinement)
        plan = copy.deepcopy(staged["children"][1])
        envelope = dict(staged["validation_envelope"])
        operator = "resident adaptive banded FMM with pFFT-FGMRES"
    else:
        exact_args = argparse.Namespace(**vars(args))
        exact_args.solver = (
            "pfft"
            if args.solver == "pfft" or
            (args.solver == "auto" and args.ka >= 10.0)
            else "fmm"
        )
        plan = make_single_plan(
            exact_args, profile, output, refinement, "run"
        )
        envelope = {
            "selection": "automatic_direct_fmm",
            "shape": args.shape,
            "sides": args.sides if args.shape == "prism" else None,
            "aspect": args.aspect if args.shape == "prism" else None,
            "ka": args.ka,
            "relative_refractive_index": args.ri,
            "refinement": refinement,
            "electrical_density": (
                args.ka * shortest_wavelength_factor(args)
                / float(1 << refinement)
            ),
            "theta_samples": plan["effective_parameters"]["ntheta"],
        }
        operator = (
            "resident FMM with pFFT-FGMRES"
            if exact_args.solver == "pfft"
            else "resident direct FMM with MBJ"
        )

    result = (output / "result.json").resolve()
    replace_command_option(
        plan["command"], "--iteration-log", str(output / "iterations.csv")
    )
    replace_command_option(
        plan["command"], "--checkpoint", str(output / "checkpoint")
    )
    replace_command_option(plan["command"], "--out", str(result))
    out_index = plan["command"].index("--out")
    plan["command"].insert(out_index, "--adaptive-fast")
    plan.update({
        "kind": "adaptive_fast_run",
        "calculation_kind": "run",
        "output_directory": str(output.resolve()),
        "result_path": str(result),
    })
    plan["effective_parameters"].update({
        "stage": "inprocess_adaptive_residual_ladder",
        "adaptive_residual_levels": list(FAST_RESIDUAL_LEVELS),
        "observable_relative_tolerance": (
            FAST_OBSERVABLE_RELATIVE_TOLERANCE
        ),
        "required_consecutive_stable_levels": (
            FAST_REQUIRED_CONSECUTIVE_STABLE_LEVELS
        ),
        "minimum_residual_reduction_factor": (
            FAST_MINIMUM_RESIDUAL_REDUCTION_FACTOR
        ),
        "resident_operator_reuse": True,
    })
    envelope.update({
        "maximum_exact_operator_residual": profile.tolerance,
        "adaptive_residual_levels": list(FAST_RESIDUAL_LEVELS),
        "observable_relative_tolerance": (
            FAST_OBSERVABLE_RELATIVE_TOLERANCE
        ),
        "required_consecutive_stable_levels": (
            FAST_REQUIRED_CONSECUTIVE_STABLE_LEVELS
        ),
        "minimum_residual_reduction_factor": (
            FAST_MINIMUM_RESIDUAL_REDUCTION_FACTOR
        ),
        "minimum_early_stop_residual": 1.0e-3,
        "fallback": "standard_1e-5",
        "operator": operator,
        "operator_setup_count": 1,
    })
    plan["validation_envelope"] = envelope
    return plan


def has_pipeline_overrides(args: argparse.Namespace) -> bool:
    return any(
        value is not None
        for value in (
            args.max_leaf,
            args.pfft_inner_tolerance,
            args.pfft_inner_iterations,
            args.pfft_outer_restart,
            args.pfft_order,
            args.pfft_correction_radius,
            args.pfft_grid_safety,
        )
    )


def use_automatic_acceleration(
    args: argparse.Namespace,
    profile: Profile,
    refinement: int,
) -> bool:
    dofs = estimate_dofs(args, refinement)
    if profile.name == "memory" and dofs >= 2_000_000:
        return False
    return (
        not args.single_stage
        and profile.name in {"quick", "standard", "memory"}
        and args.shape in {"sphere", "cube", "prism"}
        and args.ka >= 60.0
        and refinement >= 4
        and dofs >= 100_000
        and args.solver in {"auto", "pfft"}
        and not has_pipeline_overrides(args)
    )


def create_plan(args: argparse.Namespace, kind: str) -> dict[str, Any]:
    if args.ka <= 0.0:
        fail("--ka must be positive")
    if args.ri <= 0.0:
        fail("--ri must be positive")
    profile = PROFILES[QUALITY_ALIASES.get(args.quality, args.quality)]
    if profile.name == "fast":
        if kind != "run":
            fail(
                "adaptive fast currently supports fixed-orientation runs; "
                "use standard or memory for orientation averaging"
            )
        if args.single_stage:
            fail(
                "adaptive fast requires multiple exact residual levels; "
                "use quick or standard with --single-stage"
            )
        if args.tolerance is not None:
            fail(
                "--tol cannot override the adaptive fast residual ladder; "
                "use quick or standard for a fixed residual target"
            )
    if profile.name == "preview":
        preview_case = (
            kind == "run"
            and args.shape == "prism"
            and args.sides == 6
            and math.isclose(args.aspect, 1.0)
            and math.isclose(args.ka, 80.0)
            and math.isclose(args.ri, 1.3)
            and (args.ref is None or args.ref == 6)
            and not args.independent_polarizations
            and args.solver != "fmm"
        )
        if not preview_case:
            fail(
                "the preview profile is validated only for a regular "
                "six-sided prism with ka=80, m=1.3, ref=6, one fixed "
                "orientation, and verified cyclic polarization correction"
            )
    numeric_checks = {
        "--tol": selected(args, "tolerance", profile.tolerance),
        "--digits": selected(args, "fmm_digits", profile.fmm_digits),
        "--duffy-order": selected(args, "duffy_order", profile.duffy_order),
        "--ntheta": selected(args, "ntheta", profile.ntheta),
        "--max-iters": selected(
            args, "maximum_iterations", profile.maximum_iterations
        ),
        "--max-leaf": selected(args, "max_leaf", profile.max_leaf),
        "--fmm-near-radius": selected(args, "fmm_near_radius", 3),
        "--mbj-nodes": selected(args, "mbj_nodes", 50),
        "--pfft-inner-tol": selected(args, "pfft_inner_tolerance", 4.0e-2),
        "--pfft-outer-restart": selected(args, "pfft_outer_restart", 40),
        "--pfft-order": selected(args, "pfft_order", 2),
        "--pfft-grid-safety": selected(args, "pfft_grid_safety", 1.0),
    }
    for option, value in numeric_checks.items():
        if float(value) <= 0.0:
            fail(f"{option} must be positive")
    if selected(args, "ntheta", profile.ntheta) < 2:
        fail("--ntheta must be at least 2")
    if (
        profile.name == "fast"
        and selected(args, "ntheta", profile.ntheta) < 3
    ):
        fail("adaptive fast requires --ntheta at least 3 for angular integrals")
    if selected(args, "gmres_restart", profile.gmres_restart) < 0:
        fail("--gmres-restart must be non-negative")
    if not 1 <= selected(args, "fmm_near_radius", 3) <= 6:
        fail("--fmm-near-radius must be in [1,6]")
    if selected(args, "mbj_overlap", 0) < 0:
        fail("--mbj-overlap must be non-negative")
    if selected(args, "pfft_correction_radius", 0.0) < 0.0:
        fail("--pfft-correction-radius must be non-negative")
    pfft_order = selected(args, "pfft_order", 2)
    if pfft_order < 2 or pfft_order > 5:
        fail("--pfft-order must be in [2,5]")
    pfft_grid_safety = selected(args, "pfft_grid_safety", 1.0)
    if pfft_grid_safety <= 0.5 or pfft_grid_safety > 1.0:
        fail("--pfft-grid-safety must be in (0.5,1]")
    pfft_inner_tolerance = selected(args, "pfft_inner_tolerance", 4.0e-2)
    if pfft_inner_tolerance >= 1.0:
        fail("--pfft-inner-tol must be in (0,1)")
    inner_iterations = selected(args, "pfft_inner_iterations", "auto")
    if inner_iterations != "auto":
        try:
            if int(inner_iterations) < 1:
                raise ValueError
        except ValueError:
            fail("--pfft-inner-iters must be 'auto' or a positive integer")
    refinement = automatic_refinement(args, profile)
    output = Path(args.out).expanduser() if args.out else default_output(args)
    output = output.resolve()

    if profile.name == "fast":
        if args.binary:
            # External/older solver binaries may not implement the resident
            # ladder yet; retain the audited multi-process compatibility path.
            return make_adaptive_fast_plan(
                args, profile, output, refinement
            )
        return make_inprocess_adaptive_fast_plan(
            args, profile, output, refinement
        )

    if kind == "run" and use_automatic_acceleration(
        args, profile, refinement
    ):
        return make_two_stage_plan(
            args, profile, output, refinement
        )

    if not profile.two_meshes or args.single_stage:
        return make_single_plan(args, profile, output, refinement, kind)

    coarse = make_single_plan(args, profile, output / "coarse", refinement, kind)
    fine = make_single_plan(args, profile, output / "fine", refinement + 1, kind)
    fine["inputs"]["refinement_selection"] = "strict_fine"
    return {
        "schema_version": 1,
        "wrapper_version": VERSION,
        "created_at_utc": utc_now(),
        "kind": "strict_suite",
        "calculation_kind": kind,
        "quality": "strict",
        "output_directory": str(output),
        "children": [coarse, fine],
        "comparison": {
            "coarse": coarse["result_path"],
            "fine": fine["result_path"],
            "maximum_normalized_relative_l2": 0.05,
            "maximum_forward_relative_difference": 0.05,
        },
    }


def print_plan(plan: dict[str, Any], as_json: bool = False) -> None:
    if as_json:
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return
    if plan["kind"] == "adaptive_fast_run":
        envelope = plan["validation_envelope"]
        levels = ", ".join(
            f"{float(value):.0e}"
            for value in envelope["adaptive_residual_levels"]
        )
        print("fast adaptive calculation (one resident operator):")
        print(f"  exact residual ladder: {levels}")
        print(
            "  early stop: two consecutive Mueller/forward/integral/extinction "
            f"changes <= {envelope['observable_relative_tolerance']:.0e}"
        )
        print("  fallback: continue automatically to the standard 1e-5 residual")
        print(f"  operator: {envelope['operator']}")
        print(
            f"  case: {envelope['shape']}, ka={envelope['ka']:g}, "
            f"m={envelope['relative_refractive_index']:g}, "
            f"ref={envelope['refinement']}"
        )
        print(f"  output: {plan['output_directory']}")
        print(f"  command: {shlex.join(plan['command'])}")
        return
    if plan["kind"] == "adaptive_fast_suite":
        envelope = plan["validation_envelope"]
        levels = ", ".join(
            f"{float(value):.0e}"
            for value in envelope["adaptive_residual_levels"]
        )
        print("fast adaptive calculation:")
        print(
            "  startup: "
            + (
                "up to three inexpensive pFFT-FGMRES preview steps"
                if envelope["pfft_preview"]
                else "direct FMM+MBJ (pFFT preview is not beneficial here)"
            )
        )
        print(f"  exact residual ladder: {levels}")
        print(
            "  early stop: two consecutive Mueller/forward/integral/extinction "
            f"changes <= {envelope['observable_relative_tolerance']:.0e}"
        )
        print("  fallback: continue automatically to the standard 1e-5 residual")
        print(
            f"  case: {envelope['shape']}, ka={envelope['ka']:g}, "
            f"m={envelope['relative_refractive_index']:g}, "
            f"ref={envelope['refinement']}"
        )
        print(f"  output: {plan['output_directory']}")
        return
    if plan["kind"] in {"physical_fast_suite", "profile_two_stage_suite"}:
        envelope = plan["validation_envelope"]
        print(f"{plan['quality']} two-stage calculation:")
        print("  stage 1: up to three inexpensive pFFT-FGMRES preview steps")
        print(
            "  stage 2: exact banded-FMM corrections to the profile residual "
            "target and Mueller output"
        )
        print(
            f"  case: {envelope['shape']}, ka={envelope['ka']:g}, "
            f"m={envelope['relative_refractive_index']:g}, "
            f"ref={envelope['refinement']}; "
            f"operator residual <= {envelope['maximum_exact_operator_residual']:.0e}"
        )
        print(
            "  parameter selection: "
            f"{envelope['selection'].replace('_', ' ')}"
        )
        print(f"  output: {plan['output_directory']}")
        return
    if plan["kind"] == "strict_suite":
        print("Strict validation suite:")
        for child in plan["children"]:
            mesh = child["inputs"]
            print(
                f"  ref={mesh['refinement']} ({mesh['refinement_selection']}): "
                f"~{child['estimate']['system_dofs']:,} unknowns, "
                f"~{child['estimate']['gpu_memory_gib']:.2f} GiB GPU, "
                f"{solver_label(child['effective_parameters']['solver'])}"
            )
            shortest_resolution = mesh.get(
                "estimated_points_per_shortest_wavelength",
                mesh.get("estimated_points_per_exterior_wavelength"),
            )
            shortest_target = mesh.get(
                "target_points_per_shortest_wavelength",
                mesh.get("target_points_per_exterior_wavelength"),
            )
            if shortest_resolution is not None:
                print(
                    "    shortest-wavelength resolution: "
                    f"{shortest_resolution:.1f} points (target >= "
                    f"{shortest_target:g})"
                )
            orientation = child["effective_parameters"].get("orientation")
            if orientation:
                print(
                    f"    averaging: {orientation['mode']}, "
                    f"alpha={orientation['alpha']}, "
                    f"symmetry={orientation['symmetry_order']}"
                )
        print(f"  output: {plan['output_directory']}")
        return
    print(
        f"{plan['quality']} {plan['kind']}: {plan['inputs']['shape']}, "
        f"ka={plan['inputs']['ka']:g}, m={plan['inputs']['relative_refractive_index']:g}, "
        f"ref={plan['inputs']['refinement']}"
    )
    print(
        f"  estimate: {plan['estimate']['system_dofs']:,} unknowns, "
        f"{plan['estimate']['gpu_memory_gib']:.2f} GiB GPU"
    )
    mesh = plan["inputs"]
    shortest_resolution = mesh.get(
        "estimated_points_per_shortest_wavelength",
        mesh.get("estimated_points_per_exterior_wavelength"),
    )
    shortest_target = mesh.get(
        "target_points_per_shortest_wavelength",
        mesh.get("target_points_per_exterior_wavelength"),
    )
    if shortest_resolution is not None:
        print(
            f"  mesh: {mesh['refinement_selection']} ref={mesh['refinement']}, "
            f"~{shortest_resolution:.1f} points/shortest wavelength "
            f"(target >= {shortest_target:g})"
        )
    print(f"  solver: {solver_label(plan['effective_parameters']['solver'])}")
    orientation = plan["effective_parameters"].get("orientation")
    if orientation:
        if orientation["mode"] == "adaptive":
            maximum_base = orientation["maximum_base_orientations"]
            maximum_solved = orientation.get("maximum_solved_base_orientations")
            if maximum_solved is None:
                maximum_solved = (
                    (maximum_base + 2) // 2
                    if orientation.get("dihedral_symmetry_reuse") else maximum_base
                )
            print(
                "  averaging: adaptive beta/gamma "
                f"J={orientation['minimum_level']}..{orientation['maximum_level']}, "
                f"alpha={orientation['alpha']}, "
                f"up to {maximum_solved} solved base orientations ({maximum_base} "
                "quadrature nodes)"
            )
        else:
            print(
                "  averaging: fixed "
                f"alpha={orientation['alpha']}, beta={orientation['beta']}, "
                f"gamma={orientation['gamma']}"
            )
        if orientation.get("operator_setup_reused"):
            print(
                "  operator reuse: one prepared operator is shared by all "
                "base orientations"
            )
    print(f"  output: {plan['output_directory']}")
    print(f"  command: {shlex.join(plan['command'])}")


def plan_leaves(plan: dict[str, Any]) -> Iterable[dict[str, Any]]:
    if plan["kind"] in {
        "strict_suite", "physical_fast_suite", "profile_two_stage_suite",
        "adaptive_fast_suite",
    }:
        yield from plan["children"]
    else:
        yield plan


def enforce_memory(plan: dict[str, Any], allow_risk: bool) -> None:
    for leaf in plan_leaves(plan):
        status = gpu_memory_status_gib(int(leaf["runtime"]["gpu"]))
        if status is None:
            continue
        total, free = status
        estimated = float(leaf["estimate"]["gpu_memory_gib"])
        if leaf["quality"] == "preview":
            if min(total, free) < estimated and not allow_risk:
                fail(
                    f"the validated preview needs about {estimated:.1f} GiB, "
                    f"while GPU {leaf['runtime']['gpu']} has {free:.1f} GiB free "
                    f"of {total:.1f} GiB"
                )
            continue
        memory_policy = str(
            leaf.get("effective_parameters", {}).get("memory_policy", "")
        )
        sequential = "sequential_currents" in memory_policy
        total_fraction = 0.92 if sequential else 0.85
        safe_budget = min(total_fraction * total, max(0.0, free - 0.75))
        if estimated > safe_budget:
            message = (
                f"ref={leaf['inputs']['refinement']} is estimated to need "
                f"{estimated:.1f} GiB, while GPU {leaf['runtime']['gpu']} has "
                f"{free:.1f} GiB free of {total:.1f} GiB "
                f"({safe_budget:.1f} GiB safe budget)"
            )
            if not allow_risk:
                fail(
                    message + "; close other GPU jobs, choose a smaller --ref, "
                    "or use --allow-memory-risk"
                )
            print(f"warning: {message}", file=sys.stderr)

    checkpoint_need = max(
        (
            float(leaf.get("estimate", {}).get("checkpoint_disk_gib", 0.0))
            for leaf in plan_leaves(plan)
        ),
        default=0.0,
    )
    if checkpoint_need <= 0.0:
        return
    output = Path(plan["output_directory"])
    probe = output
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    free_disk = shutil.disk_usage(probe).free / (1024.0 ** 3)
    # Atomic replacement temporarily keeps the old and new checkpoint.
    required_disk = max(0.25, 2.0 * checkpoint_need + 0.1)
    if free_disk < required_disk:
        message = (
            f"checkpoints need about {required_disk:.2f} GiB of temporary "
            f"disk space, but {probe} has {free_disk:.2f} GiB free"
        )
        if not allow_risk:
            fail(message + "; free disk space or use --allow-memory-risk")
        print(f"warning: {message}", file=sys.stderr)


def write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def write_execution_state(
    plan: dict[str, Any], status: str, **details: Any,
) -> None:
    state = {
        "schema_version": 1,
        "updated_at_utc": utc_now(),
        "status": status,
        "quality": plan["quality"],
        "calculation_kind": plan.get("calculation_kind", plan["kind"]),
        "result_path": plan.get("result_path"),
    }
    state.update(details)
    write_json_atomic(
        Path(plan["output_directory"]) / "execution_state.json", state
    )


def usable_solver_checkpoint(path: Path, dofs: int) -> bool:
    try:
        # Header plus one complex<double> solution vector.  A shorter file is
        # necessarily interrupted/corrupt and must not skip the preview.
        return path.stat().st_size >= 64 + 16 * dofs
    except OSError:
        return False


def write_single_files(plan: dict[str, Any]) -> None:
    output = Path(plan["output_directory"])
    output.mkdir(parents=True, exist_ok=True)
    write_json_atomic(output / CONFIG_NAME, plan)
    runtime = plan["runtime"]
    script = (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f"export OMP_NUM_THREADS={shlex.quote(str(runtime['threads']))}\n"
        f"export CUDA_VISIBLE_DEVICES={shlex.quote(str(runtime['gpu']))}\n"
    )
    for name, value in runtime.get("environment", {}).items():
        script += f"export {name}={shlex.quote(str(value))}\n"
    script += f"exec {shlex.join(plan['command'])}\n"
    command_path = output / "command.sh"
    command_path.write_text(script, encoding="utf-8")
    command_path.chmod(0o755)


def write_plan_files(plan: dict[str, Any]) -> None:
    output = Path(plan["output_directory"])
    output.mkdir(parents=True, exist_ok=True)
    write_json_atomic(output / CONFIG_NAME, plan)
    for leaf in plan_leaves(plan):
        write_single_files(leaf)


def ensure_binary(plan: dict[str, Any], no_build: bool) -> None:
    binary = Path(plan["runtime"]["binary"])
    if binary.is_file() and os.access(binary, os.X_OK):
        return
    target = plan["runtime"]["build_target"]
    if no_build or not target:
        fail(f"missing executable {binary}")
    command = [
        "make", target,
        f"CXX={plan['runtime']['cxx']}",
        f"CUDA_HOME={plan['runtime']['cuda_home']}",
        f"-j{max(1, int(plan['runtime']['threads']))}",
    ]
    print(f"Building solver: {shlex.join(command)}")
    completed = subprocess.run(command, cwd=ROOT, check=False)
    if completed.returncode != 0:
        fail(f"build failed with code {completed.returncode}", 1)


def residuals(data: dict[str, Any]) -> list[float]:
    values: list[float] = []
    if isinstance(data.get("iterations"), dict):
        value = data["iterations"].get("maximum_residual")
        if value is not None:
            values.append(float(value))
    if isinstance(data.get("mbj"), dict):
        value = data["mbj"].get("fmm_residual")
        if value is not None:
            values.append(float(value))
    if isinstance(data.get("physical"), dict):
        value = data["physical"].get("parallel_fmm_residual")
        if value is not None:
            values.append(float(value))
    return values


def mueller_data(data: dict[str, Any]) -> tuple[list[float], list[Any]] | None:
    if isinstance(data.get("physical"), dict):
        theta = data["physical"].get("theta_degrees")
        mueller = data["physical"].get("mueller")
    else:
        theta = data.get("theta_degrees")
        mueller = data.get("mueller")
    if not isinstance(theta, list) or not isinstance(mueller, list):
        return None
    return theta, mueller


def flatten(values: Any) -> list[float]:
    if isinstance(values, list):
        result: list[float] = []
        for value in values:
            result.extend(flatten(value))
        return result
    return [float(values)]


def interpolate_series(
    source_x: list[float], source_y: list[float], target_x: list[float]
) -> list[float]:
    if len(source_x) != len(source_y) or len(source_x) < 2:
        fail("Mueller comparison requires at least two matching angular samples")
    if any(b <= a for a, b in zip(source_x, source_x[1:])):
        fail("Mueller comparison angles must be strictly increasing")
    if not target_x or any(b <= a for a, b in zip(target_x, target_x[1:])):
        fail("target Mueller comparison angles must be strictly increasing")
    if target_x[0] < source_x[0] or target_x[-1] > source_x[-1]:
        fail("Mueller comparison angle ranges do not overlap completely")
    result: list[float] = []
    lower = 0
    for target in target_x:
        while lower + 1 < len(source_x) and source_x[lower + 1] < target:
            lower += 1
        if target == source_x[lower]:
            result.append(source_y[lower])
            continue
        upper = min(lower + 1, len(source_x) - 1)
        if target == source_x[upper]:
            result.append(source_y[upper])
            continue
        fraction = (target - source_x[lower]) / (source_x[upper] - source_x[lower])
        result.append(source_y[lower] + fraction * (source_y[upper] - source_y[lower]))
    return result


def resample_mueller(
    source_theta: list[float], source_mueller: list[Any], target_theta: list[float]
) -> list[Any]:
    if len(source_mueller) != 4 or any(len(row) != 4 for row in source_mueller):
        fail("Mueller comparison requires a 4x4 matrix layout")
    return [
        [
            interpolate_series(source_theta, [float(value) for value in values], target_theta)
            for values in row
        ]
        for row in source_mueller
    ]


def inspect_result(
    path: Path,
    require_physical: bool = True,
    enforce_tolerance: bool = True,
) -> tuple[dict[str, Any], bool]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return {"path": str(path), "errors": [str(error)], "warnings": []}, False

    errors: list[str] = []
    warnings: list[str] = []
    tolerance = float(data.get("tolerance", 0.0))
    found_residuals = residuals(data)
    pfft_metadata = data.get("pfft_fgmres")
    residual_verified = not (
        isinstance(pfft_metadata, dict)
        and pfft_metadata.get("fmm_residual_verified") is False
    )
    if not found_residuals:
        errors.append("no final residual found")
    elif tolerance <= 0.0:
        errors.append("missing positive tolerance")
    elif enforce_tolerance and max(found_residuals) > 2.0 * tolerance:
        errors.append(
            f"maximum residual {max(found_residuals):.3e} exceeds 2*tolerance"
        )
    if found_residuals and not residual_verified:
        warnings.append(
            "final residual is an explicitly trusted Krylov projection, "
            "not an independently verified full-operator residual"
        )

    physical_metadata = data.get("physical")
    if isinstance(physical_metadata, dict):
        if physical_metadata.get("trusted_cyclic_exact_geometry_used") is True:
            errors.append(
                "second polarization was accepted without a direct operator "
                "residual check"
            )
        if require_physical:
            parallel_residual = physical_metadata.get("parallel_fmm_residual")
            if (
                parallel_residual is None
                or not math.isfinite(float(parallel_residual))
                or float(parallel_residual) < 0.0
            ):
                errors.append(
                    "verified second-polarization operator residual is missing"
                )

    physical = mueller_data(data)
    if physical is None and require_physical:
        errors.append("Mueller matrix is missing")
    elif physical is not None:
        theta, mueller = physical
        flat = flatten(mueller)
        if not theta or not flat:
            errors.append("Mueller matrix is empty")
        elif not all(math.isfinite(value) for value in flat):
            errors.append("Mueller matrix contains non-finite values")

    if data.get("software_version") is None:
        warnings.append("software_version is absent (pre-release result)")
    adaptive = data.get("adaptive")
    if isinstance(adaptive, dict) and adaptive.get("enabled"):
        if not adaptive.get("converged"):
            errors.append(
                "adaptive orientation averaging reached its maximum level "
                "without satisfying convergence tolerances"
            )
    adaptive_fast = data.get("adaptive_fast")
    if data.get("adaptive_fast_enabled") is True:
        if not isinstance(adaptive_fast, dict):
            errors.append("adaptive fast metadata is missing")
        else:
            selected_target = float(
                adaptive_fast.get("selected_residual_target", 0.0)
            )
            completed_levels = int(adaptive_fast.get("completed_levels", 0))
            stable_levels = int(
                adaptive_fast.get("consecutive_stable_levels", 0)
            )
            comparisons = adaptive_fast.get("comparisons")
            if selected_target <= 0.0 or not math.isclose(
                selected_target, tolerance, rel_tol=1.0e-12
            ):
                errors.append(
                    "adaptive fast selected target does not match the "
                    "reported solver tolerance"
                )
            if completed_levels < 1 or not isinstance(comparisons, list):
                errors.append("adaptive fast residual ladder is incomplete")
            if selected_target > 1.0e-5 and stable_levels < 2:
                errors.append(
                    "adaptive fast stopped before two independent physical "
                    "stability checks passed"
                )
            if isinstance(comparisons, list):
                required_values = (
                    "full_mueller_l2", "m11_l2",
                    "forward_m11_relative",
                    "integrated_m11_relative",
                    "extinction_relative",
                    "previous_residual", "current_residual",
                    "residual_reduction_factor",
                )
                for comparison in comparisons:
                    if not isinstance(comparison, dict) or any(
                        name not in comparison or
                        not math.isfinite(float(comparison[name]))
                        for name in required_values
                    ):
                        errors.append(
                            "adaptive fast comparison contains missing or "
                            "non-finite metrics"
                        )
                        break
    if data.get("hdiv_conforming") and not data.get("sharp_edge_formulation_validated"):
        warnings.append("sharp-edge H(div) result still requires independent validation")
    report = {
        "path": str(path),
        "software_version": data.get("software_version"),
        "solver": data.get("solver"),
        "tolerance": tolerance,
        "maximum_residual": max(found_residuals) if found_residuals else None,
        "target_met": bool(
            found_residuals
            and tolerance > 0.0
            and max(found_residuals) <= tolerance
        ),
        "residual_verified": residual_verified,
        "adaptive_fast_selected_target": (
            adaptive_fast.get("selected_residual_target")
            if isinstance(adaptive_fast, dict) else None
        ),
        "errors": errors,
        "warnings": warnings,
    }
    return report, not errors


def compare_results(first_path: Path, second_path: Path) -> dict[str, Any]:
    first = json.loads(first_path.read_text(encoding="utf-8"))
    second = json.loads(second_path.read_text(encoding="utf-8"))
    first_physical = mueller_data(first)
    second_physical = mueller_data(second)
    if first_physical is None or second_physical is None:
        fail("both comparison results must contain Mueller matrices")
    first_theta, first_mueller = first_physical
    second_theta, second_mueller = second_physical
    interpolated = first_theta != second_theta
    interpolation_target = "none"
    comparison_theta = first_theta
    if interpolated:
        # Preserve the coarser native angular data.  Upsampling a sparse,
        # rapidly oscillating high-ka curve creates artificial agreement or
        # disagreement between its actual samples.
        if len(first_theta) <= len(second_theta):
            second_mueller = resample_mueller(
                second_theta, second_mueller, first_theta
            )
            interpolation_target = "reference_to_candidate_grid"
        else:
            first_mueller = resample_mueller(
                first_theta, first_mueller, second_theta
            )
            comparison_theta = second_theta
            interpolation_target = "candidate_to_reference_grid"
    a = flatten(first_mueller)
    b = flatten(second_mueller)
    if len(a) != len(b) or not a:
        fail("comparison results use incompatible Mueller layouts")
    a0 = float(first_mueller[0][0][0])
    b0 = float(second_mueller[0][0][0])
    if a0 == 0.0 or b0 == 0.0:
        fail("M11(0) is zero in a comparison result")
    an = [value / a0 for value in a]
    bn = [value / b0 for value in b]
    raw_den = math.sqrt(sum(value * value for value in b)) or 1.0
    norm_den = math.sqrt(sum(value * value for value in bn)) or 1.0
    return {
        "comparison_angles": len(comparison_theta),
        "reference_interpolated": interpolated,
        "interpolation_target": interpolation_target,
        "raw_relative_l2": math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b))) / raw_den,
        "normalized_relative_l2": math.sqrt(
            sum((x - y) ** 2 for x, y in zip(an, bn))
        ) / norm_den,
        "maximum_normalized_absolute_difference": max(
            abs(x - y) for x, y in zip(an, bn)
        ),
        "forward_m11_ratio": a0 / b0,
        "forward_relative_difference": abs(a0 / b0 - 1.0),
    }


def solid_angle_weights(theta_degrees: list[float]) -> list[float]:
    if len(theta_degrees) < 2:
        fail("observable stability requires at least two scattering angles")
    theta = [math.radians(float(value)) for value in theta_degrees]
    if any(right <= left for left, right in zip(theta, theta[1:])):
        fail("observable stability angles must be strictly increasing")
    weights: list[float] = []
    for index, angle in enumerate(theta):
        if index == 0:
            width = 0.5 * (theta[1] - theta[0])
        elif index == len(theta) - 1:
            width = 0.5 * (theta[-1] - theta[-2])
        else:
            width = 0.5 * (theta[index + 1] - theta[index - 1])
        weights.append(max(0.0, math.sin(angle) * width))
    if sum(weights) <= 0.0:
        fail("observable stability solid-angle weights are zero")
    return weights


def extinction_observable(data: dict[str, Any]) -> float:
    physical = data.get("physical")
    amplitudes = physical.get("amplitudes") if isinstance(physical, dict) else None
    if not isinstance(amplitudes, dict):
        fail("adaptive fast requires forward amplitudes for extinction control")
    forward: list[float] = []
    for name in ("S1", "S2"):
        values = amplitudes.get(name)
        if (
            not isinstance(values, list)
            or not values
            or not isinstance(values[0], list)
            or len(values[0]) != 2
        ):
            fail(f"adaptive fast requires a complex forward {name} amplitude")
        forward.append(float(values[0][0]))
    value = sum(forward)
    if not math.isfinite(value) or value == 0.0:
        fail("adaptive fast encountered a zero/non-finite extinction observable")
    # In the solver's Bohren-Huffman amplitude convention the unpolarized
    # optical-theorem extinction is proportional to Re[S1(0)+S2(0)].  Its
    # constant scale and convention-dependent sign cancel between levels.
    return value


def observable_stability_metrics(
    previous_path: Path,
    current_path: Path,
    relative_tolerance: float = FAST_OBSERVABLE_RELATIVE_TOLERANCE,
) -> dict[str, Any]:
    previous = json.loads(previous_path.read_text(encoding="utf-8"))
    current = json.loads(current_path.read_text(encoding="utf-8"))
    previous_physical = mueller_data(previous)
    current_physical = mueller_data(current)
    if previous_physical is None or current_physical is None:
        fail("adaptive fast requires Mueller matrices at every exact level")
    previous_theta, previous_mueller = previous_physical
    current_theta, current_mueller = current_physical
    interpolation_target = "none"
    theta = previous_theta
    if previous_theta != current_theta:
        if len(previous_theta) <= len(current_theta):
            current_mueller = resample_mueller(
                current_theta, current_mueller, previous_theta
            )
            interpolation_target = "current_to_previous_grid"
        else:
            previous_mueller = resample_mueller(
                previous_theta, previous_mueller, current_theta
            )
            theta = current_theta
            interpolation_target = "previous_to_current_grid"

    previous_forward = float(previous_mueller[0][0][0])
    current_forward = float(current_mueller[0][0][0])
    if previous_forward == 0.0 or current_forward == 0.0:
        fail("adaptive fast cannot normalize a zero forward M11")
    weights = solid_angle_weights([float(value) for value in theta])

    weighted_difference = 0.0
    weighted_reference = 0.0
    weighted_m11_difference = 0.0
    weighted_m11_reference = 0.0
    maximum_normalized_difference = 0.0
    for row in range(4):
        for column in range(4):
            for angle, weight in enumerate(weights):
                old = float(previous_mueller[row][column][angle]) / previous_forward
                new = float(current_mueller[row][column][angle]) / current_forward
                difference = new - old
                weighted_difference += weight * difference * difference
                weighted_reference += weight * new * new
                maximum_normalized_difference = max(
                    maximum_normalized_difference, abs(difference)
                )
                if row == 0 and column == 0:
                    weighted_m11_difference += weight * difference * difference
                    weighted_m11_reference += weight * new * new

    previous_integral = sum(
        weight * float(previous_mueller[0][0][angle])
        for angle, weight in enumerate(weights)
    )
    current_integral = sum(
        weight * float(current_mueller[0][0][angle])
        for angle, weight in enumerate(weights)
    )
    if current_integral == 0.0:
        fail("adaptive fast encountered a zero integrated M11")
    previous_extinction = extinction_observable(previous)
    current_extinction = extinction_observable(current)

    full_l2 = math.sqrt(
        weighted_difference / max(weighted_reference, sys.float_info.min)
    )
    m11_l2 = math.sqrt(
        weighted_m11_difference
        / max(weighted_m11_reference, sys.float_info.min)
    )
    forward_difference = abs(previous_forward / current_forward - 1.0)
    integral_difference = abs(previous_integral / current_integral - 1.0)
    extinction_difference = abs(
        previous_extinction / current_extinction - 1.0
    )
    passes = all(
        value <= relative_tolerance
        for value in (
            full_l2,
            m11_l2,
            forward_difference,
            integral_difference,
            extinction_difference,
        )
    )
    return {
        "previous_result": str(previous_path),
        "current_result": str(current_path),
        "comparison_angles": len(theta),
        "interpolation_target": interpolation_target,
        "relative_tolerance": relative_tolerance,
        "solid_angle_weighted_normalized_full_mueller_l2": full_l2,
        "solid_angle_weighted_normalized_m11_l2": m11_l2,
        "forward_m11_relative_difference": forward_difference,
        "integrated_m11_relative_difference": integral_difference,
        "optical_theorem_extinction_relative_difference": (
            extinction_difference
        ),
        "maximum_forward_normalized_element_difference": (
            maximum_normalized_difference
        ),
        "passes": passes,
    }


def result_is_complete(
    plan: dict[str, Any], require_physical: bool = True,
) -> bool:
    path = Path(plan["result_path"])
    return path.is_file() and inspect_result(path, require_physical)[1]


def run_process(
    plan: dict[str, Any], no_build: bool, resume: bool,
    require_physical: bool = True,
    enforce_tolerance: bool = True,
) -> dict[str, Any]:
    if resume and result_is_complete(plan, require_physical):
        print(f"Already complete: {plan['result_path']}")
        validation_path = Path(plan["output_directory"]) / "validation.json"
        if validation_path.is_file():
            return json.loads(validation_path.read_text(encoding="utf-8"))
        report, _ = inspect_result(
            Path(plan["result_path"]), require_physical
        )
        return report
    started = time.monotonic()
    ensure_binary(plan, no_build)
    output = Path(plan["output_directory"])
    environment = os.environ.copy()
    environment["OMP_NUM_THREADS"] = str(plan["runtime"]["threads"])
    environment["CUDA_VISIBLE_DEVICES"] = str(plan["runtime"]["gpu"])
    environment.update(
        {
            str(name): str(value)
            for name, value in plan["runtime"].get("environment", {}).items()
        }
    )
    log_path = output / "run.log"
    print(f"Running: {shlex.join(plan['command'])}")
    sys.stdout.flush()
    with log_path.open("a", encoding="utf-8") as log:
        process = subprocess.Popen(
            plan["command"],
            cwd=ROOT,
            env=environment,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            log.write(line)
            log.flush()
        return_code = process.wait()
    if return_code != 0:
        fail(
            f"solver exited with code {return_code}; see {log_path}",
            return_code if return_code > 0 else 1,
        )
    report, valid = inspect_result(
        Path(plan["result_path"]), require_physical, enforce_tolerance
    )
    report["wall_time_s"] = time.monotonic() - started
    write_json_atomic(output / "validation.json", report)
    if not valid:
        fail(f"result validation failed; see {output / 'validation.json'}", 1)
    print(f"Finished: {plan['result_path']}")
    print(f"Validation: PASS ({output / 'validation.json'})")
    return report


def publish_adaptive_fast_result(
    source: Path, destination: Path,
) -> dict[str, Any]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    shutil.copy2(source, temporary)
    temporary.replace(destination)
    report, valid = inspect_result(destination, require_physical=True)
    if not valid or not report.get("residual_verified", False):
        fail("selected adaptive fast result failed final validation", 1)
    write_json_atomic(destination.parent / "validation.json", report)
    return report


def execute_adaptive_fast(
    plan: dict[str, Any], no_build: bool, resume: bool,
) -> None:
    output = Path(plan["output_directory"])
    summary_path = output / "adaptive_fast_summary.json"
    final_path = Path(plan["result_path"])
    if resume and summary_path.is_file() and final_path.is_file():
        final_report, valid = inspect_result(final_path, require_physical=True)
        if valid and final_report.get("residual_verified", False):
            print(f"Already complete: {final_path}")
            write_execution_state(
                plan, "complete", resumed=True,
                summary_path=str(summary_path),
            )
            return

    children = plan["children"]
    preview_count = int(plan.get("preview_stage_count", 0))
    preview_report: dict[str, Any] | None = None
    if preview_count:
        preview = children[0]
        checkpoint_file = Path(
            plan["checkpoint_prefix"] + ".FMM_pFFT_FGMRES.bin"
        )
        preview_validation = (
            Path(preview["output_directory"]) / "validation.json"
        )
        if resume and usable_solver_checkpoint(
            checkpoint_file, int(preview["estimate"]["system_dofs"])
        ):
            print(f"Using saved adaptive-fast checkpoint: {checkpoint_file}")
            if preview_validation.is_file():
                preview_report = json.loads(
                    preview_validation.read_text(encoding="utf-8")
                )
            else:
                preview_report = {"wall_time_s": 0.0, "resumed": True}
        else:
            write_execution_state(
                plan, "preview_running", resumed=resume,
                checkpoint=str(checkpoint_file),
            )
            preview_report = run_process(
                preview,
                no_build,
                resume=False,
                require_physical=False,
                enforce_tolerance=False,
            )

    exact_stages = children[preview_count:]
    comparisons: list[dict[str, Any]] = []
    exact_reports: list[dict[str, Any]] = []
    consecutive_stable = 0
    previous_stage: dict[str, Any] | None = None
    selected_stage: dict[str, Any] | None = None
    selected_tolerance: float | None = None
    observable_tolerance = float(
        plan["validation_envelope"]["observable_relative_tolerance"]
    )
    required_stable = int(
        plan["validation_envelope"]["required_consecutive_stable_levels"]
    )
    minimum_early_residual = float(
        plan["validation_envelope"]["minimum_early_stop_residual"]
    )
    minimum_reduction = float(
        plan["validation_envelope"]["minimum_residual_reduction_factor"]
    )

    for stage in exact_stages:
        tolerance = float(stage["effective_parameters"]["tolerance"])
        write_execution_state(
            plan,
            "exact_level_running",
            resumed=resume,
            tolerance=tolerance,
            completed_exact_levels=len(exact_reports),
        )
        report = run_process(
            stage, no_build, resume=resume, require_physical=True
        )
        exact_reports.append(report)
        residual = report.get("maximum_residual")
        if residual is None or float(residual) > tolerance:
            fail(
                "adaptive fast exact residual gate failed: "
                f"{residual} > {tolerance:g}",
                1,
            )
        if not report.get("residual_verified", False):
            fail("adaptive fast requires a verified full-operator residual", 1)

        if previous_stage is not None:
            previous_residual = float(
                exact_reports[-2]["maximum_residual"]
            )
            current_residual = float(residual)
            residual_reduction = (
                previous_residual / current_residual
                if current_residual > 0.0 else math.inf
            )
            independent_update = residual_reduction >= minimum_reduction
            stability = observable_stability_metrics(
                Path(previous_stage["result_path"]),
                Path(stage["result_path"]),
                observable_tolerance,
            )
            stability.update({
                "previous_residual_target": float(
                    previous_stage["effective_parameters"]["tolerance"]
                ),
                "current_residual_target": tolerance,
                "previous_exact_residual": previous_residual,
                "current_exact_residual": current_residual,
                "residual_reduction_factor": residual_reduction,
                "minimum_residual_reduction_factor": minimum_reduction,
                "independent_residual_update": independent_update,
            })
            comparisons.append(stability)
            write_json_atomic(
                Path(stage["output_directory"]) / "observable_stability.json",
                stability,
            )
            if independent_update:
                consecutive_stable = (
                    consecutive_stable + 1 if stability["passes"] else 0
                )
            print(
                "Adaptive fast observables: "
                f"full={stability['solid_angle_weighted_normalized_full_mueller_l2']:.3e}, "
                f"M11={stability['solid_angle_weighted_normalized_m11_l2']:.3e}, "
                f"forward={stability['forward_m11_relative_difference']:.3e}, "
                f"integral={stability['integrated_m11_relative_difference']:.3e}; "
                f"extinction={stability['optical_theorem_extinction_relative_difference']:.3e}; "
                + (
                    f"stable {consecutive_stable}/{required_stable}"
                    if independent_update else
                    "not counted (no independent residual reduction)"
                )
            )

        previous_stage = stage
        if (
            tolerance <= minimum_early_residual
            and tolerance > float(PROFILES["standard"].tolerance)
            and consecutive_stable >= required_stable
        ):
            selected_stage = stage
            selected_tolerance = tolerance
            break

    if selected_stage is None:
        if not exact_reports or previous_stage is None:
            fail("adaptive fast produced no exact result", 1)
        selected_stage = previous_stage
        selected_tolerance = float(
            selected_stage["effective_parameters"]["tolerance"]
        )
        if selected_tolerance > float(PROFILES["standard"].tolerance):
            fail("adaptive fast did not reach its standard fallback", 1)

    final_report = publish_adaptive_fast_result(
        Path(selected_stage["result_path"]), final_path
    )
    preview_wall = float(
        preview_report.get("wall_time_s", 0.0) if preview_report else 0.0
    )
    exact_wall = sum(
        float(report.get("wall_time_s", 0.0)) for report in exact_reports
    )
    standard_tolerance = float(PROFILES["standard"].tolerance)
    summary = {
        "quality": plan["quality"],
        "selection": (
            "observable_stability_early_stop"
            if selected_tolerance > standard_tolerance
            else "standard_residual_fallback"
        ),
        "selected_residual_target": selected_tolerance,
        "selected_result_source": selected_stage["result_path"],
        "result_path": str(final_path),
        "preview_wall_time_s": preview_wall,
        "exact_wall_time_s": exact_wall,
        "pipeline_wall_time_s": preview_wall + exact_wall,
        "completed_exact_levels": len(exact_reports),
        "consecutive_stable_levels": consecutive_stable,
        "validation_envelope": plan["validation_envelope"],
        "observable_comparisons": comparisons,
        "result_validation": final_report,
    }
    write_json_atomic(summary_path, summary)
    write_execution_state(
        plan, "complete", resumed=resume,
        summary_path=str(summary_path),
        selected_residual_target=selected_tolerance,
        selection=summary["selection"],
    )
    print(
        "Adaptive fast complete: "
        f"{summary['selection']}, residual target {selected_tolerance:.0e}"
    )
    print(f"Adaptive fast summary: {summary_path}")


def execute_plan(plan: dict[str, Any], no_build: bool, resume: bool) -> None:
    started = time.monotonic()
    write_plan_files(plan)
    write_execution_state(plan, "running", resumed=resume)
    if plan["kind"] == "adaptive_fast_suite":
        execute_adaptive_fast(plan, no_build, resume)
        return
    if plan["kind"] in {"physical_fast_suite", "profile_two_stage_suite"}:
        stage1, stage2 = plan["children"]
        checkpoint_file = Path(
            plan["checkpoint_prefix"] + ".FMM_pFFT_FGMRES.bin"
        )
        stage1_validation = Path(stage1["output_directory"]) / "validation.json"
        checkpoint_ready = usable_solver_checkpoint(
            checkpoint_file, int(stage1["estimate"]["system_dofs"])
        )
        if resume and checkpoint_ready:
            print(f"Using saved stage-1 checkpoint: {checkpoint_file}")
            if stage1_validation.is_file():
                stage1_report = json.loads(
                    stage1_validation.read_text(encoding="utf-8")
                )
            else:
                stage1_report = {"wall_time_s": 0.0, "resumed": True}
        else:
            write_execution_state(
                plan, "stage1_running", resumed=resume,
                checkpoint=str(checkpoint_file),
            )
            stage1_report = run_process(
                stage1, no_build, resume=False, require_physical=False
            )
        write_execution_state(
            plan, "stage1_complete", resumed=resume,
            checkpoint=str(checkpoint_file),
        )
        write_execution_state(
            plan, "stage2_running", resumed=resume,
            checkpoint=str(checkpoint_file),
        )
        stage2_report = run_process(
            stage2, no_build, resume=resume, require_physical=True
        )
        target_residual = float(
            plan["validation_envelope"]["maximum_exact_operator_residual"]
        )
        measured_residual = stage2_report.get("maximum_residual")
        if (
            measured_residual is None
            or float(measured_residual) > target_residual
        ):
            fail(
                "two-stage exact residual gate failed: "
                f"{measured_residual} > {target_residual:g}",
                1,
            )
        if not stage2_report.get("residual_verified", False):
            fail("two-stage full-operator residual verification failed", 1)
        stage1_wall = float(stage1_report.get("wall_time_s", 0.0))
        stage2_wall = float(stage2_report.get("wall_time_s", 0.0))
        pipeline_wall = stage1_wall + stage2_wall
        summary = {
            "quality": plan["quality"],
            "stage1_wall_time_s": stage1_wall,
            "stage2_wall_time_s": stage2_wall,
            "pipeline_wall_time_s": pipeline_wall,
            "result_path": stage2["result_path"],
            "validation_envelope": plan["validation_envelope"],
            "result_validation": stage2_report,
        }
        summary_name = (
            "physical_fast_summary.json"
            if plan["kind"] == "physical_fast_suite"
            else "two_stage_summary.json"
        )
        summary_path = Path(plan["output_directory"]) / summary_name
        write_json_atomic(summary_path, summary)
        print(f"Two-stage summary: {summary_path}")
        write_execution_state(
            plan, "complete", resumed=resume,
            summary_path=str(summary_path),
        )
        return
    if plan["kind"] != "strict_suite":
        run_process(plan, no_build, resume)
        write_execution_state(plan, "complete", resumed=resume)
        return
    for child in plan["children"]:
        run_process(child, no_build, resume)
    comparison = compare_results(
        Path(plan["comparison"]["coarse"]),
        Path(plan["comparison"]["fine"]),
    )
    comparison["passes"] = (
        comparison["normalized_relative_l2"] <=
        plan["comparison"]["maximum_normalized_relative_l2"]
        and comparison["forward_relative_difference"] <=
        plan["comparison"]["maximum_forward_relative_difference"]
    )
    comparison["suite_wall_time_s"] = time.monotonic() - started
    write_json_atomic(Path(plan["output_directory"]) / "mesh_convergence.json", comparison)
    if not comparison["passes"]:
        fail("strict two-mesh convergence gate failed", 1)
    write_execution_state(
        plan, "complete", resumed=resume,
        comparison_path=str(
            Path(plan["output_directory"]) / "mesh_convergence.json"
        ),
    )
    print("Strict two-mesh convergence gate: passed")


def command_calculate(args: argparse.Namespace, kind: str) -> int:
    plan = create_plan(args, kind)
    print_plan(plan, args.json)
    sys.stdout.flush()
    enforce_memory(plan, args.allow_memory_risk)
    if args.dry_run:
        return 0
    output = Path(plan["output_directory"])
    if output.exists() and any(output.iterdir()):
        fail(f"output directory is not empty: {output}; use 'bem resume {output}'")
    if plan["kind"] == "strict_suite" and not args.yes:
        if not sys.stdin.isatty():
            fail("strict mode requires --yes in a non-interactive session")
        answer = input("Run both FP64 refinements? [y/N] ").strip().lower()
        if answer not in {"y", "yes"}:
            print("Cancelled.")
            return 0
    execute_plan(plan, args.no_build, resume=False)
    return 0


def command_resume(args: argparse.Namespace) -> int:
    directory = Path(args.directory).expanduser().resolve()
    config = directory / CONFIG_NAME
    if not config.is_file():
        fail(f"missing {config}")
    plan = json.loads(config.read_text(encoding="utf-8"))
    for leaf in plan_leaves(plan):
        environment = leaf.setdefault("runtime", {}).setdefault("environment", {})
        if leaf.get("kind") == "average":
            environment["BEM_MULLER_GPU_ASSEMBLY"] = "1"
        profile = leaf.get("profile", {})
        effective = leaf.setdefault("effective_parameters", {})
        planned_memory_policy = str(effective.get("memory_policy", ""))
        forced_sequential = (
            "sequential_currents" in planned_memory_policy
            or "shared_operator" in planned_memory_policy
        )
        tolerance = effective.get("tolerance", profile.get("tolerance", 1.0))
        if profile.get("mixed_precision") and tolerance <= 1.0e-5:
            environment["BEM_MIXED_ITERATIVE_REFINEMENT"] = "1"
            environment["BEM_FMM_L2P_FP32"] = (
                "1"
                if effective.get("l2p_precision") ==
                "fp32_krylov_fp64_restart_residual"
                else "0"
            )
            effective["strict_residual_refinement"] = True
        if profile.get("compact_caches") or profile.get("low_memory"):
            environment["BEM_FMM_PHASE_CACHE"] = "0"
            environment["BEM_FMM_FLAT_NEAR_SOURCES"] = "0"
            if not forced_sequential:
                effective["memory_policy"] = (
                    "recompute_phases_and_direct_near_lists"
                )
        environment["BEM_FMM_PAIR_CURRENTS"] = (
            "0"
            if profile.get("sequential_currents") or forced_sequential
            else "1"
        )
        if effective.get("strict_residual_refinement") and (
            effective.get("solver") == "fmm_pfft_fgmres"
        ):
            effective["krylov_operator_policy"] = (
                "mixed_fmm_with_fp64_restart_residual"
            )
        else:
            effective["krylov_operator_policy"] = "profile_operator"
        if profile.get("sequential_currents") and not forced_sequential:
            effective["memory_policy"] = (
                "sequential_currents_and_recompute_caches"
            )
    print_plan(plan, args.json)
    enforce_memory(plan, args.allow_memory_risk)
    execute_plan(plan, args.no_build, resume=True)
    return 0


def command_validate(args: argparse.Namespace) -> int:
    path = Path(args.result).expanduser().resolve()
    report, valid = inspect_result(path)
    if args.reference:
        reference = Path(args.reference).expanduser().resolve()
        comparison = compare_results(path, reference)
        comparison["passes"] = (
            comparison["normalized_relative_l2"] <= args.max_normalized_l2
            and comparison["forward_relative_difference"] <= args.max_forward_difference
        )
        report["comparison"] = comparison
        valid = valid and comparison["passes"]
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(f"Result: {'PASS' if valid else 'FAIL'}")
        print(f"  solver: {report.get('solver')}")
        print(f"  maximum residual: {report.get('maximum_residual')}")
        for warning in report["warnings"]:
            print(f"  warning: {warning}")
        for error in report["errors"]:
            print(f"  error: {error}")
        if "comparison" in report:
            print(
                "  normalized L2 difference: "
                f"{report['comparison']['normalized_relative_l2']:.3e}"
            )
            print(
                "  forward M11 difference: "
                f"{report['comparison']['forward_relative_difference']:.3e}"
            )
            if report["comparison"]["reference_interpolated"]:
                print("  reference Mueller matrix: linearly interpolated by angle")
    return 0 if valid else 1


def command_presets(args: argparse.Namespace) -> int:
    data = {name: asdict(profile) for name, profile in PROFILES.items()}
    if args.json:
        print(json.dumps(data, indent=2, ensure_ascii=False))
    else:
        for name, profile in PROFILES.items():
            print(f"{name:8s} {profile.purpose}")
    return 0


def command_explain(args: argparse.Namespace) -> int:
    profile = PROFILES[QUALITY_ALIASES.get(args.quality, args.quality)]
    if args.json:
        print(json.dumps(asdict(profile), indent=2, ensure_ascii=False))
        return 0
    precision = "mixed FP32/FP64" if profile.mixed_precision else "FP64"
    print(f"{profile.name}: {profile.purpose}")
    print(f"  precision: {precision}")
    print(f"  residual target: {profile.tolerance:.0e}")
    print(f"  angular samples: {profile.ntheta}")
    if profile.name == "fast":
        print(
            "  solver: exact FMM+MBJ correction ladder; optional pFFT "
            "warm start only when profitable"
        )
    elif profile.solver_policy == "adaptive_pfft":
        print("  solver: FMM+MBJ for ka<10; FMM+pFFT-FGMRES for ka>=10")
    else:
        print("  solver: FMM with MBJ")
    print(
        "  automatic mesh target: "
        f"{profile.points_per_wavelength:g} points/shortest wavelength"
    )
    print(
        "  adaptive averaging: "
        f"J={profile.orientation_minimum_level}..{profile.orientation_maximum_level}, "
        f"M11/integral/component tolerances "
        f"{profile.orientation_m11_tolerance:g}/"
        f"{profile.orientation_integral_tolerance:g}/"
        f"{profile.orientation_component_tolerance:g}"
    )
    if profile.name == "quick":
        print("  high contrast: Jmax=4 for m>=2; maximum iterations=400 for m>=2.5")
    elif profile.name == "preview":
        print("  validation domain: regular prism, ka=80, m=1.3, ref=6")
        print("  stopping rule: three outer steps; projected residual only")
        print("  polarization: C6 candidate followed by an operator check/correction")
        print("  measured physical error: 0.388% full-Mueller weighted L2")
    elif profile.name == "fast":
        levels = ", ".join(f"{value:.0e}" for value in FAST_RESIDUAL_LEVELS)
        print(f"  exact residual ladder: {levels}")
        print(
            "  early stop: two consecutive solid-angle-weighted Mueller, "
            "M11, forward-M11, integrated-M11, and optical-theorem "
            "extinction changes <= 1e-3"
        )
        print("  fallback: continue automatically to the standard 1e-5 target")
        print(
            "  startup: pFFT preview only when the high-frequency system is "
            "large enough to benefit; otherwise direct FMM+MBJ"
        )
    elif profile.name in {"standard", "memory"}:
        print("  high contrast: Jmax=5 for m>=2; MBJ100 for m>=2.5")
    if profile.name in {"quick", "standard", "memory"}:
        print(
            "  automatic fixed-orientation path: adaptive two-stage banded "
            "FMM for built-in meshes with ka>=60, ref>=4, and >=100000 "
            "estimated unknowns"
        )
        print(
            "  averaging: one operator setup and atomic per-orientation "
            "restart; paired GPU-GMRES is retained when available"
        )
    if profile.compact_caches:
        print("  memory: phase and flattened near-source caches are disabled")
    if profile.sequential_currents:
        print("  memory: electric and magnetic FMM currents are evaluated sequentially")
    if profile.two_meshes:
        print("  validation: two successive meshes and a Mueller-matrix comparison")
    return 0


def add_calculation_arguments(parser: argparse.ArgumentParser, average: bool) -> None:
    parser.add_argument("--shape", choices=("sphere", "cube", "prism", "obj"), required=True)
    parser.add_argument("--ka", type=float, required=True, help="equal-volume size parameter")
    parser.add_argument("--ri", type=float, required=True, help="real relative refractive index")
    parser.add_argument(
        "--quality",
        choices=tuple(PROFILES) + tuple(QUALITY_ALIASES),
        default="standard",
    )
    parser.add_argument("--ref", type=int, help="surface refinement; automatic for built-in shapes")
    parser.add_argument(
        "--points-per-wavelength",
        type=float,
        help="override points per shortest external/interior wavelength",
    )
    parser.add_argument("--sides", type=int, default=6, help="number of prism sides")
    parser.add_argument("--aspect", type=float, default=1.0, help="prism height/diameter ratio")
    parser.add_argument("--obj", help="OBJ mesh for --shape obj")
    parser.add_argument("--out", help="output directory")
    parser.add_argument("--threads", type=int, default=min(16, os.cpu_count() or 1))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--binary", help="expert override for the solver executable")
    parser.add_argument("--cxx", default="g++-12")
    parser.add_argument("--cuda-home", default="/usr")
    parser.add_argument("--no-build", action="store_true")
    parser.add_argument("--allow-memory-risk", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--yes", action="store_true", help="confirm strict two-grid execution")
    parser.add_argument("--json", action="store_true", help="print the effective plan as JSON")
    parser.add_argument("--solver", choices=("auto", "fmm", "pfft"), default="auto")
    parser.add_argument(
        "--single-stage",
        action="store_true",
        help="disable the automatic validated two-stage high-frequency path",
    )
    parser.add_argument("--tol", dest="tolerance", type=float)
    parser.add_argument("--digits", dest="fmm_digits", type=int)
    parser.add_argument("--quad", dest="quadrature", type=int, choices=(4, 7, 13))
    parser.add_argument("--duffy-order", type=int)
    parser.add_argument("--ntheta", type=int)
    parser.add_argument("--max-iters", dest="maximum_iterations", type=int)
    parser.add_argument("--gmres-restart", type=int)
    parser.add_argument(
        "--gmres-deflation-rank", type=int,
        help="harmonic-Ritz GCRO deflation rank (0 disables it)",
    )
    parser.add_argument(
        "--gmres-deflation-file",
        help="persistent operator deflation basis",
    )
    parser.add_argument("--max-leaf", type=int)
    parser.add_argument(
        "--fmm-near-radius",
        type=int,
        help="FMM neighboring-cell radius evaluated by the direct near field",
    )
    parser.add_argument("--mbj-nodes", type=int)
    parser.add_argument("--mbj-overlap", type=int)
    parser.add_argument("--pfft-inner-tol", dest="pfft_inner_tolerance", type=float)
    parser.add_argument("--pfft-inner-iters", dest="pfft_inner_iterations")
    parser.add_argument("--pfft-outer-restart", type=int)
    parser.add_argument("--pfft-order", type=int)
    parser.add_argument("--pfft-correction-radius", type=float)
    parser.add_argument("--pfft-grid-safety", type=float)
    parser.add_argument(
        "--independent-polarizations",
        action="store_true",
        help=(
            "disable the verified cyclic-symmetry candidate for a regular prism"
        ),
    )
    if average:
        parser.add_argument("--alpha", "--orientations", type=int)
        parser.add_argument("--beta", type=int, help="fixed-grid beta nodes")
        parser.add_argument("--gamma", type=int, help="fixed-grid gamma nodes")
        parser.add_argument(
            "--fixed-grid",
            action="store_true",
            help="disable adaptive beta/gamma refinement",
        )
        parser.add_argument(
            "--adaptive-levels",
            nargs=2,
            type=int,
            metavar=("MIN", "MAX"),
        )
        parser.add_argument("--adaptive-m11-tol", dest="adaptive_m11_tolerance", type=float)
        parser.add_argument(
            "--adaptive-integral-tol",
            dest="adaptive_integral_tolerance",
            type=float,
        )
        parser.add_argument(
            "--adaptive-component-tol",
            dest="adaptive_component_tolerance",
            type=float,
        )
        parser.add_argument("--symmetry-order", type=int)
        parser.add_argument("--orient-warm-max-angle", type=float)
        parser.add_argument("--orient-recycle-rank", type=int)
        parser.add_argument("--orient-zero-start", action="store_true")
        parser.add_argument(
            "--orient-paired-gpu-gmres",
            action=argparse.BooleanOptionalAction,
            default=None,
        )


def register(subparsers) -> None:
    run = subparsers.add_parser("run", help="single-orientation calculation")
    add_calculation_arguments(run, average=False)
    run.set_defaults(handler=lambda args: command_calculate(args, "run"))

    average = subparsers.add_parser("euler-average", aliases=["average"], help="численное усреднение по углам Эйлера")
    add_calculation_arguments(average, average=True)
    average.set_defaults(handler=lambda args: command_calculate(args, "average"))

    presets = subparsers.add_parser("presets", help="list quality profiles")
    presets.add_argument("--json", action="store_true")
    presets.set_defaults(handler=command_presets)

    explain = subparsers.add_parser("explain", help="show one quality profile")
    explain.add_argument(
        "quality", choices=tuple(PROFILES) + tuple(QUALITY_ALIASES)
    )
    explain.add_argument("--json", action="store_true")
    explain.set_defaults(handler=command_explain)

    resume = subparsers.add_parser("resume", help="resume a saved calculation")
    resume.add_argument("directory")
    resume.add_argument("--no-build", action="store_true")
    resume.add_argument("--allow-memory-risk", action="store_true")
    resume.add_argument("--json", action="store_true")
    resume.set_defaults(handler=command_resume)

    validate = subparsers.add_parser("validate", help="validate a result JSON")
    validate.add_argument("result")
    validate.add_argument("--reference")
    validate.add_argument("--max-normalized-l2", type=float, default=0.05)
    validate.add_argument("--max-forward-difference", type=float, default=0.05)
    validate.add_argument("--json", action="store_true")
    validate.set_defaults(handler=command_validate)
