"""Direct plane-wave illumination of the D6h column, including SO(3) quadrature."""

import json
import math
from pathlib import Path
import tempfile
import subprocess
import time

import numpy as np

from . import facets, prism
from .cases import THETA, ASPECT, WAVE


def body_angles(orientation):
    """Incident polar, azimuthal and polarization angles for active body ZYZ."""
    alpha, beta, gamma = np.asarray(orientation, dtype=float)
    if not np.isfinite(orientation).all() or not 0 <= beta <= 180:
        raise ValueError("ZYZ needs finite angles and 0 <= beta <= 180")
    return float(beta), float((180 - gamma) % 360), float((180 - alpha) % 360)


def fold_d6h(rays, euler):
    """Keep one incidence per orbit of the two remaining reflections.

    The roll grid is invariant under psi -> -psi. The horizontal mirror
    additionally needs psi -> pi-psi, so fold beta only with an even count.
    In Stokes space either mirror multiplies U and V by -1 at both ends.
    """
    na, nb, ng = euler
    k = np.arange(na // 2 + 1)
    i = np.arange((nb + 1) // 2 if ng % 2 == 0 else nb)
    block = rays.reshape(nb, na, 4)[i[:, None], k]
    block[:, :, 3] *= np.where((2 * k) % na == 0, 1.0, 2.0)
    if ng % 2 == 0:
        block[:, :, 3] *= np.where(i * 2 == nb - 1, 1.0, 2.0)[:, None]
    return block.reshape(-1, 4)


def column(
    ka,
    *,
    aspect=ASPECT,
    index=1.3116,
    wavelength=WAVE,
    threads=1,
    device="cpu",
    bits=32,
    theta=THETA,
    incident=(0, 0, 0),
    euler=None,
    members=None,
    preset="fast",
    settings=None,
    paired=False,
    gpu_weights=False,
    fold=True,
    low_memory=False,
    memory_gib=None,
    plan=False,
    scratch=None,
):
    """Excite independent incident rays once, rotate the two columns at detection."""
    start = time.monotonic()
    theta = facets.angles_array(theta)
    args = prism.parameters(ka, aspect, index, preset)
    if settings:
        args.update(settings)
    rays, rolls = facets.grid(incident, euler)
    if members is not None and euler is not None:
        raise ValueError("individual fields require a list of fixed incident waves")
    # Exact C6 rotation with the same incident and detector bases.
    if euler is not None:
        rays[:, 1] /= 6
        if fold:
            rays = fold_d6h(rays, euler)
    name = "fixed_cuda" if device == "cuda" and not plan else "fixed"
    binary = facets.ROOT / "build" / name
    if not binary.is_file():
        prism.build_if_needed(binary, "gauss")
    env = facets.environment(threads)
    free = facets.available()
    budget = (
        memory_gib
        if memory_gib is not None
        else (0.78 * free / facets.GIB if free is not None else None)
    )
    if free is not None:
        budget = min(free / facets.GIB, budget)
    if scratch is not None:
        Path(scratch).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="bem-direct-", dir=scratch) as name:
        work = Path(name)
        facets.save_grid(
            work / "directions", theta, rays, rolls, explicit=euler is None, members=members
        )
        params = [
            ka,
            index,
            aspect,
            wavelength,
            args["step"],
            args["edge"],
            args["near"],
            args["margin"],
            *np.rad2deg(rays[0, :3]),
            threads,
            bits,
        ]

        def command(estimate):
            flags = int(paired) + 2 * int(low_memory) + 4 * int(estimate) + 8 * int(gpu_weights)
            flags += 16 * int(plan and device == "cuda")
            return [binary, *map(str, params), str(flags), work]

        while True:
            sizes = json.loads(subprocess.check_output(command(True), env=env))
            peak = 1.1 * sizes["array_bytes"] / facets.GIB + 0.16
            if budget is None or peak <= budget or low_memory or device == "cuda":
                break
            low_memory = True
        sizes.update(
            approx_ram_gib=peak,
            host_budget_gib=budget,
            gpu_min_gib=sizes["gpu_solver_bytes_min"] / facets.GIB,
            far_field_site_visits=len(rays) * len(rolls) * len(theta) * sizes["points"],
        )
        report = dict(
            method="d6h",
            task="numeric-average" if euler else "fixed",
            ka=ka,
            aspect=aspect,
            index=index,
            loss=0.0,
            wavelength_um=wavelength,
            threads=threads,
            device=device,
            bits=bits,
            resources=sizes,
            paired_assembly=paired,
            gpu_weights=gpu_weights,
            low_memory=low_memory,
            preset=preset,
            grid={k: args[k] for k in ("step", "edge", "near", "margin")},
            rays=len(rays),
            rolls=len(rolls),
            orientations=len(rays) * len(rolls),
            theta_count=len(theta),
        )
        if euler:
            report.update(
                euler=list(euler),
                azimuth_range_deg=60.0,
                folded=fold,
                quadrature_orientations=math.prod(euler),
            )
        else:
            facets.describe_beams(report, incident, rays, members)
            if members is not None:
                sizes["temporary_jones_gib"] = 64 * len(theta) * len(rays) / facets.GIB
        if plan:
            return facets.Result(report, theta)
        if budget is not None and peak > budget:
            raise MemoryError(
                f"direct calculation needs approximately {peak:.2f} GiB host RAM, "
                f"budget {budget:.2f} GiB"
            )
        if members is not None:
            facets.check_member_space(work, members, len(theta), len(rays))
        if index == 1:
            report.update(no_contrast=True, wall_s=time.monotonic() - start)
            return facets.Result(
                report,
                theta,
                np.zeros((len(theta), 4, 4)),
                facets.fixed_output(work, report, theta, members) if not euler else None,
            )
        subprocess.run(command(False), env=env, check=True)
        meta = json.loads((work / "surface.json").read_text())
        matrix = np.fromfile(work / "mean.bin", "<f8").reshape(len(theta), 4, 4)
        if euler and fold:
            matrix[:, :2, 2:] = 0.0
            matrix[:, 2:, :2] = 0.0
        jones = facets.fixed_output(work, report, theta, members) if not euler else None
        if jones is not None:
            fwd = np.flatnonzero(theta == 0.0)
            if len(fwd):
                report["cext_um2"] = (2 * wavelength * jones[fwd[0]].diagonal().imag).tolist()
        if not np.isfinite(matrix).all() or np.min(matrix[:, 0, 0]) < 0:
            raise ArithmeticError("invalid Mueller output")
        back = np.flatnonzero(theta == 180.0)
        if len(back):
            m = matrix[back[0]]
            report["m11_back"] = float(m[0, 0])
            den = m[0, 0] + m[1, 1]
            if euler and den > 0:
                report["ldr"] = float((m[0, 0] - m[1, 1]) / den)
        report.update(
            points=meta["points"],
            current_bits=meta["current_bits"],
            radiation_device=device,
            initial_s=meta["initial_s"],
            currents_s=meta["currents_s"],
            radiation_s=meta["total_s"] - meta["currents_s"],
            total_s=meta["total_s"],
            wall_s=time.monotonic() - start,
        )
        return facets.Result(report, theta, matrix, jones)
