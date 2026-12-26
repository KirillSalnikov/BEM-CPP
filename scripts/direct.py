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


def reciprocal_jones(forward, reverse):
    """Project an axial Jones cut onto Lorentz reciprocity before squaring."""
    if reverse.shape != forward.shape or forward.shape[1:] != (2, 2):
        raise ValueError("inconsistent forward and reciprocal Jones arrays")
    # The right-handed basis of the reversed wave keeps its first
    # vector but negates the second. Use a transpose, no conjugation.
    dual = reverse.transpose(0, 2, 1) * np.array([[1., -1.], [-1., 1.]])
    gap = np.linalg.norm(forward - dual) / max(np.linalg.norm(forward), 1.e-300)
    if not np.isfinite(gap):
        raise ArithmeticError("invalid reciprocal amplitude")
    return 0.5 * (forward + dual), float(gap)


def column(
    ka,
    *,
    aspect=ASPECT,
    cavity_mu=0.0,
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
    block_lu=False,
    panel_fft=False,
    axial_reciprocity=False,
    spectral_azimuth=False,
    fast_panel=False,
    mixed_assembly=False,
    pinned_transfer=False,
    lu_cache_gib=None,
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
    if spectral_azimuth:
        block_lu = pinned_transfer = True
        if scratch is None:
            scratch = Path(tempfile.gettempdir())
    panel_fft = panel_fft or fast_panel or spectral_azimuth
    if panel_fft and (device != "cuda" or bits != 32 or euler is None):
        raise ValueError("--panel-fft requires a CUDA FP32 numeric average")
    if block_lu and (device != "cuda" or paired or bits != 32):
        raise ValueError("plane-wave --block-lu requires CUDA FP32 without paired assembly")
    if (mixed_assembly or pinned_transfer) and not block_lu:
        raise ValueError("plane-wave mixed assembly and pinned transfers require --block-lu")
    if lu_cache_gib is not None and not (
        block_lu and scratch is not None and 0 <= lu_cache_gib < 2**34
    ):
        raise ValueError("--lu-cache-gib requires --block-lu, --lu-scratch and a nonnegative size")
    args = prism.parameters(ka, aspect, index, preset, cavity_mu)
    if settings:
        args.update(settings)
    rays, rolls = facets.grid(incident, euler)
    if axial_reciprocity and (
        euler is not None or members is not None or len(rays) != 1
        or rays[0, 0] not in (0., np.pi)
    ):
        raise ValueError("--axial-reciprocity needs one wave at beta=0 or 180 deg")
    if members is not None and euler is not None:
        raise ValueError("individual fields require a list of fixed incident waves")
    # Exact C6 rotation with the same incident and detector bases.
    if euler is not None:
        rays[:, 1] /= 6
        if fold:
            rays = fold_d6h(rays, euler)
    if panel_fft and (len(rolls) * len(theta) > 1_000_000 or len(rays) * len(rolls) == 1):
        raise ValueError("--panel-fft needs multiple orientations and at most 1,000,000 detectors per ray")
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
    if spectral_azimuth and lu_cache_gib is None:
        lu_cache_gib = max(0.0, 0.8 * (budget or 0.0) - 0.5)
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
            flags += 32 * int(block_lu) + 64 * int(mixed_assembly) + 128 * int(pinned_transfer)
            flags += 256 * int(panel_fft) + (512 + 1024) * int(spectral_azimuth) + 2048 * int(fast_panel)
            flags += 8192 * int(axial_reciprocity)
            cmd = [binary, *map(str, params), str(flags), work, str(cavity_mu)]
            if block_lu and scratch is not None:
                cmd.append(str(int((lu_cache_gib or 0) * facets.GIB)))
            return cmd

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
            gpu_panel_estimate_gib=sizes.get("gpu_panel_bytes_estimate", 0) / facets.GIB,
            far_field_site_visits=len(rays) * len(rolls) * len(theta) * sizes["points"],
        )
        report = dict(
            method="d6h",
            task="numeric-average" if euler else "fixed",
            ka=ka,
            aspect=aspect,
            cavity_mu=cavity_mu,
            index=index,
            loss=0.0,
            wavelength_um=wavelength,
            threads=threads,
            device=device,
            bits=bits,
            resources=sizes,
            paired_assembly=paired,
            block_lu=block_lu,
            panel_fft=panel_fft,
            spectral_azimuth=spectral_azimuth,
            axial_only=bool(sizes.get("axial_only")),
            axial_reciprocity=axial_reciprocity,
            fast_panel=fast_panel,
            mixed_assembly=mixed_assembly,
            pinned_transfer=pinned_transfer,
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
        if spectral_azimuth:
            if "solved_rays" not in sizes:
                raise RuntimeError("rebuild fixed and fixed_cuda to enable --spectral-azimuth")
            sizes["temporary_gib"] = (sizes["trace_scratch_bytes"] + sizes["block_scratch_bytes"]) / facets.GIB
            report.update(solved_rays=sizes["solved_rays"], lu_cache_gib=lu_cache_gib)
        if axial_reciprocity:
            if not report["axial_only"] or sizes.get("solved_rays") != len(theta) + 1:
                raise RuntimeError("rebuild fixed and fixed_cuda to enable --axial-reciprocity")
            # Only the forward field is evaluated at all physical sites.
            # The reverse fields use one common detector inside sector 1.
            report.update(reverse_rays=len(theta), solved_rays=sizes["solved_rays"])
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
        if spectral_azimuth:
            if (
                meta.get("solved_rays") != sizes["solved_rays"]
                or meta.get("azimuth_checks") != sizes["azimuth_rings"]
            ):
                raise RuntimeError("azimuth compression does not match the plan")
            report.update(
                azimuth_checks=meta["azimuth_checks"],
                azimuth_current_relative_l2=meta["azimuth_current_relative_l2"],
                azimuth_tail_limit=meta["azimuth_tail_limit"],
            )
        if fast_panel:
            from .direct_orientations import relative_gap
            if not meta.get("fast_panel"):
                raise RuntimeError("rebuild fixed_cuda to enable --fast-panel")
            trial = np.fromfile(work / "panel-check.bin", "<f8").reshape(len(theta), 4, 4)
            exact = np.fromfile(work / "direct-check" / "mean.bin", "<f8").reshape(len(theta), 4, 4)
            report["panel_audit"] = relative_gap(trial, exact, theta)
            if report["panel_audit"]["max_percent"] > 0.1:
                raise ArithmeticError("panel check above 0.1% of M11, repeat without --fast-panel")
        matrix = np.fromfile(work / "mean.bin", "<f8").reshape(len(theta), 4, 4)
        if euler and fold:
            matrix[:, :2, 2:] = 0.0
            matrix[:, 2:, :2] = 0.0
        jones = facets.fixed_output(work, report, theta, members) if not euler else None
        if axial_reciprocity:
            from .direct_so3 import mueller

            if not meta.get("axial_reciprocity") or not report["axial_only"] or jones is None:
                raise RuntimeError("rebuild fixed for reciprocal axial amplitudes")
            reverse = np.fromfile(work / "reverse.bin", "<c16").reshape(len(theta), 2, 2)
            jones, report["reciprocity_relative_l2"] = reciprocal_jones(jones, reverse)
            matrix = mueller(jones)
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
