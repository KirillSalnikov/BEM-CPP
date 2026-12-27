"""Direct plane-wave illumination of the D6h column, including SO(3) quadrature."""

import json
import math
import os
import shutil
from pathlib import Path
import tempfile
import subprocess
import time

import numpy as np

from . import column_krylov, facets, prism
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


def _scratch_volumes(scratch, overflow, scratch_gib):
    """Quota shared by LU and near-field weights, in the requested disk order."""
    volumes = []
    seen = set()
    remaining = None if scratch_gib is None else int(scratch_gib * facets.GIB)
    for path in [Path(scratch), *(Path(p) for p in (overflow or ()))]:
        if not path.is_dir() or not os.access(path, os.W_OK | os.X_OK):
            raise ValueError(f"unavailable scratch directory {path}")
        filesystem = path.stat().st_dev
        if filesystem in seen:
            raise ValueError("--lu-overflow requires distinct filesystems")
        seen.add(filesystem)
        free = shutil.disk_usage(path).free
        reserve = max(256 << 20, free // 20 if overflow else 0)
        limit = max(0, free - reserve)
        if remaining is not None:
            limit = min(limit, remaining)
            remaining -= limit
        volumes.append(dict(path=str(path.resolve()), free_bytes=free, budget_bytes=limit))
    return volumes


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
    lu_vram_gib=None,
    lu_gemm=None,
    economy_gpu_gib=None,
    overflow=None,
    scratch_gib=None,
    checks=None,
    gpu_weights=False,
    fold=True,
    low_memory=False,
    memory_gib=None,
    plan=False,
    scratch=None,
    native_gmres=None,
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
    lu = prism.lu_options(block_lu, bits, lu_vram_gib, lu_gemm)
    if (overflow or scratch_gib is not None) and economy_gpu_gib is None:
        raise ValueError("additional scratch volumes and disk limits need economy mode")
    if scratch_gib is not None and not 0 <= scratch_gib < 2**34:
        raise ValueError("--lu-scratch-gib requires a nonnegative disk limit")
    if checks is None:
        checks = 32 if economy_gpu_gib is not None else 0
    if checks and not native_gmres:
        if not block_lu or euler is not None or not isinstance(checks, int) or not 1 <= checks < 2**31:
            raise ValueError("direct residual needs fixed block LU and a positive site count")
        lu.extend(["--residual-sites", str(checks)])
    if economy_gpu_gib is not None:
        if (not block_lu or not mixed_assembly or not gpu_weights or not low_memory
                or euler is not None or scratch is None or not 0 < economy_gpu_gib < 2**30):
            raise ValueError("economy needs fixed CUDA mixed block LU, scratch and a positive GPU budget")
        lu.extend(["--economy-gpu-bytes", str(int(economy_gpu_gib * facets.GIB))])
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
    if native_gmres and (len(rays) != 1 or euler or device != "cuda" or bits != 32 or block_lu):
        raise ValueError("native GMRES needs one explicit CUDA FP32 incidence")
    name = "fixed_cuda" if device == "cuda" and not plan and not native_gmres else "fixed"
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
    if economy_gpu_gib is not None and lu_cache_gib is None:
        lu_cache_gib = min(32.0, max(0.0, 0.70 * (budget or 0.0) - 1.0))
    if scratch is not None:
        scratch = Path(scratch)
        if plan and not scratch.exists():
            # Use the same volume without creating the requested directory.
            scratch = next(p for p in scratch.resolve().parents if p.is_dir())
        else:
            scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="bem-direct-", dir=scratch) as name:
        work = Path(name)
        facets.save_grid(
            work / "directions", theta, rays, rolls, explicit=euler is None, members=members
        )
        if economy_gpu_gib is not None:
            # Use identical limits in the native plan and the solve, even on
            # a single SSD. The native solver also rechecks actual free space.
            volumes = _scratch_volumes(scratch, overflow, scratch_gib)
            for v in volumes:
                lu.extend(["--scratch-volume", v["path"], str(v["budget_bytes"])])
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
            if native_gmres and not estimate:
                exe = facets.ROOT / "build" / "column_fft"
                prism.build_if_needed(exe, "none")
                return column_krylov.command(exe, params, cavity_mu, native_gmres, checks, work)
            flags = int(paired) + 2 * int(low_memory) + 4 * int(estimate) + 8 * int(gpu_weights)
            flags += 16 * int(plan and device == "cuda")
            flags += 32 * int(block_lu) + 64 * int(mixed_assembly) + 128 * int(pinned_transfer)
            flags += 256 * int(panel_fft) + (512 + 1024) * int(spectral_azimuth) + 2048 * int(fast_panel)
            flags += 8192 * int(axial_reciprocity) + 16384 * int(bool(native_gmres))
            cmd = [binary, *map(str, params), str(flags), work, str(cavity_mu)]
            if block_lu and scratch is not None:
                cmd.append(str(int((lu_cache_gib or 0) * facets.GIB)))
            return cmd + lu

        while True:
            sizes = json.loads(subprocess.check_output(command(True), env=env))
            if native_gmres:
                column_krylov.resources(sizes, native_gmres, checks, budget)
            peak = 1.1 * sizes["array_bytes"] / facets.GIB + 0.16
            if budget is None or peak <= budget or low_memory or device == "cuda":
                break
            low_memory = True
        sizes.update(
            approx_ram_gib=peak,
            host_budget_gib=budget,
            gpu_min_gib=sizes["gpu_solver_bytes_min"] / facets.GIB,
            lu_preferred_gpu_gib=sizes.get("lu_preferred_gpu_bytes", 0) / facets.GIB,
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
        if native_gmres:
            report.update(krylov=True, pfft=bool(native_gmres["pfft_step"]), **native_gmres)
            if not plan and not sizes["gpu_fits_estimate"]:
                raise MemoryError(f"native D6h GMRES estimates {sizes['gpu_estimate_gib']:.2f} GiB "
                                  f"of GPU arrays, budget {sizes['gpu_array_budget_gib']:.2f} GiB")
        if economy_gpu_gib is not None:
            if (sizes.get("economy_gpu_budget_bytes") != int(economy_gpu_gib * facets.GIB)
                    or "lu_gpu_only_parts" not in sizes):
                raise RuntimeError("rebuild fixed and fixed_cuda to enable --economy")
            usable = sum(v["budget_bytes"] for v in volumes)
            required = sizes["block_scratch_bytes"] + sizes["weight_scratch_bytes"]
            space = sum(d["free_bytes"] for d in volumes)
            sizes.update(temporary_gib=required / facets.GIB, scratch_free_gib=space / facets.GIB,
                         lu_gpu_only_scratch_gib=sizes["lu_gpu_only_scratch_bytes"] / facets.GIB,
                         scratch_usable_gib=usable / facets.GIB, scratch_volumes=volumes,
                         scratch_fits=usable >= required)
            report.update(economy=True, lu_cache_gib=lu_cache_gib, gpu_arrays_gib=economy_gpu_gib,
                          lu_scratch=str(scratch), lu_scratch_gib=scratch_gib)
            if not plan and not sizes["scratch_fits"]:
                raise OSError(f"economy needs {required/facets.GIB:.2f} GiB of scratch "
                              f"space, usable {usable/facets.GIB:.2f} GiB")
        elif block_lu and scratch is not None:
            # A normal CUDA solve can also spill when the host cache is
            # capped. Include the current archive in the space check.
            required = sizes["block_scratch_bytes"] + sizes["trace_scratch_bytes"]
            free_disk = shutil.disk_usage(scratch).free
            usable = max(0, free_disk - (256 << 20))
            sizes.update(temporary_gib=required / facets.GIB, scratch_free_gib=free_disk / facets.GIB,
                         scratch_usable_gib=usable / facets.GIB, scratch_fits=usable >= required)
            if not plan and required > usable:
                raise OSError(f"Недостаточно места в {scratch}. Для LU и токов требуется "
                              f"{required/facets.GIB:.2f} ГиБ, доступно {usable/facets.GIB:.2f} ГиБ")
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
        if native_gmres:
            if (not math.isfinite(meta["gmres_residual"])
                    or meta["gmres_residual"] > native_gmres["gmres_rtol"]):
                raise ArithmeticError("native GMRES stopped without a verified solution")
            if native_gmres["gmres_refine"] and (
                    meta.get("defect_sites") != sizes["points"] or not math.isfinite(meta["defect_relative"])
                    or not math.isfinite(meta["correction_relative"])
                    or meta["correction_relative"] > meta["correction_rtol"]):
                raise ArithmeticError("invalid GMRES defect correction")
            report.update(meta)
        if block_lu:
            report.update(prism.lu_report(meta))
            report["gpu_array_bytes"] = meta.get("gpu_array_bytes")
        if checks:
            residual = json.loads((work / "residual.json").read_text())
            if (residual["sites"] != sizes["residual_sites"]
                    or not residual["systems"]
                    or (not native_gmres and len(residual["systems"]) != meta["lu_systems"])
                    or not math.isfinite(residual["max_relative"])):
                raise ArithmeticError("invalid plane-wave residual check")
            report.update(residual=residual, residual_sites=residual["sites"],
                          residual_max=residual["max_relative"], residual_s=meta["residual_s"])
        if economy_gpu_gib is not None:
            if meta.get("lu_parts") != sizes["lu_parts"]:
                raise RuntimeError("LU partition does not match the plan")
            report.update({k: v for k, v in meta.items() if k.startswith("weight_")})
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
            radiation_s=meta["total_s"] - meta["currents_s"] - meta.get("residual_s", 0.0),
            total_s=meta["total_s"],
            wall_s=time.monotonic() - start,
        )
        return facets.Result(report, theta, matrix, jones)
