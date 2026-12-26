"""Nested D6h orientation quadrature with direct plane-wave BEM.

A direction is solved once at both polarizations. The CUDA detector accumulates
three periodic rules (g/4, g/2 and g scattering-plane rotations) from the same
fields. Batches contain no T-matrix data. Only per-direction Mueller means and
their coordinates survive a successful batch.
"""

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import numpy as np

from . import facets, prism

GIB = 2**30


def ring_weights(n):
    """Clenshaw–Curtis on [-1,1], reflected to [0,1] and normalized."""
    if n < 1:
        raise ValueError("positive polar interval count required")
    # Positive half of a 2*n interval rule, endpoints at beta=0 and pi/2.
    j = np.arange(n + 1)
    w = 1.0 - (-1.0) ** j / (4 * n * n - 1)
    for k in range(1, n):
        w -= 2 * np.cos((np.pi * k / n) * j) / (4 * k * k - 1)
    w /= n
    w[0] = 1 / (4 * n * n - 1)
    w[-1] *= 0.5
    return w


def azimuth_weights(n):
    """Periodic rule on a 60 degree sector folded at its two mirrors."""
    w = np.full(n + 1, 1.0 / n)
    w[[0, -1]] *= 0.5
    return w


def ring_intervals(n, a, reduced=False):
    """Dyadically prune the azimuth grid toward the pole, keeping both mirrors.

    The sin² rule is a heuristic for allocating work, never an error bound.
    Keep at least six intervals where possible and leave every other node
    available for a separate, exactly nested half-azimuth comparison.
    """
    counts = np.full(n + 1, a, dtype=np.int64)
    if reduced:
        target = np.maximum(6., a * np.sin(np.arange(n + 1) * (np.pi / (2 * n))) ** 2)
        while True:
            halve = (counts % 4 == 0) & (counts / 2 + 1.e-12 * a >= target)
            if not np.any(halve):
                break
            counts[halve] //= 2
    return counts


def grid_ids(n, a, end, *, reduced=False):
    if end[0] % n or end[1] % a:
        raise ValueError("incompatible nested intervals")
    r, p = np.indices((n + 1, a + 1)).reshape(2, -1)
    if reduced:
        stride = a // ring_intervals(n, a, True)
        mask = p % stride[r] == 0
        r, p = r[mask], p[mask]
    return np.column_stack((r * (end[0] // n), p * (end[1] // a)))


def directions(ids, end):
    beta, phi = (ids / np.array(end) * np.array([np.pi / 2, np.pi / 6])).T
    return np.column_stack((beta, phi, np.zeros(len(ids)), np.full(len(ids), 1 / len(ids))))


def plan_args(spec, folder, cache, estimate, threads):
    g = prism.parameters(spec["ka"], spec["aspect"], spec["index"], spec["preset"], spec["cavity_mu"])
    flags = 2 | 8 | 32 | 64 | 128 | (20 if estimate else 0)
    if spec.get("panel_fft", False):
        flags |= 256
    if spec.get("stream_currents", False):
        flags |= 512
    if spec.get("spectral_azimuth", False):
        flags |= 1024
    if spec.get("fast_panel", False):
        flags |= 2048
    if spec.get("spectral_polar", False):
        flags |= 4096
    args = [
        spec["ka"],
        spec["index"],
        spec["aspect"],
        spec["wavelength_um"],
        g["step"],
        g["edge"],
        g["near"],
        g["margin"],
        0,
        0,
        0,
        threads,
        32,
        flags,
        folder,
        spec["cavity_mu"],
    ]
    if cache is not None:
        args.append(int(cache * GIB))
    args.extend(prism.lu_options(True, 32, spec.get("lu_vram_gib"), spec.get("lu_gemm")))
    program = prism.ROOT / "build" / ("fixed" if estimate else "fixed_cuda")
    prism.build_if_needed(program, "none")
    return [str(program), *map(str, args)]


def validate(spec):
    prism.lu_options(True, 32, spec.get("lu_vram_gib"), spec.get("lu_gemm"))
    if not (
        0 < spec["ka"] < 500
        and 0 <= spec["cavity_mu"] < 1
        and 0 < spec["aspect"] < math.inf
        and 0 < spec["wavelength_um"] < math.inf
    ):
        raise ValueError("invalid size, cavity, aspect ratio or wavelength")
    if not 0.8 <= spec["index"] <= 2 or abs(spec["index"] - 1) < 0.02:
        raise ValueError("mixed assembly needs a real index in [0.8, 2] and contrast >= 0.02")
    if spec["preset"] not in prism.PRESETS:
        raise ValueError("choose a known surface grid preset")
    for key in ("spectral_azimuth", "spectral_polar", "fast_panel", "stream_currents", "panel_fft", "reduced_rings"):
        if key in spec and not isinstance(spec[key], bool):
            raise ValueError(f"{key} must be a boolean")
    levels = spec["levels"]
    if not isinstance(levels, (list, tuple)) or not all(
        isinstance(level, (list, tuple)) and len(level) == 2 for level in levels
    ):
        raise ValueError("levels must be pairs of polar and azimuth interval counts")
    if not levels or not all(
        type(z) is int
        for z in (
            spec["ntheta"],
            spec["rolls"],
            spec["batch"],
            spec["threads"],
            *(num for level in levels for num in level),
        )
    ):
        raise ValueError("use a non-empty sequence of integer quadrature levels")
    if spec.get("fast_panel", False) and not spec.get("panel_fft", False):
        raise ValueError("fast_panel requires panel_fft")
    if spec.get("spectral_polar", False) and not spec.get("spectral_azimuth", False):
        raise ValueError("spectral_polar requires spectral_azimuth")
    if spec.get("spectral_azimuth", False) and not spec.get("stream_currents", False):
        raise ValueError("spectral_azimuth requires stream_currents")
    if spec.get("stream_currents", False) and not spec.get("panel_fft", False):
        raise ValueError("stream_currents requires panel_fft")
    if not 1 <= spec["threads"] <= 1024:
        raise ValueError("invalid number of CPU threads")
    if spec.get("panel_fft", False) and spec["rolls"] * spec["ntheta"] > 1_000_000:
        raise ValueError("panel_fft supports up to one million observation directions per incidence")
    if spec["ntheta"] < 2 or not (0 < spec["rtol"] < 1):
        raise ValueError("invalid angles or tolerance")
    if spec["rolls"] < 8 or spec["rolls"] % 8 or spec["batch"] < 1:
        raise ValueError("use a positive batch and a multiple of eight rolls")
    for n, a in levels:
        if n < 2 or a < 2 or n % 2 or a % 2:
            raise ValueError("interval counts must be even")
    for (n, a), (m, b) in zip(levels, levels[1:]):
        if m % n or b % a or (m, b) == (n, a):
            raise ValueError("choose successively nested grids")
        if spec.get("reduced_rings") and np.any(
            ring_intervals(m, b, True)[:: m // n] % ring_intervals(n, a, True)
        ):
            raise ValueError("reduced rings must be nested, try doubling the interval counts")


def saved_nodes(data, spec):
    """Reuse a completed batch if a finer nested level was appended."""
    source = json.loads(str(data["model"]))
    levels = source.pop("levels")
    # Storage location may change between batches. An explicit change in
    # product arithmetic must start a fresh sequence, including roll refinement.
    if source.pop("lu_gemm", "auto") != spec.get("lu_gemm", "auto"):
        raise ValueError("incompatible lu_gemm in orientation batch")
    for key in ("spectral_azimuth", "spectral_polar", "fast_panel"):
        if source.get(key, False) != spec.get(key, False):
            raise ValueError(f"incompatible {key} in orientation batch")
    if spec["levels"][: len(levels)] != levels or any(spec.get(k) != v for k, v in source.items()):
        raise ValueError("incompatible orientation batch")
    old, new = np.array(levels[-1]), np.array(spec["levels"][-1])
    ids = data["ids"]
    if (
        ids.ndim != 2
        or ids.shape[1] != 2
        or ids.dtype.kind not in "iu"
        or np.any(ids < 0)
        or np.any(ids > old)
        or np.any(new % old)
    ):
        raise ValueError("invalid quadrature node coordinates")
    if "rays" in data and not np.allclose(
        data["rays"], directions(ids, old)[:, :3], rtol=0, atol=1e-14
    ):
        raise ValueError("direction indices do not match the stored angles")
    return ids * (new // old)


def batch(spec, root, ids, name, cache=None, threads=None, *, shifted=False, plan=False):
    """Compute one batch atomically, removing only its private scratch area."""
    if cache is not None and not 0 <= cache < 2**34:
        raise ValueError("invalid LU cache size")
    if threads is not None and not 1 <= threads <= 1024:
        raise ValueError("invalid CPU thread count")
    target = root / (name + ".npz")
    if target.exists():
        raise FileExistsError(target)
    rolls = spec["rolls"]
    rays = directions(ids, spec["levels"][-1])
    theta = np.linspace(0.0, 180.0, spec["ntheta"])
    psi = (np.arange(rolls) + (0.5 if shifted else 0.0)) * (2 * np.pi / rolls)
    threads = threads or spec["threads"]
    env = facets.environment(threads)
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="stage-", dir=root) as work:
        work = Path(work)
        with (work / "directions").open("w") as stream:
            print(len(ids), len(theta), rolls, "nested", file=stream)
            for x in (rays, np.deg2rad(theta), psi):
                np.savetxt(stream, x, fmt="%.17g")

        def cmd(plan):
            return plan_args(spec, work, cache, plan, threads)

        query = subprocess.run(cmd(True), env=env, capture_output=True, text=True)
        if query.returncode:
            raise ValueError(f"orientation plan failed: {query.stderr.strip()}")
        sizes = json.loads(query.stdout)
        if spec.get("spectral_polar") and not sizes.get("polar_half_width"):
            raise RuntimeError("rebuild fixed and fixed_cuda to enable spectral_polar")
        # A dense triplet of per-direction means coexists with the field
        # integrator. After it exits, read each file into the same allocation.
        payload = 3 * len(ids) * len(theta) * 16 * 8
        expect = sizes["array_bytes"] + payload + (512 << 20)
        scratch = sizes["block_scratch_bytes"] + sizes.get("trace_scratch_bytes", 0)
        # During publication the uncompressed means coexist with the NPZ.
        # Allow incompressible data. Anonymous coefficient files have closed.
        disk = max(scratch + payload, 2 * payload)
        free = prism.available()
        available = shutil.disk_usage(work).free
        if plan:
            return dict(
                batch=name, directions=len(ids), rolls=rolls, angles=len(theta),
                host_gib=expect / GIB, host_free_gib=free / GIB if free else None,
                gpu_solver_min_gib=sizes["gpu_solver_bytes_min"] / GIB,
                lu_preferred_gpu_gib=sizes.get("lu_preferred_gpu_bytes", 0) / GIB,
                gpu_current_groups_gib=sizes.get("current_group_gpu_bytes", 0) / GIB,
                gpu_panel_estimate_gib=sizes.get("gpu_panel_bytes_estimate", 0) / GIB,
                scratch_gib=scratch / GIB, uncompressed_means_gib=payload / GIB,
                disk_gib=disk / GIB, disk_free_gib=available / GIB,
                host_fits=(expect + 3 * GIB <= free) if free else None,
                disk_fits=disk + 4 * GIB <= available, resources=sizes,
            )
        print(
            f"{name}  {len(ids)} directions  {rolls} rolls  {len(theta)} angles  "
            f"{expect / GIB:.2f} GiB host  {scratch / GIB:.2f} GiB scratch",
            flush=True,
        )
        if spec.get("spectral_azimuth"):
            print(
                f"azimuth  {sizes['solved_rays']} pairs of RHS for {len(ids)} directions  "
                f"{sizes['azimuth_rings']} independent checks",
                flush=True,
            )
        if spec.get("spectral_polar"):
            print(f"polar  {2 * sizes['polar_half_width']} anchors per midpoint  "
                  f"{sizes['gpu_panel_bytes_estimate'] / GIB:.2f} GiB GPU for detector and currents",
                  flush=True)
        if free and expect + 3 * GIB > free:
            raise MemoryError(f"batch needs {expect / GIB:.2f} GiB plus reserve, {free / GIB:.2f} free")
        if disk + 4 * GIB > available:
            raise OSError(f"batch needs {disk / GIB:.2f} GiB plus disk reserve, {available / GIB:.2f} free")
        with (root / (name + ".log")).open("a") as out:
            print(time.strftime("%FT%T%z"), cmd(False), file=out, flush=True)
            subprocess.run(cmd(False), env=env, stdout=out, stderr=subprocess.STDOUT, check=True)
        meta = json.loads((work / "surface.json").read_text())
        if spec.get("spectral_azimuth") and (
            meta.get("azimuth_checks") != sizes["azimuth_rings"]
            or meta.get("solved_rays") != sizes["solved_rays"]
            or bool(meta.get("spectral_polar")) != spec.get("spectral_polar", False)
            or meta.get("polar_half_width", 0) != sizes.get("polar_half_width", 0)
        ):
            raise RuntimeError("azimuth compression does not match the plan")
        data = np.empty((3, len(ids), len(theta), 4, 4), dtype="<f8")
        for grid, target_values in zip(("mean", "half", "quarter"), data):
            file = work / (grid + ".bin")
            if file.stat().st_size != target_values.nbytes:
                raise ValueError(f"incomplete detector output {grid}")
            with file.open("rb") as stream:
                if stream.readinto(target_values) != target_values.nbytes:
                    raise OSError(f"truncated detector output {grid}")
        if meta.get("panel_fft"):
            i = len(ids) // 2
            check = np.fromfile(work / "direct-check" / "mean.bin", "<f8").reshape(-1, 4, 4)
            audit = relative_gap(data[0, i], check, theta)
            meta["panel_audit"] = dict(audit, direction_id=ids[i].tolist())
            print(
                f"panel FFT vs direct sum  {audit['max_percent']:.6g}%  "
                f"{audit['element']} {audit['theta_deg']:g}°",
                flush=True,
            )
            if spec.get("fast_panel") and audit["max_percent"] > 0.1:
                raise ArithmeticError("panel check above 0.1% of M11, repeat without fast_panel")
        if not np.isfinite(data).all() or np.min(data[:, :, :, 0, 0]) < 0:
            raise ArithmeticError("nonfinite data or negative intensity")
        # A mirror flips Stokes U and V for both beams. Include the missing
        # half of the 60 degree sector exactly. Do not enforce reciprocity.
        data[..., :2, 2:] = 0
        data[..., 2:, :2] = 0
        meta.update(plan=sizes, count=len(ids), rolls=rolls, wall_s=time.monotonic() - start)
        payload = {
            k: spec[k]
            for k in (
                "ka",
                "index",
                "wavelength_um",
                "cavity_mu",
                "aspect",
                "preset",
                "rolls",
                "ntheta",
                "levels",
            )
        }
        for key in ("spectral_azimuth", "spectral_polar", "fast_panel"):
            if spec.get(key, False):
                payload[key] = True
        if spec.get("lu_gemm", "auto") != "auto":
            payload["lu_gemm"] = spec["lu_gemm"]
        if shifted:
            payload["roll_offset_steps"] = 0.5
            meta["roll_offset_steps"] = 0.5
        temp = work / "batch.npz"
        np.savez_compressed(
            temp,
            ids=ids,
            rays=rays[:, :3],
            theta=theta,
            values=data,
            metadata=json.dumps(meta),
            model=json.dumps(payload, sort_keys=True),
        )
        # Publish only a fully written file, without replacing an earlier result.
        os.link(temp, target)
        print(f"{name}  {meta['wall_s']:.2f} s", flush=True)


def double_rolls(source, root, level, cache=None, threads=None):
    """Add the missing odd nodes of a periodic rule, using a new job folder.

    The direction set must already be complete for the specified coarse
    level. Only the intensity means were retained, so the incident currents
    have to be solved once again. Reuse all old detector results.
    """
    base = json.loads((source / "job.json").read_text())
    spec = json.loads((root / "job.json").read_text())
    validate(base)
    validate(spec)
    if source.resolve() == root.resolve() or spec["rolls"] != 2 * base["rolls"]:
        raise ValueError("use a new folder and double the roll count")
    if spec.get("lu_gemm", "auto") != base.get("lu_gemm", "auto"):
        raise ValueError("lu_gemm changed during roll refinement")
    for key in ("spectral_azimuth", "spectral_polar", "fast_panel", "reduced_rings"):
        if spec.get(key, False) != base.get(key, False):
            raise ValueError(f"{key} changed during roll refinement")
    for k in ("levels", "ka", "index", "aspect", "wavelength_um", "cavity_mu", "ntheta", "preset"):
        if spec[k] != base[k]:
            raise ValueError(f"{k} changed during roll refinement")
    result = root / f"batch-{level:02d}-000000.npz"
    if result.exists():
        return
    if any(root.glob("batch-*.npz")):
        raise ValueError("a roll refinement must start in a new job")
    end = base["levels"][-1]
    expected = grid_ids(*base["levels"][level], end, reduced=base.get("reduced_rings", False))
    required = set(map(tuple, expected))
    nodes = []
    sources = []
    metadata = []
    theta = np.linspace(0.0, 180.0, spec["ntheta"])
    for path in sorted(source.glob("batch-*.npz")):
        with np.load(path, allow_pickle=False) as data:
            ids = saved_nodes(data, base)
            if not any(tuple(x) in required for x in ids):
                continue
            if not np.array_equal(theta, data["theta"]):
                raise ValueError("inconsistent observation angles")
            nodes.append(ids)
            sources.append(path)
            metadata.append(json.loads(str(data["metadata"])))
    if not nodes or sum(map(len, nodes)) != len(required):
        raise ValueError("missing or duplicate directions for roll refinement")
    ids = np.vstack(nodes)
    if set(map(tuple, ids)) != required:
        raise ValueError("wrong direction set in the coarser job")
    if len(ids) > spec["batch"]:
        raise ValueError("roll refinement needs one batch covering the coarser grid")
    coarse = dict(spec, rolls=base["rolls"])
    tag = f"offset-{base['rolls']}"
    mid = root / (tag + ".npz")
    if not mid.exists():
        batch(coarse, root, ids, tag, cache, threads, shifted=True)
    with np.load(mid, allow_pickle=False) as data:
        if not np.array_equal(ids, saved_nodes(data, dict(coarse, roll_offset_steps=0.5))):
            raise ValueError("shifted batch contains different directions")
        model = json.loads(str(data["model"]))
        if model.pop("roll_offset_steps", None) != 0.5 or not np.array_equal(theta, data["theta"]):
            raise ValueError("missing midpoint angles")
        model["rolls"] = spec["rolls"]
        meta = json.loads(str(data["metadata"]))
        meta.pop("roll_offset_steps")
        metadata.append(meta.copy())
        values = data["values"]
    # C and S are the even and odd nodes of the new g-point rule. At
    # either pole a Mueller entry has only harmonics 0, ±2 and ±4 in
    # roll. This gives a separate check on the repeated current solves.
    start = 0
    peak = 0.0
    for path in sources:
        with np.load(path, allow_pickle=False) as data:
            even = data["values"]
            odd = values[:, start : start + even.shape[1]]
            if odd.shape != even.shape:
                raise ValueError("angle or batch size mismatch")
            a, b = even[0, :, :: len(theta) - 1], odd[0, :, :: len(theta) - 1]
            peak = max(peak, float(np.max(abs(a - b) / a[..., :1, :1])))
            odd[0] = 0.5 * (even[0] + odd[0])
            odd[1:] = even[:2]
            start += even.shape[1]
    if not np.isfinite(values).all() or start != len(expected):
        raise ArithmeticError("invalid doubled grid")
    print(f"even/odd detector agreement at both poles: {100 * peak:.6g}%", flush=True)
    if peak > spec["rtol"]:
        raise ArithmeticError("separate current solves disagree at the poles")
    meta.pop("panel_audit", None)
    meta.update(
        rolls=spec["rolls"],
        roll_refinement=True,
        pole_gap_percent=100 * peak,
        component_batches=metadata,
        panel_audits=[m["panel_audit"] for m in metadata if "panel_audit" in m],
    )
    for key in ("wall_s", "currents_s", "total_s", "initial_s"):
        meta[key] = sum(m[key] for m in metadata)
    with tempfile.TemporaryDirectory(prefix="stage-", dir=root) as work:
        temp = Path(work) / "double.npz"
        np.savez_compressed(
            temp,
            ids=ids,
            theta=theta,
            rays=directions(ids, end)[:, :3],
            values=values,
            metadata=json.dumps(meta),
            model=json.dumps(model, sort_keys=True),
        )
        os.link(temp, result)


def next_batch(root, level, limit=None, cache=None, threads=None, *, plan=False):
    spec = json.loads((root / "job.json").read_text())
    validate(spec)
    ids = grid_ids(
        *spec["levels"][level], spec["levels"][-1], reduced=spec.get("reduced_rings", False)
    )
    known = set()
    for path in sorted(root.glob("batch-*.npz")):
        with np.load(path, allow_pickle=False) as data:
            known.update(map(tuple, saved_nodes(data, spec)))
    todo = np.asarray([row for row in ids if tuple(row) not in known])
    if not len(todo):
        if plan:
            return dict(level=level, required=len(ids), remaining=0, batches=0)
        return False
    size = int(spec["batch"] if limit is None else limit)
    if size <= 0:
        raise ValueError("positive batch size required")
    if spec.get("spectral_polar") and (len(todo) != len(ids) or size < len(todo)):
        raise ValueError("spectral_polar requires one complete level in a fresh directory, increase --batch")
    # Balance the remaining work so no expensive factorization is repeated
    # for a final group of just a few incident directions.
    step = math.ceil(len(todo) / math.ceil(len(todo) / size))
    name = f"batch-{level:02d}-{len(known):06d}"
    if plan:
        return dict(
            level=level, required=len(ids), remaining=len(todo), batches=math.ceil(len(todo) / step),
            next=batch(spec, root, todo[:step], name, cache, threads, plan=True),
        )
    batch(spec, root, todo[:step], name, cache, threads)
    return True


def relative_gap(candidate, reference, theta):
    """Report the worst local absolute error divided by reference M11."""
    m11 = reference[:, 0, 0]
    if not np.isfinite(candidate).all() or not np.isfinite(reference).all():
        raise ValueError("nonfinite Mueller data")
    if np.any(m11 <= 0):
        raise ValueError("the convergence denominator M11 must be positive")
    gap = 100 * np.abs(candidate - reference) / m11[:, None, None]
    k, i, j = np.unravel_index(gap.argmax(), gap.shape)
    return {
        "max_percent": float(gap[k, i, j]),
        "element": f"M{i + 1}{j + 1}",
        "theta_deg": float(theta[k]),
        "per_element_percent": gap.max(axis=0).tolist(),
        "m11_back_percent": float(gap[-1, 0, 0]) if theta[-1] == 180.0 else None,
    }


def weights_at(ids, end, n, a, *, counts=None):
    """Select the specified subgrid without interpolating data."""
    step = np.asarray(end) // [n, a]
    if not np.array_equal(step * [n, a], end):
        raise ValueError("the quadrature must be nested")
    active = np.all(ids % step == 0, axis=1)
    i, j = (ids[active] // step).T
    w = np.zeros(len(ids))
    if counts is None:
        w[active] = ring_weights(n)[i] * azimuth_weights(a)[j]
    else:
        if counts.shape != (n + 1,) or np.any(counts <= 0) or np.any(a % counts):
            raise ValueError("invalid azimuth counts")
        keep = j % (a // counts[i]) == 0
        phase = np.where((j == 0) | (j == a), 0.5, 1.0) / counts[i]
        w[active] = ring_weights(n)[i] * phase * keep
    return w


def reference_at(source, theta, spec):
    # When metadata is available, a solid prism at the same ka is not a
    # valid check of a hollow column. An intensity comparison also needs
    # the same length units and wavelength.
    for path in (source / "surface.json", source / "summary.json", source / "stages.json"):
        if not path.is_file():
            continue
        model = json.loads(path.read_text())
        for key in ("ka", "index", "wavelength_um", "cavity_mu", "aspect"):
            value = model.get(key, model.get("wavelength") if key == "wavelength_um" else None)
            if value is not None and not np.isclose(
                complex(str(value).replace("i", "j")), spec[key], atol=0, rtol=2e-13
            ):
                raise ValueError(f"{path} has incompatible {key}")
        if model.get("loss", 0):
            raise ValueError(f"absorbing reference {path} is incompatible with a real index")
    with np.load(source / "mueller.npz") as data:
        if "theta_deg" in data:
            t, v = data["theta_deg"], data["mueller_um2_per_sr"]
        else:
            t, v = data["theta"], data["matrix"]
    if v.shape != (len(t), 4, 4):
        raise ValueError("invalid reference Mueller matrix")
    return v[facets.angle_indices(t, theta)]


def reduce_level(root, level):
    spec = json.loads((root / "job.json").read_text())
    validate(spec)
    n, a = spec["levels"][level]
    end = spec["levels"][-1]
    theta = np.linspace(0.0, 180.0, spec["ntheta"])
    tests = {
        "full": (n, a, 0),
        "half_beta": (n // 2, a, 0),
        "half_phi": (n, a // 2, 0),
        "half_roll": (n, a, 1),
        "quarter_roll": (n, a, 2),
        "half_all": (n // 2, a // 2, 1),
    }
    if level:
        tests["previous"] = (*spec["levels"][level - 1], 0)
    out = root / f"level-{level:02d}"
    out.mkdir(exist_ok=True)
    total = {k: np.zeros((len(theta), 4, 4)) for k in tests}
    integrated = {k: 0.0 for k in tests}
    reduced = spec.get("reduced_rings", False)
    required = set(map(tuple, grid_ids(n, a, end, reduced=reduced)))
    # Use the actual fine-ring stride to form each half rule. Reapplying
    # the six-interval floor would leave some azimuths completely untested.
    counts = {}
    if reduced:
        fine = ring_intervals(n, a, True)
        for label, (m, b, _) in tests.items():
            counts[label] = (ring_intervals(m, b, True) if label == "previous"
                             else fine[:: n // m] // (a // b))
    seen = set()
    wall = 0.0
    seconds = 0.0
    audits = []
    solved = controls = 0
    current_gap = 0.0
    lu = {}
    for path in sorted(root.glob("batch-*.npz")):
        with np.load(path, allow_pickle=False) as data:
            ids = saved_nodes(data, spec)
            keys = set(map(tuple, ids))
            if len(keys) != len(ids) or seen.intersection(keys):
                raise ValueError(f"duplicate quadrature nodes in {path}")
            seen.update(keys)
            if not keys.intersection(required):
                continue
            if not np.array_equal(data["theta"], theta):
                raise ValueError(f"inconsistent scattering angles in {path}")
            values = data["values"]
            meta = json.loads(str(data["metadata"]))
            for component in meta.get("component_batches", [meta]):
                solved += component.get("solved_rays", component.get("probes", len(ids)))
                controls += component.get("azimuth_checks", 0)
                current_gap = max(current_gap, component.get("azimuth_current_relative_l2", 0.0))
                for key, value in prism.lu_report(component).items():
                    if key in ("lu_extra_gpu_bytes", "block_lu", "block_staged_bytes",
                               "block_scratch_bytes", "block_spill_bytes"):
                        lu[key] = max(lu.get(key, 0), value)
                    else:
                        lu[key] = lu.get(key, 0) + value
            wall += meta["wall_s"]
            seconds += meta["currents_s"]
            audits.extend(meta.get("panel_audits", []))
            if "panel_audit" in meta:
                audits.append(meta["panel_audit"])
            for name, (m, b, j) in tests.items():
                w = weights_at(ids, end, m, b, counts=counts.get(name))
                total[name] += np.einsum("i,itpq->tpq", w, values[j])
                integrated[name] += w.sum()
            del values
    if not required.issubset(seen):
        raise ValueError(f"missing {len(required - seen)} incident directions")
    if any(abs(x - 1) > 2e-12 for x in integrated.values()):
        raise ArithmeticError("wrong normalization of incident quadrature")
    full = total["full"]
    changes = {k: relative_gap(m, full, theta) for k, m in total.items() if k != "full"}
    # The reference cannot affect the computed mean or its stopping test.
    checks = ["half_beta", "half_phi", "half_roll", "half_all"]
    if level:
        checks.append("previous")
    worst = max(changes[k]["max_percent"] for k in checks)
    summary = dict(
        task="numeric-average",
        method="d6h",
        engine="plane-wave",
        level=level,
        interval_counts=[n, a],
        incident_directions=len(required),
        reduced_rings=reduced,
        rectangular_directions=(n + 1) * (a + 1),
        batch_solves_including_checks=solved,
        spectral_azimuth=bool(spec.get("spectral_azimuth")),
        spectral_polar=bool(spec.get("spectral_polar")),
        fast_panel=bool(spec.get("fast_panel")),
        azimuth_checks=controls,
        azimuth_current_relative_l2=current_gap,
        rolls=spec["rolls"],
        orientations=len(required) * spec["rolls"],
        count=len(theta),
        rtol=spec["rtol"],
        checks=checks,
        changes=changes,
        worst_percent=worst,
        panel_audits=audits,
        orientation_error_measure="max_ij_theta |coarser-full|/M11_full",
        device="cuda",
        bits=32,
        quadrature="Clenshaw-Curtis and periodic D6h quadrature",
        converged=bool(worst <= 100 * spec["rtol"]),
        wall_s=wall,
        currents_s=seconds,
        **lu,
        m11_180=float(full[-1, 0, 0]),
        ldr_180=float((full[-1, 0, 0] - full[-1, 1, 1]) / (full[-1, 0, 0] + full[-1, 1, 1])),
        **{k: spec[k] for k in ("ka", "index", "wavelength_um", "cavity_mu", "aspect", "preset")},
    )
    ref = root / spec["reference"] if "reference" in spec else None
    if ref and (ref / "mueller.npz").exists():
        summary["vs_analytic"] = relative_gap(full, reference_at(ref, theta, spec), theta)
    np.savez_compressed(
        out / "mueller.npz",
        theta_deg=theta,
        mueller_um2_per_sr=full,
        wavelength_um=spec["wavelength_um"],
    )
    np.savez_compressed(out / "coarser.npz", theta_deg=theta, **total)
    fields = [f"M{i + 1}{j + 1}" for i in range(4) for j in range(4)]
    np.savetxt(
        out / "mueller.csv",
        np.column_stack((theta, full.reshape(-1, 16))),
        delimiter=",",
        comments="",
        header="theta_deg," + ",".join(fields),
    )
    prism.write_json(out / "summary.json", summary)
    print(
        f"level {level}  {len(required)} directions  max {worst:.6g}%  "
        f"M11(180) {full[-1, 0, 0]:.10g}  LDR {summary['ldr_180']:.7g}",
        flush=True,
    )
    for k, v in changes.items():
        print(f"{k}  {v['max_percent']:.6g}%  {v['element']} {v['theta_deg']:g}°", flush=True)
    if "vs_analytic" in summary:
        print(
            f"independent analytic comparison {summary['vs_analytic']['max_percent']:.6g}%", flush=True
        )
    return summary


def add_arguments(parser):
    parser.add_argument("folder", type=Path, help="каталог пакетов и итоговых средних")
    parser.add_argument("--job", type=Path, help="параметры нового расчёта в JSON")
    parser.add_argument("--level", type=int, default=0, help="номер сетки в levels, начиная с нуля")
    parser.add_argument("--batch", type=int, help="предел числа падений в одном пакете")
    parser.add_argument("-j", "--threads", type=int, help="число потоков CPU")
    parser.add_argument("--cache", type=float, help="объём ОЗУ для блоков LU, ГиБ")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="оценить память следующего пакета без CUDA")
    mode.add_argument("--one", action="store_true", help="решить один пакет и остановиться")
    mode.add_argument("--reduce", action="store_true", help="получить среднее по готовым пакетам")
    mode.add_argument(
        "--double-rolls-from", type=Path, help="добавить повороты к результатам из другого каталога"
    )
    parser.add_argument(
        "--to-tolerance", action="store_true", help="уточнять сетку до допуска rtol из job.json"
    )


def run(args):
    root = args.folder
    job = root / "job.json"
    source = args.job or job
    spec = json.loads(source.read_text())
    try:
        validate(spec)
    except (TypeError, KeyError) as exc:
        raise ValueError(f"некорректные поля в {source}: {exc}") from exc
    if args.cache is not None and not 0 <= args.cache < 2**34:
        raise ValueError("invalid LU cache size")
    if args.threads is not None and not 1 <= args.threads <= 1024:
        raise ValueError("invalid CPU thread count")
    if args.batch is not None and args.batch < 1:
        raise ValueError("positive batch size required")
    if args.to_tolerance and (args.one or args.reduce or args.plan):
        raise ValueError("--to-tolerance requires a complete calculation")
    if args.double_rolls_from is not None and args.batch is not None:
        raise ValueError("--double-rolls-from uses the batch size from job.json")
    if not 0 <= args.level < len(spec["levels"]):
        raise ValueError("--level is outside the configured grid sequence")
    if spec.get("spectral_polar") and args.to_tolerance and args.level + 1 < len(spec["levels"]):
        raise ValueError("spectral_polar uses one full grid, select the desired --level directly")
    if args.job is not None:
        if job.exists():
            if json.loads(job.read_text()) != spec:
                raise ValueError(f"{job} differs from --job, choose a new directory")
        else:
            if root.exists() and any(root.iterdir()):
                raise ValueError("new job requires an empty directory")
            if args.reduce:
                raise ValueError("no orientation batches for a new job")
            if not args.plan:
                root.mkdir(parents=True, exist_ok=True)
                with job.open("x") as stream:
                    json.dump(spec, stream, indent=2, allow_nan=False)
                    stream.write("\n")
    if args.plan:
        if job.exists():
            info = next_batch(root, args.level, args.batch, args.cache, args.threads, plan=True)
        else:
            # Use the target filesystem for the free-space check. A dry run
            # never creates the requested directory or publishes a job.
            base = next(p for p in (root, *root.parents) if p.exists())
            with tempfile.TemporaryDirectory(prefix="plan-", dir=base) as tmp:
                (Path(tmp) / "job.json").write_text(json.dumps(spec, allow_nan=False))
                info = next_batch(Path(tmp), args.level, args.batch, args.cache, args.threads, plan=True)
        print(json.dumps(info, indent=2, allow_nan=False))
        return
    if args.double_rolls_from is not None:
        double_rolls(args.double_rolls_from, root, args.level, args.cache, args.threads)
    if args.reduce:
        reduce_level(root, args.level)
        return
    for level in range(args.level, len(spec["levels"])):
        while next_batch(root, level, args.batch, args.cache, args.threads):
            if args.one:
                return
        summary = reduce_level(root, level)
        if summary["converged"] or not args.to_tolerance:
            return
    raise SystemExit("finest supplied grid is not converged")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    try:
        run(parser.parse_args())
    except (ValueError, RuntimeError, OSError, MemoryError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
