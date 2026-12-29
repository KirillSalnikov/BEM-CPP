"""Independent shapes with a shared native solver and optional CPU/GPU overlap.

Pass (key, mesh, options) triples. Each options dictionary contains physical
and discretization arguments for facets.solve, with no process or output
controls. The generator produces (key, Result) pairs in the same order.
Use contextlib.closing if a consumer may stop before iterating to the end.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import time

import numpy as np

from . import facets


def _task(kw):
    return "numeric-average" if kw.get("rqmc") is not None else "analytic-average"


def plan(cases, *, device="cpu", threads=1, angular_threads=0, memory_gib=None):
    if not cases or not 1 <= threads <= 1024 or not 0 <= angular_threads <= 1024:
        raise ValueError("need a nonempty ensemble and valid thread counts")
    reserved = {"device", "threads", "scratch", "save_t", "plan", "task", "session", "memory_gib", "_ensemble_t"}
    rows = []
    peak = disk = previous = previous_t = 0.0
    quadrature = None
    for key, mesh, kw in cases:
        if reserved.intersection(kw):
            raise ValueError(f"put batch controls outside the case {key}")
        rule = tuple(kw.get("rqmc") or ())
        if quadrature is not None and rule != quadrature:
            raise ValueError("inconsistent ensemble quadrature")
        quadrature = rule
        if rule and angular_threads:
            raise ValueError("SO(3) threads require an analytic ensemble")
        r = facets.solve(
            mesh, **kw, task=_task(kw), device=device, threads=threads, memory_gib=memory_gib, plan=True
        ).report
        mem = r["resources"]
        ram = mem["approx_ram_gib"]
        size = mem["temporary_t_gib"]
        if rule:
            # Keep one accumulator over shapes and allow the previous
            # result to stay live as the worker starts the next shape.
            ram += (
                128 * (kw.get("output_count") or r["theta_count"]) * (2 * rule[0] + 4) + 24 * r["rays"]
            ) / facets.GIB
            disk = max(disk, mem["temporary_rqmc_gib"])
        if angular_threads:
            # At most two T files and one SO(3) reduction are live at once.
            ram += previous
            previous = 1.12 * mem["so3_arrays_gib"] + 0.16
        peak = max(peak, ram)
        disk = max(disk, size + previous_t)
        previous_t = size if angular_threads else 0.0
        rows.append(
            dict(
                key=key,
                points=r["points"],
                order=r["order"],
                gpu_weights=r["gpu_weights"],
                tensor_lu_requested=r["tensor_lu_requested"],
                gpu_tile=r.get("gpu_tile"),
                resources=mem,
                supported=r["angular_order_supported"],
                host_budget_gib=r["host_budget_gib"],
            )
        )
    stats = dict(
        members=len(cases),
        approx_ram_gib=peak,
        temporary_t_gib=0.0 if quadrature else disk,
        gpu_array_gib=max(x["resources"].get("gpu_array_gib", 0.0) for x in rows),
        supported=all(x["supported"] for x in rows),
        cases=rows,
    )
    if quadrature:
        stats.update(temporary_rqmc_gib=disk)
    return stats


def finish(result, folder, threads, resources):
    r = result.report
    t0 = time.monotonic()
    try:
        if r.get("no_contrast"):
            matrix = np.zeros((len(result.theta), 4, 4))
        else:
            matrix = facets.angular(
                folder, r["order"], r["wavelength_um"], result.theta, threads,
                bool(r.get("native_t_bytes")),
            )
    finally:
        (folder / "t.bin").unlink(missing_ok=True)
    if not np.isfinite(matrix).all() or np.min(matrix[:, 0, 0]) < 0:
        raise ArithmeticError("invalid result of orientation average")
    r.pop("t_file")
    r.pop("t_layout")
    elapsed = time.monotonic() - t0
    r.update(
        task="analytic-average",
        angular_threads=threads,
        keep_t=False,
        resources=resources,
        theta_count=len(result.theta),
        so3_s=elapsed,
        wall_s=r["wall_s"] + elapsed,
        overlapped=True,
    )
    at180 = np.flatnonzero(result.theta == 180.0)
    if len(at180):
        m = matrix[at180[0]]
        r["m11_back"] = float(m[0, 0])
        if m[0, 0] + m[1, 1] > 0:
            r["ldr"] = float((m[0, 0] - m[1, 1]) / (m[0, 0] + m[1, 1]))
    result.matrix = matrix
    return result


def iter_results(cases, *, device="cpu", threads=1, angular_threads=0, scratch=None, memory_gib=None):
    """Reuse the solver. Positive angular_threads overlaps the next solve.

    Per-particle wall_s sums the elapsed times of both stages without queue
    delays. Measure the complete loop for the actual ensemble wall time.
    """
    cases = list(cases)
    if not cases:
        return
    sizes = plan(
        cases, device=device, threads=threads, angular_threads=angular_threads, memory_gib=memory_gib
    )
    if not sizes["supported"]:
        raise ValueError("angular order above 256 in ensemble")
    budget = sizes["cases"][0]["host_budget_gib"]
    if budget is not None and sizes["approx_ram_gib"] > budget:
        raise MemoryError(f"ensemble needs approximately {sizes['approx_ram_gib']:.2f} GiB host RAM")
    if scratch is not None:
        Path(scratch).mkdir(exist_ok=True, parents=True)
    modes = {(kw.get("pfft", False), kw.get("mlfma", False)) for _, _, kw in cases}
    if len(modes) != 1:
        raise ValueError("a batch requires a common far-field mode")
    pfft, mlfma = modes.pop()
    with facets.Session(device, threads, pfft=pfft, mlfma=mlfma) as worker:
        if not angular_threads:
            for key, mesh, kw in cases:
                result = worker.solve(
                    mesh, **kw, task=_task(kw), scratch=scratch, memory_gib=memory_gib
                )
                result.report["overlapped"] = False
                yield key, result
            return
        with tempfile.TemporaryDirectory(prefix="bem-ensemble-", dir=scratch) as area:
            slots = [Path(area) / str(i) for i in range(2)]

            def launch(idx):
                _, mesh, kw = cases[idx]
                return worker.solve(
                    mesh,
                    **kw,
                    task="tmatrix",
                    _ensemble_t=True,
                    scratch=area,
                    save_t=slots[idx % 2] / "t.bin",
                    memory_gib=memory_gib,
                )

            with ThreadPoolExecutor(max_workers=1) as pool:
                waiting = pool.submit(launch, 0)
                for i, (key, _, _) in enumerate(cases):
                    result = waiting.result()
                    if i + 1 < len(cases):
                        waiting = pool.submit(launch, i + 1)
                    yield (
                        key,
                        finish(result, slots[i % 2], angular_threads, sizes["cases"][i]["resources"]),
                    )
