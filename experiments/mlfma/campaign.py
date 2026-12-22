"""Sahara340 worker extension. Called only by the locked sampled work process."""

import contextlib
import sys
from pathlib import Path
import time

import numpy as np
import orientation_groups as grid
import orientation_series as sample
import run as base
from stream_extension import preflight


HOME = Path(__file__).resolve().parent
ROOT = sample.ROOT / "mlfma"
sys.path.append(str(HOME.parents[1]))
from hybrid import facets as hybrid_facets  # noqa: E402

NATIVE_COMPUTE = sample.compute
MAX_DIFF_PERCENT = 0.01


def signature(native):
    root = HOME.parents[1]
    files = [
        HOME / "campaign.py",
        *(root / "build").glob("facets_mlfma*"),
        *(root / "hybrid").glob("*.py"),
    ]
    return dict(
        native=native, files={p.name: base.digest(p) for p in files}, max_diff_percent=MAX_DIFF_PERCENT
    )


def resources(body, opts):
    plan = hybrid_facets.solve(
        body, device="cuda", threads=grid.THREADS, mlfma=True, plan=True, **opts
    ).report
    z = plan["resources"]
    gpu, ram = z["gpu_array_gib"], z["approx_ram_gib"]
    if gpu > grid.BUDGET or ram > 42:
        raise MemoryError(f"MLFMA plan GPU={gpu:.2f} host={ram:.2f} GiB")
    preflight(gpu, ram, z["temporary_rqmc_gib"])
    return plan, gpu, ram


def compute_mlfma(session, task, body, spec, depth, stamp, budget, *, options):
    start = time.monotonic()
    resources(body, options)
    with hybrid_facets.Session(device="cuda", threads=grid.THREADS, mlfma=True) as worker:
        x, frames, r = NATIVE_COMPUTE(worker, task, body, spec, depth, stamp, budget, options=options)
    base.require(
        0 < r["mlfma_applications"] <= r["gmres_iterations"],
        "missing hybrid applications",
    )
    r.update(method="mlfma", process_s=time.monotonic() - start)
    return x, frames, r


def pilot(native, case, tasks, stamp, depth, doc):
    # Reuse completed direct checkpoints.
    times = []
    candidate_stamp = sample.ident(signature(stamp))
    for j in grid.order(tasks)[:2]:
        t = tasks[j]
        path = native.ROOT / "results" / base.key(*case) / f"grid{depth}" / (t["particle_id"] + ".npz")
        ref, frames, r = grid.read(path, t, depth, stamp)
        base.require(r["directions_per_replica"] == 1, "pilot requires first RQMC batch")
        body = base.input_mesh(t)
        opts, _ = native.plan(t, body, depth, 1, 0, layout=(r["max_patch_edge"], r["gmres_restart"]))
        baseline = r["batches"][0]["elapsed_s"]
        row = dict(shape=t["particle_id"], baseline_s=baseline, depth=depth)
        doc["controls"].append(row)
        candidate = ROOT / "results" / base.key(*case) / f"grid{depth}" / path.name
        if not candidate.exists():
            x, f, new = compute_mlfma(
                None, t, body, grid.PROFILES[depth], depth, candidate_stamp, grid.BUDGET, options=opts
            )
            new.update(
                directions_per_replica=1,
                total_seconds=new["process_s"],
                total_orientations=new["orientations"],
                batches=[
                    dict(
                        rays=new["rays"],
                        skip=0,
                        elapsed_s=new["process_s"],
                        gmres_residual=new["gmres_residual"],
                        residual=new["residual_max"],
                        iterations=new["gmres_iterations"],
                        utc=new["finished_utc"],
                    )
                ],
            )
            new.pop("orientation_error", None)
        else:
            x, f, new = grid.read(candidate, t, depth, candidate_stamp)
        row["elapsed_s"] = new["process_s"]
        if new["points"] != r["points"] or not np.array_equal(f, frames):
            raise ValueError("unmatched pilot")
        delta = float(100 * np.max(np.abs(x - ref) / ref[:, :, :1, :1]))
        row.update(max_percent=delta, residual=new["gmres_residual"])
        if not delta <= MAX_DIFF_PERCENT or row["elapsed_s"] >= baseline:
            return False
        if not candidate.exists():
            candidate.parent.mkdir(exist_ok=True, parents=True)
            sample.save(candidate, x, f, new)
            grid.read(candidate, t, depth, candidate_stamp)
        times.append(row["elapsed_s"])
    return len(times) == 2


def select(native, gid, case, tasks, stamp, levels):
    path = ROOT / f"choice-{gid}.json"
    sig = signature(stamp)
    if path.exists():
        doc = base.read(path)
        base.require(doc["signature"] == sig, "MLFMA selection signature changed")
        return doc["chosen"]
    ROOT.mkdir(exist_ok=True, parents=True)
    depth = 2 if 2 in levels else levels[-1]
    doc = dict(signature=sig, group=gid, controls=[], chosen="native")
    try:
        # Skip a comparison if either test surface already exceeds capacity.
        for j in grid.order(tasks)[:2]:
            t = tasks[j]
            body = base.input_mesh(t)
            opts, _ = native.plan(t, body, depth, 1, 0)
            resources(body, opts)
        if any(
            not (
                native.ROOT
                / "results"
                / base.key(*case)
                / f"grid{depth}"
                / (tasks[j]["particle_id"] + ".npz")
            ).exists()
            for j in grid.order(tasks)[:2]
        ):
            native.perform(gid, case, tasks, stamp, count=2, levels=[depth], n=1)
        if pilot(native, case, tasks, stamp, depth, doc):
            doc["chosen"] = "mlfma"
    except (TimeoutError, MemoryError, RuntimeError, ValueError, OSError) as exc:
        doc["reason"] = str(exc)
    doc["utc"] = base.utc()
    base.write(path, doc)
    base.progress(f"solver choice {gid}: {doc}")
    return doc["chosen"]


@contextlib.contextmanager
def configuration(native):
    old = grid.ROOT, grid.plan, sample.compute

    def compute(*args, **kwargs):
        try:
            return compute_mlfma(*args, **kwargs)
        except (RuntimeError, ValueError, MemoryError, OSError) as exc:
            reason = str(exc)
        base.progress(f"MLFMA fallback to native for identical frames: {reason}")
        x, frames, r = old[2](*args, **kwargs)
        r["mlfma_fallback"] = reason
        return x, frames, r

    grid.ROOT, grid.plan, sample.compute = ROOT, native.plan, compute
    try:
        yield grid
    finally:
        grid.ROOT, grid.plan, sample.compute = old


def dispatch(native, gid, case, tasks, stamp, job):
    kw = dict(count=job["count"], levels=job["levels"], n=job["n"])
    if select(native, gid, case, tasks, stamp, job["levels"]) == "native":
        return native.perform(gid, case, tasks, stamp, **kw)
    with configuration(native) as worker:
        return worker.perform(gid, case, tasks, sample.ident(signature(stamp)), **kw)
