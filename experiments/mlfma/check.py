"""Audit the uncorrected product, a Jones matrix and sampled Mueller matrices."""
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts import facets, mesh  # noqa: E402


def check(ka, aspect, task, loss, depth):
    shape = mesh.load_mesh("prism", ka, aspect=aspect)
    options = dict(
        task=task,
        index=1.31,
        loss=loss,
        density=0.31,
        padding=1,
        reach=4.2,
        quad=7,
        max_patch_edge=36,
        check=64,
        krylov=True,
        gmres_restart=48,
        quiet=True,
        gpu_arrays_gib=1.2,
        theta=[0.0, 51.0, 87.0, 117.0, 180.0],
    )
    if task == "numeric-average":
        options.update(rqmc=(4, 1, 8), seed=132)
    with facets.Session(device="cuda", threads=4) as session:
        ref = session.solve(shape, **options)
    for mode in (True, "compact", "tuned"):
        # A smaller leaf keeps the same number of levels with the wider
        # tuned root. This also covers the leaf size used for dust.
        leaf = 13 if mode == "tuned" else 16
        with facets.Session(device="cuda", threads=4, mlfma=mode) as session:
            new = session.solve(shape, mlfma_leaf=leaf, **options)
        verify(ref, new, depth, task, mode)


def verify(ref, new, depth, task, mode):
    r = new.report
    assert r["mlfma_levels"] == depth
    assert 0 < r["mlfma_applications"] <= r["gmres_iterations"]
    assert r["mlfma_local_pairs"] < r["points"] ** 2
    assert r["residual_max"] < 5e-5 and r["gmres_residual"] <= 3e-6
    assert r["gpu_array_bytes"] <= r["resources"]["gpu_array_gib"] * facets.GIB
    for key in ("gmres_near_pairs", "gmres_planar_pairs", "gmres_storage_bytes"):
        assert ref.report[key] == r[key]
    if task == "fixed":
        delta = np.linalg.norm(new.jones - ref.jones) / np.linalg.norm(ref.jones)
    else:
        key = "replica_means_um2_per_sr"
        np.testing.assert_array_equal(
            new.orientation["incident_frames_deg"], ref.orientation["incident_frames_deg"]
        )
        delta = np.max(abs(new.orientation[key] - ref.orientation[key]) / ref.orientation[key][:, :, :1, :1])
    print(task, depth, mode, "operator", r["mlfma_first_gap"], "observable", delta,
          "residual", r["gmres_residual"], "seconds", r["wall_s"])
    if mode in ("compact", "tuned"):
        assert r["mlfma_tuned"] == (mode == "tuned")
        assert r["mlfma_compact"] and not r["mlfma_audit_rejected"]
        assert r["mlfma_probe_pairs"] in (1, 3)
        if r["mlfma_timing_rejected"]:
            assert r["mlfma_applications"] == 1
    assert r["mlfma_first_gap"] < 1e-4 and delta < 2e-4


if __name__ == "__main__":
    os.environ["BEM_MLFMA_AUDIT"] = "1"
    check(12.5, 44, "fixed", 0.009653489, 3)
    check(11, 20, "numeric-average", 0, 2)
