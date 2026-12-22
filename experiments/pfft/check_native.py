"""Run after make build/facets_cuda build/facets_pfft [build/facets_bricks] on a CUDA host."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts import facets, mesh  # noqa: E402


def check(mode):
    body = mesh.load_mesh("prism", 4.8)
    for task, loss in (("fixed", 0.0), ("numeric-average", 0.009653489)):
        opts = dict(
            task=task,
            index=1.465,
            loss=loss,
            density=0.58,
            reach=2.7,
            quad=5,
            check=32,
            krylov=True,
            gmres_restart=16,
            quiet=True,
            theta=[0.0, 31.0, 87.0, 157.0, 180.0],
        )
        if task == "numeric-average":
            opts.update(rqmc=(4, 1, 8), seed=132)
        results = []
        for method in (False, mode):
            with facets.Session(device="cuda", threads=4, pfft=method) as session:
                results.append(session.solve(body, **opts))
        ref, new = results
        r = new.report
        assert r["gmres_residual"] <= 3e-6 and r["residual_max"] <= 5e-5
        assert 0 < r["pfft_applications"] <= r["gmres_iterations"]
        assert r["gmres_applications"] == r["gmres_cycles"] + r["gmres_iterations"]
        assert r["gpu_array_bytes"] <= r["resources"]["gpu_array_gib"] * facets.GIB
        for key in ("gmres_near_pairs", "gmres_planar_pairs", "gmres_storage_bytes"):
            assert r[key] == ref.report[key]
        if task == "fixed":
            gap = np.linalg.norm(ref.jones - new.jones) / np.linalg.norm(ref.jones)
        else:
            key = "replica_means_um2_per_sr"
            gap = np.max(abs(ref.orientation[key] - new.orientation[key]) / ref.matrix[:, :1, :1])
        print(mode, task, "relative error", gap, "GMRES residual", r["gmres_residual"])
        assert gap < 2e-4


if __name__ == "__main__":
    check(True)
    if facets.solver_binary("cuda", "bricks").is_file():
        check("bricks")
