"""Cross-check the independent CPU planner and the MLFMA CLI settings."""
import numpy as np
import pytest

from scripts import facets, mesh
from scripts.mlfma import Tree


def test_forced_source_is_local_across_parent_boundary():
    xyz = np.array([[-90, 0, 0], [75, 4, 3], [76, 4, 3], [33, 2, 1]], dtype=float)
    tree = Tree(xyz)
    before = tree.plan(1.465)
    tree.panel(1, 3, np.array([0]))
    after = tree.plan(1.465)
    assert len(after["mlfma_tree"]) == 2
    assert after["mlfma_local_pairs"] == before["mlfma_local_pairs"] + 2


def test_local_cardinality():
    xyz = np.random.default_rng(42).uniform(-200, 200, (300, 3))
    plan = Tree(xyz).plan(1.465)
    cells = np.floor(xyz / 16)
    d2 = ((cells[:, None, :] - cells[None, :, :]) ** 2).sum(axis=-1)
    assert plan["mlfma_local_pairs"] == np.count_nonzero(d2 < 8)
    assert len(plan["mlfma_tree"]) == 3


def test_mlfma_plan():
    body = mesh.load_mesh("prism", 29)
    kw = dict(plan=True, device="cuda", density=0.36, task="fixed", max_patch_edge=28)
    with pytest.raises(ValueError, match="krylov"):
        facets.solve(body, mlfma=True, **kw)
    with pytest.raises(ValueError, match="combined"):
        facets.solve(body, krylov=True, pfft=True, mlfma=True, **kw)
    direct = facets.solve(body, krylov=True, **kw).report["resources"]
    waves = facets.solve(body, krylov=True, mlfma=True, **kw).report["resources"]
    assert direct["gmres_near_pairs"] == waves["gmres_near_pairs"]
    assert waves["gpu_array_gib"] == pytest.approx(direct["gpu_array_gib"] + waves["mlfma_gpu_gib"])
    assert facets.solver_binary("cuda", mlfma=True).name == "facets_mlfma"


def test_checkpoint_uses_selected_solver(monkeypatch):
    from types import SimpleNamespace
    import json
    from scripts import ensemble_checkpoint as checkpoint

    args = SimpleNamespace(
        device="cuda", mlfma=True, krylov=True, rqmc=True, threads=1, so3_threads=0, ka=80,
        theta=np.array([0, 180]), direct_angles=True,
    )
    monkeypatch.setattr(checkpoint, "digest", lambda path: path.name)
    files = json.loads(checkpoint.manifest(args, [], "test"))["programs"]
    assert "build/facets_mlfma" in files and "build/facets_cuda" not in files
    assert "scripts/mlfma.py" in files
