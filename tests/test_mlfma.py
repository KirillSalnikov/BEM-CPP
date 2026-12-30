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


def test_nodes_on_box_faces_are_stable():
    xyz = np.array([[0., -16., 32.], [-1.e-13, -16. - 2.e-13, 32. - 1.e-13],
                    [-1.e-7, -16. - 1.e-7, 32. - 1.e-7]])
    original = xyz.copy()
    tree = Tree(xyz)
    np.testing.assert_array_equal(tree.cells[tree.owner], [[0, -1, 2], [0, -1, 2], [-1, -2, 1]])
    np.testing.assert_array_equal(xyz, original)


def test_local_cardinality():
    xyz = np.random.default_rng(42).uniform(-200, 200, (300, 3))
    plan = Tree(xyz).plan(1.465)
    cells = np.floor(xyz / 16)
    d2 = ((cells[:, None, :] - cells[None, :, :]) ** 2).sum(axis=-1)
    assert plan["mlfma_local_pairs"] == np.count_nonzero(d2 < 8)
    assert len(plan["mlfma_tree"]) == 3


def test_packed_translation_offsets():
    # One level, two directed links and one absolute shift. Both directions
    # have a nontrivial azimuthal reflection and opposite signs in z.
    tree = Tree(np.array([[-32., 16., 0.], [16., -16., -16.]]))
    plan = tree.plan(1.465)
    row, = plan["mlfma_tree"]
    assert row["boxes"] == row["links"] == 2 and row["shifts"] == 1
    local_bytes = 4 * (2 + 2 + 1)
    level_bytes = 8 * 3 + 20 * 2 + 8 * 2
    spectra = sum(2 * n**2 * (16 + 8) for n in row["polar"])
    expected = local_bytes + 2 * level_bytes + spectra + plan["mlfma_workspace_bytes"]
    assert plan["mlfma_gpu_gib"] * facets.GIB == expected


@pytest.mark.parametrize("leaf", [8, 13, 16, 32])
def test_compact_leaf_planner(leaf):
    xyz = np.random.default_rng(42).uniform(-80, 80, (260, 3))
    xyz[:2] = [[-leaf, 0., leaf], [-leaf - 1.e-13, -1.e-13, leaf - 1.e-13]]
    tree = Tree(xyz, leaf=leaf)
    assert tree.owner[0] == tree.owner[1]
    data = tree.plan(1.465, compact=True)
    assert data["mlfma_leaf"] == leaf
    c = np.floor(xyz / leaf)
    c[1] = c[0]
    d2 = ((c[:, None] - c[None, :]) ** 2).sum(axis=-1)
    assert data["mlfma_local_pairs"] == np.count_nonzero(d2 < 5)
    for level, row in enumerate(data["mlfma_tree"]):
        x = np.sqrt(3) * (leaf << level) * np.array([1., 1.465])
        np.testing.assert_array_equal(row["polar"], np.ceil(x + 2.6 * np.cbrt(x) + 2))


@pytest.mark.parametrize("mode,leaf", [("compact", 7), ("compact", 33), ("compact", 12.5),
                                       ("compact", True), (True, 13), (False, 13)])
def test_invalid_leaf(mode, leaf):
    with pytest.raises(ValueError, match="leaf"):
        facets.solve(mesh.load_mesh("prism", 3), device="cuda", plan=True, mlfma=mode, mlfma_leaf=leaf)


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("extent", [15., 90., 200., 390.])
def test_shared_plane_wave_storage(compact, extent):
    xyz = np.random.default_rng(42).uniform(-extent, extent, (240, 3))
    plan = Tree(xyz).plan(1.465, compact=compact)
    levels = plan["mlfma_tree"]
    assert plan["mlfma_phase_bytes"] == sum(
        8 * 8 * 2 * n**2 for row in levels[1:] for n in row["polar"]
    )
    cap = plan["mlfma_workspace_bytes"] // 8
    slabs = tmp = 0
    for medium in (0, 1):
        sizes = [8 * s["boxes"] * s["polar"][medium] ** 2 for s in levels]
        slabs = max(slabs, sum(sizes))
        for i, size in enumerate(sizes):
            low, high = sum(sizes[:i]), sum(sizes[:i+1])
            assert high <= cap - size  # translation
            if i:
                prev = levels[i-1]
                work = 4 * prev["boxes"] * prev["polar"][medium] * levels[i]["polar"][medium]
                tmp = max(tmp, 2 * work)
                assert low + work <= cap - sizes[i-1]  # longitude
                assert low + work <= cap - size  # ascent
                assert high + work <= cap  # descent
                # A child box holds two polarizations, each with two components.
                # A short last tile may use only part of the free suffix.
                tile = 8 * prev["polar"][medium] * levels[i]["polar"][medium]
                span = min(prev["boxes"], (cap - high) // tile)
                assert span >= 1
                completed = 0
                for first in range(0, prev["boxes"], span):
                    count = min(prev["boxes"] - first, span)
                    assert high + tile * count <= cap
                    assert first == completed
                    completed += count
                assert completed == prev["boxes"]
                # Check lifetimes in the shared suffix with explicit
                # half-open intervals for the two incident polarizations.
                def halves(span):
                    return [(cap - span, cap - span // 2), (cap - span // 2, cap)]

                child = halves(sizes[i-1])
                parent = halves(size)
                order = (1, 0) if sizes[i-1] > size else (0, 1)
                for pol in order:
                    child[pol] = None  # staged in longitude scratch
                    a, b = parent[pol]
                    assert low + work <= a < b <= cap
                    assert all(v is None or b <= v[0] or a >= v[1] for v in child)
    assert 8 * (2 * slabs + tmp - cap) == plan["mlfma_workspace_saved_bytes"]
    assert (plan["mlfma_workspace_saved_bytes"] > 0) == (len(levels) > 1)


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


def test_compact_angular_grid_and_window_reserve():
    """Memory for the plane waves cannot be reused by an incoming near band."""
    body = mesh.load_mesh("prism", 29)
    kw = dict(plan=True, device="cuda", density=0.36, task="fixed", max_patch_edge=28, krylov=True)
    full = facets.solve(body, mlfma=True, **kw).report["resources"]
    result = facets.solve(body, mlfma="compact", **kw).report
    small = result["resources"]
    assert result["mlfma_mode"] == "compact"
    assert small["gmres_near_pairs"] == full["gmres_near_pairs"]
    assert small["mlfma_local_pairs"] < full["mlfma_local_pairs"]
    assert small["mlfma_gpu_gib"] < full["mlfma_gpu_gib"]
    assert small["mlfma_min_distance_squared"] == 5
    assert small["mlfma_interpolation_taps"] == 10
    budget = small["gmres_fixed_gib"] + 3 / 1024
    r = facets.solve(body, mlfma="compact", gmres_window_mib=1, gpu_arrays_gib=budget, **kw)
    mem = r.report["resources"]
    assert mem["gpu_array_gib"] <= budget and mem["gmres_windows"] > 1
    assert mem["gmres_host_near_gib"] > 0
    assert mem["gmres_resident_gib"] + mem["gmres_host_near_gib"] == mem["gmres_near_gib"]
    assert 0 < mem["gmres_window_gib"] <= 1 / 1024
    with pytest.raises(ValueError):
        facets.solver_binary("cuda", mlfma="typo")


def test_compact_preserves_all_forced_pairs():
    pts = np.array([[0., 0., 0.], [32., 16., 0.], [145., 0., 0.]])
    tree = Tree(pts)
    assert tree.plan(1.31, compact=True)["mlfma_local_pairs"] == 3
    tree.panel(0, 1, np.array([1, 2]))
    assert tree.plan(1.31, compact=True)["mlfma_local_pairs"] == 5


def test_tuned_order_and_forced_neighbors():
    xyz = np.array([[-65., 0., 0.], [1., 0., 0.], [64., 0., 12.], [63., 0., 12.]])
    tree = Tree(xyz, leaf=13)
    with pytest.raises(ValueError, match="compact"):
        tree.plan(1.465, tuned=True)
    tree.panel(2, 4, np.array([0]))
    compact = tree.plan(1.465, compact=True)
    tuned = tree.plan(1.465, compact=True, tuned=True)
    assert len(compact["mlfma_tree"]) == 2 and len(tuned["mlfma_tree"]) == 1
    assert tuned["mlfma_local_pairs"] == compact["mlfma_local_pairs"] == 8
    for row in (tuned, compact):
        c = 1.5 if row["mlfma_tuned"] else 2.6
        for h, layer in enumerate(row["mlfma_tree"]):
            x = np.sqrt(3) * (13 << h) * np.array([1., 1.465])
            np.testing.assert_array_equal(layer["polar"], np.ceil(x + c * np.cbrt(x) + 2))


def test_tuned_groups_only_coplanar_children():
    body = mesh.load_mesh("prism", 21)
    kw = dict(plan=True, device="cuda", density=.47, task="fixed", max_patch_edge=12,
              gmres_block=64, gmres_coarse=32, mlfma_leaf=13, krylov=True)
    compact, tuned = [facets.solve(body, mlfma=k, **kw).report for k in ("compact", "tuned")]
    assert tuned["mlfma_mode"] == "tuned" and tuned["points"] == compact["points"]
    a, b = tuned["resources"], compact["resources"]
    for key in ("gmres_near_pairs", "gmres_planar_pairs", "gmres_coarse_sites",
                "gmres_coarse_bytes", "mlfma_local_pairs", "gmres_near_gib"):
        assert a[key] == b[key]
    assert a["gmres_blocks"] < b["gmres_blocks"]
    assert a["gmres_block_bytes"] < b["gmres_block_bytes"]


@pytest.mark.parametrize("block", [64, 256, 320, 384, 512])
def test_schur_streaming_workspace(block):
    body = mesh.load_mesh("prism", 21)
    kw = dict(plan=True, device="cuda", density=.47, task="fixed", max_patch_edge=12,
              gmres_block=block, mlfma="tuned", mlfma_leaf=13, krylov=True)
    full, packed = [facets.solve(body, **kw, gmres_schur=k).report for k in (False, True)]
    assert packed["gmres_schur"] and not full["gmres_schur"]
    assert full["points"] == packed["points"]
    a, b = full["resources"], packed["resources"]
    groups = b["gmres_blocks"]
    for key in ("gmres_blocks", "gmres_vectors_gib", "gmres_near_gib", "mlfma_local_pairs"):
        assert a[key] == b[key]
    matrix = 8 * (2 * block) ** 2
    assert a["gmres_block_bytes"] - b["gmres_block_bytes"] == groups * matrix
    chunk = min(groups * 2, (32 << 20) // matrix)
    extra = (chunk - chunk % 2) * (2 * matrix + 4 * (2 * block + 1) + 16)
    assert b["gmres_block_setup_bytes"] - b["gmres_block_bytes"] == extra


@pytest.mark.parametrize("block", [256, 320, 384, 448, 512])
@pytest.mark.parametrize("n,steps", [(1200, 4), (50000, 80), (150000, 128)])
def test_schur_batch_reuses_arnoldi_budget(block, n, steps):
    from scripts.krylov import block_workspace

    basis, groups, persistent, setup = block_workspace([n], n, steps, 0, 1, block, schur=True)
    matrix = 8 * (2 * block) ** 2
    per_system = 2 * matrix + 4 * (2 * block + 1) + 16
    old = min(2 * groups, (32 << 20) // matrix)
    old -= old % 2
    actual, remainder = divmod(setup - persistent, per_system)
    assert remainder == 0 and not actual % 2 and old <= actual <= 2 * groups
    assert setup - persistent <= max(old * per_system, min(basis, 256 << 20))
    if block == 512 and n >= 50000:
        assert actual > old
    else:
        assert actual == old


@pytest.mark.parametrize("change", [dict(gmres_block=i) for i in [0, 32, 90, 544, "auto"]] + [
    dict(mlfma="compact"), dict(gmres_window_mib=4), dict(gmres_coarse=32),
    dict(gmres_refine=True), dict(gmres_panels="gemm"), dict(gmres_schur=1),
])
def test_schur_rejects_incompatible_plans(change):
    kw = dict(plan=True, device="cuda", density=.47, task="fixed", max_patch_edge=12,
              gmres_block=320, mlfma="tuned", gmres_schur=True, krylov=True)
    with pytest.raises(ValueError, match="gmres-schur"):
        facets.solve(mesh.load_mesh("prism", 21), **{**kw, **change})


@pytest.mark.parametrize("change", [
    dict(mlfma="compact"), dict(gmres_operator="save"), dict(gmres_window_mib=1),
    dict(gmres_refine=True), dict(gmres_panels="gemm"), dict(gmres_coarse=16), dict(plan=False),
])
def test_operator_requires_batch_and_resident_plan(change):
    kw = dict(plan=True, device="cuda", density=.47, task="fixed", max_patch_edge=12,
              gmres_operator="keep", mlfma="tuned", krylov=True)
    with pytest.raises(ValueError, match="gmres_operator"):
        facets.solve(mesh.load_mesh("prism", 21), **{**kw, **change})


def test_schur_regions_require_a_shared_edge():
    from scripts.krylov import block_regions

    xyz = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 1.e-4],
                    [-1, 0, 0], [0, -1, 0], [0, 1, 1]])
    tri = np.array([[0, 1, 2], [0, 4, 5], [2, 1, 3], [0, 2, 6]])
    parents = np.array([0, 0, 1, 2, 2, 2, 3])
    np.testing.assert_array_equal(block_regions(tri, xyz, parents, .001), [0, 0, 2, 3, 3, 3, 6])
    np.testing.assert_array_equal(block_regions(tri, xyz, parents, .1), [0, 0, 2, 0, 0, 0, 6])
    np.testing.assert_array_equal(block_regions(tri, xyz, parents, 180), [0, 0, 2, 0, 0, 0, 0])


def test_schur_region_plan_preserves_operator():
    body = mesh.load_mesh("prism", 21)
    kw = dict(plan=True, device="cuda", density=.47, task="fixed", max_patch_edge=12,
              gmres_block=320, mlfma="tuned", gmres_schur=True, krylov=True)
    before = facets.solve(body, **kw).report
    after = facets.solve(body, gmres_join_angle=.1, **kw).report
    assert "gmres_join_angle" not in before and after["gmres_join_angle"] == .1
    assert before["points"] == after["points"]
    a, b = before["resources"], after["resources"]
    for k in ("gmres_near_pairs", "gmres_planar_pairs", "gmres_intervals", "gmres_vectors_gib",
              "gmres_near_gib", "mlfma_local_pairs", "mlfma_gpu_gib"):
        assert a[k] == b[k]
    assert b["gmres_region_count"] == 8
    assert b["gmres_blocks"] < a["gmres_blocks"]
    assert b["gmres_block_bytes"] < a["gmres_block_bytes"]
    for value in (0, -1, 181, np.nan, np.inf, "1", True):
        with pytest.raises(ValueError, match="gmres-join-angle"):
            facets.solve(body, gmres_join_angle=value, **kw)
    with pytest.raises(ValueError, match="gmres-join-angle"):
        facets.solve(body, gmres_join_angle=.1, **{**kw, "gmres_schur": False})


def test_surface_seed_plan():
    body = mesh.load_mesh("prism", 21)
    kw = dict(plan=True, device="cuda", density=.47, task="fixed", max_patch_edge=12,
              gmres_block=320, mlfma="tuned", gmres_schur=True, krylov=True)
    ref = facets.solve(body, **kw).report["resources"]
    for mode in ("keep", "consume"):
        actual = facets.solve(body, gmres_seed=mode, **kw).report["resources"]
        assert actual["gpu_array_gib"] == ref["gpu_array_gib"]
        assert actual["approx_ram_gib"] == pytest.approx(ref["approx_ram_gib"] + actual["gmres_seed_gib"])
        assert actual["gmres_seed_gib"] > .5
    for extra in (dict(gmres_seed="save"), dict(gmres_operator="keep"), dict(gmres_schur=False), dict(plan=False)):
        with pytest.raises(ValueError, match="gmres_seed"):
            facets.solve(body, **{**kw, "gmres_seed": "keep", **extra})

def test_ray_pairs_plan():
    body = mesh.load_mesh("sphere", 5.2, ref=0)
    kw = dict(plan=True, device="cuda", density=.7, task="numeric-average", rqmc=(8, 1, 16),
              gmres_block=64, mlfma="tuned", gmres_schur=True, krylov=True,
              gmres_restart=32, check=32, max_patch_edge=4.)
    single = facets.solve(body, **kw).report
    both = facets.solve(body, **kw, gmres_ray_pairs=True).report
    a, b = single["resources"], both["resources"]
    expected = (8 * single["points"] * 38 + 32 + 16 * a["gmres_blocks"] * 64) * 8
    assert b["gmres_paired_work_bytes"] == expected
    assert b["gpu_array_gib"] == a["gpu_array_gib"] + expected / 2**30
    assert a["approx_ram_gib"] < b["approx_ram_gib"]
    for k in ("points", "rqmc", "rays", "rolls", "theta_count", "gmres_rtol", "gmres_restart"):
        assert single[k] == both[k]
    for extra in (dict(rqmc=(5, 1, 16)), dict(task="fixed", rqmc=None), dict(gmres_recycle=4),
                  dict(gmres_check_period=2), dict(check=-1), dict(gmres_schur=False), dict(gmres_ray_pairs=1)):
        with pytest.raises(ValueError, match="gmres-ray-pairs"):
            facets.solve(body, **{**kw, "gmres_ray_pairs": True, **extra})
