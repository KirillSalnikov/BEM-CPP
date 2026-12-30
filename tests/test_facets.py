"""Independent field, SO(3), flux and accuracy checks on a general boundary."""

from pathlib import Path
import tempfile

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from scipy.special import roots_legendre

from scripts import direct, facets, krylov, mesh, project
from scripts.direct_so3 import mueller
from scripts.validate_shapes import check_sphere


def test_gmres_product_counts_include_only_executed_checks():
    report = dict(gmres_iterations=28, gmres_cycles=7, gmres_estimated=2,
                  gmres_applications=33, gmres_initial_products=0)
    assert krylov.valid_product_counts(report, 2)
    assert not krylov.valid_product_counts(report, 1)
    report.update(gmres_initial_products=1, gmres_applications=34)
    assert krylov.valid_product_counts(report, 2)
    for bad in (dict(gmres_applications=36), dict(gmres_estimated=8, gmres_applications=28),
                dict(gmres_estimated=-1, gmres_applications=37), dict(gmres_initial_products=True)):
        assert not krylov.valid_product_counts(report | bad, 2)
    del report["gmres_initial_products"]
    report.update(gmres_estimated=0, gmres_applications=35)
    assert krylov.valid_product_counts(report, 1)
    del report["gmres_estimated"]
    assert not krylov.valid_product_counts(report, 1)


def test_gmres_execution_checks_cover_initial_and_correction_products():
    plan = dict(gmres_blocks=2, gmres_block_bytes=32, gmres_block_setup_bytes=64,
                gmres_coarse_sites=0, gmres_coarse_bytes=0, gmres_coarse_setup_bytes=0)

    def check(report, seeded=True, refine=False):
        krylov.check_execution(report, plan, "facets_mlfma", rays=2, check_period=2, rtol=3e-6,
                               seeded=seeded, refine=refine)

    # Both incoming currents already satisfy the directly checked tolerance.
    initial = dict(plan, gmres_iterations=0, gmres_cycles=0, gmres_estimated=0, gmres_initial_products=2,
                   gmres_initial_rejected=0, gmres_applications=2, gmres_residual=1e-6)
    check(initial)
    with pytest.raises(RuntimeError, match="facets_mlfma: gmres_block_setup_bytes=8, expected 64"):
        check(dict(initial, gmres_block_setup_bytes=8))
    for r in (float("nan"), -1, 3.1e-6, None):
        with pytest.raises(RuntimeError, match="residual"):
            check(dict(initial, gmres_residual=r))
    with pytest.raises(RuntimeError, match="product counts"):
        check(dict(initial, gmres_initial_rejected=1))
    refined = dict(plan, gmres_iterations=11, gmres_cycles=4, gmres_estimated=0, gmres_applications=21,
                   correction_iterations=6, gmres_residual=3e-6)
    check(refined, False, True)
    with pytest.raises(RuntimeError, match="product counts"):
        check(dict(refined, gmres_applications=15), False, True)
    with pytest.raises(RuntimeError, match="product counts"):
        check(dict(refined, gmres_estimated=2, gmres_applications=19), False, True)


def test_stream_checkpoint_distinguishes_updates(monkeypatch):
    """Do not combine members computed with different arithmetic on restart."""
    import json
    from types import SimpleNamespace
    from scripts import ensemble_checkpoint as checkpoint

    args = SimpleNamespace(device="cuda", rqmc=False, threads=2, so3_threads=1,
                           ka=30, theta=np.array([0, 180]), shapes=["shape"])
    body = SimpleNamespace(corners=np.eye(3), report={"sha256": "mesh"})
    monkeypatch.setattr(checkpoint, "digest", lambda path: path.name)
    lazy = [(0, body, {"auto_stream": True})]
    monkeypatch.setenv("BEM_STREAM_GAUSS", "0")
    initial = checkpoint.manifest(args, lazy, "test")
    monkeypatch.delenv("BEM_STREAM_GAUSS")
    assert checkpoint.manifest(args, lazy, "test") == initial
    monkeypatch.setenv("BEM_STREAM_GAUSS", "1")
    for opts in ({"auto_stream": True}, {"stream_lu": True}, {}):
        desc = json.loads(checkpoint.manifest(args, [(0, body, opts)], "test"))
        active = desc.get("numerical_environment", {})
        assert ("BEM_STREAM_GAUSS" in active) == bool(opts)
    assert checkpoint.manifest(args, lazy, "test") != initial


@pytest.fixture
def tmp_path():
    with tempfile.TemporaryDirectory(prefix="bem-shape-test-") as work:
        yield Path(work)


@pytest.mark.parametrize("order", [1, 3, 8, 17, 26])
def test_tiled_dense_average(tmp_path, monkeypatch, order):
    """Include a single degree, short SIMD tails, several v batches and a second file tile."""
    rng = np.random.default_rng(order)
    q = 2 * order * (order + 2)
    theta = np.linspace(0, 180, 91)
    for _ in range(q):
        with (tmp_path / "t.bin").open("ab") as f:
            rng.standard_normal(q * 2).tofile(f)

    def run(value):
        monkeypatch.setenv("BEM_SO3_TILED", value)
        mem = facets.estimate(10, q, order, 32, 2, True, len(theta))
        return facets.angular(tmp_path, order, 0.34, theta, 2), mem["so3_arrays_gib"]

    reference, before = run("0")
    tiled, after = run("1")
    assert 0 < after <= before
    assert (after < before) == (order == 26)
    np.testing.assert_allclose(tiled, reference, rtol=2e-13, atol=1e-13)
    with pytest.raises(ValueError, match="BEM_SO3_TILED"):
        run("invalid")


def particle(folder, x=0.83):
    f = folder / "irregular.obj"
    f.write_text("""v 0 0 0
v 1.3 0 0
v 0.17 1.14 0
v 0.04 0.2 1.41
f 1 3 2
f 1 2 4
f 2 3 4
f 3 1 4
""")
    return mesh.load_mesh(f, x)


@pytest.mark.parametrize("order", [3, 26])
def test_native_dense_scratch(tmp_path, monkeypatch, order):
    q = 2 * order * (order + 2)
    theta = np.linspace(0, 180, 91)
    rng = np.random.default_rng(order)
    raw = rng.standard_normal((q, q, 2), dtype=np.float32).view(np.complex64)
    monkeypatch.setenv("BEM_SO3_TILED", "1")
    file = tmp_path / "t.bin"
    raw.astype(np.complex128).tofile(file)
    reference = facets.angular(tmp_path, order, 0.34, theta, 2)
    raw.tofile(file)
    with pytest.raises(ValueError, match="invalid dense T size"):
        facets.angular(tmp_path, order, 0.34, theta, 2)
    actual = facets.angular(tmp_path, order, 0.34, theta, 2, native=True)
    np.testing.assert_array_equal(actual, reference)


def test_native_ensemble_keeps_public_layout(tmp_path, monkeypatch):
    from scripts import ensemble

    kw = dict(index=1.465, loss=0.009653489, order=6, density=1.32, theta=[0, 12, 90, 180])
    body = mesh.load_mesh("prism", 1.3)
    q = 2 * kw["order"] * (kw["order"] + 2)
    monkeypatch.setenv("BEM_SO3_TILED", "1")
    monkeypatch.setenv("BEM_SO3_NATIVE_T", "1")
    file = tmp_path / "public.bin"
    reference = facets.solve(body, **kw, save_t=file, scratch=tmp_path)
    assert file.stat().st_size == 16 * q * q
    assert reference.report["t_layout"].startswith("complex128-")
    file.unlink()
    cases = [(i, body, kw) for i in range(3)]
    for threads in (0, 2):
        sizes = ensemble.plan(cases, angular_threads=threads)
        assert sizes["temporary_t_gib"] * facets.GIB == (2 if threads else 1) * 8 * q * q
        for _, result in ensemble.iter_results(cases, angular_threads=threads, scratch=tmp_path):
            assert result.report["native_t_bytes"] == 8 * q * q
            np.testing.assert_array_equal(result.matrix, reference.matrix)
        assert not list(tmp_path.iterdir())
    full = facets.solve(body, **kw, bits=64, plan=True)
    assert full.report["resources"]["temporary_t_gib"] * facets.GIB == 16 * q * q
    monkeypatch.setenv("BEM_SO3_NATIVE_T", "invalid")
    with pytest.raises(ValueError, match="BEM_SO3_NATIVE_T"):
        facets.solve(body, **kw, plan=True)


def test_mapped_cuda_plan_keeps_modes_when_tiled():
    body = mesh.load_mesh("prism", 18.0)
    opts = dict(device="cuda", plan=True, order=34, density=0.78)
    full = facets.solve(body, **opts).report
    panel = facets.solve(body, gpu_tile=128, **opts).report
    for field in ("unknowns", "columns", "order", "points", "gpu_waves", "gpu_weights"):
        assert panel[field] == full[field]
    assert panel["gpu_tile"] == 128 and panel["columns"] == 2448
    assert panel["resources"]["gpu_array_gib"] < full["resources"]["gpu_array_gib"]
    assert panel["resources"]["temporary_t_gib"] == full["resources"]["temporary_t_gib"]
    for changes in (
        dict(device="cpu"),
        dict(split_smooth=True),
        dict(gpu_weights=False),
        dict(verify_gpu=True),
        dict(task="fixed", order=None),
        dict(gpu_tile=0),
        dict(gpu_tile=65536),
        dict(gpu_tile=1.5),
    ):
        with pytest.raises(ValueError, match="gpu-tile"):
            facets.solve(body, **{**opts, "gpu_tile": 128, **changes})


def test_polynomial_cuda_plan_keeps_modes_when_tiled():
    body = mesh.load_mesh("greek", 5.23)
    opts = dict(device="cuda", degree=2, order=36, plan=True)
    full = facets.solve(body, **opts).report
    panel = facets.solve(body, gpu_tile=256, **opts).report
    assert full["gpu_weights"] and panel["gpu_weights"] and panel["gpu_waves"]
    assert panel["points"] == full["points"] == 4812
    assert panel["gpu_tile"] == 256 and panel["columns"] == full["columns"] == 2736
    assert panel["resources"]["gpu_array_gib"] < full["resources"]["gpu_array_gib"]
    assert not facets.solve(body, gpu_weights=False, **opts).report["gpu_weights"]


def test_gpu_plan_recognizes_unsupported_long_triangles():
    body = mesh.load_mesh("prism", 70.0)
    opts = dict(device="cuda", plan=True, order=40, density=0.4)
    assert not facets.solve(body, **opts).report["gpu_weights"]
    with pytest.raises(ValueError, match="triangle orders"):
        facets.solve(body, gpu_tile=256, **opts)


def relative(a, b):
    return float(np.max(abs(a - b) / b[:, :1, :1]))


@pytest.mark.parametrize("settings", [dict(degree=2), dict(density=1.5, padding=2.5)])
def test_full_angular_average_chiral_body(tmp_path, settings):
    shape = particle(tmp_path)
    common = dict(
        index=1.465,
        loss=0.018,
        threads=2,
        bits=64,
        check=-1,
        theta=[0.0, 15.0, 74.0, 90.0, 121.0, 171.0, 180.0],
        scratch=tmp_path,
        **settings,
    )
    analytic = facets.solve(shape, order=13, **common)
    direct = facets.solve(shape, task="numeric-average", euler=(26, 14, 25), **common)
    assert analytic.report["residual_max"] < 1.0e-12
    assert direct.report["residual_max"] < 1.0e-12
    assert np.max(abs(analytic.matrix[:, 1, 0] - analytic.matrix[:, 0, 1])) > 1.0e-12
    assert np.max(abs(analytic.matrix[:, 3, 2] + analytic.matrix[:, 2, 3])) > 1.0e-12
    assert relative(analytic.matrix, direct.matrix) < 1.0e-8
    assert np.max(abs(analytic.matrix[:, 0, 3])) > 1.0e-12
    assert not list(tmp_path.glob("bem-*"))


@pytest.mark.parametrize("settings", [dict(degree=2), dict(density=1.5, padding=2.5)])
def test_oblique_basis_and_mirror_parity(tmp_path, settings):
    """Transform the actual boundary, re-read OBJ and solve the scattering problem again."""
    shape = particle(tmp_path, 1.3)
    common = dict(
        index=1.48,
        loss=0.02,
        theta=[0, 5, 45, 73, 114, 141, 179, 180],
        bits=64,
        threads=2,
        scratch=tmp_path,
        **settings,
    )
    wave = 0.532
    avg = facets.solve(shape, order=11, wavelength=wave, **common)
    fixed = facets.solve(shape, task="fixed", incident=(39, 58, 26), wavelength=wave, **common)
    # A nonzero coupling between I and V is needed to distinguish the mirror image.
    assert np.max(abs(avg.matrix[:, 0, 3])) > 1e-10
    frame = Rotation.from_euler("ZYZ", [58, 39, 26], degrees=True).as_matrix()
    rotation = Rotation.from_euler("ZYZ", [37, 62, 18], degrees=True).as_matrix()
    for parity in (1, -1):
        flip = np.diag([1, parity, 1])
        axes = rotation @ flip
        path = tmp_path / f"rotated-{parity}.obj"
        # Translation and file units disappear when centering and setting ka.
        points = 7 * shape.vertices @ axes.T + [7, 8, 9]
        mesh.Mesh(points, shape.triangles, {}).write(path)
        other = mesh.load_mesh(path, 1.3)
        assert other.report["reoriented_triangles"] == (4 if parity == -1 else 0)
        # The local transverse triad must remain right-handed after reflection.
        basis = Rotation.from_matrix(axes @ frame @ flip)
        phi, beta, roll = basis.as_euler("ZYZ", degrees=True)
        field = facets.solve(
            other, task="fixed", incident=(beta, phi % 360, roll % 360), wavelength=2 * wave, **common
        )
        mean = facets.solve(other, order=11, wavelength=2 * wave, **common)
        # Jones amplitudes scale as wavelength and intensities as wavelength squared.
        j = np.diag([1, parity])
        stokes = np.diag([1, 1, parity, parity])
        assert np.linalg.norm(j @ field.jones @ j / 2 - fixed.jones) < 1e-11 * np.linalg.norm(
            fixed.jones
        )
        assert relative(stokes @ mean.matrix @ stokes / 4, avg.matrix) < 1e-11


def test_raw_projection_irradiance_and_reciprocity(tmp_path):
    shape = particle(tmp_path, 1.3)
    x, w = roots_legendre(17)
    grid = np.rad2deg(np.arccos(x))
    settings = dict(index=1.48, loss=0.02, threads=2, bits=64, density=1.6, padding=2.5, quad=7)
    result = facets.solve(shape, theta=grid, order=14, save_t=tmp_path / "tmatrix.bin", **settings)
    result.report.update(ka=1.3)
    facets.save(result, tmp_path)
    assert 2 * np.pi * np.dot(w, result.matrix[:, 0, 0]) == pytest.approx(
        result.report["csca"], rel=3e-12
    )
    assert result.report["cext"] > result.report["csca"] > 0
    assert result.report["reciprocity"] < 0.035
    q = 2 * 14 * 16
    t = np.fromfile(tmp_path / "tmatrix.bin", "<c16").reshape(q, q).T
    az = np.array([m for l in range(1, 15) for m in range(-l, l + 1) for _ in range(2)])
    ids = np.arange(q) - 4 * az
    phases = 1 - 2 * (az % 2)
    adj = t.T[np.ix_(ids, ids)] * phases[None] * phases[:, None]
    defect = np.linalg.norm(adj - t) / np.linalg.norm(t)
    assert defect == pytest.approx(result.report["reciprocity"], rel=1e-12)
    for inc in ((0.0, 10.0, 20.0), (67.0, 140.0, 30.0), (180.0, 40.0, 35.0)):
        a = project.evaluate(tmp_path, inc, grid)
        b = facets.solve(shape, theta=grid, task="fixed", incident=inc, **settings)
        np.testing.assert_allclose(mueller(b.jones), b.matrix, rtol=1.0e-12, atol=2.0e-18)
        assert np.linalg.norm(a.jones - b.jones) / np.linalg.norm(b.jones) < 1.0e-9


def test_column_cross_formulation():
    # Identical flat facets, unrelated near-integration maps and no group
    # reduction on the triangular side. Compare the complex phases as well.
    x = 1.4
    m = mesh.load_mesh("sciice-column", x)
    args = dict(theta=[0, 25, 60, 90, 120, 165, 180], incident=(54, 13, 23), threads=2, bits=64)
    ref = direct.column(x, settings=dict(step=0.48), **args)
    result = facets.solve(m, task="fixed", density=1.5, padding=2.0, quad=7, reach=2.5, **args)
    assert np.linalg.norm(ref.jones - result.jones) / np.linalg.norm(ref.jones) < 1.5e-3


def test_mie_sphere_refinement():
    base = check_sphere(ref=0, bits=64, threads=2, check=-1)
    fine = check_sphere(ref=1, bits=64, threads=2, check=-1)
    assert fine.report["mie"]["max_percent"] < 1.0 < base.report["mie"]["max_percent"]
    assert abs(fine.report["mie"]["csca_percent"]) < 0.3
    assert abs(fine.report["mie"]["cext_percent"]) < 0.7
    assert fine.report["residual_max"] < 1.0e-11


def test_constant_medium(tmp_path):
    m = particle(tmp_path)
    for task in ("analytic-average", "numeric-average", "fixed"):
        result = facets.solve(m, index=1.0, task=task, theta=[0.0, 35.0, 180.0])
        assert result.report["no_contrast"]
        assert not result.matrix.any()
        assert "ldr" not in result.report


def test_resource_guard_and_cleanup(tmp_path, monkeypatch):
    m = particle(tmp_path)
    with pytest.raises(MemoryError):
        facets.solve(m, memory_gib=1.0e-6, scratch=tmp_path)
    assert not list(tmp_path.glob("bem-facets-*"))

    def fail(work, *_):
        assert (work / "t.bin").is_file()
        raise RuntimeError("forced averaging failure")

    monkeypatch.setattr(facets, "angular", fail)
    with pytest.raises(RuntimeError, match="forced"):
        facets.solve(m, scratch=tmp_path)
    assert not list(tmp_path.glob("bem-facets-*"))
    assert not list(tmp_path.rglob("*.bin"))


def test_repeated_surfaces_in_one_context(tmp_path):
    opts = dict(
        density=0.65,
        padding=1.1,
        quad=5,
        loss=0.002,
        theta=[0, 5, 62, 138, 180],
        scratch=tmp_path,
        check=-1,
    )
    with facets.Session(threads=2) as session:
        p = session.process.pid
        for shape, x, bits in (("prism", 1.3, 64), ("sphere", 1.1, 32), ("prism", 0.75, 32)):
            model = mesh.load_mesh(shape, x)
            series = session.solve(model, bits=bits, **opts)
            single = facets.solve(model, bits=bits, threads=2, **opts)
            assert session.process.pid == p
            assert np.max(abs(series.matrix - single.matrix) / single.matrix[:, :1, :1]) < 2.0e-6
            assert series.report["residual_mode"] == "full"
            assert not list(tmp_path.iterdir())
        with pytest.raises(ValueError):
            facets.solve(model, threads=1, session=session)
    assert session.process is None
    with pytest.raises(RuntimeError):
        session.solve(model, **opts)
    assert not list(tmp_path.iterdir())


def test_meridian_matches_nonuniform_detector_angles():
    rng = np.random.default_rng(202612)
    for L, inc in [(19, (52, 35, 22)), (33, (0, 270, 5)), (72, (90, 180, 0))]:
        harmonic = project.Harmonics(L)
        beam = project.frame(inc)
        theta = np.sort(np.r_[0.0, rng.uniform(0.0, 180.0, 250), 90.0, 180.0])
        shape = 2 * L * (L + 2), 2
        u = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        a, n = project.meridian(harmonic, *beam, theta, u, 2)
        b, m = project.meridian(harmonic, *beam, theta, u, 2, True)
        assert n == 2 * L + 1 and m == len(theta)
        assert np.linalg.norm(a - b) < 5.0e-12 * np.linalg.norm(b)


def test_tensor_lu_plan_and_guards():
    body = mesh.load_mesh("greek", 5.23)
    opts = dict(device="cuda", degree=2, order=36, plan=True, tensor_lu=True)
    full = facets.solve(body, **opts).report
    panel = facets.solve(body, gpu_arrays_gib=3.1, **opts).report
    assert panel["tensor_lu_requested"] and panel["gpu_weights"] and panel["gpu_waves"]
    assert full["columns"] == panel["columns"] == 2736
    assert panel["resources"]["gpu_array_gib"] <= 3.1 < full["resources"]["gpu_array_gib"]
    assert panel["gpu_tile"] and full["gpu_tile"] is None
    assert full["resources"]["tensor_scratch_gib"] > 36 * 256 * 19248 / facets.GIB
    assert facets.solve(body, **opts, check=-1).report["gpu_waves"]
    for changes in (
        dict(device="cpu"),
        dict(bits=64),
        dict(task="fixed", order=None),
        dict(check=0),
        dict(check=15),
        dict(verify_gpu=True),
        dict(gpu_weights=False),
    ):
        with pytest.raises(ValueError, match="tensor-lu"):
            facets.solve(body, **{**opts, **changes})


@pytest.mark.parametrize("n,block", [(39996, 256), (40000, 128), (43244, 128)])
def test_tensor_lu_scratch_budget(n, block):
    size = {"matrix_gib": n * n * 8 / facets.GIB}
    width, estimate = facets._device_arrays(size, n // 4, 54, 32, 16, True, None, 14.25, True)
    assert width is not None and estimate <= 14.25
    assert estimate >= (n * n * 8 + 36 * block * n) / facets.GIB
    with pytest.raises(MemoryError):
        facets._device_arrays(size, n // 4, 54, 32, 16, True, None, size["matrix_gib"], True)


def test_streamed_memory_and_guards():
    body = mesh.load_mesh("sphere", 15.3, ref=0)
    opts = dict(
        device="cuda",
        order=12,
        density=0.65,
        plan=True,
        stream_lu=True,
        tensor_lu=True,
        gpu_arrays_gib=0.27,
    )
    r = facets.solve(body, **opts).report
    mem = r["resources"]
    n, w, q = r["unknowns"], r["stream_rows"], r["columns"]
    count = mem["stream_blocks"]
    assert count > 2 and w % 4 == 0 and w * (count - 1) < n <= w * count
    storage = sum(min(w, n - j) * (max(n - j - w, 0) + q) for j in range(0, n, w))
    assert storage * 8 == mem["stream_upper_gib"] * facets.GIB
    assert mem["gpu_array_gib"] <= 0.27 < mem["matrix_gib"]
    assert mem["approx_ram_gib"] > mem["stream_upper_gib"]
    for bits in (22, 32):
        r = facets.solve(body, stream_bits=bits, **opts).report
        mem = r["resources"]
        n, w, q = r["unknowns"], r["stream_rows"], r["columns"]
        count = mem["stream_blocks"]
        cells = sum(min(w, n - j) * (max(0, n - j - w) + q) for j in range(0, n, w))
        assert mem["stream_upper_gib"] * facets.GIB == cells * bits // 4
        assert r["stream_bits"] == bits and mem["gpu_array_gib"] <= 0.27
        nr = [min(w, n - i * w) for i in range(count)]
        cached = mem["stream_rhs_cache_rows"]
        rows = list(range(count - 1, count - 1 - cached, -1))
        assert 0 < cached < count
        assert mem["stream_rhs_cache_bytes"] == sum(nr[i] * q * bits // 4 for i in rows)
        assert mem["stream_rhs_upload_saved_bytes"] == sum(i * nr[i] * q * bits // 4 for i in rows)
        off = facets.solve(body, stream_bits=bits, lu_vram_gib=0, **opts).report["resources"]
        assert not off["stream_rhs_cache_bytes"] and not off["stream_rhs_cache_rows"]
        assert off["gpu_array_gib"] == mem["gpu_array_gib"]
        limit = nr[-1] * q * bits // 4
        one = facets.solve(body, stream_bits=bits, lu_vram_gib=limit / facets.GIB, **opts)
        assert one.report["resources"]["stream_rhs_cache_rows"] == 1
    for gib in (-1, float("nan"), True, float("inf")):
        with pytest.raises(ValueError, match="lu-vram-gib"):
            facets.solve(body, lu_vram_gib=gib, **opts)
    for bits in (0, -1, 22.0, 16, 24, 64, True):
        with pytest.raises(ValueError, match="stream-bits"):
            facets.solve(body, stream_bits=bits, **opts)
    with pytest.raises(ValueError, match="stream-bits"):
        facets.solve(body, stream_bits=22, plan=True)
    for change in (
        dict(bits=64),
        dict(device="cpu"),
        dict(density=None),
        dict(gpu_tile=16),
        dict(check=0),
        dict(gpu_weights=False),
        dict(order=None, task="fixed"),
        dict(verify_gpu=True),
    ):
        with pytest.raises(ValueError, match="stream-lu"):
            facets.solve(body, **{**opts, **change})
    with pytest.raises(MemoryError, match="streamed LU"):
        facets.solve(body, **{**opts, "gpu_arrays_gib": 0.01})


def test_large_patches_preserve_oriented_area():
    from scripts.krylov import subdivide_patches

    body = mesh.load_mesh("sphere", 97.0, ref=0)
    original = body.corners
    parts = subdivide_patches(original, 0.58, 1.0, 1.465)
    assert len(parts) > len(original)

    def measures(c):
        normal = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
        return np.linalg.norm(normal, axis=1).sum() * 0.5, np.sum(c[:, 0] * normal) / 6.0

    np.testing.assert_allclose(measures(original), measures(parts), rtol=1.0e-13)
    _, _, _, (u, v, longest) = facets.patch_layout(parts, 0.58, 1.0, 6.0)
    assert u <= 32 and v <= 128 and longest * 1.465 <= 128


def test_krylov_plan_and_guards():
    body = mesh.load_mesh("sphere", 6.4, ref=0)
    opts = dict(
        task="fixed",
        device="cuda",
        index=1.465,
        loss=0.01,
        density=0.58,
        reach=1.8,
        krylov=True,
        plan=True,
        gmres_restart=24,
    )
    r = facets.solve(body, **opts).report
    mem = r["resources"]
    assert r["krylov"] and r["gpu_weights"] and not r["gpu_waves"]
    assert r["columns"] == 2 and mem["temporary_t_gib"] == 0.0
    assert 0 < mem["gmres_near_pairs"] < r["points"] ** 2
    assert mem["gpu_array_gib"] >= mem["gmres_vectors_gib"] + mem["gmres_near_gib"]
    bank = facets.solve(body, gmres_recycle=4, **opts).report["resources"]
    assert (bank["gmres_vectors_gib"] - mem["gmres_vectors_gib"]) * facets.GIB == (
        13 * 8 * r["points"] + 4
    ) * 8
    local = facets.solve(body, gmres_block=32, gmres_check_period=2, **opts).report["resources"]
    assert local["gmres_blocks"] * 32 >= r["points"]
    assert local["gmres_block_setup_bytes"] > local["gmres_block_bytes"] > 0
    assert (local["gmres_vectors_gib"] - mem["gmres_vectors_gib"]) * facets.GIB == 2 * 64 * r["points"]
    two = facets.solve(body, gmres_block=256, gmres_coarse=1, **opts).report["resources"]
    n = r["points"]
    assert two["gmres_block_size"] == 256 and two["gmres_coarse_sites"] == n
    assert two["gmres_coarse_bytes"] == 8 * n + 8 * (4*n)**2 + 6 * 4*n * 8
    assert two["gmres_coarse_setup_bytes"] > two["gmres_coarse_bytes"]
    assert two["gmres_fixed_gib"] * facets.GIB >= two["gmres_coarse_bytes"] + two["gmres_block_setup_bytes"]
    alone = facets.solve(body, gmres_coarse=16, **opts).report["resources"]
    assert 0 < alone["gmres_coarse_sites"] < n
    assert (alone["gmres_vectors_gib"] - mem["gmres_vectors_gib"]) * facets.GIB == 64 * n
    all_near = facets.solve(body, **{**opts, "reach": 100.0}).report
    assert all_near["resources"]["gmres_near_pairs"] == r["points"] ** 2
    for change in (
        dict(device="cpu"),
        dict(task="analytic-average"),
        dict(bits=64),
        dict(density=None),
        dict(check=0),
        dict(gpu_weights=False),
        dict(incident=[[0, 0, 0], [34, 0, 0]]),
        dict(verify_gpu=True),
        dict(gmres_restart=1),
        dict(gmres_block=-1),
        dict(gmres_block=1025),
        dict(gmres_coarse=-1),
        dict(gmres_coarse=257),
        dict(gmres_coarse=True),
        dict(gmres_quadrature="single"),
        dict(gmres_block=True),
        dict(gmres_recycle=13),
        dict(gmres_recycle=-1),
        dict(gmres_recycle=1, gmres_check_period=2),
        dict(gmres_recycle=True),
        dict(gmres_check_period=33),
        dict(gmres_check_period=0),
        dict(gmres_limit=0),
        dict(gmres_rtol=1.0e-2),
    ):
        with pytest.raises(ValueError, match="krylov"):
            facets.solve(body, **{**opts, **change})
    with pytest.raises(MemoryError, match="GMRES"):
        facets.solve(body, **{**opts, "plan": False, "gpu_arrays_gib": 0.005})


def test_krylov_subdivision_and_large_index_range():
    from scripts.krylov import subdivide_patches

    body = mesh.load_mesh("sphere", 100.0, ref=0)
    opts = dict(
        device="cuda",
        index=1.465,
        density=0.58,
        task="fixed",
        krylov=True,
        plan=True,
        reach=1.5,
        max_patch_edge=42.0,
    )
    r = facets.solve(body, **opts).report
    mem = r["resources"]
    parts, parent = subdivide_patches(body.corners, 0.58, 1.0, 1.465, max_edge=42.0, with_parents=True)
    lengths = np.linalg.norm(parts - parts[:, [1, 2, 0]], axis=2)
    assert lengths.max() <= r["max_patch_edge"] == 42.0
    assert np.array_equal(np.unique(parent), np.arange(len(body.corners)))
    assert np.all(parent[1:] >= parent[:-1])
    assert len(parts) == r["surface_patches"] > len(body.corners)
    assert r["points"] > 65535
    assert mem["gpu_array_gib"] < 3.0 and mem["dense_equivalent_gib"] > 500.0
    assert 0 < mem["gmres_planar_pairs"] < mem["gmres_near_pairs"]
    with pytest.raises(ValueError, match="requires --density"):
        facets.solve(body, max_patch_edge=42.0, plan=True)
    for bound in (np.nan, 0.0, -1.0, np.inf):
        with pytest.raises(ValueError, match="edge bound"):
            facets.solve(body, **{**opts, "max_patch_edge": bound})


def test_gmres_band_boundaries():
    from scripts.krylov import bands

    row = np.array([4, 3, 5, 1, 2, 1], dtype=np.int64)
    assert bands(row, 16, 5) == (16, 0, 0)
    assert bands(row, 12, 5) == (7, 5, 2)
    assert bands(row, 11, 5) == (4, 5, 3)
    assert bands(row, 5, 5) == (0, 5, 4)
    assert bands(row, -1, 5) == (0, 5, 4)
    with pytest.raises(ValueError, match="complete target row"):
        bands(row, 10, 4)


@pytest.mark.parametrize("pfft", [False, True, "bricks"])
def test_gmres_window_planning(pfft):
    body = mesh.load_mesh("sphere", 6.4, ref=0)
    opts = dict(device="cuda", density=0.58, reach=2.7, task="fixed", krylov=True, pfft=pfft)
    full = facets.solve(body, **opts, plan=True).report["resources"]
    fixed = full["gmres_fixed_gib"]
    assert full["gmres_host_near_gib"] == full["gmres_windows"] == 0
    assert full["gpu_array_gib"] == fixed + full["gmres_near_gib"]
    for room in (1, 1.8, 2.5):
        budget = fixed + room / 1024
        stats = facets.solve(body, **opts, gmres_window_mib=1, gpu_arrays_gib=budget, plan=True).report[
            "resources"
        ]
        assert 1 <= stats["gmres_windows"] and 0 < stats["gmres_window_gib"] <= 1 / 1024
        assert stats["gmres_near_gib"] == full["gmres_near_gib"]
        assert stats["gmres_host_near_gib"] + stats["gmres_resident_gib"] == stats["gmres_near_gib"]
        assert stats["gpu_array_gib"] == fixed + stats["gmres_resident_gib"] + stats["gmres_window_gib"]
        assert stats["gpu_array_gib"] <= budget
    with pytest.raises(MemoryError, match="GMRES needs"):
        facets.solve(body, **opts, gmres_window_mib=1, gpu_arrays_gib=fixed)
    for mib in (-1, 0, 1.5, True, 8193):
        with pytest.raises(ValueError, match="window"):
            facets.solve(body, **opts, gmres_window_mib=mib, plan=True)
    with pytest.raises(ValueError, match="window"):
        facets.solve(body, task="fixed", gmres_window_mib=2, plan=True)


def test_krylov_sampled_storage_is_bounded():
    """Only frame metadata may grow with the number of phase-checked rays."""
    body = mesh.load_mesh("prism", 3.04, aspect=1.46)

    def plan(n, check):
        return facets.solve(
            body,
            device="cuda",
            density=0.58,
            reach=2.7,
            task="numeric-average",
            krylov=True,
            plan=True,
            check=check,
            rqmc=(8, n, 12),
            theta=[0.0, 90.0, 180.0],
        ).report["resources"]

    small = plan(1, 64)
    many = plan(512, 64)
    full = plan(512, -1)
    assert small["gmres_ray_stream"] and many["gmres_ray_stream"] and not full["gmres_ray_stream"]
    assert small["gmres_rhs_columns"] == many["gmres_rhs_columns"] == 2
    assert small["gpu_array_gib"] == many["gpu_array_gib"]
    assert small["temporary_rqmc_gib"] == many["temporary_rqmc_gib"]
    delta = many["approx_ram_gib"] - small["approx_ram_gib"]
    assert delta * facets.GIB == pytest.approx((4096 - 8) * 96)
    assert many["columns"] == full["columns"] == full["gmres_rhs_columns"] == 8192
    assert full["approx_ram_gib"] > many["approx_ram_gib"]

    # Repeat with an FP64 audit large enough to dominate preparation and solve.
    from scripts.krylov import host_memory

    meta = dict(points=4_000_000, gmres_maps_bytes=0, gmres_intervals=0, gmres_host_near_gib=0)
    assert host_memory(meta, 120_000, 16, 64) == host_memory(meta, 120_000, 8192, 64)


def test_sparse_assembly_host_window_budget():
    from scripts.krylov import host_memory

    def peak(n):
        meta = dict(points=n, gmres_maps_bytes=0, gmres_intervals=1_000_000, gmres_host_near_gib=0)
        return host_memory(meta, 64, 2, 64) * facets.GIB

    # One more point for geometry and planning, plus one capped upload window.
    assert peak(8192) - peak(8191) == pytest.approx(1.10 * (32 * 2 + 512 + 96 + (24 << 20)))


def test_pfft_planning_preserves_native_interactions():
    shape = mesh.load_mesh("prism", 5)
    options = dict(task="fixed", device="cuda", density=0.58, plan=True)
    with pytest.raises(ValueError, match="krylov"):
        facets.solve(shape, pfft=True, **options)
    direct = facets.solve(shape, krylov=True, **options).report["resources"]
    hybrid = facets.solve(shape, krylov=True, pfft=True, **options).report["resources"]
    for key in ("gmres_near_pairs", "gmres_planar_pairs", "gmres_near_gib"):
        assert direct[key] == hybrid[key]
    assert len(hybrid["pfft_grid"]) == 3 and all(k % 2 == 0 for k in hybrid["pfft_grid"])
    assert hybrid["gpu_array_gib"] == pytest.approx(direct["gpu_array_gib"] + hybrid["pfft_gpu_gib"])
    assert hybrid["approx_ram_gib"] > direct["approx_ram_gib"]
    bricks = facets.solve(shape, krylov=True, pfft="bricks", **options).report["resources"]
    assert bricks["pfft_grid"][0] % 8 == 0
    assert 0 < bricks["pfft_bricks"] <= bricks["pfft_total_bricks"]
    assert bricks["gmres_near_pairs"] == direct["gmres_near_pairs"]
    for mode in (True, "bricks"):
        custom = facets.solve(shape, krylov=True, pfft=mode, pfft_step=1.36,
                              pfft_width=14, pfft_radius=18.5, **options).report
        assert custom["resources"]["gmres_near_pairs"] == direct["gmres_near_pairs"]
        assert custom["pfft_step"] == 1.36
    for invalid in [dict(pfft_width=8.5), dict(pfft_width=25), dict(pfft_width=3), dict(pfft_step=0),
                    dict(pfft_radius=7.), dict(pfft_radius=81.), dict(pfft_step=3.14)]:
        with pytest.raises(ValueError, match="pFFT grid"):
            facets.solve(shape, krylov=True, pfft=True, **options, **invalid)


@pytest.mark.parametrize("pfft", [True, "bricks"])
def test_pfft_grid_index_limit(pfft):
    from scripts.krylov import memory

    # Four sites suffice to exercise the padded-grid limit. Do not allocate it.
    corners = np.array([[[0., 0., 0.], [4000., 1000., 0.], [0., 4000., 4000.]]])
    with pytest.raises(MemoryError, match="pFFT indexing limit"):
        memory(corners, "4 8 0\n2 2 2\n", 8., 4.7, 96, [0], pfft=pfft)


def test_surface_bricks():
    from scripts.krylov import surface_bricks

    origins = np.array([[0, 0, 0], [1, 4, 3], [1, 4, 3], [8, 8, 16]])
    cells = {tuple((p + t) // 4) for p in origins for t in np.ndindex(12, 12, 12)}
    assert surface_bricks(origins * 1.18, (20, 20, 28)) == (len(cells), 175)


@pytest.mark.parametrize("shape,aspect,mu", [
    ("prism", 10/7, 0.), ("sciice-column", 1.6495721976846454, .8), ("prism", .32, .55)
])
def test_pfft_d6h_plan(shape, aspect, mu):
    from scripts.krylov import column_orbit

    body = mesh.load_mesh(shape, 8.5, aspect=aspect, cavity_mu=mu)
    face, parents, n, layout, dims = column_orbit(body, .91, 1., 6., 1.3116, 9.)
    assert n % 24 == 0 and len(face) % 24 == 0
    assert len(set(parents)) == (18 if mu else 8)
    assert np.all(parents[:-1] <= parents[1:])
    assert len(layout.splitlines()) == len(face) + 1 and int(layout.split()[0]) == n
    assert dims[0] <= 32 and dims[1] <= 128
    normal = np.cross(face[:, 1]-face[:, 0], face[:, 2]-face[:, 0])
    assert np.linalg.norm(normal, axis=1).sum() / 2 == pytest.approx(body.report["area_k2"])
    assert np.sum(face[:, 0] * normal) / 6 == pytest.approx(4 * np.pi * 8.5**3 / 3)
    opts = dict(device="cuda", density=.91, edge=6., max_patch_edge=9., task="fixed",
                krylov=True, pfft=True, plan=True, gmres_window_mib=1, gpu_arrays_gib=3.)
    plans = [facets.solve(body, pfft_d6h=mode, **opts).report for mode in ("mesh","near","lists")]
    assert all(r["points"] == n for r in plans)
    raw, near, lists = [r["resources"] for r in plans]
    for r in (near, lists):
        assert r["gmres_near_pairs"] == raw["gmres_near_pairs"]
        assert r["gmres_near_gib"] * 24 == raw["gmres_near_gib"]
        assert r["gmres_host_near_gib"] == 0 and r["gmres_windows"] == 0
        assert r["pfft_grid"] == raw["pfft_grid"]
    assert near["d6h_map_bytes"] == 4*n
    assert lists["d6h_map_bytes"] == 104*n
    assert lists["pfft_gpu_gib"] < near["pfft_gpu_gib"]


def test_pfft_d6h_rejects_incompatible_inputs():
    opts = dict(device="cuda", density=.91, task="fixed", krylov=True, plan=True)
    column = mesh.load_mesh("prism", 6.)
    with pytest.raises(ValueError, match="pfft-d6h"):
        facets.solve(column, pfft_d6h="near", **opts)
    with pytest.raises(ValueError, match="pfft-d6h"):
        facets.solve(column, pfft_d6h="invalid", pfft=True, **opts)
    for obj in [mesh.load_mesh("prism", 6., ref=1), mesh.load_mesh("sphere", 6.)]:
        with pytest.raises(ValueError, match="pfft-d6h"):
            facets.solve(obj, pfft_d6h="near", pfft=True, **opts)
