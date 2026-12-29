"""Cross-check the D6h cavity model against geometry and independent excitations."""

import json

import numpy as np
import pytest

from scripts import bem_cli, blocks, mesh, prism
from scripts.direct_orientations import (
    azimuth_weights,
    grid_ids,
    reduce_level,
    ring_weights,
    weights_at,
)


def cli(*args):
    bem_cli.main(list(map(str, args)))


@pytest.mark.parametrize("mu", [0.0, 0.33, 0.8, 0.97])
def test_column_volume_and_mesh(mu, tmp_path, capsys):
    x, aspect = 6.0, 1.65
    w = prism.column_width(x, aspect, mu)
    h = w * aspect
    radius = w / np.sqrt(3)
    depth = mu * h / 2
    expected = 6 * radius * (h + np.hypot(w / 2, depth))
    m = mesh.load_mesh("prism", x, aspect=aspect, cavity_mu=mu, strict=True)
    assert m.report["input_faces"] == (18 if mu else 8)
    assert np.ptp(m.vertices[:, 2]) == pytest.approx(h)
    assert m.report["area_k2"] == pytest.approx(expected)
    t = m.vertices[m.triangles]
    volume = np.einsum("ij,ij->", t[:, 0], np.cross(t[:, 1], t[:, 2])) / 6
    assert volume == pytest.approx(4 * np.pi * x**3 / 3)
    cli("plan", "--shape", "prism", "--ka", x, "--aspect", aspect, "--cavity-mu", mu)
    data = json.loads(capsys.readouterr().out)
    assert data["width_k"] == pytest.approx(w)
    assert data["height_k"] == pytest.approx(h)
    assert data["pit_depth_k"] == pytest.approx(depth)
    assert data["area_k2"] == pytest.approx(expected, rel=3e-4)
    if mu:
        path = tmp_path / "cavity.obj"
        cli("mesh", "prism", "--ka", x, "--aspect", aspect, "--cavity-mu", mu, "--write-obj", path)
        assert mesh.load_mesh(path, x, strict=True).report["area_k2"] == pytest.approx(expected)


def test_angular_storage_plan():
    from scripts.average_t import storage_plan

    gib = 2**30
    groups, ram = storage_plan(341, 341, 4, 0, "cuda", "auto", 55 * gib)
    assert groups == 114 and 17 * gib < ram < 18 * gib
    groups, ram = storage_plan(341, 341, 4, 0, "cpu", "auto", 48 * gib)
    assert 1 <= groups < 114 and ram < 48 * gib * 0.9
    with pytest.raises(MemoryError):
        storage_plan(341, 341, 4, 0, "cuda", "host", 8 * gib)
    assert storage_plan(341, 341, 4, 0, "cuda", "panels", 8 * gib)[1] == 32 << 20
    for projected in (False, True):
        groups, ram = storage_plan(589, 589, 1, 0, "cuda", "host", 49*gib, projected, 40*gib)
        assert groups == 197 and 38*gib < ram < 41*gib
        with pytest.raises(MemoryError):
            storage_plan(589, 589, 1, 0, "cuda", "host", 49*gib, projected, 1 << 20)


def test_cavity_physical_input_and_limits(tmp_path, capsys):
    for bad in (-0.1, 1.0, 1.01, "nan", "inf"):
        with pytest.raises(SystemExit):
            cli("plan", "--ka", 5, "--cavity-mu", bad)
    with pytest.raises(SystemExit):
        cli("plan", "--ka", 5, "--shape", "sphere", "--cavity-mu", 0.8)
    capsys.readouterr()
    cli("plan", "--ka", 3, "--index", "1.31+0.01i", "--cavity-mu", 0.8)
    r = json.loads(capsys.readouterr().out)
    assert r["cavity_mu"] == 0.8 and r["method"] != "d6h"
    with pytest.raises(SystemExit):
        cli("plan", "--ka", 2, "--index", "1.3+0.02i", "--cavity-mu", 0.8, "--method", "d6h")


@pytest.mark.parametrize("beta,phi,roll,mu", [(0, 17, -11, 0.8), (180, 59, 33, 0.0)])
def test_axial_reciprocity(tmp_path, capsys, beta, phi, roll, mu):
    """Reverse-sector contractions must agree with the symmetrized T, including phase."""
    opts = ["--ka", 4, "--cavity-mu", mu, "--preset", "standard", "--device", "cpu", "--fp64", "-j", 2]
    theta = [0, 7, 55, 90, 117, 161, 180]
    inc = ["--incident", beta, phi, "--roll", roll, "--angles", *theta]
    fixed = [*opts, "--task", "fixed", *inc]
    cli("plan", *fixed, "--axial-reciprocity")
    meta = json.loads(capsys.readouterr().out)
    assert meta["axial_only"] and meta["orientations"] == 1
    assert meta["solved_rays"] == len(theta) + 1 and meta["reverse_rays"] == len(theta)
    cli("solve", *opts, "--task", "tmatrix", "--L", 29, "--mmax", 29, "-o", tmp_path / "T")
    cli("project", tmp_path / "T", *inc, "-o", tmp_path / "proj")
    cli("solve", *fixed, "--axial-reciprocity", "-o", tmp_path / "dual")
    cli("solve", *fixed, "-o", tmp_path / "raw")
    meta = json.loads((tmp_path / "dual" / "summary.json").read_text())
    assert meta["reciprocity_relative_l2"] > 0
    with np.load(tmp_path / "dual" / "mueller.npz") as dual, np.load(
        tmp_path / "proj" / "mueller.npz"
    ) as projected, np.load(tmp_path / "raw" / "mueller.npz") as raw:
        j = dual["jones_um"]
        np.testing.assert_allclose(j, projected["jones_um"], rtol=2e-10, atol=1e-12)
        gap = 2 * np.linalg.norm(j - raw["jones_um"]) / np.linalg.norm(raw["jones_um"])
        assert gap == pytest.approx(meta["reciprocity_relative_l2"], abs=1e-12)


@pytest.mark.parametrize("args", [
    ["--task", "fixed", "--incident", 15, 20],
    ["--task", "fixed", "--method", "facets"],
    ["--task", "analytic-average"],
    ["--task", "numeric-average"],
])
def test_axial_reciprocity_rejects_other_tasks(args):
    with pytest.raises(SystemExit):
        cli("plan", "--ka", 2, "--axial-reciprocity", *args)


def test_cavity_reprojection_and_independent_means(tmp_path):
    opts = ["--ka", 2.8, "--cavity-mu", 0.8, "--device", "cpu", "-j", 2]
    base = tmp_path / "T"
    cli(
        "solve",
        *opts,
        "--raw",
        "--save-t",
        "--engine",
        "mstm",
        "--L",
        20,
        "--mmax",
        20,
        "--check",
        "all",
        "--ntheta",
        13,
        "--fp64",
        "-o",
        base,
    )
    ref = bem_cli.load_angles(base)[1]
    report = bem_cli.read(base / "summary.json")
    assert report["keep_t"] and report["t_blocks_written"]
    path = base / "s0p0.bin"
    assert blocks.block_cavity(path) == 0.8
    with pytest.raises(ValueError, match="cavity"):
        blocks.load(path, expected_mu=0.0)
    angle = ["--incident", 49, 14, "--roll", 27, "--ntheta", 13]
    beam = tmp_path / "beam"
    cli("project", base, *angle, "-j", 2, "-o", beam)
    cli("solve", *opts, "--fp64", "--task", "fixed", *angle, "-o", tmp_path / "direct")
    projected = bem_cli.load_angles(beam)[1]
    fixed = bem_cli.load_angles(tmp_path / "direct")[1]
    assert np.max(abs(fixed - projected) / fixed[:, :1, :1]) < 2e-8
    cli("average", base, "--ntheta", 13, "-o", tmp_path / "replay")
    reuse = tmp_path / "reuse"
    cli("average", base, "--reuse-mean", "--angles", 180, 90, 0, "-o", reuse)
    meta = bem_cli.read(reuse / "summary.json")
    assert meta["engine"] == "saved-angles" and meta["cavity_mu"] == 0.8
    assert meta["aspect"] == report["aspect"]
    np.testing.assert_array_equal(bem_cli.load_angles(reuse)[1], ref[[12, 6, 0]])
    with pytest.raises(SystemExit):
        cli("average", reuse, "--reuse-mean", "--angles", 1, "-o", tmp_path / "sparse")
    cli(
        "solve",
        *opts,
        "--task",
        "numeric-average",
        "--fp64",
        "--euler",
        12,
        24,
        32,
        "--ntheta",
        13,
        "-o",
        tmp_path / "numeric",
    )
    for folder in (tmp_path / "replay", tmp_path / "numeric"):
        assert bem_cli.read(folder / "summary.json")["cavity_mu"] == 0.8
        m = bem_cli.load_angles(folder)[1]
        assert np.max(abs(m - ref) / ref[:, :1, :1]) < 2e-5
    with pytest.raises(SystemExit):
        cli("average", tmp_path / "numeric", "--reuse-mean", "--angles", 0, "-o", tmp_path / "bad")
    cli(
        "solve", *opts, "--task", "backscatter", "--polar", 20, "--azimuth", 15, "-o", tmp_path / "back"
    )
    back = bem_cli.read(tmp_path / "back" / "summary.json")
    for j in (0, 1, 3):
        assert abs(back[f"M{j + 1}{j + 1}"] - ref[-1, j, j]) < 1e-5 * ref[-1, 0, 0]


def test_cavity_header_rejects_incompatible_models():
    for tag in ("IITMHEX2", "IITMPLN1"):
        assert blocks.column_cavity(tag) == 0.0
    assert blocks.column_cavity("IITMCAV2_0.80000000000000004") == 0.8
    for bad in (
        "IITMCAV1_0.8",
        "IITMCAV2_nan",
        "IITMCAV2_0",
        "IITMBOR2_0.8",
        "IITMCAV2_1",
        "IITMCAV2_0.8oops",
        "IITMCAV2_-0.1",
    ):
        with pytest.raises(ValueError):
            blocks.column_cavity(bad)


def test_nested_orientation_measures(tmp_path):
    n, a = 12, 6
    p = np.linspace(0, np.pi / 6, a + 1)
    z = np.cos(np.linspace(0, np.pi / 2, n + 1))
    w = ring_weights(n)
    v = azimuth_weights(a)
    for k in range(n + 1):
        assert w @ z ** (2 * k) == pytest.approx(1 / (2 * k + 1), abs=3e-14)
    assert v.sum() == pytest.approx(1.0)
    for k in range(1, 2 * a):
        assert v @ np.cos(6 * k * p) == pytest.approx(0, abs=1e-14)
    ids = grid_ids(n, a, (n, a))
    assert weights_at(ids, (n, a), n // 2, a // 2).sum() == pytest.approx(1.0)
    spec = dict(
        levels=[[6, 2], [12, 6]],
        ka=1,
        aspect=1,
        index=1.3,
        wavelength_um=0.532,
        cavity_mu=0.8,
        preset="fast",
        rolls=64,
        batch=128,
        threads=2,
        rtol=0.01,
        ntheta=3,
    )
    (tmp_path / "job.json").write_text(json.dumps(spec))
    values = np.ones((3, len(ids), 3, 4, 4))
    values[:, :, :, 0, 0] = 1 + z[ids[:, 0], None] ** 2
    values[1, :, 1, 2, 3] += 0.04
    np.savez(
        tmp_path / "batch-01-test.npz",
        ids=ids,
        model=json.dumps(spec),
        theta=np.array([0.0, 90.0, 180.0]),
        values=values,
        metadata=json.dumps(dict(wall_s=1.0, currents_s=0.4)),
    )
    r = reduce_level(tmp_path, 1)
    assert not r["converged"] and r["worst_percent"] == pytest.approx(3.0)
    assert r["changes"]["half_roll"]["element"] == "M34"
    assert r["changes"]["half_roll"]["theta_deg"] == 90


def test_saved_nodes_reuse_only_identical_physical_directions():
    from scripts.direct_orientations import directions, saved_nodes

    spec = dict(levels=[[6, 2], [12, 4]], cavity_mu=0.8)
    ids = grid_ids(6, 2, (12, 4))
    data = dict(model=json.dumps(spec), ids=ids, rays=directions(ids, (12, 4))[:, :3])
    extended = dict(spec, levels=[*spec["levels"], [24, 4]])
    np.testing.assert_array_equal(saved_nodes(data, extended), grid_ids(6, 2, (24, 4)))
    np.testing.assert_array_equal(
        saved_nodes(data, dict(extended, lu_gemm="auto", lu_vram_gib=.5)), grid_ids(6, 2, (24, 4))
    )
    with pytest.raises(ValueError, match="lu_gemm"):
        saved_nodes(data, dict(extended, lu_gemm="standard"))
    explicit = dict(data, model=json.dumps(dict(spec, lu_gemm="3m")))
    with pytest.raises(ValueError, match="lu_gemm"):
        saved_nodes(explicit, extended)
    np.testing.assert_array_equal(
        saved_nodes(explicit, dict(extended, lu_gemm="3m")), grid_ids(6, 2, (24, 4))
    )
    with pytest.raises(ValueError, match="incompatible"):
        saved_nodes(data, dict(extended, cavity_mu=0.7))
    with pytest.raises(ValueError, match="directions|angles"):
        saved_nodes(dict(data, rays=data["rays"] + 0.1), extended)


def test_reference_must_have_same_shape_and_angles(tmp_path):
    from scripts.direct_orientations import reference_at

    a = np.arange(0, 181, 2, dtype=float)
    m = np.arange(16 * len(a), dtype=float).reshape(-1, 4, 4)
    np.savez(tmp_path / "mueller.npz", theta_deg=a, mueller_um2_per_sr=m)
    spec = dict(ka=5, index=1.3116, cavity_mu=0.8, aspect=1, wavelength_um=0.532)
    (tmp_path / "surface.json").write_text(json.dumps(spec))
    np.testing.assert_array_equal(reference_at(tmp_path, a[::3], spec), m[::3])
    with pytest.raises(ValueError, match="cavity"):
        reference_at(tmp_path, a, dict(spec, cavity_mu=0))
    with pytest.raises(ValueError, match="angles"):
        reference_at(tmp_path, np.array([3.0]), spec)


def test_mstm_uses_temporary_blocks_for_mean_only(tmp_path, capsys):
    opts = ["--ka", 1.8, "--cavity-mu", 0.8, "--device", "cpu", "--engine", "mstm", "-j", 2]
    cli("plan", *opts)
    plan = json.loads(capsys.readouterr().out)
    assert not plan["keep_t"] and plan["t_disk_gib"] > 0
    target = tmp_path / "average"
    cli("solve", *opts, "-o", target)
    report = bem_cli.read(target / "summary.json")
    assert report["t_blocks_written"] and not report["keep_t"]
    assert not list(target.glob("s?p?.bin*"))
    assert (target / "mueller.npz").is_file()


def test_spectral_plan_and_limits(tmp_path, capsys):
    opts = ["plan", "--shape", "sciice-column", "--ka", 40, "--device", "cuda",
            "--cavity-mu", .8, "--task", "numeric-average", "--ntheta", 181]
    flags = ["--spectral-azimuth", "--fast-panel", "--lu-scratch", tmp_path, "--lu-cache-gib", 1]
    cli(*opts, "--euler", 64, 32, 48, *flags)
    rec = json.loads(capsys.readouterr().out)
    r = rec["resources"]
    assert rec["spectral_azimuth"] and rec["fast_panel"] and rec["panel_fft"]
    assert rec["block_lu"] and rec["pinned_transfer"] and rec["lu_cache_gib"] == 1
    assert r["azimuth_rings"] == 16 and rec["solved_rays"] == r["solved_rays"] < rec["rays"]
    assert rec["rays"] == 33 * 16 and rec["quadrature_orientations"] == 64 * 32 * 48
    assert r["trace_cached_bytes"] + r["trace_scratch_bytes"] == 64 * r["points"] * rec["solved_rays"]
    assert r["temporary_gib"] * 2**30 == r["block_scratch_bytes"] + r["trace_scratch_bytes"]
    for rest in (["--device", "cpu"], ["--fp64"], ["--euler", 1, 1, 1],
                 ["--method", "facets"], ["--task", "fixed"]):
        with pytest.raises(SystemExit):
            cli(*opts, *flags, *rest)
    assert not list(tmp_path.iterdir())


def test_reduced_rings_are_nested_and_check_each_axis(tmp_path):
    from scripts.direct_orientations import ring_intervals, validate

    n, a = 24, 48
    end = (n, a)
    ids = grid_ids(n, a, end, reduced=True)
    before = grid_ids(n // 2, a // 2, end, reduced=True)
    assert set(map(tuple, before)) < set(map(tuple, ids))
    counts = ring_intervals(n, a, True)
    np.testing.assert_array_equal(np.bincount(ids[:, 0]), counts + 1)
    assert counts[0] == 6 and counts[-1] == a
    assert np.all(np.diff(counts) >= 0)
    w = weights_at(ids, end, n, a, counts=counts)
    np.testing.assert_allclose(np.bincount(ids[:, 0], weights=w), ring_weights(n), atol=1e-14)
    coarse = weights_at(ids, end, n, a // 2, counts=counts // 2)
    assert coarse.sum() == pytest.approx(1.0)
    np.testing.assert_array_equal(coarse[ids[:, 0] == 0] > 0, np.arange(7) % 2 == 0)
    spec = dict(levels=[[n // 2, a // 2], [n, a]], ka=1, aspect=1, index=1.3, wavelength_um=.532,
                cavity_mu=.8, preset="fast", rolls=32, batch=256, threads=2, rtol=.01, ntheta=3,
                reduced_rings=True)
    with pytest.raises(ValueError, match="nested"):
        validate(dict(spec, levels=[[12, 16], [24, 48]]))
    (tmp_path / "job.json").write_text(json.dumps(spec))
    values = np.ones((3, len(ids), 3, 4, 4))
    # A sixth azimuth harmonic on a six-interval polar ring is invisible
    # to the fine mean but aliases on its three-interval check grid.
    phi = ids[:, 1] / a * np.pi / 6
    values[:, :, 1, 0, 1] += (ids[:, 0] == 3) * np.cos(36 * phi)
    np.savez(tmp_path / "batch-01-test.npz", ids=ids, model=json.dumps(spec),
             theta=np.array([0., 90., 180.]), values=values,
             metadata=json.dumps(dict(wall_s=1., currents_s=.4)))
    r = reduce_level(tmp_path, 1)
    assert r["reduced_rings"] and r["incident_directions"] == len(ids)
    assert r["changes"]["half_beta"]["max_percent"] < 1.e-10
    assert r["changes"]["half_phi"]["max_percent"] == pytest.approx(100 * ring_weights(n)[3])
    assert not r["converged"]


def test_next_orientation_plan_without_cuda(tmp_path):
    from scripts.direct_orientations import next_batch

    spec = dict(levels=[[16, 24]], ka=5, index=1.3116, wavelength_um=.532, aspect=1.65,
                cavity_mu=.8, preset="fast", rolls=64, batch=500, threads=2, rtol=.01, ntheta=181,
                panel_fft=True, stream_currents=True, spectral_azimuth=True, fast_panel=True,
                reduced_rings=True)
    (tmp_path / "job.json").write_text(json.dumps(spec))
    info = next_batch(tmp_path, 0, cache=0, plan=True)
    x = info["next"]
    assert info["required"] == info["remaining"] == x["directions"] < 17 * 25
    assert x["resources"]["solved_rays"] < x["directions"]
    assert x["disk_gib"] >= x["scratch_gib"] + x["uncompressed_means_gib"]
    assert x["disk_gib"] >= 2 * x["uncompressed_means_gib"] > 0
    assert x["gpu_solver_min_gib"] > 0 and x["host_gib"] > 0
    assert list(tmp_path.iterdir()) == [tmp_path / "job.json"]
    assert next_batch(tmp_path, 0, limit=120, cache=0, plan=True)["batches"] > 1


def test_polar_current_plan_and_guards(tmp_path, capsys):
    from scripts.direct_orientations import next_batch, validate

    spec = dict(levels=[[48, 24]], ka=5, index=1.3116, wavelength_um=.532, aspect=1.65,
                cavity_mu=.8, preset="fast", rolls=64, batch=1500, threads=2, rtol=.01, ntheta=181,
                panel_fft=True, stream_currents=True, spectral_azimuth=True,
                reduced_rings=True, fast_panel=True)
    job = tmp_path / "job.json"
    job.write_text(json.dumps(spec))
    baseline = next_batch(tmp_path, 0, cache=0, plan=True)["next"]
    spec["spectral_polar"] = True
    job.write_text(json.dumps(spec))
    plan = next_batch(tmp_path, 0, cache=0, plan=True)["next"]
    r = plan["resources"]
    new = tmp_path / "nested" / "new"
    cli("orientations", new, "--job", job, "--plan", "--cache", 0)
    assert json.loads(capsys.readouterr().out)["next"]["resources"] == r
    assert not new.parent.exists()
    cli("orientations", tmp_path, "--plan", "--cache", 0)
    assert json.loads(capsys.readouterr().out)["next"]["resources"] == r
    with pytest.raises(SystemExit):
        cli("orientations", new, "--job", job, "--plan", "--reduce")
    other = tmp_path / "other.json"
    other.write_text(json.dumps(dict(spec, ka=7)))
    with pytest.raises(SystemExit):
        cli("orientations", tmp_path, "--job", other, "--plan")
    assert json.loads(job.read_text()) == spec
    other.unlink()
    assert plan["directions"] == baseline["directions"]
    assert 49 < r["solved_rays"] < baseline["resources"]["solved_rays"]
    assert r["azimuth_rings"] == 49 and 3 <= r["polar_half_width"] <= 20
    assert 0 < r["polar_incident_bound"] <= 2e-6
    assert plan["gpu_panel_estimate_gib"] > plan["gpu_current_groups_gib"] > baseline["gpu_current_groups_gib"]
    # On a small mesh publication of all three NPZ grids can set the
    # peak even if the temporary surface coefficients shrank.
    assert plan["scratch_gib"] < baseline["scratch_gib"]
    assert plan["disk_gib"] <= baseline["disk_gib"]
    with pytest.raises(ValueError, match="complete level"):
        next_batch(tmp_path, 0, limit=30, cache=0, plan=True)
    with pytest.raises(ValueError, match="spectral_polar requires"):
        validate(dict(spec, spectral_azimuth=False))
    with pytest.raises(ValueError, match="boolean"):
        validate(dict(spec, spectral_polar="false"))
    job.write_text(json.dumps(dict(spec, levels=[[8, 24]])))
    with pytest.raises(ValueError, match="polar bandwidth|dense beta"):
        next_batch(tmp_path, 0, cache=0, plan=True)
    assert list(tmp_path.iterdir()) == [job]


def test_axial_plane_waves_match_unrestricted_sector_sum(tmp_path):
    opts = ["--ka", 3.7, "--cavity-mu", .8, "--task", "fixed", "--fp64",
            "--device", "cpu", "--ntheta", 19, "-j", 2, "--keep-members"]
    beams = tmp_path / "incident.txt"
    samples = "0 41 35\n180 73 59\n"
    outputs = []
    for case, extra in (("polar", ""), ("general", "32 48 90\n")):
        beams.write_text(samples + extra)
        target = tmp_path / case
        cli("solve", *opts, "--incident-file", beams, "-o", target)
        assert bem_cli.read(target / "summary.json")["axial_only"] == (case == "polar")
        outputs.append(target / "members")
    for j in ("00000", "00001"):
        with np.load(outputs[0]/j/"mueller.npz") as a, np.load(outputs[1]/j/"mueller.npz") as b:
            np.testing.assert_allclose(a["jones_um"], b["jones_um"], rtol=2e-11, atol=1e-12)


def test_lu_vram_plan_without_gpu(tmp_path, capsys):
    opts = ["plan", "--shape", "sciice-column", "--ka", 200, "--preset", "standard",
            "--device", "cuda", "--cavity-mu", .8, "--block-lu", "--mixed-assembly",
            "--pinned-transfer", "--lu-scratch", tmp_path, "--lu-cache-gib", 1]
    plans = []
    for extra in ([], ["--lu-vram-gib", 1.5], ["--lu-vram-gib", 0, "--lu-gemm", "standard"]):
        cli(*opts, "--L", 320, "--mmax", 190, *extra)
        plans.append(json.loads(capsys.readouterr().out))
    full, limited, old = plans
    assert full["lu_preferred_extra_bytes"] > 1.5 * 2**30
    assert 0 < limited["lu_preferred_extra_bytes"] <= 1.5 * 2**30
    assert old["lu_preferred_extra_bytes"] == 0
    assert full["lu_preferred_gpu_gib"] > limited["lu_preferred_gpu_gib"] > old["lu_preferred_gpu_gib"]
    for field in ("gpu_solver_bytes_min", "block_scratch_bytes", "coefficient_bytes", "max_rhs"):
        assert full[field] == limited[field] == old[field]
    for task in ("fixed", "numeric-average"):
        args = ["--euler", 4, 6, 8] if task == "numeric-average" else []
        cli(*opts, "--task", task, "--lu-vram-gib", .75, "--lu-gemm", "3m", *args)
        resources = json.loads(capsys.readouterr().out)["resources"]
        assert 0 < resources["lu_preferred_extra_bytes"] <= .75 * 2**30
    for extra in (["--lu-vram-gib", -1], ["--lu-vram-gib", "inf"], ["--lu-vram-gib", "nan"],
                  ["--fp64", "--lu-gemm", "3m"]):
        with pytest.raises(SystemExit):
            cli(*opts, *extra)
    with pytest.raises(SystemExit):
        cli("plan", "--ka", 10, "--device", "cuda", "--lu-vram-gib", 0)
    assert not list(tmp_path.iterdir())


def test_spherical_economy_frontier(tmp_path, capsys, monkeypatch):
    # This offline plan assumes a 20 GiB budget independent of the test GPU.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    base = ["plan", "--shape", "sciice-column", "--device", "cuda", "--cavity-mu", .8,
            "--ka", 300, "--L", 507, "--mmax", 507, "--task", "analytic-average", "--save-t",
            "--ntheta", 181, "--lu-scratch", tmp_path, "--memory-gib", 49,
            "--lu-cache-gib", 0, "--batch", 1, "--check", 128, "-j", 16, "--economy"]
    cli(*base)
    r = json.loads(capsys.readouterr().out)
    assert r["points"] == 585960 and r["order"] == r["max_m"] == 507
    assert r["lu_parts"] == 8 and r["lu_deferred_average"] == 1
    assert r["estimated_peak_gib"] < 49 and 0 < r["gpu_angular_min_gib"] < 20
    assert 0 < r["gpu_solve_gib"] <= r["lu_preferred_gpu_gib"] <= 20
    assert r["lu_weight_scratch_bytes"] == r["near_bytes"] > 0
    assert r["scratch_gib"] * 2**30 == r["block_scratch_bytes"] + r["lu_weight_scratch_bytes"]
    assert r["t_disk_gib"] > 220 and r["scratch_gib"] + r["t_disk_gib"] < 470
    cli(*base, "--ka", 303, "--L", 512, "--mmax", 512, "--gpu-arrays-gib", 12)
    larger = json.loads(capsys.readouterr().out)
    assert larger["lu_parts"] > 8 and larger["order"] == larger["max_m"] == 512
    assert larger["gpu_solve_gib"] <= 12 and larger["gpu_angular_min_gib"] <= 12
    assert larger["estimated_peak_gib"] < 49
    cli(*base, "--ka", 350, "--L", 589, "--mmax", 589)
    wide = json.loads(capsys.readouterr().out)
    assert wide["lu_panel_output"] and wide["lu_host_bands"] >= 2
    assert wide["lu_host_band_bytes"] < wide["coefficient_bytes"]
    assert wide["order"] == wide["max_m"] == 589 and wide["points"] == 790800
    assert wide["gpu_angular_min_gib"] < 20 and wide["estimated_peak_gib"] < 49
    assert wide["scratch_gib"] + wide["t_disk_gib"] < 840
    assert 580 < wide["shared_peak_gib"] < 584
    cli(*base, "--ka", 372, "--L", 624, "--mmax", 624)
    last = json.loads(capsys.readouterr().out)
    assert last["order"] == last["max_m"] == 624
    assert last["lu_parts"] == 12 and last["gpu_angular_min_gib"] < 20
    assert last["estimated_peak_gib"] < 49
    assert last["t_disk_gib"] + last["scratch_gib"] > 1024
    assert 729 < last["shared_peak_gib"] < 732
    for bad in (["--L", 625], ["--gpu-arrays-gib", 4], ["--engine", "mstm"],
                ["--weight-storage", "resident"], ["--lu-overflow", tmp_path],
                ["--lu-scratch-gib", 2], ["--device", "cpu"], ["--fp64"]):
        with pytest.raises(SystemExit):
            cli(*base, *bad)
    assert not list(tmp_path.iterdir())


def test_spherical_cache_reuse(tmp_path, capsys):
    base = ["plan", "--shape", "sciice-column", "--device", "cuda", "--cavity-mu", .8,
            "--ka", 8, "--L", 46, "--mmax", 46, "--task", "analytic-average", "--save-t",
            "--lu-scratch", tmp_path, "--gpu-arrays-gib", .7505, "--economy", "--batch", 1]
    for gib,prefer_lu in ((.0001, True), (.001, False)):
        cli(*base, "--lu-cache-gib", gib)
        p = json.loads(capsys.readouterr().out)
        budget = int(gib * 2**30)
        assert p["lu_parts"] == 8 and p["near_bytes"] > budget
        assert (p["lu_lower_savings_bytes"] > 17 * budget) == prefer_lu
        assert (p["lu_weight_cache_bytes"] == 0) == prefer_lu
        assert (p["block_staged_bytes"] > 0) == prefer_lu
        used = p["block_staged_bytes"] + p["lu_weight_cache_bytes"]
        assert budget - 8 < used <= budget
        assert p["lu_weight_cache_bytes"] + p["lu_weight_scratch_bytes"] == p["near_bytes"]
    assert not list(tmp_path.iterdir())


def test_spherical_economy_separates_average(tmp_path, capsys):
    base = ["plan", "--device", "cuda", "--ka", 240, "--cavity-mu", .8,
            "--L", 409, "--mmax", 409, "--task", "analytic-average", "--save-t",
            "--lu-scratch", tmp_path, "--lu-cache-gib", 0, "--batch", 1, "--preset", "fine"]
    cli(*base, "--gpu-weights", "--mixed-assembly", "--block-lu",
        "--weight-storage", "stream", "--low-memory", "--gpu-tile", 256)
    old = json.loads(capsys.readouterr().out)
    cli(*base, "--economy")
    new = json.loads(capsys.readouterr().out)
    for key in ("points", "order", "max_m", "max_rhs", "t_payload_bytes", "coefficient_bytes",
                "near_bytes", "largest_block", "wave_input_bytes"):
        assert old[key] == new[key]
    assert old["gpu_solve_gib"] > 23 and new["gpu_solve_gib"] < 12
    assert old["estimated_peak_gib"] > 46 and new["estimated_peak_gib"] < 20
    assert old["lu_parts"] == 4 and new["lu_parts"] == 6 and new["lu_deferred_average"]


def test_fixed_economy_budget_and_limits(tmp_path, capsys):
    base = ["plan", "--shape", "sciice-column", "--task", "fixed", "--device", "cuda",
            "--ka", 400, "--cavity-mu", .8, "--incident", 60, 15, "--ntheta", 181,
            "--lu-scratch", tmp_path, "--lu-cache-gib", 29]
    cli(*base, "--block-lu", "--mixed-assembly", "--low-memory", "--preset", "fine")
    large = json.loads(capsys.readouterr().out)
    for gib in (20, 12):
        cli(*base, "--economy", "--gpu-arrays-gib", gib)
        small = json.loads(capsys.readouterr().out)
        assert small["grid"] == large["grid"] and small["preset"] == "fine"
        assert small["economy"] and small["gpu_weights"] and small["block_lu"]
        r = small["resources"]
        assert r["residual_sites"] == 32
        assert r["residual_storage_bytes"] > 0
        for key in ("points", "unknowns", "largest_block", "near_bytes", "solved_rays"):
            assert r[key] == large["resources"][key]
        assert 4 < r["lu_parts"] <= 64
        assert r["gpu_min_gib"] <= gib < large["resources"]["gpu_min_gib"]
        assert r["gpu_min_gib"] <= r["lu_preferred_gpu_gib"] <= gib
        assert r["block_staged_bytes"] + r["weight_cache_bytes"] <= 29 * 2**30
        assert r["weight_cache_bytes"] + r["weight_scratch_bytes"] == r["near_bytes"]
        assert r["temporary_gib"] * 2**30 == r["weight_scratch_bytes"] + r["block_scratch_bytes"]
    for other in (["--device", "cpu"], ["--no-gpu-weights"], ["--fp64"],
                  ["--paired-assembly"], ["--task", "analytic-average"], ["--method", "facets"],
                  ["--lu-overflow", tmp_path]):
        with pytest.raises(SystemExit):
            cli(*base, "--economy", *other)
    assert not list(tmp_path.iterdir())


def test_economy_uses_patch_orders_instead_of_fixed_ka_limit(tmp_path, capsys):
    base = ["plan", "--shape", "sciice-column", "--task", "fixed", "--device", "cuda",
            "--cavity-mu", .8, "--economy", "--lu-scratch", tmp_path, "--ntheta", 181]
    cli(*base, "--ka", 521)
    sample = json.loads(capsys.readouterr().out)
    assert sample["resources"]["points"] == 1721256
    # One more step calls for 258 horizontal nodes, beyond the 256-lane rule.
    with pytest.raises(SystemExit):
        cli(*base, "--ka", 522)
    assert not list(tmp_path.iterdir())


def test_economy_scratch_limit_controls_partition(tmp_path, capsys):
    base = ["plan", "--shape", "sciice-column", "--task", "fixed", "--device", "cuda",
            "--ka", 12, "--incident", 60, 15, "--cavity-mu", .8, "--ntheta", 181,
            "--lu-scratch", tmp_path, "--gpu-arrays-gib", 1, "--lu-cache-gib", 0]
    with pytest.raises(SystemExit):
        cli(*base, "--lu-scratch-gib", .01)
    for bad in (-1, "nan", "inf"):
        with pytest.raises(SystemExit):
            cli(*base, "--economy", "--lu-scratch-gib", bad)
    for mib, parts, fit in [(20, 4, True), (19.1, 6, True), (19, 14, True), (0, 42, False)]:
        cli(*base, "--economy", "--lu-scratch-gib", mib/1024)
        r = json.loads(capsys.readouterr().out)["resources"]
        assert r["lu_gpu_only_parts"] == 4 and r["lu_parts"] == parts
        assert r["scratch_usable_gib"] * 2**30 == int(mib * 2**20)
        assert r["scratch_fits"] == fit
        assert r["temporary_gib"] <= r["lu_gpu_only_scratch_gib"]
        assert r["gpu_min_gib"] <= r["lu_preferred_gpu_gib"] <= 1
    assert not list(tmp_path.iterdir())
