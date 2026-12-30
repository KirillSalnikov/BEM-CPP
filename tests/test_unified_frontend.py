"""The v2 user interface is tested from argument parsing down to the native solvers."""

import csv
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest

from scripts import bem_cli, direct

ROOT = Path(__file__).resolve().parents[1]


def call(*args):
    bem_cli.main(list(map(str, args)))


def fail(*args):
    with pytest.raises(SystemExit) as exc:
        call(*args)
    assert exc.value.code != 0


def read(out):
    return json.loads((out / "summary.json").read_text())


def test_gpu_tile_general_plan(capsys):
    opts = ("--ka", 18, "--device", "cuda", "--density", 0.78, "--gpu-tile", 128)
    call("plan", "--shape", "prism", "--method", "facets", *opts)
    r = json.loads(capsys.readouterr().out)
    assert r["gpu_tile"] == 128 and r["gpu_waves"]
    call("ensemble", "--plan", "--shapes", ROOT / "examples/greek.obj", *opts)
    r = json.loads(capsys.readouterr().out)
    assert r["resources"]["cases"][0]["gpu_tile"] == 128
    fail("plan", "--shape", "prism", "--method", "facets", *opts, "--no-gpu-weights")


def test_automatic_gpu_arrays_per_particle(capsys):
    args = ("--ka", 5.23, "--device", "cuda", "--L", 36, "--degree", 2)
    call("ensemble", "--plan", "--shapes", "greek", "sphere", *args, "--gpu-arrays-gib", 3.1)
    r = json.loads(capsys.readouterr().out)["resources"]
    assert r["gpu_array_gib"] <= 3.1
    a, b = r["cases"]
    assert a["gpu_tile"] == 512 and b["gpu_tile"] is None
    assert a["order"] == b["order"] == 36
    assert a["points"] == 4812 and b["points"] == 480
    call("plan", "--shape", "greek", *args, "--gpu-tile", 512)
    manual = json.loads(capsys.readouterr().out)
    for k in ("gpu_array_gib", "matrix_gib", "temporary_t_gib"):
        assert manual["resources"][k] == a["resources"][k]
    fail("plan", "--shape", "greek", *args, "--gpu-arrays-gib", 2.8)
    fail("plan", "--shape", "sphere", "--ka", 1, "--gpu-arrays-gib", 2)
    fail("plan", "--ka", 1, "--device", "cuda", "--gpu-arrays-gib", 2)
    fail("plan", "--shape", "sphere", *args, "--gpu-arrays-gib", 1, "--no-gpu-weights")
    fail("plan", "--shape", "sphere", *args, "--gpu-arrays-gib", 1, "--gpu-tile", 128)


def test_launch_from_outside_checkout(tmp_path):
    exe = ROOT / "bem"
    expected = "BEM-CPP " + (ROOT / "VERSION").read_text().strip()
    assert subprocess.check_output([exe, "--version"], cwd=tmp_path, text=True).strip() == expected
    assert "numeric-average" in subprocess.check_output([exe, "methods"], cwd=tmp_path, text=True)
    rep = json.loads(subprocess.check_output([exe, "mesh", "greek"], cwd=tmp_path, text=True))
    assert rep["triangles"] == 802 and len(rep["removed_triangles"]) == 4


@pytest.mark.parametrize("task", bem_cli.TASKS)
def test_cpu_build_can_plan_both_devices(task, tmp_path, capsys):
    for device in ("cpu", "cuda"):
        out = tmp_path / "dry"
        call("plan", "--task", task, "--ka", 80, "--device", device, "-o", out)
        x = json.loads(capsys.readouterr().out)
        r = x.get("resources", x)
        assert r["points"] == 23448 and r["largest_block"] == 7816
        assert (r["gpu_solver_bytes_min"] > 0) == (device == "cuda")
        if task == "analytic-average" and x["engine"] == "gauss":
            assert (x["gpu_angular_min_gib"] > 0) == (device == "cuda")
            assert x["gpu_angular_min_gib"] <= x["angular_before_batch_reduction_gib"]
        assert x["device"] == device and x["task"] == task
        if task == "numeric-average":
            assert x["rays"] == 5504 and x["interpolated"]
        if task == "backscatter":
            assert r["rays"] > 2000 and r["rhs_bytes"] > 0
        assert not out.exists()


def test_shape_and_dimensions(tmp_path, capsys):
    path = tmp_path / "scaled.obj"
    call("mesh", "greek", "--write-obj", path, "--ka", 2)
    a = json.loads(capsys.readouterr().out)
    call("mesh", path, "--strict-mesh")
    b = json.loads(capsys.readouterr().out)
    assert abs(b["equivalent_radius_input"] - 2) < 1.0e-13
    assert a["triangles"] == b["triangles"] == 802
    fail("mesh", "greek", "--write-obj", path)
    capsys.readouterr()
    call(
        "solve",
        "--dry-run",
        "--shape",
        path,
        "--radius-um",
        0.340,
        "--wavelength",
        0.340,
        "--index",
        "1.6+0.002i",
        "--degree",
        2,
        "--check",
        "all",
    )
    x = json.loads(capsys.readouterr().out)
    assert x["points"] == 4812 and x["ka"] == pytest.approx(2 * np.pi)
    assert x["loss"] == 0.002 and x["method"] == "facets"
    assert x["resources"]["full_residual"]


@pytest.mark.parametrize(
    "extra",
    [
        "--ka nan",
        "--ka 1 --index 1.4-0.1i",
        "--ka 1 --index 1.4+0.1i --loss .1",
        "--ka 1 --shape greek --method d6h",
        "--ka 1 --shape sphere --aspect 1",
        "--ka 1 --device cpu --gpu-weights",
        "--ka 1 --loss .02 --method d6h",
        "--ka 1 --euler 2 3 4",
        "--ka 1 --angles 181",
        "--ka 1 --task tmatrix --ntheta 2",
        "--ka 1 --task fixed --incident 191 1",
        "--ka 1 --task fixed --orientation 1 4 2 --roll 3",
        "--ka 1 --degree 2",
        "--ka 1 --task fixed --save-t",
        "--ka 1 --task numeric-average --euler 0 2 2",
        "--ka 1 --L 1",
        "--ka 1 --task fixed --angles nan",
        "--ka 1 --task backscatter --index 1",
    ],
)
def test_bad_flags_are_rejected(extra, tmp_path):
    fail("solve", "--dry-run", *extra.split(), "-o", tmp_path / "none")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("task", ["fixed", "analytic-average", "backscatter"])
def test_hard_memory_guard(task, tmp_path):
    fail("solve", "--task", task, "--ka", 3, "--memory-gib", 1.0e-4, "-o", tmp_path / "limit")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("shape", ["sciice-column", "sphere"])
def test_stored_t_and_direct_fields(shape, tmp_path, capsys):
    p = tmp_path
    common = ["--shape", shape, "--ka", 1.25, "-j", 2, "--fp64"]
    order = ["--L", 14]
    if shape == "sphere":
        common += ["--index", "1.55+0.02i", "--ref", 0, "--degree", 2]
    else:
        order += ["--mmax", 14, "--raw"]
    table = p / "angles.txt"
    table.write_text("0\n47.2\n92.56\n179.1\n180\n")
    angles = ["--angle-file", table]
    call("solve", *common, *order, "--task", "tmatrix", "--check", "all", "-o", p / "T")
    assert not (p / "T" / "mueller.npz").exists()
    info = read(p / "T")
    assert info["keep_t"] and info["residual_max"] < 1.0e-11
    if shape == "sphere":
        assert info["residual_mode"] == "full" and info["residual_columns"] == 2 * 14 * 16
    else:
        assert len(list((p / "T").glob("s?p?.bin"))) == 8 and info["residual_mode"] == "phase_coded"
    call("average", p / "T", *angles, "-j", 2, "-o", p / "mean")
    call("solve", *common, *order, *angles, "-o", p / "clean")
    assert not list((p / "clean").glob("s?p?.bin*"))
    assert not (p / "clean" / "tmatrix.bin").exists()
    assert not read(p / "clean")["keep_t"]
    capsys.readouterr()
    call("compare", p / "mean", p / "clean")
    delta = json.loads(capsys.readouterr().out)
    assert delta["max_percent"] < 0.0004
    call("project", p / "T", *angles, "--orientation", 158, 52, 145, "-o", p / "project")
    call(
        "solve",
        *common,
        "--task",
        "fixed",
        "--incident",
        52,
        35,
        "--roll",
        22,
        *angles,
        "-o",
        p / "fixed",
    )
    with np.load(p / "project" / "mueller.npz") as a, np.load(p / "fixed" / "mueller.npz") as b:
        np.testing.assert_array_equal(a["theta_deg"], np.loadtxt(table))
        assert np.linalg.norm(a["jones_um"] - b["jones_um"]) / np.linalg.norm(b["jones_um"]) < 2.0e-11
        np.testing.assert_allclose(a["mueller_um2_per_sr"], b["mueller_um2_per_sr"], atol=2.0e-13)
    assert np.loadtxt(p / "fixed" / "mueller.csv", delimiter=",", skiprows=1).shape == (5, 17)
    assert "ldr" not in read(p / "fixed")
    fail("project", p / "clean", "-o", p / "none")
    fail("average", p / "clean", "-o", p / "none")
    fail("solve", *common, "-o", p / "T")
    old = (p / "T" / "summary.json").read_bytes()
    fail("solve", *common, "-o", p / "T")
    assert (p / "T" / "summary.json").read_bytes() == old
    capsys.readouterr()
    call("series", p)
    assert len(list(csv.reader(capsys.readouterr().out.splitlines()))) == 6


@pytest.mark.parametrize("extra", [[], ["--shape", "sphere", "--ref", 0, "--loss", 0.002]])
def test_polynomial_reuse_no_t(extra, tmp_path):
    p = tmp_path
    base = ["solve", "--ka", 1.5, "--L", 11, "-j", 2, *extra]
    call(*base, "--ntheta", 41, "-o", p / "base")
    angles = ["--angles", 0, 16.3, 25.6, 116.3, 180]
    call("average", p / "base", *angles, "-o", p / "new")
    call(*base, *angles, "-o", p / "direct")
    assert read(p / "new")["engine"] == "polynomial"
    a = bem_cli.load_angles(p / "new")[1]
    b = bem_cli.load_angles(p / "direct")[1]
    assert np.max(abs(a - b) / b[:, :1, :1]) < 2.0e-11
    call("average", p / "base", "--reuse-mean", *angles, "-o", p / "reused")
    np.testing.assert_array_equal(a, bem_cli.load_angles(p / "reused")[1])
    fail("average", p / "base", "--reuse-mean", "--device", "cuda", "-o", p / "bad")
    fail("compare", p / "new", p / "base")


@pytest.mark.parametrize("generic", [True, False])
def test_polar_scattering_needs_only_three_rolls(tmp_path, generic):
    a, b = tmp_path / "short", tmp_path / "full"
    cmd = ["solve", "--task", "numeric-average", "--ka", 1.1, "--fp64", "-j", 2]
    if generic:
        cmd += ["--method", "facets", "--degree", 1, "--index", "1.5+0.01i"]
    call(*cmd, "--angles", 0, 180, "-o", a)
    np_, nb, ng = read(a)["euler"]
    assert ng == (3 if generic else 6)
    call(*cmd, "--angles", 0, 90, 180, "--euler", np_, nb, 16, "-o", b)
    assert read(b)["euler"][2] == 16
    x = bem_cli.load_angles(a)[1]
    y = bem_cli.load_angles(b)[1][[0, 2]]
    assert np.max(abs(x - y) / y[:, :1, :1]) < 2.0e-12


def test_numeric_interpolation_and_orbit(tmp_path):
    p = tmp_path
    base = [
        "solve",
        "--ka",
        1.5,
        "-j",
        2,
        "--task",
        "numeric-average",
        "--euler",
        3,
        5,
        6,
        "--ntheta",
        93,
        "--fp64",
    ]
    call(*base, "-o", p / "fast")
    call(*base, "--full-orbit", "--direct-angles", "-o", p / "full")
    assert read(p / "fast")["interpolated"] and not read(p / "full")["interpolated"]
    assert read(p / "fast")["rays"] == 6 and read(p / "full")["rays"] == 15
    a = bem_cli.load_angles(p / "fast")[1]
    b = bem_cli.load_angles(p / "full")[1]
    assert np.max(abs(a - b) / b[:, :1, :1]) < 1.0e-12


@pytest.mark.parametrize("grid", [(4, 6, 6), (4, 5, 7), (3, 3, 7), (1, 3, 1)])
def test_orbit_folding(grid):
    params = dict(euler=grid, theta=[0, 5, 32, 90, 135, 180], bits=64, threads=2)
    a = direct.column(2.2, fold=True, **params)
    b = direct.column(2.2, fold=False, **params)
    assert np.max(abs((a.matrix - b.matrix) / b.matrix[:, :1, :1])) < 2.0e-13


@pytest.mark.parametrize("shape", ["sphere", "prism"])
def test_no_contrast_zero(shape, tmp_path):
    call("solve", "--ka", 1.1, "--index", 1, "--shape", shape, "--ntheta", 7, "-j", 2, "-o", tmp_path)
    assert not np.any(bem_cli.load_angles(tmp_path)[1])
    assert read(tmp_path).get("ldr") is None


@pytest.mark.parametrize("so3", [0, 1])
def test_ensemble_overlapping_cpu(tmp_path, capsys, so3):
    dst = tmp_path / "both"
    scratch = tmp_path / "jobs with spaces"
    common = [
        "--ref",
        0,
        "--degree",
        1,
        "--angles",
        0,
        13,
        118,
        180,
        "--index",
        "1.465+0.009i",
        "--ka",
        0.91,
        "-j",
        1,
        "--fp64",
    ]
    names = ["sphere", "prism", "sphere"]
    cmd = [
        "ensemble",
        "--shapes",
        *names,
        *common,
        "--scratch",
        scratch,
        "--out",
        dst,
        "--keep-members",
        "--so3-threads",
        so3,
    ]
    call(*cmd, "--plan")
    sizes = json.loads(capsys.readouterr().out)["resources"]
    assert sizes["members"] == 3 and not dst.exists()
    assert sizes["temporary_t_gib"] > 0
    call(*cmd)
    assert not list(scratch.iterdir())
    assert not list(dst.rglob("*.bin"))
    avg = read(dst)
    assert avg["members"] == 3 and avg["method"] == "ensemble"
    assert avg["angular_threads"] == so3 and avg["shapes"] == names
    matrices = []
    for i, shape in enumerate(names):
        out = tmp_path / str(i)
        call("solve", "--shape", shape, "--method", "facets", *common, "-o", out)
        with np.load(out / "mueller.npz") as f:
            matrices.append(f["mueller_um2_per_sr"])
        folder = dst / "members" / f"{i:05d}"
        with np.load(folder / "mueller.npz") as m:
            np.testing.assert_allclose(m["mueller_um2_per_sr"], matrices[i], atol=2e-16, rtol=1e-12)
        assert not read(folder)["keep_t"] and read(folder)["overlapped"] == bool(so3)
    with np.load(dst / "mueller.npz") as f:
        np.testing.assert_allclose(
            f["mueller_um2_per_sr"], np.mean(matrices, axis=0), atol=2e-16, rtol=1e-12
        )
    ldr = (np.mean(matrices, axis=0)[-1, 0, 0] - np.mean(matrices, axis=0)[-1, 1, 1]) / (
        np.mean(matrices, axis=0)[-1, 0, 0] + np.mean(matrices, axis=0)[-1, 1, 1]
    )
    assert abs(avg["ldr"] - ldr) < 1.0e-12


def test_compare_weak_angles_and_intensity_peak(tmp_path, capsys):
    from scripts.validate_beams import metrics

    ref = np.zeros((3, 4, 4))
    ref[:, 0, 0] = [1000, 10, 0.01]
    trial = ref.copy()
    trial[2, 1, 0] = -0.0003
    trial[0, 3, 2] = 0.1
    for name, m in (("x", trial), ("r", ref)):
        d = tmp_path / name
        d.mkdir()
        np.savez(
            d / "mueller.npz",
            theta_deg=[0, 80, 149.4],
            mueller_um2_per_sr=m,
            jones_um=np.ones((3, 2, 2), complex),
        )
    a, b = tmp_path / "x", tmp_path / "r"
    call("compare", a, b)
    result = json.loads(capsys.readouterr().out)
    check = metrics(a, b)
    assert result["element"] == check["element"] == "M21"
    assert result["theta_deg"] == check["theta_deg"] == 149.4
    assert result["max_percent"] == check["percent"] == pytest.approx(3.0)
    assert result["percent_of_peak"] == check["percent_of_peak"] == pytest.approx(0.01)
    assert result["reference_m11_at_max"] == check["m11"] == 0.01
    assert result["reference_m11_peak"] == check["m11_peak"] == 1000.0
    fail("compare", a, b, "--per-shape")


def test_compare_nested_angles_without_interpolation(tmp_path, capsys):
    a, b = tmp_path / "coarse.npz", tmp_path / "fine.npz"
    t = np.linspace(0.0, 180.0, 1801)
    ref = np.zeros((len(t), 4, 4))
    ref[:, 0, 0] = 100 + t
    ref[1, 0, 0] = 1e6  # Outside the matched subset, even for the peak metric.
    trial = ref[::10].copy()
    trial[90, 3, 2] = 1.9
    np.savez(a, theta_deg=t[::10], mueller_um2_per_sr=trial)
    t[900] += 1e-12
    np.savez(b, theta_deg=t[::-1], mueller_um2_per_sr=ref[::-1])
    fail("compare", a, b)
    call("compare", a, b, "--match-angles")
    result = json.loads(capsys.readouterr().out)
    assert (result["compared_angles"], result["reference_angles"]) == (181, 1801)
    assert not result["interpolated"] and result["reference_m11_peak"] == 280
    assert result["max_percent"] == pytest.approx(1.0)
    assert (result["element"], result["theta_deg"]) == ("M43", 90)
    for invalid in (90.001, 91.0, np.nan):
        t[900] = invalid
        np.savez(b, theta_deg=t, mueller_um2_per_sr=ref)
        fail("compare", a, b, "--match-angles")
    t[900], t[901] = 90, 90
    np.savez(b, theta_deg=t, mueller_um2_per_sr=ref)
    fail("compare", a, b, "--match-angles")


def test_ensemble_before_shape_cancellation(tmp_path, capsys):
    a, b = tmp_path / "coarse", tmp_path / "fine"
    common = [
        "ensemble",
        "--shapes",
        "sphere",
        "prism",
        "--ka",
        0.9,
        "--ref",
        0,
        "--angles",
        0,
        60,
        180,
        "-j",
        1,
        "--keep-members",
        "--fp64",
    ]
    for folder, degree in ((a, 0), (b, 1)):
        call(*common, "--degree", degree, "-o", folder)
    capsys.readouterr()
    call("compare", a, b, "--per-shape")
    result = json.loads(capsys.readouterr().out)

    def fields(folder):
        return np.stack([bem_cli.load_angles(folder / "members" / f"{i:05d}")[1] for i in range(2)])

    x, y = fields(a), fields(b)
    normal = y.mean(0)[:, :1, :1]
    bound = 100 * np.mean(abs(x - y), axis=0) / normal
    direct = 100 * abs(x.mean(0) - y.mean(0)) / normal
    assert result["members"] == 2 and result["absolute_before_mean"]
    assert result["max_percent"] == pytest.approx(bound.max())
    assert result["direct_mean_percent"] == pytest.approx(direct.max())
    np.testing.assert_allclose(result["per_element_percent"], bound.max(axis=0))
    # Equal, opposite changes must survive even when the ensemble mean stays unchanged.
    h = bem_cli.load_angles(b)[0]
    for i, sign in enumerate((1, -1)):
        m = y[i].copy()
        m[1, 2, 3] += sign * 0.02 * normal[1, 0, 0]
        np.savez(b / "members" / f"{i:05d}" / "mueller.npz", theta_deg=h, mueller_um2_per_sr=m)
    for i, m in enumerate(y):
        np.savez(a / "members" / f"{i:05d}" / "mueller.npz", theta_deg=h, mueller_um2_per_sr=m)
    np.savez(a / "mueller.npz", theta_deg=h, mueller_um2_per_sr=y.mean(0))
    call("compare", a, b, "--per-shape")
    change = json.loads(capsys.readouterr().out)
    assert change["max_percent"] == pytest.approx(2)
    assert change["direct_mean_percent"] == 0
    assert change["element"] == "M34" and change["theta_deg"] == 60
    # Reject an incomplete or incompatible set instead of silently averaging it.
    metadata = read(a)
    for key, value in (("loss", 0.01), ("members", 1)):
        (a / "summary.json").write_text(json.dumps({**metadata, key: value}))
        fail("compare", a, b, "--per-shape")
    (a / "summary.json").write_text(json.dumps(metadata))
    member = a / "members" / "00000"
    (member / "summary.json").write_text(json.dumps({**read(member), "shape": "other"}))
    fail("compare", a, b, "--per-shape")


def test_ensemble_empty_scatter_and_limit(tmp_path):
    out = tmp_path / "ens"
    cmd = [
        "ensemble",
        "--shapes",
        "sphere",
        "sphere",
        "--ref",
        0,
        "--index",
        1,
        "--ka",
        1,
        "--so3-threads",
        1,
        "-j",
        1,
        "--out",
        out,
    ]
    fail(*cmd, "--memory-gib", 0.01)
    assert not out.exists()
    call(*cmd)
    assert read(out)["csca"] == 0 and "ldr" not in read(out)
    with np.load(out / "mueller.npz") as v:
        assert not np.any(v["mueller_um2_per_sr"])


@pytest.mark.parametrize("shape", ["prism", "sphere"])
def test_project_batch_and_exact_fourier(tmp_path, shape):
    folder = tmp_path / "T"
    batch = tmp_path / "batch"
    table = tmp_path / "beams.dat"
    beams = [[0, 0, 0, 2], [52, 35, 22, 3], [90, 135, 0, 0], [180, 70, 25, 11]]
    np.savetxt(table, beams)
    extra = ["--ref", 0, "--degree", 1] if shape == "sphere" else ["--mmax", 11]
    call(
        "solve",
        "--task",
        "tmatrix",
        "--shape",
        shape,
        "--ka",
        1.3,
        "--L",
        11,
        "--fp64",
        *extra,
        "-j",
        2,
        "-o",
        folder,
    )
    call("project", folder, "--incident-file", table, "--keep-members", "-o", batch)
    r = read(batch)
    assert r["task"] == "weighted-average" and "ldr" not in r and r["radiation_samples"] == 23
    assert r["orientations"] == 4 and r["batches"] == 1
    agg = 0.0
    for i, (beta, phi, psi, weight) in enumerate(beams):
        dst = tmp_path / f"one{i}"
        call("project", folder, "--incident", beta, phi, "--roll", psi, "--direct-angles", "-o", dst)
        assert read(dst)["radiation_samples"] == 1801
        with (
            np.load(dst / "mueller.npz") as a,
            np.load(batch / "members" / f"{i:05d}" / "mueller.npz") as b,
        ):
            np.testing.assert_allclose(a["jones_um"], b["jones_um"], rtol=3e-10, atol=2e-13)
            agg = agg + weight / 16 * a["mueller_um2_per_sr"]
    with np.load(batch / "mueller.npz") as data:
        assert "jones_um" not in data
        np.testing.assert_allclose(data["mueller_um2_per_sr"], agg, rtol=1.0e-10, atol=1e-14)
    fail("project", folder, "--incident-file", table, "--roll", 0, "-o", tmp_path / "bad")
    for line in ("0 0 0 -1\n", "20 3\n", "0 0 0 0\n", "0 nan 0 1\n", "200 0 0\n"):
        table.write_text(line)
        fail("project", folder, "--incident-file", table, "-o", tmp_path / "bad")


@pytest.mark.parametrize("shape", ["sciice-column", "sphere"])
@pytest.mark.parametrize("matched", [False, True])
def test_direct_batch_reuses_lu_and_preserves_every_complex_field(shape, matched, tmp_path, capsys):
    beams = np.array([[0, 0, 20, 2], [52, 35, 22, 3], [90, 135, 0, 0], [180, 70, 25, 11]])
    table = tmp_path / "input.txt"
    np.savetxt(table, beams)
    dst = tmp_path / "batch"
    indexes = ["--index", 1] if matched else []
    common = [
        "--shape",
        shape,
        "--ka",
        1.25,
        "--task",
        "fixed",
        "--fp64",
        "--angles",
        0,
        1.2,
        73,
        110,
        179,
        180,
        "-j",
        2,
        *indexes,
    ]
    if shape == "sphere":
        common.extend(["--ref", 0, "--degree", 1])
        if not matched:
            common.extend(["--index", "1.5+0.01i"])
    code = [*common, "--incident-file", table, "--keep-members", "-o", dst]
    call("plan", *code)
    plan = json.loads(capsys.readouterr().out)
    assert plan["task"] == "weighted-average" and plan["rays"] == len(beams)
    assert plan["resources"]["temporary_jones_gib"] == 4 * 6 * 64 / 2**30
    assert not dst.exists()
    call("solve", *code)
    report = read(dst)
    assert (
        "ldr" not in report
        and report["keep_members"]
        and report["weights"] == pytest.approx(beams[:, 3] / 16)
    )
    assert report["incidents_deg"] == beams[:, :3].tolist()
    with np.load(dst / "mueller.npz") as mean:
        assert "jones_um" not in mean
        m = mean["mueller_um2_per_sr"]
        expected = np.zeros_like(m)
    for i, (beta, phi, psi, weight) in enumerate(beams):
        single = tmp_path / f"one{i}"
        call("solve", *common, "--incident", beta, phi, "--roll", psi, "-o", single)
        member = dst / "members" / f"{i:05d}"
        assert read(member)["weight"] == pytest.approx(weight / 16)
        with np.load(single / "mueller.npz") as ref, np.load(member / "mueller.npz") as part:
            expected += weight / 16 * ref["mueller_um2_per_sr"]
            for key in ("mueller_um2_per_sr", "jones_um"):
                np.testing.assert_allclose(part[key], ref[key], atol=1e-14, rtol=1e-11)
    np.testing.assert_allclose(m, expected, atol=1.0e-14, rtol=1.0e-11)
    other = tmp_path / "aggregate"
    call("solve", *common, "--incident-file", table, "-o", other)
    assert not (other / "members").exists() and not list(other.rglob("*.bin"))
    with np.load(other / "mueller.npz") as aggr:
        np.testing.assert_allclose(aggr["mueller_um2_per_sr"], m, atol=1e-14, rtol=1e-11)
    one = tmp_path / "one_line"
    np.savetxt(table, beams[:1, :3])
    call("solve", *common, "--incident-file", table, "--keep-members", "-o", one)
    assert read(one)["task"] == "fixed"
    with np.load(one / "mueller.npz") as p, np.load(one / "members" / "00000" / "mueller.npz") as q:
        np.testing.assert_array_equal(p["jones_um"], q["jones_um"])


def test_wrong_batch_flags_are_rejected(tmp_path):
    table = tmp_path / "input.txt"
    common = ["plan", "--ka", 1.5, "--task", "fixed", "--incident-file", table]
    np.savetxt(table, [[25, 10, 12]])
    fail(*common, "--incident", 25, 35)
    fail(*common, "--roll", 25)
    fail("plan", "--ka", 1.5, "--keep-members")
    fail("plan", "--ka", 1.5, "--incident-file", table)
    for item in (
        [0, 40],
        [0, 20, 45, 0],
        [0, 20, 45, -1],
        [190, 2, 3],
        [23, np.inf, 1],
        [25, 0, 50, np.nan],
    ):
        np.savetxt(table, [item])
        fail(*common)


def test_tensor_lu_cli(capsys):
    opts = ("--ka", 5.23, "--device", "cuda", "--L", 36, "--tensor-lu")
    call("plan", "--shape", "greek", *opts)
    r = json.loads(capsys.readouterr().out)
    assert r["tensor_lu_requested"] and r["gpu_waves"]
    call("ensemble", "--plan", "--shapes", "greek", "sphere", *opts)
    cases = json.loads(capsys.readouterr().out)["resources"]["cases"]
    assert all(c["tensor_lu_requested"] for c in cases)
    fail("plan", "--shape", "prism", *opts)
    for extra in [("--fp64",), ("--check", 8), ("--no-gpu-weights",), ("--device", "cpu")]:
        fail("plan", "--shape", "greek", *opts, *extra)


def test_stream_and_krylov_cli(capsys):
    opts = ("--shape", "sphere", "--ka", 4.0, "--device", "cuda", "--density", 0.6)
    call("plan", *opts, "--L", 10, "--tensor-lu", "--stream-lu", "--gpu-arrays-gib", 0.26)
    r = json.loads(capsys.readouterr().out)
    assert r["tensor_lu_requested"] and r["resources"]["stream_blocks"] > 2
    call("plan", *opts, "--L", 10, "--stream-lu", "--lu-vram-gib", 0, "--gpu-arrays-gib", 0.26)
    assert json.loads(capsys.readouterr().out)["resources"]["stream_rhs_cache_bytes"] == 0
    fail("plan", *opts, "--L", 10, "--stream-lu", "--lu-gemm", "3m")
    fail("plan", *opts, "--lu-vram-gib", 1)
    call("plan", *opts, "--task", "fixed", "--krylov", "--gmres-recycle", 3)
    assert json.loads(capsys.readouterr().out)["gmres_recycle"] == 3
    call("plan", *opts, "--task", "fixed", "--krylov", "--gmres-check-period", 4)
    assert json.loads(capsys.readouterr().out)["gmres_check_period"] == 4
    fail("plan", *opts, "--task", "fixed", "--gmres-check-period", 4)
    call("plan", *opts, "--task", "fixed", "--krylov", "--gmres-block", 32)
    assert json.loads(capsys.readouterr().out)["gmres_block"] == 32
    fail("plan", *opts, "--task", "fixed", "--krylov", "--gmres-block", 1025)
    fft = (*opts, "--task", "fixed", "--krylov")
    for mode in ("--pfft", "--pfft-bricks"):
        call("plan", *fft, mode, "--pfft-batch", 2)
        double = json.loads(capsys.readouterr().out)["resources"]["pfft_gpu_gib"]
        call("plan", *fft, mode, "--pfft-batch", 1)
        assert json.loads(capsys.readouterr().out)["resources"]["pfft_gpu_gib"] < double
    call("plan", *fft, "--pfft", "--pfft-backend", "auto")
    assert json.loads(capsys.readouterr().out)["pfft_backend"] == "auto"
    fail("plan", *fft, "--pfft-bricks", "--pfft-backend", "auto")
    fail("plan", *fft, "--pfft-batch", 1)
    call("plan", *opts, "--task", "fixed", "--krylov", "--gmres-restart", 42, "--gpu-arrays-gib", 1.0)
    r = json.loads(capsys.readouterr().out)
    assert r["krylov"] and r["gmres_restart"] == 42 and r["resources"]["gmres_near_pairs"] > 0
    call("plan", *opts, "--L", 10, "--stream-lu", "--stream-bits", 22, "--gpu-arrays-gib", 0.26)
    assert json.loads(capsys.readouterr().out)["stream_bits"] == 22
    call("plan", *opts, "--task", "fixed", "--krylov", "--max-patch-edge", 1.5)
    split = json.loads(capsys.readouterr().out)
    assert split["max_patch_edge"] == 1.5 and split["surface_patches"] > r["surface_patches"]
    fail("plan", *opts, "--stream-bits", 22)
    fail("plan", *opts, "--task", "fixed", "--stream-lu")
    fail("plan", *opts, "--krylov")
    call("plan", *opts, "--task", "fixed", "--krylov", "--gmres-window-mib", 32)
    assert json.loads(capsys.readouterr().out)["gmres_window_mib"] == 32
    fail("plan", *opts, "--task", "fixed", "--gmres-window-mib", 12)
    fail("plan", *opts, "--task", "fixed", "--krylov", "--gmres-window-mib", 0)
    fail("plan", *opts, "--task", "fixed", "--gmres-limit", 23)
    fail("plan", *opts, "--task", "fixed", "--krylov", "--fp64")


@pytest.mark.parametrize("beta", [0., 180.])
def test_incident_pole_exact_order_one(beta):
    from scripts.project import Harmonics, frame

    waves = Harmonics(37)
    d, a, b = frame([beta, 115., 47.])
    src = waves.incident(d, a, b)
    live = np.repeat(abs(waves.m) == 1, 2)
    assert np.all(src[~live] == 0) and np.count_nonzero(live) == 4 * waves.order
    # Compare both polarization bases to the one-sided spherical-harmonic limit.
    edge = 1.e-7 if beta == 0 else 180. - 1.e-7
    nearby = waves.incident(*frame([edge, 115., 47.]))
    assert np.linalg.norm(nearby[~live]) > 0
    np.testing.assert_allclose(src[live], nearby[live], rtol=2.e-12, atol=3.e-12)


@pytest.mark.parametrize("live", [[], [0, 3, 10], list(range(11))])
def test_apply_mapped_columns_once(tmp_path, live):
    from scripts.project import apply_columns

    rng = np.random.default_rng(42)
    a = rng.normal(size=(11, 11, 2)).view("complex128")[..., 0]
    b = rng.normal(size=(11, 6, 2)).view("complex128")[..., 0]
    b[np.setdiff1d(np.arange(11), live)] = 0
    file = tmp_path / "sector"
    file.write_bytes(b"abc" + a.tobytes(order="F"))
    table = np.memmap(file, dtype="<c16", mode="r", offset=3, shape=a.shape, order="F")
    for width in (1, 3, 64):
        result = apply_columns(table, b, slab_bytes=width * 11 * 16)
        np.testing.assert_allclose(result, a @ b, rtol=2e-14, atol=2e-14)


def test_apply_columns_recycles_slabs_and_has_serial_fallback(tmp_path, monkeypatch):
    import os
    from scripts.project import apply_columns

    rng = np.random.default_rng(128)
    a = rng.normal(size=(177, 177, 2)).view("complex128")[..., 0]
    b = rng.normal(size=(177, 4, 2)).view("complex128")[..., 0]
    file = tmp_path / "fortran"
    file.write_bytes(b"header" + a.tobytes(order="F"))
    table = np.memmap(file, dtype="<c16", mode="r", offset=6, shape=a.shape, order="F")
    slab = 177 * 2 * 16
    parallel = apply_columns(table, b, slab_bytes=slab)
    monkeypatch.delattr(os, "preadv", raising=False)
    serial = apply_columns(table, b, slab_bytes=slab)
    np.testing.assert_allclose(parallel, a @ b, rtol=2.e-13, atol=2.e-13)
    np.testing.assert_array_equal(serial, parallel)


@pytest.mark.parametrize("extra", [
    "--device cpu", "--task tmatrix", "--task analytic-average", "--fp64",
    "--gmres-block 0 --gmres-pair opposite", "--gmres-block -1 --gmres-pair mirror",
    "--gmres-restart 8 --gmres-recycle 9", "--gmres-rtol 1", "--gmres-limit 0",
    "--gmres-sectors off --gmres-restart 8 --gmres-recycle 5",
    "--gmres-check-period 0", "--gmres-coarse -1", "--gmres-block 1025",
    "--gmres-check-kernel orbit", "--pfft --gmres-sectors off --gmres-check-kernel orbit",
    "--pfft --gmres-check-kernel wrong",
    "--gmres-sectors off --gmres-recycle 1 --gmres-check-period 2",
    "--pfft-step 1.8", "--pfft --pfft-step 3", "--pfft --pfft-width 9", "--pfft-backend cufft",
    "--pfft-batch 1", "--pfft --pfft-batch 3",
    "--pfft --pfft-radius 5", "--pfft-bricks", "--pfft --pfft-d6h lists",
    "--gmres-panels compact", "--gmres-panels tensor",
    "--gmres-panels compact-tensor",
    "--mlfma", "--no-gpu-weights", "--block-lu", "--economy", "--near 0.1",
])
def test_bad_native_gmres_options(extra):
    fail("plan", "--device", "cuda", "--task", "fixed", "--ka", 10, "--krylov", *extra.split())


def test_gmres_column_flags_do_not_change_other_backends():
    fail("plan", "--ka", 10, "--task", "fixed", "--device", "cuda", "--gmres-block", 64)
    fail("plan", "--ka", 10, "--task", "fixed", "--device", "cuda",
         "--method", "facets", "--krylov", "--gmres-sectors", "on")


def test_schur_region_cli(capsys):
    opts = ("--shape", "prism", "--method", "facets", "--ka", 21., "--device", "cuda",
            "--task", "fixed", "--krylov", "--density", .47, "--mlfma-tuned",
            "--gmres-block", 320, "--gmres-join-angle", .1)
    call("plan", *opts, "--gmres-schur")
    report = json.loads(capsys.readouterr().out)
    assert report["gmres_join_angle"] == .1
    assert report["resources"]["gmres_region_count"] == 8
    fail("plan", *opts)
