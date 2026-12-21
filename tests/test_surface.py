"""Regression and physics tests for the hexagonal-column solver.

Run with make check. No network, external IITM checkout, or GPU is required.
"""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pytest

from scripts import blocks
from scripts.audit_surface import verify
from scripts.cases import ASPECT, THETA, ROW, COL
from scripts.mean_surface import mean, error
from scripts.quadrature import interpolate

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "build/prism"


@pytest.fixture
def tmp_path():
    # Do not keep binary T matrices in pytest's retained directories.
    with tempfile.TemporaryDirectory(prefix="prism-test-") as work:
        yield Path(work)


def cli(folder, *options, fail=False):
    cmd = [sys.executable, str(ROOT / "prism"), "--out", str(folder), "-j", "2", *map(str, options)]
    p = subprocess.run(
        cmd,
        cwd=ROOT,
        capture_output=True,
        text=True,
        env=dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"),
    )
    assert (p.returncode != 0) == fail, (p.stdout, p.stderr)
    return p


def read(folder, name):
    return json.loads((folder / (name + ".json")).read_text())


def test_plan_and_budget(tmp_path):
    result = cli(tmp_path / "skip", "--ka", 80, "--plan")
    plan = json.loads(result.stdout)
    assert plan["points"] == 23448 and plan["unknowns"] == 93792
    assert (plan["largest_block"], plan["order"], plan["max_m"]) == (7816, 119, 76)
    assert plan["near_bytes"] == 145190544
    assert plan["angular_bytes"] > 1.0e9 and abs(plan["area_error"]) < 2.0e-6
    assert not (tmp_path / "skip").exists()
    msg = cli(tmp_path / "tiny", "--ka", 80, "--memory-gib", 0.2, fail=True)
    assert "budget" in msg.stderr and not (tmp_path / "tiny").exists()


@pytest.mark.parametrize(
    "bad",
    [
        ["--ka", 0],
        ["--ka", 1, "--index", "nan"],
        ["--ka", 80, "--lmax", 10, "--mmax", 11],
        ["--ka", 1, "--batch", 0],
        ["--ka", 10, "--check-assembly"],
        ["--ka", 80, "--near", -1],
        ["--ka", 5, "--residual-sites", -1],
        ["--ka", 5, "--residual-limit", 1e-4],
        ["--ka", 5, "--weight-storage", "resident"],
        ["--ka", 5, "--weight-storage", "grouped"],
        ["--ka", 5, "--pinned-transfer"],
    ],
)
def test_bad_input(tmp_path, bad):
    cli(tmp_path / "x", *bad, fail=True)


def test_no_contrast(tmp_path):
    folder = tmp_path / "uniform"
    cli(folder, "--ka", 4, "--index", 1, "--discard-t")
    a = read(folder, "summary")
    assert a["csca"] == a["cext"] == 0.0
    assert a["balance"] is None and a["ldr_180"] is None
    assert not list(folder.glob("s*p*.bin"))
    assert not np.any(np.load(folder / "mueller.npz")["matrix"])
    assert "new or empty" in cli(folder, "--ka", 4, fail=True).stderr


def test_phase_residual_and_limit(tmp_path):
    a, b, rejected = (tmp_path / d for d in ("all", "partial", "rejected"))
    opts = ["--ka", 8, "--discard-t", "--fp64", "--engine", "gauss", "--residual-sites"]
    cli(a, *opts, "all", "--residual-limit", 1e-11)
    stats = read(a, "residual")
    assert stats["sites"] == stats["total_sites"] == 42
    assert stats["codes"] == 2 and len(stats["systems"]) == 12
    values = np.array([s["relative"] for s in stats["systems"]])
    assert values.shape == (12, 2) and np.all(values > 0)
    assert values.max() == stats["max_relative"] < 1e-11
    assert read(a, "summary")["residual_passed"]
    cli(b, *opts, 7, "--reference", a / "mueller.csv")
    assert read(b, "summary")["difference"]["max_over_m11"] < 2e-7
    assert read(b, "residual")["sites"] == 7
    message = cli(rejected, *opts, 7, "--residual-limit", 1e-22, fail=True)
    assert "residual exceeds" in message.stderr
    assert not read(rejected, "summary")["residual_passed"]
    assert not list(rejected.glob("s?p?.bin*"))


def test_interpolate():
    m = 28
    theta = np.linspace(0, 180, m + 1)
    x = np.deg2rad(theta)
    y = np.array([np.cos(m * x), np.cos(5 * x), np.ones(m + 1)])
    np.testing.assert_allclose(interpolate(y, theta), y.T, atol=2.0e-14)
    np.testing.assert_allclose(interpolate(y, THETA)[:, 0], np.cos(np.deg2rad(THETA) * m), atol=5.0e-13)


@pytest.mark.parametrize("raw,limit,aspect", [(False, 14, ASPECT), (True, 19, 0.8)])
def test_random_orientation(tmp_path, raw, limit, aspect):
    folder = tmp_path / "prism"
    cli(
        folder,
        "--ka",
        8,
        "--preset",
        "fine",
        "--engine",
        "gauss",
        "--fp64",
        "--lmax",
        19,
        "--mmax",
        limit,
        "--batch",
        3,
        "--aspect",
        aspect,
        *(["--raw", "--low-memory"] if raw else []),
    )
    a = read(folder, "summary")
    assert abs(a["integral_rel"]) < 3.0e-6
    assert a["engine"] == "gauss"
    u = np.load(folder / "mueller.npz")["matrix"]
    assert u.shape == (1801, 4, 4)
    assert np.all(u[:, 0, 0] > 0)
    assert np.all(abs(u) <= 1.00001 * u[:, :1, :1])
    v, check = mean(folder, threads=2, skip_zeros=False)
    reference = np.load(folder / "mueller.npz")["matrix"]
    # Compare all 16 entries even when discretization breaks reciprocity.
    assert error(u[:, ROW, COL], v)["max_over_m11"] < 4.0e-6
    assert np.max(abs(u - reference) / reference[:, :1, :1]) < 4.0e-6
    for field in ("csca", "cext", "column_defect"):
        assert a[field] == pytest.approx(check[field], rel=3.0e-10, abs=1.0e-13)
    for s in range(4):
        for h in range(2):
            c, ell, mm, t = blocks.load(folder / f"s{s}p{h}.bin")
            assert c == (8.0, complex(1.3116), aspect, s, h)
            assert np.all(np.remainder(mm, 6) == s)
            assert not np.any(t[:, np.abs(mm) > limit])
            if not raw:
                sign = 1 - 2 * (ell % 2)
                np.testing.assert_allclose(t, t.T * sign * sign[:, None], atol=1.0e-15)


def test_direct_fields_and_reference(tmp_path):
    folder = tmp_path / "probes"
    cli(folder, "--ka", 8, "--preset", "fine", "--probes", 4)
    report = verify(folder, targets=12, angles=48, mode_check=4)
    for part in ("inside_e", "inside_h", "outside_e", "outside_h"):
        assert report[part]["rms"] < 0.002
    assert report["null_amplitude_rel"] < 0.002
    assert report["t_vs_currents_rel"] < 0.002
    a = read(folder, "summary")
    assert a["balance"] < 0.001
    v = np.load(ROOT / "results/iitm/k8/averages.npz")["L68"]
    calc = np.load(folder / "mueller.npz")["matrix"][:, ROW, COL]
    gap = error(calc, v)
    assert gap["max_over_m11"] < 0.0095 and abs(gap["ldr_rel"]) < 0.006


def test_direct_euler_sum_including_raw_polarization(tmp_path):
    from scripts.direct_so3 import direct_average

    folder = tmp_path / "direct"
    cli(
        folder,
        "--ka",
        2,
        "--aspect",
        0.8,
        "--raw",
        "--lmax",
        5,
        "--mmax",
        5,
        "--fp64",
        "--engine",
        "gauss",
    )
    idx = [0, 147, 870, 1537, 1800]
    exact = direct_average(folder, THETA[idx])
    result = np.load(folder / "mueller.npz")["matrix"][idx]
    assert np.max(abs(exact[:, 1, 0] - exact[:, 0, 1])) > 1.0e-10
    assert np.max(abs(exact - result) / exact[:, :1, :1]) < 3.0e-6


def test_plane_wave_backscatter(tmp_path):
    target = tmp_path / "target"
    cli(target, "--ka", 8, "--lmax", 30, "--mmax", 30, "--raw", "--discard-t")
    output = tmp_path / "direct.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.backscatter",
            "--ka",
            "8",
            "-j",
            "2",
            "--polar",
            "30",
            "--azimuth",
            "9",
            "--batch",
            "21",
            "--out",
            str(output),
            "--reference",
            str(target / "mueller.csv"),
        ],
        cwd=ROOT,
        check=True,
    )
    stats = json.loads(output.read_text())
    assert stats["directions"] == 270
    assert max(map(abs, stats["difference"].values())) < 3.0e-6


def test_polar_rings_and_block_average(tmp_path):
    from scripts.benchmark_direct import aggregate

    dest = tmp_path / "compare"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.benchmark_direct",
            str(dest),
            "--ka",
            "8",
            "--device",
            "cpu",
            "--threads",
            "2",
            "--repeat",
            "1",
        ],
        check=True,
        cwd=ROOT,
    )
    records = read(dest, "directions")
    all_paths = {r["name"]: r for r in aggregate(records)}
    assert all_paths["blocks"]["angles"] == 1801
    uniform, adaptive = all_paths["uniform"], all_paths["rings"]
    assert uniform["directions"] == 270
    assert adaptive["directions"] == 123
    assert adaptive["vs_uniform"] < 2e-6
    assert adaptive["max_over_m11"] < 3e-6
    assert not list(dest.rglob("s?p?.bin*"))


def test_adjoint_recovers_finite_mueller_change(tmp_path):
    from scripts.attribution import measure, read_table
    from scripts.direct_so3 import direct_average
    from scripts.blocks import compare

    left = tmp_path / "left"
    right = tmp_path / "right"
    for folder, step in ((left, 1.35), (right, 2.4)):
        cli(folder, "--ka", 3, "--step", step, "--lmax", 6, "--mmax", 6, "--raw")
    angles = [0.0, 43.1, 150.8, 180.0]
    result = measure(left, right, tmp_path / "out", 6, angles, threads=2, batch=3)
    target = direct_average(left, angles) - direct_average(right, angles)
    np.testing.assert_allclose(result["predicted"], target[:, [0, 1, 3], [0, 1, 3]], atol=2e-13)
    assert result["common_t_relative"] == pytest.approx(compare(left, right)["relative_frobenius"])
    # Test the sign of a partial contribution by swapping only sector 1,
    # parity 0, and recomputing the two exact averages.
    import shutil

    hybrid_a, hybrid_b = tmp_path / "a", tmp_path / "b"
    for base, other, output in ((left, right, hybrid_a), (right, left, hybrid_b)):
        shutil.copytree(base, output)
        shutil.copyfile(other / "s1p0.bin", output / "s1p0.bin")
    val = read_table(tmp_path / "out/attribution.csv")["sector"][2]
    contribution = (target - direct_average(hybrid_a, angles) + direct_average(hybrid_b, angles)) / 2
    np.testing.assert_allclose(
        [val[f"M44_{i}"] for i in range(len(angles))], contribution[:, 3, 3], atol=2e-13
    )


def test_angular_benchmark_tables():
    from scripts import report

    metadata, curves = report.read()
    for row in report.postprocessing():
        k = row["ka"]
        complete = row["contract"] == row["L"]
        left = f"gauss_full{k}" if complete else f"gauss_iitm{k}"
        right = f"large_iitm{k}" if complete else f"iitm{k}"
        observed = report.difference(metadata, curves, left, right)["max_over_m11"]
        assert observed <= row["max_over_m11"] < 5e-6
        assert row["pack_max_over_m11"] < 1e-6
        assert row["native_repeats"] == row["repeats"] == 3
        assert row["speedup"] == pytest.approx(row["iitm_average_s"] / row["device_wall_s"])


def test_angular_batches_and_scaling(tmp_path):
    first = tmp_path / "a"
    second = tmp_path / "b"
    cli(first, "--ka", 5, "--batch", 1)
    cli(
        second,
        "--ka",
        5,
        "--batch",
        6,
        "--low-memory",
        "--wavelength",
        1.064,
        "--reference",
        first / "mueller.csv",
        "--discard-t",
    )
    x = read(first, "summary")
    y = read(second, "summary")
    assert abs(y["ldr_180"] - x["ldr_180"]) < 5.0e-7
    assert y["csca"] == pytest.approx(4 * x["csca"], rel=1.0e-6)
    assert y["difference"]["max_over_m11"] == pytest.approx(3.0, abs=2.0e-5)
    assert not list(second.glob("s*p*.bin"))


def test_single_sector(tmp_path):
    folder = tmp_path / "one"
    opts = [
        str(BINARY),
        "--ka",
        "4",
        "--lmax",
        "12",
        "--mmax",
        "9",
        "--threads",
        "1",
        "--block",
        "2",
        "--out",
        str(folder),
    ]
    subprocess.run(opts, check=True)
    assert [p.name for p in folder.glob("s*p*.bin")] == ["s1p0.bin"]
    c = blocks.compare(folder, folder, partial=True)
    assert c["relative_frobenius"] == 0 and c["count"] == 1
    with pytest.raises(ValueError):
        mean(folder)
    assert subprocess.run([*opts, "--angular-batch", "4"]).returncode != 0


def test_cleanup_after_validation_or_error(tmp_path):
    result = tmp_path / "checked"
    cli(result, "--ka", 4, "--discard-t", "--audit", "--probes", 2)
    assert read(result, "audit")["incidences"] == 2
    assert (result / "mueller.csv").is_file() and not list(result.glob("s?p?.bin*"))
    assert not (result / "traces.bin").exists()
    failed = tmp_path / "failed"
    cli(
        failed,
        "--ka",
        4,
        "--discard-t",
        "--engine",
        "mstm",
        "--reference",
        tmp_path / "missing.csv",
        fail=True,
    )
    assert (failed / "surface.json").is_file() and not list(failed.glob("*.bin*"))


def test_sector_prefix(tmp_path):
    from scripts.convergence import prefix

    root = tmp_path / "all"
    cli(root, "--ka", 4, "--lmax", 14, "--mmax", 14)
    clipped = tmp_path / "clipped"
    cli(clipped, "--ka", 4, "--lmax", 10, "--mmax", 10)
    short = tmp_path / "tmp.bin"
    for k in range(8):
        name = f"s{k // 2}p{k % 2}.bin"
        prefix(root / name, short, 10)
        desc, ll, mm, table = blocks.load(short)
        _, _, _, original = blocks.load(root / name)
        assert max(ll) == 10 and desc[3:] == (k // 2, k % 2)
        np.testing.assert_array_equal(table, original[: len(ll), : len(ll)])
        assert blocks.block_error(short, clipped / name)["common_error"] < 3.0e-6


@pytest.mark.parametrize("width", [1, 3, 7, 10])
def test_azimuth_groups(tmp_path, width):
    full, split = tmp_path / "all", tmp_path / "sliced"
    opts = ("--ka", 8, "--raw", "--discard-t", "--lmax", 20, "--mmax", 17)
    cli(full, *opts)
    cli(split, *opts, "--azimuth-batch", width, "--reference", full / "mueller.csv")
    assert read(split, "surface")["azimuth_batch"] == min(width, 6)
    assert read(split, "summary")["difference"]["max_over_m11"] < 1e-6
    a, b = [np.load(p / "mueller.npz")["matrix"] for p in (full, split)]
    assert np.max(abs(a - b) / a[:, :1, :1]) < 1.0e-6


def test_small_reports_match_raw_curves():
    import csv
    from scripts import report

    cases, curves = report.read()
    rows = report.differences(cases, curves)
    with (report.DIRECTORY / "differences.csv").open() as f:
        csv_rows = list(csv.DictReader(f))
    assert len(rows) == len(csv_rows)
    for result, saved in zip(rows, csv_rows):
        for k, v in result.items():
            if isinstance(v, str) or v is None:
                assert saved[k] == (v or "")
            else:
                assert float(saved[k]) == pytest.approx(v, rel=1.0e-10, abs=1.0e-13)
    # Regression on the published pilot angles, not the closest points of
    # the 0.1-degree grid. All results are in physical units.
    mbs = report.mbs()
    assert mbs["count"] == 65 and mbs["component"] == "M11" and mbs["theta_deg"] == 180
    assert mbs["max_over_m11"] == pytest.approx(0.31823250, rel=1.0e-6)
    with pytest.raises(ValueError):
        report.difference(cases, curves, "fast80", "fast100")
    assert report.timings()


def test_reduced_block_diagnostics():
    from scripts import report

    studies = read(report.DIRECTORY, "blocks")
    for group in studies.values():
        samples = group["blocks"]
        weight = np.array([b["norm_square"] * b["multiplicity"] for b in samples])
        value = np.array([b["full_error"] ** 2 for b in samples])
        assert all(r["tail"] <= r["full_error"] for r in samples)
        assert np.sqrt(np.dot(weight, value) / weight.sum()) == pytest.approx(
            group["relative_frobenius"], rel=1.0e-11
        )
        assert all(r["multiplicity"] == (2 if r["block"][1] in "12" else 1) for r in samples)
    assert len(studies["iitm80L320fine"]["blocks"]) == 8


def test_rejects_bad_gpu_and_batch_options(tmp_path):
    for options in [
        ("--gpu-tile", 100),
        ("--gpu-weights",),
        ("--pinned-transfer",),
        ("--weight-storage", "grouped"),
        ("--paired-assembly",),
        ("--azimuth-batch", 0),
        ("--azimuth-batch", 3, "--engine", "mstm"),
    ]:
        cli(tmp_path / "missing", "--ka", 8, *options, fail=True)
    assert not (tmp_path / "missing").exists()


def fixed(folder, *options, fail=False):
    cmd = [
        sys.executable,
        "-m",
        "scripts.fixed",
        "-j",
        "2",
        "--ka",
        "8",
        "--incident",
        "52",
        "35",
        "--roll",
        "22",
        "--angles",
        "0",
        "30",
        "134",
        "180",
        "--out",
        str(folder),
        *map(str, options),
    ]
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    assert (p.returncode != 0) == fail, (p.stdout, p.stderr)
    return p


def test_fixed_direction_jones_against_raw_multipoles(tmp_path):
    from scripts.direct_so3 import jones, mueller

    plane = tmp_path / "direct"
    fixed(plane, "--fp64")
    data = read(plane, "summary")
    rotation = np.array([*data["polarization"], data["incident"]]).T
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-14)
    assert np.linalg.det(rotation) == pytest.approx(1.0)
    assert not list(plane.glob("*.bin"))
    folder = tmp_path / "multipoles"
    cli(folder, "--ka", 8, "--lmax", 30, "--mmax", 30, "--fp64", "--raw", "--engine", "gauss")
    with np.load(plane / "fields.npz") as result:
        ref = np.array([jones(folder, rotation[None], t)[0] for t in result["theta_deg"]])
        np.testing.assert_allclose(result["jones"], ref, rtol=2e-10, atol=1e-10)
        np.testing.assert_allclose(result["mueller"], mueller(ref), rtol=2e-9, atol=1e-10)
        np.testing.assert_allclose(
            np.cross(result["basis"][:, 0], result["basis"][:, 1]), result["direction"], atol=1e-14
        )
        np.testing.assert_allclose(data["cext_um2"], 2 * data["wavelength"] * ref[0].diagonal().imag)
    assert np.loadtxt(plane / "mueller.csv", delimiter=",", skiprows=1).shape == (4, 17)
    fixed(plane, fail=True)


def test_fixed_near_field_without_contrast(tmp_path):
    from scripts.fixed import support

    points = tmp_path / "targets.csv"
    points.write_text("0,0,0\n1,2,3\n")
    plane = tmp_path / "direct"
    fixed(plane, "--fp64", "--index", 1, "--step", 0.9, "--points", points)
    info = read(plane, "summary")
    d = np.array(info["incident"])
    e = np.array(info["polarization"])
    with np.load(plane / "fields.npz") as result:
        np.testing.assert_array_equal(result["inside"], [True, False])
        phase = np.exp(2j * np.pi * (result["xyz_um"] @ d) / info["wavelength"])[:, None, None]
        np.testing.assert_allclose(result["E"], phase * e.T, atol=4e-6)
        np.testing.assert_allclose(result["h"], phase * np.cross(d, e).T, atol=4e-6)
        assert np.max(abs(result["jones"])) < 2e-6
        assert np.max(result["null_E"]) < 5e-6
    width = 8 * (8 * np.pi / (3 * np.sqrt(3) * ASPECT)) ** (1 / 3)
    on = width * np.array([[0, -0.5, 0], [1 / np.sqrt(3), 0, 0], [0, 0, ASPECT / 2]])
    np.testing.assert_allclose(support(on, 8, ASPECT), 0.0, atol=1e-12)
    np.savetxt(points, on * info["wavelength"] / (2 * np.pi), delimiter=",")
    assert "interface" in fixed(tmp_path / "bad", "--points", points, fail=True).stderr
    assert not (tmp_path / "bad").exists()


def test_reaverage_preserves_source_and_accepts_iitm_prefix(tmp_path):
    import hashlib
    from scripts.average_t import process

    full = tmp_path / "long"
    short = tmp_path / "short"
    cli(full, "--ka", 5, "--lmax", 20, "--mmax", 20)
    cli(short, "--ka", 5, "--lmax", 12, "--mmax", 9)
    first = process(full, tmp_path / "control", reference=full / "mueller.csv")
    assert first["difference"]["max_over_m11"] < 1e-7
    assert first["csca"] == pytest.approx(read(full, "summary")["csca"], rel=2e-13)
    # Test the IITM file convention including the complex-index token.
    for block in full.glob("s?p?.bin"):
        header, payload = block.read_bytes().split(b"\n", 1)
        fields = header.split()
        fields[0] = b"IITMHEX6"
        fields[2] += b"+0i"
        block.write_bytes(b" ".join(fields) + b"\n" + payload)
    before = {p.name: hashlib.sha256(p.read_bytes()).digest() for p in full.iterdir()}
    cropped = process(
        full, tmp_path / "cropped", contract=12, mmax=9, groups=2, reference=short / "mueller.csv"
    )
    assert cropped["difference"]["max_over_m11"] < 1e-6
    assert cropped["source_format"] == "IITMHEX6"
    assert cropped["integral_rel"] == pytest.approx(0, abs=1e-6)
    assert before == {p.name: hashlib.sha256(p.read_bytes()).digest() for p in full.iterdir()}
    with pytest.raises(ValueError):
        process(full, tmp_path / "control")
    with pytest.raises(ValueError):
        process(full, tmp_path / "bad", contract=21)
    last = full / "s3p1.bin"
    last.write_bytes(last.read_bytes()[:-1])
    with pytest.raises(subprocess.CalledProcessError):
        process(full, tmp_path / "truncated")


@pytest.mark.parametrize("raw", [True, False])
def test_host_pack_and_size_law(tmp_path, raw):
    full, reduced = tmp_path / "full", tmp_path / "reduced"
    opts = ["--ka", 8, "--lmax", 20, "--mmax", 14]
    if raw:
        opts += ["--raw"]
    cli(full, *opts)
    cli(reduced, *opts, "--discard-t", "--reference", full / "mueller.csv")
    v = read(reduced, "surface")
    u = read(full, "surface")
    assert v["host_reduced"] and not u["host_reduced"]
    for key in ["csca", "cext", "raw_reciprocity", "raw_column", "column_defect"]:
        assert v[key] == pytest.approx(u[key], rel=1e-10, abs=1e-12)
    assert read(reduced, "summary")["difference"]["max_over_m11"] < 2e-6
    assert not list(reduced.glob("s?p?.bin*"))
    a = json.loads(cli(tmp_path / "ignored", "--plan", "--ka", 200).stdout)
    assert a["unknowns"] == 4 * a["points"] == 12 * a["largest_block"]
    assert a["factor_rows"] == 44048
    assert a["lu_bytes"] == 8 * 44048**2
    high = json.loads(cli(tmp_path / "ignored", "--plan", "--ka", 300).stdout)
    assert high["order"] == 438 and high["so3_batch"] < 8
    cli(tmp_path / "ignored", "--ka", 80, "--schur", fail=True)


def test_capacity_and_block_sizes(tmp_path):
    from scripts.capacity import plan

    p = plan(80)
    assert p["n"] == 7816 and p["points"] == 23448
    assert p["q"] == 2106
    assert p["near_gib"] * 2**30 == 145190544 // 2
    assert p["two_quarters_gib"] * 2 == p["matrix_gib"]
    assert plan(80, fp64=True)["matrix_gib"] == 2 * p["matrix_gib"]
    assert plan(80, full_weights=True)["near_gib"] == 2 * p["near_gib"]
    assert plan(199)["direct_floor_gib"] < 14.53 < plan(200)["direct_floor_gib"]
    assert plan(240)["stream_floor_gib"] < 14.53 < plan(241)["stream_floor_gib"]
    assert plan(301)["block_floor_gib"] < 14.53
    assert plan(250)["block_ram_gib"] < 40 < plan(260)["block_ram_gib"]
    with pytest.raises(ValueError):
        plan(302)
    folder = tmp_path / "case"
    cli(folder, "--ka", 80, "--block-lu", fail=True)
    cli(folder, "--ka", 80, "--lu-scratch", tmp_path, fail=True)
    cli(folder, "--ka", 80, "--lu-cache-gib", 1, fail=True)
    assert not folder.exists()
    # Disk estimate is for the eight entire complex128 T blocks. Compare
    # directly with a small run, accounting for the two ASCII header lines.
    cli(folder, "--ka", 8)
    payload = 0
    for p in folder.glob("s?p?.bin"):
        with p.open("rb") as f:
            f.readline()
            f.readline()
            payload += p.stat().st_size - f.tell()
    assert payload == plan(8)["t_payload_gib"] * 2**30


def test_resource_tables_and_lu_regressions():
    import csv
    from scripts import report, resources

    data = resources.payload()
    assert len(data["grids"]["fast"]) >= 222
    report_rows = report.scaling()
    with (report.DIRECTORY / "scaling.csv").open() as stream:
        saved = list(csv.DictReader(stream))
    assert len(report_rows) == len(saved) >= 9
    for item, line in zip(report_rows, saved):
        assert item["case"] == line["case"]
        assert item["output_mib"] < 1
        assert item["optional_T_gib"] == pytest.approx(float(line["optional_T_gib"]))
        assert item["elapsed_s"] >= item["wall_s"] - 0.01
        assert abs(item["integral_rel"]) < 2e-6
        if data["grids"][item["preset"]][int(item["ka"]) - 80][1] == item["points"]:
            raw = data["grids"][item["preset"]][int(item["ka"]) - 80]
            p = dict(zip(data["fields"], raw))
            assert item["optional_T_gib"] == pytest.approx(p["t_payload_gib"], abs=6e-6)
    checks = read(report.DIRECTORY, "lu_checks")
    assert checks["high8"][-1]["spill_bytes"] > 0
    for series in checks.values():
        for row in series:
            assert len(row["block_errors"]) == 8
            tol = 2e-10 if row["bits"] == 64 else 2e-4
            assert row["t_error"] < tol and row["current_error"] < tol


def test_recorded_gpu_residuals_and_geometry():
    from scripts import report

    audit = read(report.DIRECTORY, "residuals")
    assert audit["cfast80"]["total_sites"] == audit["cfast80"]["sites"] == 977
    for run in audit.values():
        values = np.asarray([s["relative"] for s in run["systems"]])
        assert values.shape == (12, 2)
        assert np.all(np.isfinite(values)) and values.max() == run["max_relative"]
        assert values.max() < (1e-10 if run["params"]["bits"] == 64 else 2e-5)
    results = report.storage()
    assert len(results) >= 4
    for rec in results:
        assert rec["resident_uploads"] == 1 < rec["stream_uploads"]
        assert rec["resident_mib"] < rec["stream_mib"] and rec["repeats"] >= 3
        assert rec["max_over_m11"] < 2e-6


@pytest.mark.parametrize("n", [10, 13])
def test_time_reversal_identity_and_guard(n):
    from scripts.completion import replay

    rng = np.random.default_rng(42)
    q = np.linalg.qr(rng.normal(size=(n, n)))[0]
    s = (q * np.exp(1j * rng.normal(size=n))) @ q.T
    orders = rng.integers(1, 24, n)
    d = 1j**orders
    t = d[:, None] * ((s - np.eye(n)) / 2) * d.conj()
    cuts = [1e-12, 0.3, 0.8, 1.1]
    stats, out = replay(t, orders, cuts, cuts)
    assert stats["reversal_rel"] < 1e-13
    assert stats["guards"][0]["inputs"] == (n + 1) // 2
    assert stats["guards"][-1]["inputs"] == n
    for z in out.values():
        np.testing.assert_allclose(z, t, atol=1e-13)
    # An arbitrary reciprocal, lossy block violates the reversal premise.
    # With all directions rejected it must still be identical to direct T.
    stats, out = replay(0.9 * t, orders, cuts, cuts)
    assert stats["reversal_rel"] > 1e-4
    np.testing.assert_allclose(out[1.1], 0.9 * t, atol=1e-13)
    assert np.linalg.norm(out[0.3] - 0.9 * t) > 1e-4


def test_completion_mirror_basis_and_phase(tmp_path):
    from scripts.completion import expand, mirrored, replay, restrict

    raw, projected = tmp_path / "raw", tmp_path / "projected"
    cli(raw, "--ka", 8, "--raw", "--fp64", "--engine", "gauss")
    cli(projected, "--ka", 8, "--fp64", "--engine", "gauss")
    for p in raw.glob("s?p?.bin"):
        (_, _, _, s, h), ell, mm, t = blocks.load(p)
        actual = np.zeros(t.shape, complex)
        control = np.zeros(t.shape, complex)
        for _, ids, mapping in mirrored(ell, mm, s, h, 14):
            part = restrict(t, mapping)
            expand(actual, part, mapping)
            _, result = replay(part, ell[ids], [0.2], [0.2])
            expand(control, result[None], mapping)
        np.testing.assert_allclose(actual, t, atol=1e-13)
        np.testing.assert_allclose(control, blocks.load(projected / p.name)[-1], atol=1e-13)


def test_unitarity_probe_for_sector(tmp_path):
    from scripts.staged_sector import unitarity

    n = 4
    path = tmp_path / "s0p0.bin"
    # s=0 has four m=0 modes through l=4. Choose S=I+2T to
    # be skew-symmetric, complex and unitary, then add a small loss.
    m = np.array([[0, 1j], [-1j, 0]])
    s = np.kron(np.eye(2), m)
    for a in (1.0, 0.96):
        with path.open("wb") as stream:
            stream.write(b"IITMHEX3 4 1.3116 1.5 4 2 3 0 0 4\n2\n")
            np.array(((a * s - np.eye(n)) / 2).T, order="C").tofile(stream)
        result = unitarity(path)
        np.testing.assert_allclose(result["relative_to_incident"], 1 - a * a, atol=2e-15)


def test_accuracy_viewer_tables():
    from scripts import accuracy, report
    import base64

    viewer = accuracy.payload()
    assert len(viewer["pairs"]) >= 38
    cases, arrays = report.read()
    rows = read(report.DIRECTORY, "bem")["cases"]
    for row in rows:
        k = row["ka"]
        delta = report.difference(cases, arrays, f"prism{k}", f"bem{k}")
        assert delta["max_over_m11"] == pytest.approx(row["difference"]["max_over_m11"])
    for key, record in viewer["data"].items():
        values = np.frombuffer(base64.b64decode(record["values"]), dtype="<f8").reshape(-1, 6)
        if key in arrays:
            np.testing.assert_array_equal(values, arrays[key])
        else:
            assert key in ("sample80", "pilot80") and len(values) == 65
    for template in ("accuracy.html", "resources.html", "polarization.html"):
        content = (accuracy.DOC / template).read_text()
        assert "__DATA__" not in content and "<script src=" not in content


def test_polarization_controls_and_backscatter():
    from scripts import diagnose, polarization, report

    data = report.read()
    viewer = polarization.payload()
    for k in (80, 100):
        trial, ref = [data[1][name + str(k)] for name in ("fast", "iitm")]
        a = diagnose.backward(trial, ref)
        b = diagnose.backward(ref, trial)
        for key in ("m44_change", "contribution_m11", "contribution_ratio", "delta_ldr"):
            assert a[key] == pytest.approx(-b[key])
        assert a["contribution_ratio"] < a["m44_change"] < 0
        assert a["backscatter_identity"] < 1e-8
        r = viewer[f"modes{k}"]
        rows = r["groups"]["polarization"]
        assert sum(row[-1] for row in rows) == pytest.approx(1.0, abs=1e-11)
        assert rows[3][-1] > 0.59
        assert rows[3][2] < sum(row[2] for row in rows)
        assert r["closure"] < 3e-7
        assert [x for x in r["controls"] if x["change"] == "same_T_prefix"][0]["max_over_m11"] < 2e-6
    with pytest.raises(ValueError, match="identity"):
        bad = trial.copy()
        bad[-1, 5] *= 0.93
        diagnose.backward(bad, ref)


def test_ldr_extrapolation_is_held_out():
    from scripts.diagnose import ldr_prediction

    records = [
        dict(ka=20, nr=120, nt=256, contract=36, L=j, ldr_right=0.25 + 2.0 / j, ldr_left=0.19)
        for j in (40, 60, 80)
    ]
    (row,) = ldr_prediction(records)
    assert row["prediction_error"] == pytest.approx(0.0, abs=1e-13)
    assert row["conditional_limit"] == pytest.approx(0.25)
    records[2]["ldr_right"] += 0.02
    (changed,) = ldr_prediction(records)
    assert changed["LDR_predicted"] == row["LDR_predicted"]
    assert changed["prediction_error"] == pytest.approx(-0.02)
    records[2]["nt"] = 512
    assert not list(ldr_prediction(records))


def test_angular_windows_and_normalization():
    from scripts import diagnose, report

    intervals = [(0, 180), (0, 35), (35, 155), (155, 180)]
    x = np.cos(np.deg2rad(THETA))
    polynomials = np.array([x**j for j in range(10)]).T
    integrals = diagnose.integrate(polynomials, intervals)
    for (lo, hi), result in zip(intervals, integrals):
        x1, x2 = np.cos(np.deg2rad([lo, hi]))
        d = np.arange(1, 11)
        np.testing.assert_allclose(result, 2 * np.pi * (x1**d - x2**d) / d, atol=1e-14)
    cases, curves = report.read()
    for row in diagnose.order_series(cases, curves):
        if row["ka"] < 80:
            continue
        out = list(diagnose.angular_windows(cases, curves, row))
        assert sum(r["csca_ref_fraction"] for r in out[1:]) == pytest.approx(1.0, abs=1e-12)
        for field in ("trial", "reference"):
            key = "csca_trial" if field == "trial" else "csca_ref"
            assert out[0][key] == pytest.approx(cases[row[field]]["csca"], rel=3e-7)
        assert all(
            abs(r["mueller_l2"] - r["dense_vs_ref_l2"]) <= r["surface_refinement_l2"] + 1e-10
            for r in out
        )
