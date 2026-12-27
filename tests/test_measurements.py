"""Verify the shipped measurements without recalculating the large T matrices."""

import csv
import json
from pathlib import Path
from statistics import median

import numpy as np
import pytest

from scripts.report_orientations import row as orientation_row


RESULTS = Path(__file__).resolve().parents[1] / "results"


def rows(relative):
    with (RESULTS / relative).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_prism_discrepancies_follow_saved_angular_tables():
    with np.load(RESULTS / "surface/curves.npz") as f:
        probes = rows("surface/effects.csv")
        assert {int(r["ka"]) for r in probes} == {80, 100}
        for row in probes:
            a, b = f[row["trial"]], f[row["reference"]]
            assert a.shape == b.shape == (1801, 6)
            assert np.all(b[:, 0] > 0)
            error = abs(a - b) / b[:, :1]
            pos, k = np.unravel_index(error.argmax(), error.shape)
            assert f["elements"][k] == row["component"]
            assert f["theta_deg"][pos] == pytest.approx(float(row["theta_deg"]))
            assert error[pos, k] == pytest.approx(float(row["max_over_m11"]), rel=1e-10)
    for row in rows("surface/scaling.csv"):
        n = int(row["points"])
        assert int(row["unknowns"]) == 4 * n
        assert int(row["largest_block"]) * 12 == 4 * n
    for row in rows("surface/timings.csv"):
        expected = float(row["iitm_wall_s"]) / float(row["surface_wall_s"])
        assert float(row["speedup"]) == pytest.approx(expected)


def test_greek_tables_cover_all_entries_and_have_common_angles():
    with np.load(RESULTS / "greek/adda.npz") as reference, np.load(RESULTS / "greek/curves.npz") as f:
        theta = f["theta_deg"]
        np.testing.assert_array_equal(theta, reference["theta_deg"])
        assert (
            theta.shape == (187,) and theta[0] == 0 and theta[-1] == 180 and np.all(np.diff(theta) > 0)
        )
        adda = dict(zip(reference["ka"], reference["mueller_um2_per_sr"]))
        numbers = rows("greek/comparison.csv")
        other = rows("greek/iitm.csv")
        assert {float(r["ka"]) for r in numbers} == {1.1, 3.03, 5.23} == set(adda)
        by_label = {r["label"]: r for r in other}
        for row in numbers + other:
            y = f[row["label"]]
            x = float(row["ka"])
            assert y.shape == (len(theta), 4, 4) and (y[:, 0, 0] > 0).all() and np.isfinite(y).all()
            assert float(row["m11_back"]) == pytest.approx(y[-1, 0, 0])
            bases = {"adda": adda[x]}
            if "iitm_reference" in row:
                key = row["iitm_reference"]
                assert float(by_label[key]["ka"]) == x
                bases["iitm"] = f[key]
            for label, base in bases.items():
                abs_percent = 100 * abs(y - base) / base[:, :1, :1]
                pos, i, j = np.unravel_index(abs_percent.argmax(), abs_percent.shape)
                assert float(row[label + "_max_percent"]) == pytest.approx(abs_percent.max())
                assert row[label + "_element"] == f"M{i + 1}{j + 1}"
                assert float(row[label + "_angle_deg"]) == pytest.approx(theta[pos])
                assert float(row[label + "_m11_back_percent"]) == pytest.approx(
                    100 * (y[-1, 0, 0] / base[-1, 0, 0] - 1)
                )


def test_public_platform_timings_are_medians_of_matched_calls():
    record = json.loads((RESULTS / "benchmarks/platforms.json").read_text())
    table = rows("benchmarks/platforms.csv")
    assert len(record["runs"]) == 36 and len(table) == 12
    by_id = {r["label"]: r for r in record["runs"]}
    assert len(by_id) == len(record["runs"])
    guide = (RESULTS.parent / "docs/manual/MANUAL.md").read_text()
    for row in table:
        ka, task, device = int(row["ka"]), row["task"], row["device"]
        series = [by_id[f"k{ka}_{task}_{device}_8_{c}"] for c in (1, 2, 3)]
        assert all(r["reference"] == f"k{ka}_{task}_cpu_8_1" for r in series)
        assert all(r["angles"] == (1 if task == "back" else 1801) for r in series)
        for key in ("process_s", "wall_s"):
            assert float(row[key]) == pytest.approx(median(r[key] for r in series))
        peak = max(r["max_over_m11"] for r in series)
        assert float(row["max_over_m11"]) == pytest.approx(peak)
        assert peak < 0.001  # At most 0.1% of the CPU intensity for this dataset.
        if device == "cpu":
            gpu = next(
                r for r in table if r["device"] == "cuda" and int(r["ka"]) == ka and r["task"] == task
            )
            host_s, gpu_s = float(row["process_s"]), float(gpu["process_s"])
            name = {"fixed": "Одна ориентация", "t": "Среднее через T", "back": "Только назад"}[task]
            angles = "1" if task == "back" else "1 801"
            line = f"| {ka} | {name} | {angles} | {host_s:.2f} | {gpu_s:.2f} | {host_s / gpu_s:.2f} |"
            assert line.replace(".", ",") in guide


def test_greek_platform_timings_cover_the_same_solve():
    record = json.loads((RESULTS / "greek/platforms.json").read_text())
    table = rows("greek/platforms.csv")
    assert record["shape"] == "greek" and len(record["runs"]) == 12 and len(table) == 4
    for row in table:
        task, device = row["task"], row["device"]
        series = [r for r in record["runs"] if r["task"] == task and r["device"] == device]
        assert {r["cycle"] for r in series} == {1, 2, 3}
        for r in series:
            assert r["ka"] == 5.23 and r["bits"] == 32 and r["angles"] == 1801
            assert r["points"] == 4812 and r["threads"] == 8 and r["degree"] == 2
            assert r["reference"] == f"k5.23_{task}_cpu_8_1"
            assert r["gpu_weights"] == (device == "cuda")
            assert r["gpu_waves"] == (device == "cuda" and task == "t")
            assert r["residual_max"] < 1.0e-5
        assert float(row["process_s"]) == pytest.approx(median(r["process_s"] for r in series))
        assert float(row["max_over_m11"]) == pytest.approx(max(r["max_over_m11"] for r in series))
        assert float(row["max_over_m11"]) < 1.0e-3


@pytest.mark.parametrize(
    "folder,points,field",
    [("greek", [5.23], "solve_s"), ("benchmarks", [80.0, 100.0], "currents_s")],
)
def test_cpu_factorization_reports_use_published_reruns(folder, points, field):
    case = json.loads((RESULTS / folder / "platforms.json").read_text())
    fixed = {r["label"]: r for r in case["runs"] if r["device"] == "cpu" and r["task"] == "fixed"}
    data = rows(folder + "/cpu_factorization.csv")
    assert len(data) == len(fixed) == 3 * len(points)
    assert {r["label"] for r in data} == set(fixed)
    for ka in points:
        chosen = [r for r in data if float(r["ka"]) == ka]
        assert {int(r["cycle"]) for r in chosen} == {1, 2, 3}
        assert all(float(r["max_percent"]) < 0.006 for r in chosen)
        for r in chosen:
            trial = fixed[r["label"]]
            assert int(r["threads"]) == trial["threads"] == 8
            assert float(r["after_s"]) == pytest.approx(trial["process_s"])
            assert float(r["new_" + field]) == pytest.approx(trial[field])
            assert 0.0 < float(r["old_" + field]) <= float(r["before_s"])
        assert median(float(r["before_s"]) for r in chosen) > median(
            float(r["after_s"]) for r in chosen
        )


def test_fixed_column_krylov_measurements():
    timings = rows("benchmarks/d6h-fixed-krylov.csv")
    errors = rows("benchmarks/d6h-fixed-krylov-errors.csv")
    direct = {r["ka"]: r for r in rows("benchmarks/d6h-resources.csv") if r["task"] == "fixed"}
    cases = {(r["ka"], r["variant"]): r for r in timings}
    assert len(cases) == len(timings)
    assert {40, 60, 80, 90, 100, 120, 150, 175, 200, 250} <= {
        int(k) for k, variant in cases if variant == "default"}
    assert ("300", "compact-tensor") in cases and ("300", "compact") in cases
    assert len(errors) == 16 * sum(int(r["n"]) for r in timings)
    for (ka, variant), row in cases.items():
        if ka in direct:
            assert row["points"] == direct[ka]["points"]
            assert float(row["lu_wall_s"]) == float(direct[ka]["wall_s"])
        assert float(row["min_s"]) <= float(row["wall_s"]) <= float(row["max_s"])
        ratio = float(row["lu_wall_s"]) / float(row["wall_s"])
        assert float(row["speedup"]) == pytest.approx(ratio, abs=5.1e-6)
        assert 1 <= int(row["direct_checks"]) <= int(row["cycles"])
        assert 0 <= int(row["orbit_checks"]) < int(row["direct_checks"])
        assert float(row["initial_s"]) + float(row["operator_s"]) < float(row["trial_wall_s"])
        assert 0 < float(row["direct_s"]) <= float(row["operator_s"])
        assert 0 < float(row["local_s"]) <= float(row["operator_s"])
        assert int(row["pfft_batch"]) in (1, 2)
        assert 0 < float(row["gmres_residual"]) <= 3e-6
        assert int(row["check"]) == 128
        angles = [r for r in errors if (r["ka"], r["variant"]) == (ka, variant)]
        for i in range(int(row["n"])):
            part = [r for r in angles if int(r["trial"]) == i]
            assert {r["element"] for r in part} == {
                f"M{a}{b}" for a in range(1, 5) for b in range(1, 5)}
            assert all(0 <= float(r["theta_deg"]) <= 180 for r in part)
        peak = max(angles, key=lambda r: float(r["max_pct"]))
        assert row["trial_of_max"] == peak["trial"]
        assert row["element"] == peak["element"] and row["theta_deg"] == peak["theta_deg"]
        assert float(row["max_pct"]) == pytest.approx(float(peak["max_pct"]))
        back = next(r for r in angles if r["trial"] == peak["trial"] and r["element"] == "M11")
        assert float(row["m11_back_pct"]) == pytest.approx(float(back["back_pct"]))


def test_column_fp64_defects_include_all_physical_nodes():
    cases = rows("benchmarks/d6h-fixed-krylov-refine.csv")
    keys = {(int(c["ka"]), c["variant"]) for c in cases}
    assert len(keys) == len(cases)
    assert {(200, "lu"), (200, "default"), (300, "lu"), (300, "compact-tensor")} <= keys
    for r in cases:
        nodes = {200: 210696, 300: 463944}[int(r["ka"])]
        assert int(r["sites_before"]) == int(r["sites_after"]) == nodes
        assert 0 < float(r["fp64_after"]) < float(r["fp64_before"])
        assert int(r["correction_steps"]) > 0
        assert 0 < float(r["m11_back_pct"]) <= float(r["m11_max_pct"]) <= float(r["max_pct"])
        assert 0 < float(r["m12_at_102p3_pct"]) <= float(r["max_pct"])
        assert 0 <= float(r["theta_deg"]) <= 180


def test_column_grid_refinement_has_three_distinct_surfaces():
    cases = rows("benchmarks/d6h-fixed-krylov-grid.csv")
    grids = {"standard": 210696, "fine": 269376, "finer": 326544}
    assert len(cases) == 3
    assert {(c["grid"], c["reference"]) for c in cases} == {
        ("standard", "fine"), ("standard", "finer"), ("fine", "finer")}
    for c in cases:
        assert c["ka"] == "200"
        assert int(c["points"]) == grids[c["grid"]] < grids[c["reference"]] == int(c["ref_points"])
        assert 0 < float(c["median_pct"]) <= float(c["p95_pct"]) <= float(c["max_pct"])
        assert 0 <= float(c["m11_back_pct"]) <= float(c["m11_max_pct"]) <= float(c["max_pct"])
        assert 0 <= float(c["theta_deg"]) <= 180 and 0 <= float(c["under1_pct"]) <= 100
        assert 0 < max(float(c["residual"]), float(c["ref_residual"])) <= 3.e-6


def test_saved_orientation_benchmarks():
    compact = rows("benchmarks/orientations.csv")
    saved = {(float(r["ka"]), r["device"]): r for r in compact}
    files = sorted((RESULTS / "benchmarks").glob("orientation_*.json"))
    assert len(files) == len(saved) == len(compact)
    assert {(x, d) for x in (2, 8) for d in ("cuda", "cpu")} <= saved.keys()
    guide = (RESULTS.parent / "docs/manual/MANUAL.md").read_text()
    for path in files:
        record = json.loads(path.read_text())
        actual = orientation_row(record)
        published = saved[record["ka"], record["device"]]
        assert {k: "" if v is None else str(v) for k, v in actual.items()} == published
        count = actual["independent_break_even"]
        build, fixed, reuse = actual["save_and_average_s"], actual["fixed_s"], actual["reuse_s"]
        if count:
            assert build + count * reuse < count * fixed
            assert build + (count - 1) * reuse >= (count - 1) * fixed
        else:
            assert reuse >= fixed
        assert record["angles"] == 1801
        stats = record["summary"]
        shown = f"{record['ka']:g}" + ("*" if record["repeat"] == 1 else "")
        device = "CPU" if record["device"] == "cpu" else "CPU + GPU"
        line = (
            f"| {shown} | {device} | "
            + " | ".join(
                f"{stats[key]['process_s']:.3f}"
                for key in ("fixed", "numeric", "stream", "analytic", "reuse")
            )
            + " |"
        )
        assert line.replace(".", ",") in guide
        assert {"fixed", "reuse", "numeric", "stream", "analytic"} <= stats.keys()
        for stage, summary in stats.items():
            runs = [r for r in record["runs"] if r["stage"] == stage]
            assert len(runs) == (1 if stage == "full" else record["repeat"])
            for key in ("process_s", "wall_s"):
                assert summary[key] == pytest.approx(median(r[key] for r in runs))
            for key in ("vs_interpolated", "vs_t", "vs_direct"):
                if key in runs[0]:
                    assert summary[key] == pytest.approx(max(r[key]["percent"] for r in runs))
        for r in record["runs"]:
            if r["stage"] == "numeric":
                assert r["quadrature_orientations"] == int(np.prod(record["euler"]))
                assert r["orientations"] == r["rays"] * r["rolls"]
                assert r["theta_count"] == record["angles"]
                assert r["radiation_samples"] <= r["theta_count"]
            if r["stage"] == "full":
                assert not r["folded"]
                assert r["radiation_samples"] == record["angles"]
                assert r["orientations"] == r["quadrature_orientations"]


def test_measured_orientation_lists_use_identical_incident_frames():
    from scripts.benchmark_orientations import orientations
    from scripts.report_beams import row

    data = rows("benchmarks/beams.csv")
    published = {(float(r["ka"]), r["device"]): r for r in data}
    files = sorted((RESULTS / "benchmarks").glob("batch_*.json"))
    assert len(files) == len(data) == len(published) == 6
    guide = (RESULTS.parent / "docs/manual/MANUAL.md").read_text()
    for path in files:
        r = json.loads(path.read_text())
        record = published[r["ka"], r["device"]]
        assert {k: str(v) for k, v in row(r).items()} == record
        shown = f"{r['ka']:g}" + ("*" if r["repeat"] == 1 else "")
        device = "CPU" if r["device"] == "cpu" else "CPU + GPU"
        keys = ("independent_s", "shared_s", "total_t_s", "project_s")
        values = " | ".join(f"{r['medians'][k]:.2f}" for k in keys)
        assert f"| {shown} | {device} | {values} |".replace(".", ",") in guide
        np.testing.assert_allclose(r["beams"], orientations((4, 4, 1)), atol=1e-14)
        assert len(r["runs"]) == r["repeat"]
        for run in r["runs"]:
            c = run["calls"]
            assert len(c) == 19
            assert c["shared"]["orientations"] == c["project"]["orientations"] == 16
            assert c["build"]["max_m"] == r["mmax"]
            assert c["build"]["order"] == r["order"]
            assert c["project"]["device"] == "cpu"
            assert run["total_t_s"] == pytest.approx(
                c["build"]["process_s"] + c["project"]["process_s"]
            )
            singles = sum(c[f"view{i:02d}"]["process_s"] for i in range(16))
            assert run["independent_s"] == pytest.approx(singles)
            for key, call in c.items():
                if key != "build":
                    assert call["theta_count"] == 1801
                if key != "project":
                    assert call["points"] == c["build"]["points"]
                    assert call["device"] == r["device"]
            for key in ("shared", "project"):
                assert len(run["errors"][key]) == 16
        for key, t in r["medians"].items():
            assert t == pytest.approx(median(run[key] for run in r["runs"]))
        for key in ("shared", "project"):
            for name in ("percent", "relative_jones_norm"):
                peak = max(e[name] for run in r["runs"] for e in run["errors"][key])
                assert r["peaks"][key][name] == pytest.approx(peak)


def test_greek_direct_and_t_paths_cover_same_mesh_and_angles():
    records = json.loads((RESULTS / "greek/orientation_paths.json").read_text())
    assert [r["ka"] for r in records] == [1.1, 3.03, 5.23]
    for r in records:
        for label in ("fixed", "projected", "analytic", "expanded", "numeric", "finer"):
            assert r[label]["theta_count"] == r["angles"] == 187
            if label != "projected":
                assert r[label]["points"] == 4812
        for label in ("numeric", "finer"):
            grid = r[label]
            assert grid["orientations"] == np.prod(grid["euler"])
            assert grid["radiation_samples"] == 187
        assert r["expanded"]["order"] == r["analytic"]["order"] + 4
        np.testing.assert_array_equal(
            np.subtract(r["finer"]["euler"], r["numeric"]["euler"]), [16, 8, 8]
        )
        assert r["fixed"]["complex_norm_ratio"] < 1e-4
        assert r["finer"]["vs_expanded"]["percent"] < 0.01


def test_angular_extrema_use_the_local_intensity():
    for x in (80, 100):
        root = RESULTS / "benchmarks"
        bench = json.loads((root / f"batch_cuda{x}.json").read_text())
        r = json.loads((root / f"precision_cuda{x}.json").read_text())
        for name in ("ka", "order", "mmax", "beams", "device"):
            assert r[name] == bench[name]
        calls = r["calls"]
        assert calls["shared"]["points"] == calls["fp64"]["points"] == calls["build"]["points"]
        assert calls["fine"]["points"] > calls["standard"]["points"] > calls["shared"]["points"]
        assert calls["shared"]["bits"] == 32 and calls["fp64"]["bits"] == 64
        assert {k for k in r["errors"]} == {
            "shared_vs_fp64",
            "project_vs_fp64",
            "project_vs_shared",
            "shared_vs_fine",
            "standard_vs_fine",
        }
        for comparisons in r["errors"].values():
            assert len(comparisons) == len(r["beams"]) == 16
            for error in comparisons:
                assert error["m11_peak"] >= error["m11"] > 0
                assert error["percent"] == pytest.approx(100 * error["absolute"] / error["m11"])
                assert error["median_percent"] <= error["p99_percent"] <= error["percent"]
                assert error["percent_of_peak"] <= error["percent"]
        worst = set()
        for trial in bench["runs"]:
            for row in trial["errors"].values():
                worst.add(max(range(len(row)), key=lambda i: row[i]["percent"]))
        assert {d["beam"] for d in r["selected_vs_single"]} == worst


def test_paired_greek_same_shape_output_size_and_reported_error():
    from scripts.compare_greek_iitm import check_cpu

    files = sorted((RESULTS / "greek").glob("greek-pair-*.npz"))
    assert files
    sizes = set()
    shapes = set()
    precision = {}
    for path in files:
        with np.load(path) as f:
            a, b = f["bem"], f["iitm"]
            r = json.loads(str(f["report"]))
            t = f["theta_deg"]
        np.testing.assert_allclose(t, np.arange(1801) / 10, atol=5e-14, rtol=0)
        assert a.shape == b.shape == (1801, 4, 4)
        assert np.isfinite(a).all() and np.isfinite(b).all() and np.all(b[:, 0, 0] > 0)
        assert r["ka"] == 5.23 and r["device"] == "cuda" and r["threads"] == 8
        assert r["cpu_control"] == "verified" and not r["emulate55"]
        cpu_gap = check_cpu(5.23, r["case"], t, b)
        assert cpu_gap == pytest.approx(r["runs"][0]["iitm_cpu_percent"])
        assert cpu_gap < 0.01
        L, nr, nt = r["case"]
        bits = r.get("bem_bits", 32)
        assert not r["mixed_lu"] and r["degree"] == 2
        assert bits == (64 if path.stem.endswith("-fp64") else 32)
        assert (L, bits) not in precision
        precision[L, bits] = a, b, r
        sizes.add(L)
        size = 16 * (2 * L * (L + 2)) ** 2
        assert len(r["runs"]) == r["repeat"]
        for i, sample in enumerate(r["runs"]):
            assert sample["first"] == ("BEM" if i % 2 == 0 else "IITM")
            shapes.add(sample["shape_sha256"])
            assert sample["bem_bytes"] == size <= sample["iitm_bytes"] <= size + 4096
            assert sample["points"] == 4812
            assert sample["gpu_weights"] and sample["iitm_cpu_percent"] < 0.01
        for key in ("bem_s", "iitm_s"):
            assert r[key] == pytest.approx(median(sample[key] for sample in r["runs"]))
        assert r["ratio"] == pytest.approx(r["iitm_s"] / r["bem_s"])
        peak = 100 * abs(a - b) / b[:, :1, :1]
        k, i, j = map(int, np.unravel_index(peak.argmax(), peak.shape))
        first = r["runs"][0]
        assert peak[k, i, j] == pytest.approx(first["max_percent"])
        assert first["element"] == f"M{i + 1}{j + 1}"
        assert first["theta_deg"] == pytest.approx(float(t[k]))
    assert len(shapes) == 1 and {18, 36} <= sizes
    for L in (18, 36):
        x, y, fp = precision[L, 32]
        u, v, dp = precision[L, 64]
        assert fp["case"] == dp["case"] and fp["repeat"] == dp["repeat"]
        assert fp["repeat"] == (3 if L == 18 else 1)
        assert (100 * abs(x - u) / u[:, :1, :1]).max() < 3e-5
        assert (100 * abs(y - v) / v[:, :1, :1]).max() < 1e-8
        # Both datasets contain independent executions of IITM at its native FP64.
        assert fp["ratio"] > 1 and (dp["ratio"] > 1) == (L == 36)


def test_greek_iitm_arithmetic_diagnostics():
    with np.load(RESULTS / "greek/arithmetic.npz") as f:
        rows_c = rows("greek/arithmetic.csv")
        for row in rows_c:
            a, b = f[row["label"]], f[row["cpu"]]
            assert a.shape == b.shape == (187, 4, 4)
            d = 100 * np.abs(a - b) / b[:, :1, :1]
            h, i, j = np.unravel_index(d.argmax(), d.shape)
            assert d.max() == pytest.approx(float(row["max_percent"]), rel=1e-10, abs=1e-17)
            assert row["element"] == f"M{i + 1}{j + 1}"
            assert f["theta_deg"][h] == float(row["theta_deg"])
        coarse = [r for r in rows_c if r["cpu"] == "k5.23_L36r10t64"]
        assert len({(r["emulate55"], r["mixed_lu"]) for r in coarse}) == 4
        for r in coarse:
            discrepancy = float(r["max_percent"])
            if r["emulate55"] == "True":
                assert discrepancy > 100.0
            else:
                assert discrepancy < 1.0e-7
