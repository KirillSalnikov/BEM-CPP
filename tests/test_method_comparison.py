"""Regression checks for the benchmark tables. No external solver is needed."""

from pathlib import Path

import pytest

pytest.importorskip("matplotlib")
from scripts import method_comparison as cmp

DATA = Path(__file__).resolve().parents[1] / "results" / "benchmarks"


def test_measured_rows_and_model_are_disjoint(tmp_path):
    matrix, fixed, orders = cmp.measurements(DATA)
    fit, single = cmp.models(matrix, fixed, orders)
    csv_path = tmp_path / "plots" / "computed.csv"
    _, estimates = cmp.progress_estimates(DATA)
    cmp.table(csv_path, matrix, fixed, orders, fit, single, estimates[120])
    assert csv_path.read_text() == (DATA / "d6h-comparison.csv").read_text()
    rows = {int(r["ka"]): r for r in cmp.read(csv_path)}
    assert rows[200]["L"] == "336" and rows[200]["incidences"] == "9633"
    assert not rows[200]["adda_T_s"] and float(rows[200]["adda_T_scenario_s"]) > 0
    assert not rows[200]["adda_fixed_s"] and float(rows[200]["adda_fixed_scenario_s"]) > 0
    assert rows[200]["bem_T_s"] != rows[200]["bem_fit_s"]
    assert matrix[cmp.PO][40] == pytest.approx(
        min(
            float(r["wall_s"])
            for r in cmp.read(DATA / "d6h-tmatrix-methods.csv")
            if r["ka"] == "40" and r["method"] == cmp.PO and r["profile"] == "dense"
        )
    )
    # The high-order archive has a different L and cannot stand in for L=336.
    if rows[200]["iitm_T_s"]:
        assert any(
            r["method"] == cmp.II
            and r["ka"] == "200"
            and r["L"] == "336"
            and float(r["wall_s"]) == pytest.approx(float(rows[200]["iitm_T_s"]))
            for r in cmp.read(DATA / "d6h-tmatrix-methods.csv")
        )
    for k in matrix[cmp.AD]:
        assert orders[k] and matrix[cmp.AD][k] > 0
    assert set(fixed) == {cmp.AD, cmp.BEM}
    assert all(fixed[cmp.BEM][k] > 0 and t > 0 for k, t in fixed[cmp.AD].items())


def test_calibration_window_and_interpolation():
    points = {k: 15 * (k / 100) ** 4 for k in (100, 120, 150, 175)}
    points[200] = 1000  # must not influence the estimate
    assert cmp.power(points, 100, 175) == pytest.approx((15, 4))
    with pytest.raises(ValueError):
        cmp.power(points, 120, 150)
    assert cmp.crossing({5: 2, 20: 0.5}, 5, 20) == pytest.approx(10)
    with pytest.raises(ValueError):
        cmp.crossing({5: 2, 20: 1.1}, 5, 20)


def test_refinement_study_has_both_shapes_and_a_matched_grid():
    rows = cmp.read(DATA / "d6h-iitm-agreement.csv")
    extra = cmp.read(DATA / "d6h-iitm-extrapolation.csv")
    for shape in ("solid", "hollow"):
        series = [r for r in rows if r["shape"] == shape and int(r["L"]) == 64]
        assert len({r["ka"] for r in series}) == len(series) == 12
        for mode, col in [("fixed", "fixed_peak_pct"), ("average", "mean_peak_pct")]:
            raw = [
                r
                for r in rows
                if r["shape"] == shape
                and r["ka"] == "20"
                and r["L"] == "192"
                and r["nr"] == "538"
                and r["nt"] == "768"
            ]
            check = [
                r
                for r in extra
                if r["shape"] == shape
                and r["ka"] == "20"
                and r["lo"] == "128"
                and r["hi"] == "192"
                and r["mode"] == mode
            ]
            assert len(raw) == len(check) == 1
            assert check[0]["grid"] == "538x768"
            assert float(check[0]["peak_before_pct"]) == pytest.approx(float(raw[0][col]))


def test_common_mode_norms_and_storage_controls():
    raw = cmp.read(DATA / "d6h-common-orders.csv")
    comparable = {(int(r["ka"]), r["method"]): r for r in raw}
    for r in raw:
        common, tail, full = (float(r[k]) / 100 for k in ("T_common_pct", "T_tail_pct", "T_norm_pct"))
        assert full**2 == pytest.approx((1 - tail**2) * common**2 + tail**2, abs=1e-10)
        assert 0 <= float(r["T_abs_common_pct"]) <= float(r["T_common_pct"]) + 1e-8
        assert int(r["L"]) <= int(r["L_ref"])
    for r in cmp.read(DATA / "d6h-adda-gl.csv"):
        key = (int(r["ka"]), cmp.AD)
        assert float(r["T_norm_vs_ref_pct"]) == pytest.approx(float(comparable[key]["T_norm_pct"]))
        assert float(r["residual_max"]) <= 1e-5
        assert int(r["n"]) == cmp.directions(int(r["L"]))
    # The band reader expands mirrors in a different order than the dense
    # reader. Both should give the same coefficient difference at ka=40.
    c = next(
        r
        for r in cmp.read(DATA / "d6h-mbs-operators.csv")
        if r["ka"] == "40" and r["method"] == "dense" and r["reference"] == "BEM"
    )
    dense = comparable[40, "MBS-cuda-q1-d8"]
    assert c["compared_entries"] == dense["elements"]
    assert float(c["T_norm_pct"]) == pytest.approx(float(dense["T_norm_pct"]))


def test_work_estimates_are_separate_from_fitted_exponents(tmp_path):
    matrix, fixed, _ = cmp.measurements(DATA)
    file = tmp_path / "scaling.csv"
    sample = cmp.operator_samples(DATA)
    cmp.scaling_table(file, cmp.scaling_rows(matrix, fixed, sample))
    assert file.read_text() == (DATA / "d6h-scaling.csv").read_text()
    rows = cmp.read(file)
    assert len(rows) == 8 + int(25 in matrix[cmp.AD])
    for r in rows:
        mode = r["task"]
        source = (matrix if mode == "tmatrix" else fixed)[r["method"]]
        lo, hi = int(r["ka_min"]), int(r["ka_max"])
        assert int(r["n"]) == sum(lo <= k <= hi for k in source)
        assert r["work_O"].startswith("O(")
        assert 0 < float(r["R2_log"]) <= 1
        assert 2 ** float(r["time_p"]) == pytest.approx(float(r["time_double"]))
        if mode == "tmatrix" and r["method"] == cmp.BEM:
            assert r["work_O"] == "O(x^6)"
            assert hi < 200

        if r["products_q"]:
            q = float(r["products_q"])
            d = float(r["directions_p"])
            amortized = float(r["amortized_p"])
            assert r["work_at_fitted_q"].startswith("O(")
            assert q + d + amortized == pytest.approx(float(r["time_p"]))
            assert d > 0 if mode == "tmatrix" else d == 0
            assert 0 < float(r["products_R2_log"]) <= 1
        else:
            assert r["method"] != cmp.AD and mode != "fixed-pfft"
            assert not r["work_at_fitted_q"]
    by_range = {(r["task"], int(r["ka_min"])): r for r in rows if r["products_q"]}
    assert float(by_range["fixed", 10]["products_q"]) == pytest.approx(2.43345, rel=1e-5)
    assert float(by_range["fixed", 20]["products_q"]) == pytest.approx(3.31553, rel=1e-5)
    assert "x^6.32" in by_range["fixed", 20]["work_at_fitted_q"]
    assert float(by_range["fixed-pfft", 90]["products_q"]) == pytest.approx(0.85113, rel=1e-5)

    assert by_range["tmatrix", 10]["products_source"] == "fixed_direction_proxy"
    assert float(by_range["tmatrix", 10]["products_q"]) == pytest.approx(1.84926, rel=1e-5)


def test_counts_for_one_incidence_and_gl_grid_are_distinct():
    samples = cmp.operator_samples(DATA)
    assert samples["fixed"][40] == 3769
    assert samples["fixed-pfft"][200] == 184
    assert samples["incidences"] == {5: 24, 10: 65, 15: 108, 20: 176}
    assert "tmatrix" not in samples


def test_partial_iitm_run_is_not_a_measurement():
    matrix, fixed, _ = cmp.measurements(DATA)
    elapsed, estimates = cmp.progress_estimates(DATA)
    assert 200 not in matrix[cmp.II]
    assert elapsed == pytest.approx(5116.969486)
    assert estimates == pytest.approx({80: 5969.61, 100: 5840.81, 120: 5701.68}, abs=0.05)
    table = cmp.read(DATA / "d6h-comparison.csv")
    assert [int(r["ka"]) for r in table if r["iitm_progress_s"]] == [200]
    assert float(table[-1]["iitm_progress_s"]) == pytest.approx(estimates[120])
    curves = cmp.doubling_curves(matrix, fixed, estimates[120])
    for panel in curves:
        for name, points, origin, _, _, projection in panel:
            assert origin in points
            if projection is not None:
                assert name == cmp.II and 2 * origin not in points
                assert projection == estimates[120]
            else:
                assert 2 * origin in points


@pytest.mark.parametrize(
    "filename,fields",
    [
        ("d6h-adda-gl.csv", {"n": "12"}),
        ("d6h-adda-gl.csv", {"residual_max": "0.02"}),
        ("d6h-iitm-progress.csv", {"prefix_s": "-1"}),
        ("d6h-iitm-progress.csv", {"done": "-1"}),
    ],
)
def test_bad_work_metadata_is_rejected(monkeypatch, filename, fields):
    read = cmp.read
    rows = read(DATA / filename)
    rows[0].update(fields)
    monkeypatch.setattr(cmp, "read", lambda path: rows if path.name == filename else read(path))
    with pytest.raises(ValueError):
        (cmp.progress_estimates if "iitm" in filename else cmp.operator_samples)(DATA)


def test_minutes_and_weeks_are_at_exact_elapsed_times():
    import matplotlib.pyplot as plt

    from scripts.figures import elapsed_guides

    fig, ax = plt.subplots()
    try:
        ax.set_yscale("log")
        ax.set_ylim(0.1, 1e6)
        elapsed_guides(ax)
        assert [(a.get_text(), a.get_position()[1]) for a in ax.texts] == [
            ("1 мин", 60),
            ("1 час", 3600),
            ("1 день", 86400),
            ("1 неделя", 604800),
        ]
        assert [line.get_ydata()[0] for line in ax.lines] == [60, 3600, 86400, 604800]
    finally:
        plt.close(fig)


def test_common_iitm_bem_slopes_use_paired_measurements_only():
    matrix, _, _ = cmp.measurements(DATA)
    shared = matrix[cmp.II].keys() & matrix[cmp.BEM].keys()
    assert {k for k in shared if k >= 80} == {80, 100, 120}
    for lo, bem, iitm in [(20, 2.17, 3.03), (40, 3.27, 3.69), (60, 4.10, 4.56), (80, 4.62, 5.18)]:
        for method, expected in [(cmp.BEM, bem), (cmp.II, iitm)]:
            _, exponent = cmp.power({k: matrix[method][k] for k in shared}, lo, 120)
            assert round(exponent, 2) == expected
