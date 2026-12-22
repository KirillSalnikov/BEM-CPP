"""Randomized orientation quadrature, independence of batches, and units of uncertainty."""

import json
import numpy as np
import pytest
from scipy.stats import t
from scripts import bem_cli, facets, mesh, orientation


def test_sampling_is_nested_and_normalized():
    def block(n, skip=0):
        rays, roll = orientation.grid((8, n, 12), 192, skip)
        assert np.isclose(rays[:, 3].sum(), 1.0)
        assert np.all((rays[:, 2] >= 0.0) & (rays[:, 2] < np.pi / 6))
        np.testing.assert_allclose(roll, np.arange(12) * np.pi / 6)
        return rays[:, :3].reshape(8, n, 3)

    sample = block(16)
    np.testing.assert_array_equal(np.concatenate([block(8), block(8, 8)], axis=1), sample)
    assert len(np.unique(sample[:, 0], axis=0)) == 8
    for nodes in sample:
        # The scrambled net stratifies cos(beta), not beta.
        bins = np.floor(8 * (1.0 - np.cos(nodes[:, 0]))).astype(int)
        np.testing.assert_array_equal(np.sort(bins), np.arange(16))


def test_replica_statistics_and_ldr_covariance():
    data = np.zeros((4, 2, 4, 4))
    data[:, -1, 0, 0] = [1, 2, 3, 4]
    data[:, -1, 1, 1] = [0.5, 1.0, 1.5, 2.0]
    mean, info, arrays = orientation.estimate(data, [0, 180])
    se = np.sqrt(5 / 12)
    assert info["student_t"] == pytest.approx(t.ppf(0.975, 3))
    assert info["zero_intensity_angles"] == 1 and not info["simultaneous"]
    assert info["m11_back_se_um2_per_sr"] == pytest.approx(se)
    assert info["max_halfwidth95_percent_m11"] == pytest.approx(100 * t.ppf(0.975, 3) * se / 2.5)
    assert info["ldr_halfwidth95_pp"] == pytest.approx(0.0)
    assert mean[-1, 0, 0] == 2.5
    np.testing.assert_allclose(arrays["standard_error_um2_per_sr"], np.std(data, axis=0, ddof=1) / 2)
    data[-1, -1, 1, 1] = 1.0
    _, changed, _ = orientation.estimate(data, [0, 180])
    assert changed["ldr_halfwidth95_pp"] > 0
    data[2, 0, 0, 1] = np.nan
    with pytest.raises(ValueError):
        orientation.estimate(data, [0, 180])


def test_rolls_equal_explicit_solutions(tmp_path):
    body = mesh.load_mesh("prism", 1.3, aspect=1.61)
    kw = dict(
        index=1.465,
        loss=0.009653489,
        bits=64,
        degree=1,
        threads=2,
        theta=[0, 39.6, 89, 157.8, 180],
        scratch=tmp_path,
    )
    r, n, k = 4, 2, 7
    a = facets.solve(body, task="numeric-average", rqmc=(r, n, k), seed=7, **kw)
    frames = a.orientation["incident_frames_deg"]
    assert frames.shape == (r, n, 3) and not a.report["keep_t"] and a.jones is None
    samples = a.orientation["replica_means_um2_per_sr"]
    assert a.report["columns"] == 2 * n * r and a.report["orientations"] == r * n * k
    for rep, subset in enumerate(frames):
        all_angles = np.repeat(subset, k, axis=0)
        all_angles[:, 2] += np.tile(np.arange(k) * 360 / k, n)
        direct = facets.solve(body, task="fixed", incident=all_angles, **kw)
        np.testing.assert_allclose(samples[rep], direct.matrix, rtol=1.0e-11, atol=2.0e-15)
    np.testing.assert_array_equal(samples.mean(axis=0), a.matrix)
    assert not list(tmp_path.iterdir())


def test_dense_replicas_vs_so3(tmp_path):
    body = mesh.load_mesh("prism", 1.0, aspect=1.53)
    kw = dict(
        index=1.45, bits=64, degree=1, threads=2, scratch=tmp_path, theta=[0, 30, 60, 90, 120, 150, 180]
    )
    trial = facets.solve(body, task="numeric-average", rqmc=(8, 64, 16), seed=56, **kw)
    ref = facets.solve(body, task="analytic-average", order=11, **kw)
    delta = abs(trial.matrix - ref.matrix)
    err = np.max(delta / ref.matrix[:, :1, :1])
    # Joint test of mean and scale. Pointwise intervals need not cover every entry.
    assert err < 0.003
    assert np.linalg.norm(delta) < 4 * np.linalg.norm(trial.orientation["standard_error_um2_per_sr"])
    assert not list(tmp_path.iterdir())


def test_cli_estimates_after_interpolation(tmp_path, capsys):
    args = [
        "solve",
        "--task",
        "numeric-average",
        "--method",
        "facets",
        "--shape",
        "prism",
        "--ka",
        "1.1",
        "--rqmc",
        "4",
        "2",
        "6",
        "--seed",
        "11",
        "--degree",
        "1",
        "--fp64",
        "-j",
        "2",
        "--ntheta",
        "193",
    ]
    saved = []
    for i, extra in enumerate([[], ["--direct-angles"]]):
        out = tmp_path / str(i)
        bem_cli.main([*args, *extra, "-o", str(out)])
        info = json.loads((out / "summary.json").read_text())
        printed = capsys.readouterr().out
        assert "По ориентациям" in printed and "мкм²" in printed and printed.count("±") == 3
        assert info["orientation_error"]["angular_integrals"]["theta_count"] == 193
        assert info["interpolated"] == (i == 0)
        with np.load(out / "mueller.npz") as f:
            saved.append(dict(f))
            assert "jones_um" not in f
            m, c, arrays = orientation.estimate(f["replica_means_um2_per_sr"], f["theta_deg"])
            np.testing.assert_array_equal(m, f["mueller_um2_per_sr"])
            assert c == info["orientation_error"]
            for key, values in arrays.items():
                np.testing.assert_array_equal(values, f[key])
    for key in saved[0]:
        np.testing.assert_allclose(saved[0][key], saved[1][key], rtol=1e-8, atol=5.0e-15)


def test_cli_rejects_ambiguous_samples():
    base = [
        "plan",
        "--ka",
        "1.5",
        "--method",
        "facets",
        "--shape",
        "sphere",
        "--task",
        "numeric-average",
    ]
    good = ["--rqmc", "4", "1", "8"]
    for change in (
        ["--seed", "1"],
        [*good, "--euler", "2", "2", "2"],
        [*good, "--seed", "-1"],
        [*good, "--task", "fixed"],
        ["--rqmc", "3", "8", "3"],
        ["--rqmc", "4", "7", "3"],
        ["--rqmc", "8", "4", "0"],
        ["--rqmc", "2000", "256", "1"],
    ):
        with pytest.raises(SystemExit):
            bem_cli.main([*base, *change])
    with pytest.raises(SystemExit):
        bem_cli.main(["plan", "--ka", "1", "--task", "numeric-average", *good])


def test_zero_contrast():
    body = mesh.load_mesh("sphere", 1.0, ref=0)
    out = facets.solve(body, index=1.0, theta=[0, 1.3, 180], rqmc=[4, 2, 4], task="numeric-average")
    info = out.report["orientation_error"]
    assert info["zero_intensity_angles"] == 3 and "max_halfwidth95_percent_m11" not in info
    assert "ldr_halfwidth95_pp" not in info
    assert not out.matrix.any() and not out.orientation["halfwidth95_um2_per_sr"].any()


def test_integrals_are_estimated_from_whole_scrambles():
    """An exactly integrable phase function with correlated angular moments."""
    theta = np.linspace(0.0, 180.0, 181)
    mu = np.cos(np.deg2rad(theta))
    a = np.array([3.0, 2.0, 2.5, 4.0])
    b = np.array([-1.0, 1.0, 0.5, 2.0])
    c = np.array([0.75, 0.0, 0.25, 1.0])
    y = np.zeros((4, len(mu), 4, 4))
    y[:, :, 0, 0] = a[:, None] + b[:, None] * mu + c[:, None] * mu**2
    _, stats, _ = orientation.estimate(y, theta)
    result = stats["angular_integrals"]
    den = a + c / 3
    csca = 4 * np.pi * den
    expected_se = csca.std(ddof=1) / 2
    assert result["csca_um2"] == pytest.approx(csca.mean())
    assert result["csca_se_um2"] == pytest.approx(expected_se)
    assert result["csca_halfwidth95_um2"] == pytest.approx(stats["student_t"] * expected_se)
    assert abs(result["csca_minus_coarse_um2"]) < 1e-12
    assert result["g"] == pytest.approx(b.sum() / (3 * den.sum()))
    leave = [np.delete(b, j).sum() / (3 * np.delete(den, j).sum()) for j in range(len(b))]
    g_se = np.std(leave) * np.sqrt(3)
    assert result["g_se"] == pytest.approx(g_se)
    assert result["g_halfwidth95"] == pytest.approx(stats["student_t"] * g_se)
    assert abs(result["g_minus_coarse"]) < 1e-12
    assert result["coarse_theta_count"] == 91
    for v in (theta + 1.0, theta[:-1], theta[::30], theta[::-1]):
        assert "angular_integrals" not in orientation.estimate(y[:, : len(v)], v)[1]
    result = orientation.estimate(np.zeros_like(y), theta)[1]["angular_integrals"]
    assert result["csca_um2"] == result["csca_halfwidth95_um2"] == 0 and "g" not in result
