"""Geometry, incident basis and intensity normalization for the CUDA comparison."""

import math
import numpy as np
import pytest

from scripts.benchmark_adda_fixed import compare, mueller_grid, prepare, voxelize
from scripts.cases import ASPECT, WAVE
from scripts.prism import column_width


def test_symmetric_hollow_voxels_and_angle_pairs(tmp_path):
    ka = 5
    stats, flags = prepare(tmp_path, ka, 20)
    a = np.loadtxt(tmp_path / "column.dat", dtype=int)
    assert len(a) == stats["dipoles"] == len(np.unique(a, axis=0))
    assert 19.8 < stats["dpl_actual"] < 20.2
    # Check volume after -eq_rad rescaling, not the unrounded requested DPL.
    radius = float(flags[flags.index("-eq_rad") + 1])
    assert len(a) * (WAVE / stats["dpl_actual"])**3 == pytest.approx(4 * np.pi * radius**3 / 3)
    occupied = np.zeros(a.max(axis=0) + 1, dtype=bool)
    occupied[tuple(a.T)] = True
    for axis in range(3):
        np.testing.assert_array_equal(np.flip(occupied, axis), occupied)
    nx, ny, nz = occupied.shape
    assert occupied[nx // 2, ny // 2, nz // 2]
    assert not occupied[nx // 2, ny // 2, -1]
    assert occupied[:, :, -1].any()
    assert nz / ny == pytest.approx(ASPECT, rel=0.03)
    assert ny == pytest.approx(column_width(ka, ASPECT, 0.8) * 20 / math.tau, abs=0.5)
    start = flags.index("-prop") + 1
    direction = np.array(flags[start:start+3], dtype=float)
    np.testing.assert_allclose(direction, [0.83651630374, 0.22414386804, 0.5])
    angles = np.loadtxt(tmp_path / "grid.dat", skiprows=3)
    np.testing.assert_array_equal(angles[:, 0], np.arange(181))
    assert np.all(angles[:, 1] == 0)
    assert "-ntheta" not in flags
    with pytest.raises(ValueError):
        voxelize(tmp_path / "empty", 0.01, 20)


def test_read_adda_scattering_basis_and_uniform_plane(tmp_path):
    values = np.arange(1., 17.).reshape(4, 4)
    table = np.column_stack((np.arange(0, 181, 90), np.zeros(3), np.tile(values.ravel(), (3, 1))))
    path = tmp_path / "mueller_scatgrid"
    np.savetxt(path, table, header="theta phi ...")
    mueller = mueller_grid(path, 3)
    unit = (WAVE / math.tau)**2
    np.testing.assert_allclose(mueller[0] / unit,
        [[1, 2, -3, -4], [5, 6, -7, -8], [-9, -10, 11, 12], [-13, -14, 15, 16]])
    other = mueller.copy()
    other[0, 0, 0] *= 2
    other[1, 0, 0] *= 1.05
    other[2, 1, 3] -= 0.25 * unit
    result = compare(mueller, other)
    assert result["m11_slice_pct"] == pytest.approx(5)
    assert result["median_pct"] == pytest.approx(25)
    assert result["max_pct"] == pytest.approx(100)
    assert result["m11_back_pct"] == 0
    table[1, 1] = 90
    np.savetxt(path, table, header="theta phi ...")
    with pytest.raises(ValueError):
        mueller_grid(path, 3)


def test_published_comparison_has_matching_matrices_and_timings():
    import csv
    from pathlib import Path
    from statistics import median

    folder = Path(__file__).resolve().parents[1] / "results/benchmarks"
    with (folder / "d6h-fixed-adda.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (folder / "d6h-fixed-adda-runs.csv").open() as f:
        runs = list(csv.DictReader(f))
    with np.load(folder / "d6h-fixed-adda.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["theta_deg"], np.arange(181))
        np.testing.assert_array_equal(data["ka"], [int(r["ka"]) for r in rows])
        bem, gpu, adda = (data[key] for key in ("bem_auto", "bem_cuda", "adda"))
    assert bem.shape == gpu.shape == adda.shape == (15, 181, 4, 4)
    for i, row in enumerate(rows):
        for key, mode in (("bem_auto", "auto"), ("bem_cuda", "gpu"), ("adda", row["adda_variant"])):
            series = [r for r in runs if r["ka"] == row["ka"] and r["method"] == mode
                      and r["accepted"] == "1"]
            assert len(series) == int(row[key + "_n"])
            times = [float(r["wall_s"]) for r in series]
            assert median(times) == pytest.approx(float(row[key + "_s"]))
            if key == "adda":
                assert all(0 <= float(r[pol]) <= 1e-5 for r in series
                           for pol in ("residual_x", "residual_y"))
                assert all(r["bits"] == "32" and r["solver"] == "bcgs2" for r in series)
        for key in ("auto", "cuda"):
            ratio = float(row["adda_s"]) / float(row["bem_" + key + "_s"])
            assert ratio == pytest.approx(float(row["adda_over_" + key]))
        for field, value in compare(bem[i], adda[i]).items():
            assert value == pytest.approx(float(row[field]))
        assert compare(bem[i], gpu[i])["max_pct"] == pytest.approx(float(row["bem_auto_cuda_max_pct"]))
