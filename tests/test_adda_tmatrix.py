"""Far-field adapter tests without the optional ADDA or addatmatrix binaries."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.benchmark_adda_fixed import operator_counts
from scripts.benchmark_adda_tmatrix import (
    axes,
    estimate,
    projection_grid,
    sample_indices,
    scattering_plane,
)


def test_polarization_bases_and_poles():
    beam = SimpleNamespace(theta=0.68, phi=0.14)
    grid = SimpleNamespace(
        T=np.array([[beam.theta, np.pi - beam.theta], [1.01, 2.8]]),
        P=np.array([[beam.phi, np.pi + beam.phi], [3.21, 5.0]]),
    )
    u, angles, convert = scattering_plane(beam, grid)
    _, x, y = axes(beam.theta, beam.phi)
    v, et, ep = axes(grid.T, grid.P)
    np.testing.assert_allclose(angles[:2], [[0, 0], [180, 0]], atol=1e-12)
    alpha, phi = np.deg2rad(angles.T).reshape(2, 2, 2, 1)
    incident_par = np.cos(phi) * x + np.sin(phi) * y
    np.testing.assert_allclose(np.cos(alpha) * u + np.sin(alpha) * incident_par, v, atol=1e-14)
    perp = np.cross(incident_par, u)
    par = np.cross(v, perp)

    # A non-symmetric complex kernel in Cartesian coordinates exercises all
    # entries of the amplitude matrix, including the two off-diagonal signs.
    kernel = np.array([[1j, 2, 1], [1, 3j, 4], [2j, 5, 6j]])

    def dot(a, b):
        return np.sum(a * (b @ kernel.T), axis=-1)

    amplitudes = np.stack(
        [dot(perp, perp), dot(par, incident_par), dot(par, perp), dot(perp, incident_par)], axis=-1
    )
    data = np.column_stack([angles, amplitudes.reshape(-1, 4).view(float)])
    for field, pol in zip(convert(data), (y, x)):
        np.testing.assert_allclose(field, [dot(ep, pol), -dot(et, pol)], atol=1e-14)
    with pytest.raises(ValueError, match="amplitude"):
        convert(data[:-1])
    data[2, 7] = np.nan
    with pytest.raises(ValueError, match="amplitude"):
        convert(data)


def test_storage_and_incidence_counts():
    with pytest.raises(ValueError):
        projection_grid(0)
    assert projection_grid(43) == (44, 96)
    assert estimate(43)["incidences"] == 176
    large = estimate(336)
    assert large["modes"] == 227136
    assert large["incidences"] == 9633
    assert large["T_bytes"] == 16 * large["modes"] ** 2
    assert large["one_transform_bytes"] == 16 * 2 * 338 * 684 * large["modes"]


def test_operator_counts_use_final_tally_instead_of_iterations():
    raw = (
        "RE_518 = 9.2E-06\nTotal number of iterations: 930\n"
        "Total number of matrix-vector products: 3769\nTotal wall time: 327.66\n"
    )
    assert operator_counts(raw) == {"iterations": 930, "matvecs": 3769}
    for bad in [raw + raw, raw.replace("3769", "0"), raw.split("Total number of matrix")[0]]:
        with pytest.raises(ValueError):
            operator_counts(bad)


def test_sample_centers_and_exact_cover():
    np.testing.assert_array_equal(sample_indices(20, 4), [2, 7, 12, 17])
    np.testing.assert_array_equal(sample_indices(13, 13), np.arange(13))
    for count in (0, 14):
        with pytest.raises(ValueError):
            sample_indices(13, count)
