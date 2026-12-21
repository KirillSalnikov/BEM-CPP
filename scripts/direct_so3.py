"""Independent far fields from scalar spherical harmonics.

The routine direct_average is an intentionally small-order regression test
of the analytic reduction. It evaluates regular and outgoing harmonics at
actual rotated directions without Wigner matrices or reciprocal symmetry.
"""

from pathlib import Path
import json

import numpy as np

from .audit_surface import basis
from .blocks import load

STOKES = np.array([[[1, 0], [0, 1]], [[1, 0], [0, -1]], [[0, 1], [1, 0]], [[0, -1j], [1j, 0]]])


def orientation_grid(order):
    """Uniform Haar integral for a degree-order C6 particle.

    Rotation acts on the laboratory vectors, giving body-frame components.
    """
    from scipy.special import roots_legendre
    from scipy.spatial.transform import Rotation

    na = 4 * order // 6 + 1
    ng = 2 * order + 3
    x, w = roots_legendre(2 * order + 1)
    a = np.arange(na) * (np.pi / 3) / na
    g = np.arange(ng) * (2 * np.pi) / ng
    nodes = np.stack(np.meshgrid(a, np.arccos(x), g, indexing="ij"), axis=-1).reshape(-1, 3)
    weights = np.broadcast_to(w[None, :, None], (na, len(w), ng)).ravel() / (2 * na * ng)
    return Rotation.from_euler("ZYZ", nodes).as_matrix(), weights


def jones(folder: Path, rotations, theta_deg):
    """One Jones matrix for each simultaneous laboratory-to-body rotation.

    Incoming direction +z, scattering in the xz plane. The two basis vectors
    point along increasing polar angle and along +y. Returns microns.
    """
    theta = np.deg2rad(theta_deg)
    n = len(rotations)
    inc = rotations[:, :, 2]
    into = rotations[:, :, :2]
    out = rotations @ np.array([np.sin(theta), 0.0, np.cos(theta)])
    onto = rotations @ np.array([[np.cos(theta), 0.0], [0.0, 1.0], [-np.sin(theta), 0.0]])
    a = np.zeros((n, 2, 2), complex)
    for s in range(4):
        for h in range(2):
            _, ell, mm, t = load(folder / f"s{s}p{h}.bin")
            pol = (ell + mm + h) % 2
            for sign in [1, -1] if s in (1, 2) else [1]:
                phase = np.where((sign < 0) & (pol == 1), -1, 1)
                vi = basis(inc, ell, sign * mm, pol).conj() @ into
                vo = basis(out, ell, sign * mm, pol) @ onto
                right = vi * phase[:, None]
                fields = (t @ right.transpose(1, 0, 2).reshape(len(t), -1)).reshape(len(t), n, 2)
                a += (vo * phase[:, None]).transpose(0, 2, 1) @ fields.transpose(1, 0, 2)
    wave = json.loads((folder / "surface.json").read_text())["wavelength"]
    return -1j * (wave / (2 * np.pi)) * a


def mueller(j):
    """Full real 4 by 4 response, without assuming reciprocal entries."""
    y = j[:, None] @ STOKES @ j.conj().transpose(0, 2, 1)[:, None]
    return 0.5 * np.einsum("iab,njba->nij", STOKES, y).real


def direct_average(folder: Path, theta_deg):
    """Slow direct Euler sum for testing at small L only."""
    order = json.loads((folder / "surface.json").read_text())["order"]
    if order > 10:
        raise ValueError("use the reduced quadrature above order 10")
    r, w = orientation_grid(order)
    out = []
    for theta in theta_deg:
        a = mueller(jones(folder, r, theta))
        out.append(np.einsum("k,kij->ij", w, a))
    return np.array(out)
