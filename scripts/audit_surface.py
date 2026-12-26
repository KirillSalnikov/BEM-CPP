"""Independent off-surface equivalence tests without the solver's kernel code.

Exterior medium fields of the surface currents cancel the incident field
inside the prism. In the interior medium the same currents must radiate
zero outside. Test both representations, and a separate plane-wave projection.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from .blocks import load
from .prism import column_width


class Traces:
    def __init__(self, path):
        self.meta = json.loads((path / "surface.json").read_text())
        self.m = self.meta["index"]
        self.wave = self.meta["wavelength"]
        with (path / "traces.bin").open("rb") as stream:
            n, p = map(int, np.fromfile(stream, "<u8", 2))
            if n != self.meta["points"] or p != 2 * self.meta["probes"] or p == 0:
                raise ValueError("inconsistent point or ray count")
            sources = np.fromfile(stream, "<f8", 6 * p).reshape(p, 6)
            cloud = np.fromfile(stream, "<f8", 13 * n).reshape(n, 13)
            coeff = np.fromfile(stream, "<c16").reshape(p, n, 4).transpose(1, 2, 0)
        self.d, self.e = sources[:, :3], sources[:, 3:]
        self.h = np.cross(self.d, self.e)
        self.r, self.w, self.n = cloud[:, :3], cloud[:, 12], cloud[:, 9:12]
        frame = cloud[:, 3:9].reshape(n, 2, 3).transpose(0, 2, 1)
        self.j = frame @ coeff[:, :2]
        self.b = frame @ coeff[:, 2:]
        self.J = (self.j * self.w[:, None, None]).reshape(n, -1)
        self.M = (self.b * self.w[:, None, None]).reshape(n, -1)
        if not np.isfinite(coeff).all():
            raise ArithmeticError("nonfinite surface currents")

    def incident(self, x):
        phase = np.exp(1j * (x @ self.d.T))[:, None, :]
        return phase * self.e.T, phase * self.h.T

    def far(self, s, m=1.0, batch=32):
        """Far electric amplitude in units of 1/k0, projected without multipoles."""
        out = []
        for i in range(0, len(s), batch):
            t = s[i : i + batch]
            f = np.exp(-1j * m * (t @ self.r.T))
            j, b = ((f @ v).reshape(len(t), 3, -1) for v in (self.J, self.M))
            a = t[:, :, None]
            out.append(
                (1j / (4 * np.pi))
                * (j - a * np.sum(a * j, axis=1, keepdims=True) - m * np.cross(a, b, axis=1))
            )
        return np.concatenate(out)

    def potentials(self, points, m, batch=10):
        """Direct outgoing dyads away from the interface, lengths scaled by k0."""
        efield, hfield = [], []
        for start in range(0, len(points), batch):
            x = points[start : start + batch]
            n = len(x)
            r = x[:, None, :] - self.r[None, :, :]
            rad = np.linalg.norm(r, axis=2)
            v = m * rad
            g = np.exp(1j * v) / (4 * np.pi * rad**3)
            diag = g * (v * v + 1j * v - 1)
            dyad = (g * (3 - 3j * v - v * v) / rad**2)[:, :, None] * r
            cross = (g * (1j * v - 1))[:, :, None] * r

            def action(src):
                ft = (diag @ src).reshape(n, 3, -1)
                for k in range(3):
                    a = (r[:, :, k, None] * dyad).reshape(n, -1) @ src.reshape(len(src) * 3, -1)
                    ft[:, k] += a
                curl = (cross.transpose(0, 2, 1).reshape(n * 3, -1) @ src).reshape(n, 3, 3, -1)
                rot = curl[:, [1, 2, 0], [2, 0, 1]] - curl[:, [2, 0, 1], [1, 2, 0]]
                return ft, rot

            dj, cj = action(self.J)
            db, cb = action(self.M)
            efield.append(1j * dj / m**2 - cb)
            hfield.append(cj + 1j * db)
        return np.concatenate(efield), np.concatenate(hfield)


def sphere(n):
    from scipy.special import roots_legendre

    z, w = roots_legendre(n)
    phi = np.arange(2 * n) * np.pi / n
    z, phi = np.broadcast_arrays(z[:, None], phi)
    q = np.sqrt(1 - z * z)
    out = np.stack((q * np.cos(phi), q * np.sin(phi), z), axis=-1).reshape(-1, 3)
    return out, np.repeat(w, 2 * n) * (np.pi / n)


def basis(directions, ell, az, pol):
    """Transverse harmonics via independent scipy derivatives of scalar Y_lm."""
    from scipy.special import sph_harm_y

    x, y, z = directions.T
    longitude = np.arctan2(y, x)
    theta = np.arctan2(np.hypot(x, y), z)
    # A tiny offset takes the one-sided limits at the two polar axes.
    t = np.clip(theta, 1.0e-12, np.pi - 1.0e-12)
    _, der = sph_harm_y(ell[None, :], az[None, :], t[:, None], longitude[:, None], diff_n=1)
    g = der[:, :, 0]
    f = der[:, :, 1] / np.sin(t[:, None])
    v = np.where(pol[None, :], g, -1j * f)
    u = np.where(pol[None, :], f, 1j * g)
    a = np.stack((z * np.cos(longitude), z * np.sin(longitude), -np.sin(theta)), axis=-1)
    b = np.stack((-np.sin(longitude), np.cos(longitude), np.zeros_like(z)), axis=-1)
    scale = (1j) ** (-ell) * np.sqrt(4 * np.pi / (ell * (ell + 1)))
    return (v[:, :, None] * a[:, None, :] + u[:, :, None] * b[:, None, :]) * scale[None, :, None]


def from_t(folder, src, detect):
    f = np.zeros((len(detect), 3, len(src.d)), complex)
    for s in range(4):
        for p in (0, 1):
            _, ell, mm, t = load(folder / f"s{s}p{p}.bin")
            pol = (ell + mm + p) % 2
            for sign in [1, -1] if s in (1, 2) else [1]:
                phase = np.where((sign < 0) & (pol == 1), -1, 1)
                vi = basis(src.d[::2], ell, sign * mm, pol).conj()
                rhs = np.einsum("nik,njk->inj", vi, src.e.reshape(-1, 2, 3)).reshape(len(ell), -1)
                response = phase[:, None] * (t @ (phase[:, None] * rhs))
                vo = basis(detect, ell, sign * mm, pol)
                f += vo.transpose(0, 2, 1) @ response
    return -1j * f


def norms(a):
    mag = np.linalg.norm(a, axis=1)
    return {"rms": float(np.sqrt(np.mean(mag**2))), "max": float(mag.max())}


def verify(folder, targets=96, angles=160, order=0, mode_check=0):
    t0 = time.perf_counter()
    a = Traces(folder)
    ka = a.meta["ka"]
    mu = a.meta.get("cavity_mu", 0.0)
    w = column_width(ka, a.meta["aspect"], mu)
    height = w * a.meta["aspect"]
    rng = np.random.default_rng(42)
    xyz = rng.uniform(-1, 1, (targets, 3))
    # The waist between the two apices contains the whole test box.
    inside = xyz * np.array([0.32 * w, 0.32 * w, 0.36 * height * (1 - mu)])
    outside = rng.normal(size=xyz.shape)
    outside *= 1.24 * np.hypot(w / np.sqrt(3), height / 2) / np.linalg.norm(outside, axis=1)[:, None]
    xi, hi = a.incident(inside)
    xs, hs = a.potentials(inside, 1.0)
    xe, he = a.potentials(outside, a.m)
    report = dict(
        ka=ka,
        incidences=len(a.d) // 2,
        targets_per_region=targets,
        inside_e=norms(xi + xs),
        inside_h=norms(hi + hs),
        outside_e=norms(xe),
        outside_h=norms(he),
    )
    if order:
        directions, weights = sphere(order)
    else:
        directions = rng.normal(size=(angles, 3))
        directions /= np.linalg.norm(directions, axis=1)[:, None]
        weights = np.full(angles, 4 * np.pi / angles)
    far = a.far(directions)
    empty = a.far(directions, a.m)
    csc = weights @ np.sum(abs(far) ** 2, axis=1)
    null = weights @ np.sum(abs(empty) ** 2, axis=1)
    report.update(far_samples=len(weights), null_amplitude_rel=float(np.sqrt(null.sum() / csc.sum())))
    if order:
        fwd = a.far(a.d[::2])
        ext = 4 * np.pi * np.einsum("sks,sk->s", fwd[np.arange(len(a.d)) // 2], a.e).imag
        report.update(
            order=order,
            csca_um2=(csc * (a.wave / (2 * np.pi)) ** 2).tolist(),
            cext_um2=(ext * (a.wave / (2 * np.pi)) ** 2).tolist(),
            energy_max=float(abs(csc / ext - 1).max()),
        )
    if mode_check:
        rays = directions[:mode_check]
        ref = from_t(folder, a, rays)
        report.update(
            t_rays=len(rays),
            t_vs_currents_rel=float(
                np.linalg.norm(ref - far[: len(rays)]) / np.linalg.norm(far[: len(rays)])
            ),
        )
    report["elapsed_s"] = time.perf_counter() - t0
    return report


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--targets", type=int, default=96)
    p.add_argument("--angles", type=int, default=160)
    p.add_argument("--order", type=int, default=0)
    p.add_argument("--mode-check", type=int, default=0)
    p.add_argument("--threads", type=int, default=1)
    args = p.parse_args()
    with threadpool_limits(args.threads):
        report = verify(args.folder, args.targets, args.angles, args.order, args.mode_check)
    (args.folder / "audit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))
