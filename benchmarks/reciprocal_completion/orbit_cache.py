"""C6h action on regular incident fields at the prism's quadrature points."""

import numpy as np


class OrbitCache:
    """Represent [E,H] at one node per orbit, before scaling and sector packing."""

    def __init__(self, points):
        points = np.asarray(points, dtype=float)
        if (
            points.ndim != 2
            or points.shape[1] != 3
            or not points.size
            or not np.isfinite(points).all()
        ):
            raise ValueError("need a finite, nonempty array of xyz coordinates")
        x, y, z = points.T
        radius = float(np.max(np.abs(points)))
        if not radius:
            radius = 1.0
        # The sector boundary can be chosen freely. Keep it off symmetry planes.
        r = np.floor(np.arctan2(y, x) * (3 / np.pi) + 0.571).astype(int) % 6
        b = (z < 0).astype(int)
        # Keep polar samples in their original frame, including the origin.
        axis = np.hypot(x, y) <= 1e-6 * radius
        b[axis] = r[axis] = 0
        angle = r * (np.pi / 3)
        c, s, sz = np.cos(angle), np.sin(angle), 1 - 2 * b
        canonical = np.column_stack((c * x + s * y, c * y - s * x, sz * z))
        # Rounding builds keys only. Evaluate at an actual representative.
        keys = np.rint(canonical / radius / (128 * np.finfo(float).eps)).astype(np.int64)
        keys[axis, 0] = 2**56 + np.arange(np.count_nonzero(axis))
        _, first, rev = np.unique(keys, axis=0, return_index=True, return_inverse=True)
        self.rev = rev.ravel()
        self.reps = np.ascontiguousarray(canonical[first])
        rx, ry, rz = self.reps[self.rev].T
        restored = np.column_stack((c * rx - s * ry, s * rx + c * ry, sz * rz))
        self.error = float(np.max(np.abs(restored - points))) / radius
        if not self.error < 1e-13:
            raise ArithmeticError("C6h orbit reconstruction failed")
        self.count = np.bincount(self.rev).astype(float)
        self.group = 2 * r + b
        # Under z reflection E rotates by pi with parity (-1)^h,
        # H has the opposite parity. h = (l + m + p) mod 2.
        self.c, self.s, self.sz = c * sz, s * sz, sz
        m6, h = np.divmod(np.arange(8), 2)
        rot, mir = np.divmod(np.arange(12)[:, None], 2)
        self.characters = np.exp(1j * np.pi / 3 * rot * m6) * (1 - 2 * mir * h)

    def norm2(self, d):
        a = d.view(np.float64).reshape(-1, 12)
        return self.count @ np.einsum("ij,ij->i", a, a)

    def expand(self, fields, out):
        """Apply the eight characters once, then rotate each vector in xyz."""
        table = (self.characters @ fields).reshape(12, -1, 6)
        values = table[self.group, self.rev]
        full = out.reshape(-1, 6)
        for k in (0, 3):
            full[:, k] = self.c * values[:, k] - self.s * values[:, k + 1]
            full[:, k + 1] = self.s * values[:, k] + self.c * values[:, k + 1]
            full[:, k + 2] = values[:, k + 2]
        full[:, 3:] *= self.sz[:, None]
