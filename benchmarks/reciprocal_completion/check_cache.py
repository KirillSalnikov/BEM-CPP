"""Streaming and resident incident bases must give identical packet responses."""

import numpy as np

import bem_reciprocal as fast
from bem_reciprocal import grid, rel

if fast.po is None:
    raise SystemExit("Set MBS_ROOT to the MBS-fast repository root")
rng = np.random.default_rng(74471)
points = rng.normal(size=(12, 3))
x0, y0, z0 = points.T
pts = np.vstack(
    [
        np.column_stack(
            (x0 * np.cos(a) - y0 * np.sin(a), x0 * np.sin(a) + y0 * np.cos(a), sign * z0)
        )
        for a in np.arange(6) * np.pi / 3
        for sign in (-1, 1)
    ]
)
pts = np.r_[pts, [[0, 0, 1.0], [0, 0, -1.0], [0, 0, 0.0]]]
# Test the complex linear response at all independent channels.
g, w = grid(12)
x = 3
u = rng.normal(size=(len(pts) * 6, 2)) + 1j * rng.normal(size=(len(pts) * 6, 2))
v = rng.normal(size=(2, len(g) * 3)) + 1j * rng.normal(size=(2, len(g) * 3))


def action(z):
    return ((z @ u) @ v).reshape(2, len(g), 3), dict(strict_residual_x=0, strict_residual_y=0)


reference = {}
# A random linear action isn't D6h symmetric. Compare identical packets
# across implementations for each excitation scheme independently.
for limit, fold in [(1, False), (0, False), (1, True), (0, True)]:
    b = fast.Pack(x, 7, g, w, pts, limit, fold)
    if fold:
        assert b.compact < 0.2 * b.width
    for mode in [False, True, "checked", "support", "cylinder", "hex"]:
        y, r = b.execute(action, mode, adaptive=mode in ("support", "checked", "cylinder", "hex"))
        if mode not in reference:
            reference[mode] = y
        z = reference[mode]
        print("cache", limit, fold, mode, rel(y, z))
        assert rel(y, z) < 1e-10
