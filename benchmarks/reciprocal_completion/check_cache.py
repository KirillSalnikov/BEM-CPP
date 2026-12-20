"""Streaming and resident incident bases must give identical packet responses."""

import numpy as np

import bem_reciprocal as fast
from bem_reciprocal import grid, rel

if fast.po is None:
    raise SystemExit("Set MBS_ROOT to the MBS-fast repository root")
rng = np.random.default_rng(74471)
pts = rng.normal(size=(130, 3))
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
for limit in [1, 0]:
    b = fast.Pack(x, 7, g, w, pts, limit)
    for mode in [False, True, "checked", "support", "cylinder", "hex"]:
        y, r = b.execute(action, mode, adaptive=mode in ("support", "checked", "cylinder", "hex"))
        if mode not in reference:
            reference[mode] = y
        z = reference[mode]
        print("cache", limit, mode, rel(y, z))
        assert rel(y, z) < 1e-10
