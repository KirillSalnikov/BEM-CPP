"""Compare each incident and outgoing transform to a dense plane-wave integral."""

import numpy as np

from bem_reciprocal import Pack, br, grid, po

if po is None:
    raise SystemExit("Set MBS_ROOT to the MBS-fast repository root")


def test():
    from tmatrix_incident import regular_fields
    L = 6
    x = 3
    g, w = grid(18)
    pos = np.array([[0.15, 0.22, 0.11], [0.31, 0.2, 0.3], [0.4, 0.0, 0.3], [0.55, 0.6, -0.4]])
    d = g[:, :3]
    modes = br.modes(L)
    V = br.transverse_harmonics(d, L)
    frames = g[:, 3:].reshape(-1, 2, 3)
    plane = np.concatenate((frames, np.cross(d[:, None, :], frames)), axis=2)
    e = np.exp(1j * x * (pos @ d.T))
    b = np.einsum("pi,ija->paij", e, plane).reshape(len(pos) * 6, -1)
    vp = V * np.repeat(w, 2)[:, None]
    dense = b @ vp
    regular = np.stack(
        [
            4 * np.pi * 1j ** (l - p) * regular_fields(pos, (p, l, m), x).ravel()
            for p, l, m in modes
        ],
        axis=1,
    )
    err = np.linalg.norm(regular - dense) / np.linalg.norm(dense)
    print("fixed wave error", err)
    assert err < 2.0e-12
    a = Pack(x, L, g, w, pos, 1.0)
    # Check the convention using a separate direct projection.
    rng = np.random.default_rng(42)
    f = rng.normal(size=len(g) * 2) + 1j * rng.normal(size=len(g) * 2)
    out = vp.conj().T @ f
    for key, sign, u, p in a.trans:
        idx = a.tbl[key]
        j = [modes.index((k, l, m)) for l, m, k in idx]
        phase = np.exp(1j * idx[:, 1] * np.pi / 6)
        az = phase * 1j ** (idx[:, 0] - idx[:, 2])
        U = np.eye(len(p)) if u is None else u
        rhs = dense[:, j] @ ((U * az.conj()[:, None]) * (1j**p))
        r = -2j * x * ((U.T @ (az * out[j])) * ((-1j) ** p))
        assert np.linalg.norm(r - a.left[key, sign] @ f) < 1e-11
        assert np.linalg.norm(rhs.T * 1.0 / (4 * np.pi) - a.rhs[key, sign]) < 1e-11
    print("verified", a.sizes)


if __name__ == "__main__":
    test()
