from pathlib import Path

import numpy as np

from support_check import guarded

P = Path(__file__).parent


def check(pack, fit):
    rng = np.random.default_rng(864788)

    def unit(n):
        Q = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))[0]
        return Q.T @ Q

    def tab(n):
        a = np.arange(n)
        return np.stack((a + 1, 0 * a, a % 2), axis=1)

    n = 72
    u = unit(n)
    v = unit(n)
    hidden = np.eye(n, dtype=complex)
    hidden[0, 0] = 1j
    hidden[-1, -1] = -1.0
    exact = np.eye(n, dtype=complex)
    exact[:8, :8] = unit(8)
    values = {
        "general": u,
        "absorbing": v * 0.63,
        "asym": rng.random((n, n)) * 1j,
        "hidden": hidden,
        "exact": exact,
        "one": unit(1),
        "two": unit(2),
        "small": unit(5),
    }
    modes = {k: tab(len(a)) for k, a in values.items()}
    for los, rec in [(True, True), (True, False), (False, True)]:

        def solve(d):
            return {k: values[k] @ v for k, v in d.items()}

        y, info = guarded(
            solve,
            modes,
            (16.0, 9.0),
            lossless=los,
            reciprocal=rec,
            tolerance=1e-8,
            cut=0.45,
            padding=(0.0, 2.0, 4.0, None),
            pack_checks=pack,
            fit=fit,
        )
        err = max(np.linalg.norm(y[k] - a) for k, a in values.items())
        print("synthetic", los, rec, err, info["used_packed"], flush=True)
        assert err < 1e-11
        if los and rec:
            assert info["sectors"]["hidden"][0]["choice"] == "expand"
            assert info["sectors"]["exact"][0]["choice"] == "inferred"
            assert info["sectors"]["absorbing"][0]["choice"] == "complete"
            assert info["sectors"]["asym"][0]["choice"] == "complete"
            assert info["sectors"]["general"][0]["extra"] > 0
        else:
            assert info["used_packed"] == n
    print("synthetic validated", flush=True)


if __name__ == "__main__":
    for fit in ("average", "joint"):
        for pack in (False, True):
            check(pack, fit)
