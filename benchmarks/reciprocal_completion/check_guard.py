import numpy as np

from checked_completion import checked


def check():
    rng = np.random.default_rng(20261222)
    s = {}
    for n in (1, 2, 3, 7, 10, 31, 32, 55, 120):
        v = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))[0]
        s[n] = v @ v.T
    s["singular"] = np.diag([1.0, -1.0] * 10)
    s["identity"] = np.eye(40)
    s["phase"] = np.exp(0.61j) * np.eye(42)
    s["dissipative"] = 0.57 * s[55]
    # The first emissions are exactly those of a reciprocal lossless S.
    # An error in the invisible half slips past the first test.
    from completion import basis

    q, h = basis(32)
    s["hidden"] = s[32] + h @ (0.2 * np.eye(16)) @ h.conj().T

    def forward(y):
        return {k: s[k] @ v for k, v in y.items()}

    for los, rec in [(True, True), (True, False), (False, True)]:
        a, c = checked(
            forward, {k: len(v) for k, v in s.items()}, lossless=los, reciprocal=rec, tolerance=0.01
        )
        delta = max(np.linalg.norm(a[k] - v) / np.linalg.norm(v) for k, v in s.items())
        if los and rec:
            assert c["sectors"]["hidden"]["choice"] == "fallback"
            assert c["sectors"]["dissipative"]["choice"] == "complete"
            assert c["sectors"]["phase"]["choice"] == "inferred"
        else:
            assert c["used"] == c["full"]
        assert delta < 1e-12
        print("synthetic", los, rec, delta, c["used"], c["full"], flush=True)


if __name__ == "__main__":
    check()
