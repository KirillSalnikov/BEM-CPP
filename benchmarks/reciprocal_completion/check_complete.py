import numpy as np

from completion import reconstruct_symmetric_unitary


def check():
    rng = np.random.default_rng(20261220)
    s = {}
    for n in (1, 2, 3, 7, 10, 31, 32, 55, 120):
        # Any unitary V gives a symmetric unitary V V^T.
        v = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))[0]
        s[n] = v @ v.T
    s["singular"] = np.diag([1.0, -1.0] * 10)
    s["identity"] = np.eye(40)

    def forward(y):
        return {k: s[k] @ v for k, v in y.items()}

    for low in (0, 1, 7, 21):
        for anchor in (True, False):
            a, c = reconstruct_symmetric_unitary(
                forward,
                {k: len(v) for k, v in s.items()},
                0.1,
                fixed={k: min(len(v), low) for k, v in s.items()},
                lossless=True,
                reciprocal=True,
                anchor=anchor,
            )
            delta = max(np.linalg.norm(a[k] - v) / np.linalg.norm(v) for k, v in s.items())
            assert delta < 1e-12
            if low == 0:
                assert c["extra"] >= 10 and c["min_singular"] < 1e-10
            print("fixed", low, "anchor", anchor, "worst", delta, "extra", c["extra"])
    for lossless, rec in [(True, False), (False, True), (False, False)]:
        try:
            reconstruct_symmetric_unitary(forward, {1: 1}, lossless=lossless, reciprocal=rec)
        except ValueError:
            pass
        else:
            raise AssertionError


if __name__ == "__main__":
    check()
