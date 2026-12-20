"""Independent Monte Carlo stress test for a fixed (p,r) trace guarantee."""

import numpy as np
from scipy.special import gammainc, gammaincinv

from energy_probe import probe, upper_from_gram


def check():
    rng = np.random.default_rng(9520714)
    for p, r, conf in [(8, 3, 0.05), (8, 3, 0.05 / 7), (3, 1, 0.05), (1, 3, 0.05), (16, 4, 0.01)]:
        k = p * r
        # The self-normalized hinge uses E[(b-G)_+].
        b = gammaincinv(k, conf) / k
        t = gammainc(k + 1, b * k) / conf
        q = gammaincinv(p, conf)
        assert 0 < t < b
        for w in [
            [1.0],
            [0.999, 0.001],
            [0.5, 0.5],
            [0.334, 0.333, 0.333],
            [0.7] + [0.01] * 30,
            [0.25] * 4,
            [1.0 / 32] * 32,
        ]:
            a = np.asarray(w)

            def pulse(y):
                return {0: np.diag(np.sqrt(a)) @ y[0] + y[0]}

            Z = np.eye(len(w)) * 2

            # Cases with arbitrary exact maps, including linear rank deficiency.
            def response(y):
                return {0: Z @ y[0] - np.diag(np.sqrt(a)) @ y[0]}

            report = probe(response, {0: Z}, {0: 1}, p=p, failure=conf, seed=2177101)
            assert np.allclose(
                report["gram"]["spectrum"],
                np.maximum(0.0, report["gram"]["spectrum"]),
                atol=1.0e-10,
            )
            assert abs(sum(report["energies"]) - sum(report["gram"]["spectrum"])) < 1e-10
            nexp = 0
            bad = 0
            for it in range(10):
                shape = (256, len(w), p)
                z = (rng.normal(size=shape) + 1j * rng.normal(size=shape)) * np.sqrt(
                    a[None, :, None] * 0.5
                )
                W = np.swapaxes(z.conj(), 1, 2) @ z
                tr = np.trace(W, axis1=-2, axis2=-1).real / p
                large = np.linalg.eigvalsh(W)[:, -1]
                upper = np.maximum(tr / t, r * large / q)
                bad += int(np.sum(upper < 1.0))
                nexp += len(W)
                if it == 0:
                    g = upper_from_gram(100, W[0], conf, r)
                    assert np.isclose(upper[0], max(g["peak"], g["bulk"]))
            print(p, r, conf, len(w), bad, nexp)
            assert bad / nexp < conf + 5 * np.sqrt(conf / nexp)
    print("Gram checks passed")


if __name__ == "__main__":
    check()
