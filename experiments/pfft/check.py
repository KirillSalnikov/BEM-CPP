"""Compare both FFT paths against all rows of the existing Nyström operator."""

import sys

import numpy as np

from trial import parse, trial, rel


def check_pair():
    rng = np.random.default_rng(42)
    for loss in (0.0, 0.009653489):
        args = parse(["--cuda", "--threads", "2", "--block", "7", "--check", "5000"])
        args.loss = loss
        args.plan = True
        plan = trial(args, paired=True)
        args.plan = False
        n = plan["points"]
        x = rng.normal(size=(2, 4 * n)) + 1j * rng.normal(size=(2, 4 * n))
        x[1] *= 1e-3

        def single(out, pts, lib, op, apply, reference, pick):
            return [(apply(u), apply(u, True), reference(u).ravel()) for u in x]

        expected = trial(args, run=single)

        def both(out, pts, lib, op, apply, reference, pick):
            assert out["device_gib"] >= plan["near_device_gib"] + plan["grid_estimate_gib"]
            y = apply(x)
            exact = apply(x, True)
            for i, (ref, direct, original) in enumerate(expected):
                errors = (rel(y[i], ref), rel(exact[i], direct), rel(exact[i], original))
                print(f"{loss=} column={i} paired errors {errors}")
                assert errors[0] < 3e-6 and errors[1] < 1e-12 and errors[2] < 1e-6

        trial(args, run=both, paired=True)


def check():
    for single in (False, True):
        args = parse(["--direct", "--refine", "--repeat", "1", "--check", "5000", "--threads", "2"])
        args.single = single
        args.loss = 0.009653489 if single else 0.0
        expected = []
        result = trial(args, expected)
        print(result)
        assert result["points"] == result["checked_sites"]
        assert result["direct_row_rel"] < (1e-6 if single else 1e-12)
        assert result["pfft_row_rel"] < 0.002
        assert result["wave_row_rel"] < 0.002
        assert result["code"] == 0 and result["converged"]
        assert result["corrected_row_residual"] < 3e-6

        for cuda in [False, True] if single and "--cuda" in sys.argv else [False]:
            for block in (1, 7):
                opts = parse(["--repeat", "1", "--threads", "2"])
                opts.single, opts.cuda, opts.block, opts.loss = single, cuda, block, args.loss
                opts.direct = cuda
                actual = []
                run = trial(opts, actual)
                if cuda:
                    assert run["direct_row_rel"] < 1e-6
                diff = max(rel(x, y) for x, y in zip(actual, expected, strict=True))
                print(f"{single=} {cuda=} {block=} {diff=}")
                assert diff < (3e-6 if single else 1e-12)


if __name__ == "__main__":
    check()
    if "--cuda" in sys.argv:
        check_pair()
