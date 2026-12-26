"""Read regular-wave blocks and compare two calculations in a common convention."""

from pathlib import Path
import argparse
import json
import re
import numpy as np


def column_cavity(tag):
    """Return μ from native BEM or IITM D6h headers, rejecting through-bores."""
    if tag == "IITMPLN1" or re.fullmatch(r"IITMHEX[1-6]", tag):
        return 0.0
    m = re.fullmatch(r"IITMCAV[2-6]_(\d+(?:\.\d*)?|\.\d+)([eE][+-]?\d+)?", tag)
    if m:
        mu = float(tag[9:])
        if 0 < mu < 1:
            return mu
    raise ValueError(f"invalid column geometry tag {tag}")


def block_cavity(path):
    with path.open("rb") as f:
        return column_cavity(f.readline(512).decode().partition(" ")[0])


def load(path, *, expected_mu=None):
    with path.open("rb") as f:
        header = f.readline().decode().split()
        completed = int(f.readline())
        offset = f.tell()
    magic, x, m, aspect, lmax, nr, nt, s, p, n = header
    lmax, s, p, n, nr = map(int, (lmax, s, p, n, nr))
    mu = column_cavity(magic)
    if expected_mu is not None and not np.isclose(mu, expected_mu, atol=0, rtol=2e-15):
        raise ValueError(f"inconsistent cavity parameter {mu} in {path}, expected {expected_mu}")
    if completed != nr:
        raise ValueError(f"not a complete hexagonal column {path}")
    ell, mm = np.array([(l, m) for l in range(1, lmax + 1) for m in range(-l, l + 1) if m % 6 == s]).T
    if len(ell) != n or path.stat().st_size != offset + 16 * n * n:
        raise ValueError(f"block size {path}")
    table = np.memmap(path, mode="r", dtype=np.complex128, offset=offset, shape=(n, n), order="F")
    return (float(x), complex(m.replace("i", "j")), float(aspect), s, p), ell, mm, table


def block_error(left, right):
    x, ell, mm, a = load(left)
    y, _, _, b = load(right, expected_mu=block_cavity(left))
    if x != y:
        raise ValueError(f"incompatible parameters {x} and {y}")
    n = min(len(a), len(b))
    aa = bb = diff = tail = tt = 0.0
    by_order = np.zeros(ell[-1] + 1)
    for i in range(0, n, 96):
        sl = slice(i, min(i + 96, n))
        u, v = a[:n, sl], b[:n, sl]
        aa += np.sum(abs(u) ** 2)
        bb += np.sum(abs(v) ** 2)
        d = abs(u - v) ** 2
        diff += np.sum(d)
        by_order += np.bincount(ell[sl], weights=d.sum(0), minlength=len(by_order))
    for k, j in [(a, 0), (b, 1)]:
        tv = 0.0
        for i in range(0, len(k), 96):
            s = slice(i, i + 96)
            tv += np.sum(abs(k[n:, s]) ** 2)
        for i in range(n, len(k), 96):
            tv += np.sum(abs(k[:n, i : i + 96]) ** 2)
        if j:
            tt = tv
        tail += tv
    return dict(
        block=left.stem,
        modes=n,
        norm_square=float(bb + tt),
        common_power_ratio=float(aa / bb),
        common_error=float(np.sqrt(diff / bb)),
        full_error=float(np.sqrt((diff + tail) / (bb + tt))),
        tail=float(np.sqrt(tail / (bb + tt))),
        squared_by_input_l=by_order.tolist(),
    )


def compare(left, right, partial=False):
    data = []
    for s in range(4):
        for p in (0, 1):
            name = f"s{s}p{p}.bin"
            if partial and not ((left / name).is_file() and (right / name).is_file()):
                continue
            r = block_error(left / name, right / name)
            r["multiplicity"] = 2 if s in (1, 2) else 1
            data.append(r)
            print(
                name,
                *(
                    f"{x}={r[x]:.7g}"
                    for x in ["common_power_ratio", "common_error", "tail", "full_error"]
                ),
                flush=True,
            )
    total = sum(r["norm_square"] * r["multiplicity"] for r in data)
    diff = sum(r["norm_square"] * r["multiplicity"] * r["full_error"] ** 2 for r in data)
    if not total:
        raise ValueError("no nonzero reference")
    return dict(count=len(data), relative_frobenius=float(np.sqrt(diff / total)), blocks=data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    res = compare(args.left, args.right, args.partial)
    print("relative Frobenius", res["relative_frobenius"], "blocks", res["count"])
    if args.out:
        args.out.write_text(json.dumps(res, indent=2, allow_nan=False) + "\n")
