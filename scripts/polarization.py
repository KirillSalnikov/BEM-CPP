"""Generate the signed polarization contribution explorer, with no external assets."""

import json
from pathlib import Path

import numpy as np

from .diagnose import angular_windows, effects, partition, order_series
from .report import DIRECTORY, read

DOC = Path(__file__).resolve().parents[1] / "doc"
FIELDS = ["m44_at_peak", "m44_at_180", "m22_at_180", "m11_at_180", "ldr", "squared_t_share"]


def cells(directory, key, data, a, b):
    with np.load(directory / (key + "_pair.npz"), allow_pickle=False) as archive:
        z = archive["data"]
        col = dict(zip(archive["labels"].tolist(), np.moveaxis(z, 2, 0)))
    size = int(data["ka"]) // 20
    n, l = np.indices(z.shape[:2])
    idx = np.maximum(0, (n - 1) // size), np.maximum(0, (l - 1) // size)
    m11, m22 = col["M11_1"], col["M22_1"]
    ratio = (b[-1, 0] - b[-1, 1]) / (b[-1, 0] + b[-1, 1])
    ldr = (m11 - m22 - ratio * (m11 + m22)) / (a[-1, 0] + a[-1, 1])
    sq = col["squared_diff"]
    rows = []
    for weights in (col["M44_0"], col["M44_1"], m22, m11, ldr, sq / sq.sum()):
        grid = np.zeros((idx[0].max() + 1, idx[1].max() + 1))
        np.add.at(grid, idx, weights)
        rows.append(dict(values=grid.tolist(), absolute=float(np.abs(weights).sum())))
    return dict(width=size, maps=rows)


def payload(directory=DIRECTORY):
    meta, curves = read(directory)
    controls = list(effects(meta, curves))
    backward = list(order_series(meta, curves))
    records = json.loads((directory / "attribution.json").read_text())
    output = {}
    for key in sorted(records, key=lambda x: (records[x]["ka"], records[x]["order"], x)):
        data = records[key]
        k = int(data["ka"])
        if k < 80:
            continue
        a, b = np.array(data["left"]), np.array(data["right"])
        peak = data["angles"][0]
        if len(data["angles"]) != 2:
            raise ValueError("two targets expected")
        if key in curves:
            np.testing.assert_allclose(curves[key][[round(peak * 10), 1800]][:, [0, 2, 5]], b)

        def values(rows):
            x, y, z = rows[-1]
            return [rows[0, 2], z, y, x, (x - y) / (x + y)]

        groups = {}
        for row in partition(data):
            groups.setdefault(row["group"], []).append([row["bin"]] + [row[col] for col in FIELDS])
        heat = cells(directory, key, data, a, b)
        p = meta[key]["params"]
        row = dict(ka=k, trial=f"fast{k}", reference=key, L=p["order"], nr=p["nr"], nt=p["nt"])
        windows = list(angular_windows(meta, curves, row))
        totals = np.array([np.sum(item["values"]) for item in heat["maps"]])
        for series in groups.values():
            total = np.sum(np.array(series)[:, 1:], axis=0)
            np.testing.assert_allclose(total, totals, rtol=2e-9, atol=1e-10)
            np.testing.assert_allclose(
                total[:5],
                np.subtract(values(a), values(b)),
                atol=6e-6 * max(a[:, 0].max(), b[:, 0].max()),
            )
            np.testing.assert_allclose(total[-1], 1.0, rtol=2e-10)
        output[key] = dict(
            ka=k,
            peak=peak,
            order=data["order"],
            internal=meta[key]["params"]["order"],
            left=values(a),
            right=values(b),
            base=[*b[:, 0], b[1, 0], b[1, 0]],
            closure=data["closure"],
            t=data["common_t_relative"],
            groups=groups,
            heat=heat,
            windows=windows,
            controls=[r for r in controls if r["ka"] == k],
            backward=[r for r in backward if r["ka"] == k],
        )
    return output


def main():
    raw = json.dumps(payload(), allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    common = (DOC / "resources.template.html").read_text()
    style = common.split("<style>")[1].split("</style>")[0]
    icon = common.split("<header>")[1].split("</svg>")[0] + "</svg>"
    source = (DOC / "polarization.template.html").read_text()
    if "</" in raw or source.count("__DATA__") != 1:
        raise ValueError("unexpected embedding data")
    (DOC / "polarization.html").write_text(
        source.replace("__DATA__", raw).replace("__ICON__", icon).replace("__STYLE__", style)
    )


if __name__ == "__main__":
    main()
