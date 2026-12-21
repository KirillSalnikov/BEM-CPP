"""Isolate IITM GEMM emulation and LU on a fixed Greek OBJ and material."""

import argparse
import json
from pathlib import Path

import numpy as np

from .report_shapes import table
from .validate_shapes import ADDA


def reduce(source, out):
    out.mkdir(exist_ok=True, parents=True)
    records = []
    arrays = {}
    with np.load(ADDA.with_name("curves.npz")) as data:
        theta = data["theta_deg"]
        arrays["theta_deg"] = theta
        for key in ("k5.23_L18r136t182", "k5.23_L36r220t304"):
            arrays[key] = data[key]
    tiny = "k5.23_L36r10t64"
    with np.load(source / (tiny + ".npz")) as f:
        np.testing.assert_array_equal(theta, f["theta_deg"])
        arrays[tiny] = f["mueller_um2_per_sr"]

    def compare(key, values, fields):
        label = f"{key}_{'em55' if fields['emulate55'] else 'cuda'}"
        label += "_mixed" if fields["mixed_lu"] else "_fp64lu"
        if label in arrays:
            raise ValueError(f"duplicate {label}")
        a = arrays[key]
        if values.shape != a.shape or np.any(a[:, 0, 0] <= 0) or not np.isfinite(values).all():
            raise ValueError(f"invalid angular table for {label}")
        arrays[label] = values
        d = 100 * np.abs(values - a) / a[:, :1, :1]
        h, i, j = np.unravel_index(d.argmax(), d.shape)
        records.append(
            dict(
                label=label,
                cpu=key,
                **fields,
                max_percent=d[h, i, j],
                element=f"M{i + 1}{j + 1}",
                theta_deg=theta[h],
                m11_back=values[-1, 0, 0],
                m11_cpu_back=a[-1, 0, 0],
            )
        )

    for path in sorted(source.glob(tiny + "_*.npz")):
        with np.load(path) as f:
            report = json.loads(str(f["report"]))
            np.testing.assert_array_equal(theta, f["theta_deg"])
            compare(tiny, f["mueller_um2_per_sr"], {k: report[k] for k in ("emulate55", "mixed_lu")})
    for path in sorted(source.glob("greek-pair-*.npz")):
        with np.load(path) as f:
            report = json.loads(str(f["report"]))
            if report["ka"] != 5.23 or report["device"] != "cuda":
                raise ValueError(f"expected CUDA and ka=5.23, got {path}")
            key = "k5.23_L%dr%dt%d" % tuple(report["case"])
            positions = np.rint(theta * 10).astype(int)
            np.testing.assert_allclose(theta, f["theta_deg"][positions], atol=1e-12, rtol=0.0)
            # Original diagnostic runs used mixed LU before it became optional.
            compare(
                key,
                f["iitm"][positions],
                dict(emulate55=report["emulate55"], mixed_lu=report.get("mixed_lu", True)),
            )
    if len(records) < 4:
        raise ValueError("the four arithmetic combinations are needed")
    table(out / "arithmetic.csv", records)
    np.savez_compressed(out / "arithmetic.npz", **arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, default=ADDA.parent)
    args = parser.parse_args()
    reduce(args.folder, args.out)
