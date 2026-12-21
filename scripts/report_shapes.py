"""Reduce sphere and Greek validation runs to compact, reproducible tables."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

from . import facets
from .validate_shapes import ADDA, errors


def table(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def numbers(result, ref, prefix):
    err = errors(result, ref)
    return {
        f"{prefix}_{name}": err[name]
        for name in ("max_percent", "element", "angle_deg", "m11_max_percent", "m11_back_percent")
    }


def reduce_greek(bem_roots, iitm, out):
    obj = facets.ROOT / "examples/greek.obj"
    geom = sha256(obj.read_bytes()).hexdigest()
    with np.load(ADDA) as data:
        theta = data["theta_deg"]
        adda = dict(zip(data["ka"], data["mueller_um2_per_sr"]))
    curves = dict(theta_deg=theta)
    labels = set()

    def register(label, data):
        if label in labels:
            raise ValueError(f"duplicate entry {label}")
        labels.add(label)
        np.testing.assert_allclose(theta, data["theta_deg"], rtol=0, atol=1e-12)
        a = data["mueller_um2_per_sr"]
        if a.shape != (len(theta), 4, 4) or np.any(a[:, 0, 0] <= 0) or not np.isfinite(a).all():
            raise ValueError(f"invalid reference {label}")
        curves[label] = a
        return facets.Result({}, theta, a)

    references = {x: {} for x in adda}
    for path in sorted(iitm.glob("k*_L*r*t*.npz")):
        with np.load(path) as data:
            r = json.loads(str(data["report"]))
            if (r.get("cpu_max_percent") or 0.0) > 0.01:
                raise ValueError(f"{path}: inconsistent with the CPU run on the same grid")
            if r.get("emulate55") and r.get("cpu_max_percent") is None:
                raise ValueError(f"{path}: check the emulated product against CPU first")
            result = register(path.stem, data)
        x = r["ka"]
        key = (
            r["order"],
            r["nr"],
            r["nt"],
            r.get("device", "cpu") == "cpu",
            not r.get("emulate55"),
            not r.get("mixed_lu"),
        )
        if key in references[x]:
            raise ValueError(f"duplicate IITM case {x} {key}")
        references[x][key] = result, r, path.stem
    itable = []
    best = {}
    for x, refs in references.items():
        best[x] = refs[max(refs)]
        previous = None
        for key in sorted(refs):
            result, r, label = refs[key]
            row = dict(
                ka=x,
                label=label,
                device=r.get("device", "cpu"),
                emulate55=bool(r.get("emulate55")),
                mixed_lu=bool(r.get("mixed_lu")),
                cpu_max_percent=r.get("cpu_max_percent"),
                **{k: r[k] for k in ("order", "nr", "nt", "threads", "elapsed_s", "ldr", "m11_back")},
            )
            if r.get("elapsed_estimated_after_resume"):
                row["elapsed_s"] = None
            row.update(numbers(result, adda[x], "adda"))
            row.update(numbers(result, best[x][0].matrix, "last"))
            if previous is not None:
                row.update(step_previous=previous[2], **numbers(previous[0], result.matrix, "step"))
            itable.append(row)
            previous = refs[key]
    table(out / "iitm.csv", itable)
    rows = []
    for folder in bem_roots:
        for path in sorted(folder.glob("greek_*/summary.json")):
            r = json.loads(path.read_text())
            x = r["ka"]
            if r["mesh"]["sha256"] != geom or (r["index"], r["loss"], r["wavelength_um"]) != (
                1.6,
                0.002,
                1.064,
            ):
                raise ValueError(f"different material or boundary at {path}")
            label = path.parent.name
            with np.load(path.parent / "mueller.npz") as data:
                result = register(label, data)
            row = dict(ka=x, label=label)
            row.update(
                {
                    name: r.get(name)
                    for name in (
                        "profile",
                        "points",
                        "order",
                        "device",
                        "bits",
                        "threads",
                        "gpu_weights",
                        "degree",
                        "density",
                        "padding",
                        "quadrature",
                        "reach",
                        "wall_s",
                        "csca",
                        "cext",
                        "ldr",
                        "m11_back",
                        "reciprocity",
                        "residual_max",
                    )
                }
            )
            row.update(ref=r["mesh"]["ref"], iitm_reference=best[x][2])
            row.update(numbers(result, best[x][0].matrix, "iitm"))
            row.update(numbers(result, adda[x], "adda"))
            rows.append(row)
    if not rows:
        raise ValueError("missing BEM outputs")
    rows.sort(key=lambda r: (r["ka"], r["profile"], r["device"], r["bits"]))
    table(out / "comparison.csv", rows)
    np.savez_compressed(out / "curves.npz", **curves)
    for row in rows:
        if row["profile"] in ("p2", "s3", "r1p1"):
            print(
                f"{row['label']:<27} {row['points']:5d}  {row['iitm_reference']} {row['iitm_max_percent']:.4f}%  ADDA {row['adda_max_percent']:.4f}%"
            )


def reduce_mie(root, out):
    rows = []
    for path in sorted(root.glob("sphere_*/summary.json")):
        r = json.loads(path.read_text())
        record = {
            k: r[k]
            for k in (
                "ka",
                "points",
                "order",
                "threads",
                "bits",
                "device",
                "csca",
                "cext",
                "residual_max",
                "reciprocity",
                "residual_columns",
                "ldr",
            )
        }
        record.update(ref=r["mesh"]["ref"], triangles=r["mesh"]["triangles"])
        record.update({k: v for k, v in r["mie"].items() if k != "per_element_percent"})
        rows.append(record)
    if not rows:
        raise ValueError("missing sphere checks")
    table(out / "mie.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bem", type=Path, nargs="+", required=True)
    parser.add_argument("--iitm", type=Path, required=True)
    parser.add_argument("--sphere", type=Path)
    parser.add_argument("--out", type=Path, default=ADDA.parent)
    a = parser.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    reduce_greek(a.bem, a.iitm, a.out)
    if a.sphere:
        reduce_mie(a.sphere, a.out)


if __name__ == "__main__":
    main()
