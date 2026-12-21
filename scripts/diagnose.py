"""Separate changes in the solver, the angular expansion and the averaging engine."""

import argparse
import json
import math
from pathlib import Path
import numpy as np
from .report import DIRECTORY, difference, read, write_csv


def ablations():
    for k, order in ((80, 320), (100, 352)):
        base = f"iitm{k}"
        polar = f"ctrl{k}polar"
        higher = "iitm80_L320fine" if k == 80 else f"modes{k}L{order}"
        yield k, "surface_vs_iitm", f"fast{k}", base
        yield k, "surface_refinement", f"fast{k}", "precise80y" if k == 80 else "precise100x"
        yield k, "same_T_prefix", f"gauss_iitm{k}", base
        yield k, "same_T_complete", f"gauss_full{k}", f"large_iitm{k}"
        yield k, "disable_ID_series_growth", f"ctrl{k}plain", base
        yield k, "polar_nodes", polar, base
        yield k, "double_layers", f"ctrl{k}radial", polar
        yield k, "internal_L", higher, polar
        yield k, "surface_vs_high_L", f"fast{k}", higher
        yield k, "surface_vs_doubled_layers", f"fast{k}", f"ctrl{k}radial"
        for name in ("high", "fine", "refined"):
            yield k, f"surface_vs_{name}", f"fast{k}", f"ctrl{k}{name}"


def effects(cases, curves):
    for k, change, left, right in ablations():
        if left not in curves or right not in curves:
            continue
        row = difference(cases, curves, left, right)
        a, b = curves[left], curves[right]
        stats = difference(cases, curves, f"fast{k}", f"iitm{k}")
        angle = stats["theta_deg"]
        i = round(10 * angle)
        target = curves[f"fast{k}"][i, 5]
        gain = None
        if change == "internal_L":
            low, high = cases[right]["params"], cases[left]["params"]
            for field in ("nr", "nt", "contract"):
                if low[field] != high[field]:
                    raise ValueError(f"{field} changed in the internal order study")
            gain = 1 - abs(target - a[i, 5]) / abs(target - b[i, 5])
        yield dict(
            ka=k,
            change=change,
            trial=left,
            reference=right,
            max_over_m11=row["max_over_m11"],
            component=row["component"],
            theta_deg=round(row["theta_deg"], 1),
            ldr_rel=row["ldr_rel"],
            reference_ldr=row["reference_ldr"],
            trial_ldr=row["ldr"],
            fixed_angle=round(angle, 1),
            fixed_m44_trial=a[i, 5],
            fixed_m44_reference=b[i, 5],
            fraction_closed=gain,
        )


def backward(a, b):
    """Split backscatter exactly into total intensity and the polarization ratio.

    r = M44/M11 = (3d-1)/(1+d) for a reciprocal, isotropic ensemble
    with a mirror plane. The symmetric product rule is exact at finite
    differences. Evaluate r from M44, then check it independently using d.
    """
    m11, m22, m44 = np.array([a[-1], b[-1]])[:, [0, 2, 5]].T
    d = (m11 - m22) / (m11 + m22)
    ratio = m44 / m11
    residual = float(np.max(np.abs(ratio - (3 * d - 1) / (1 + d))))
    if residual > 2e-6:
        raise ValueError(f"backscatter identity violated by {residual}")
    scale = ratio.mean() * (m11[0] - m11[1])
    polar = m11.mean() * (ratio[0] - ratio[1])
    change = m44[0] - m44[1]
    np.testing.assert_allclose(scale + polar, change, rtol=2e-13, atol=1e-13)
    return dict(
        m11_rel=m11[0] / m11[1] - 1,
        ldr_left=d[0],
        ldr_right=d[1],
        delta_ldr=d[0] - d[1],
        m44_change=change,
        contribution_m11=scale,
        contribution_ratio=polar,
        backscatter_identity=residual,
    )


def order_series(cases, curves):
    for k in (20, 40, 80, 100):
        trial = f"fast{k}" if k >= 80 else f"prism{k}"
        rows = []
        seen = set()
        for key, info in cases.items():
            if info["ka"] != k or info["solver"] != "iitm":
                continue
            p = info["params"]
            if "contract" not in p or p.get("layer_lu", False) and k >= 80:
                continue
            L = p.get("order", p.get("L"))
            # Compare the same set of outgoing modes, including zero-filled tails.
            if p["contract"] != cases[trial]["params"]["order"]:
                continue
            signature = (L, p["nr"], p["nt"], p["contract"])
            if signature in seen:
                continue
            seen.add(signature)
            gap = difference(cases, curves, trial, key)
            rows.append(
                dict(
                    ka=k,
                    trial=trial,
                    reference=key,
                    L=L,
                    nr=p["nr"],
                    nt=p["nt"],
                    contract=p["contract"],
                    max_over_m11=gap["max_over_m11"],
                    component=gap["component"],
                    angle=round(gap["theta_deg"], 1),
                    **backward(curves[trial], curves[key]),
                )
            )
        yield from sorted(rows, key=lambda x: (x["L"], x["nr"], x["nt"]))


def ldr_prediction(series):
    """Diagnostics for a possible 1/L tail. Never blend in the target solution.

    Two lower orders predict the next computed value at fixed radial and
    polar grids. The asymptote is reported separately from the solver data.
    """
    groups = {}
    for row in series:
        key = tuple(row[k] for k in ["ka", "nr", "nt", "contract"])
        groups.setdefault(key, []).append(row)
    for key, rows in groups.items():
        for a, b, test in zip(rows, rows[1:], rows[2:]):
            l1, l2, l3 = (x["L"] for x in (a, b, test))
            y1, y2, y3 = (x["ldr_right"] for x in (a, b, test))
            limit = (l2 * y2 - l1 * y1) / (l2 - l1)
            predicted = limit + (y2 - limit) * l2 / l3
            yield dict(
                ka=key[0],
                nr=key[1],
                nt=key[2],
                contract=key[3],
                L1=l1,
                L2=l2,
                L_test=l3,
                LDR1=y1,
                LDR2=y2,
                LDR_predicted=predicted,
                LDR_test=y3,
                prediction_error=predicted - y3,
                last_step=y2 - y3,
                conditional_limit=limit,
                surface=test["ldr_left"],
            )


def integrate(values, windows):
    """Integrate columns over 2π d(cos θ) by a cosine interpolant.

    On the uniform 1801-angle grid the integrals of Mueller elements
    and their products are exact up to rounding for L <= 450.
    """
    count = len(values) - 1
    series = np.fft.rfft(np.concatenate((values, values[-2:0:-1])), axis=0).real / count
    series[[0, -1]] *= 0.5
    # T_0 integrates to T_1. T_1 integrates to T_2/4 + const.
    # For n>1 integrate T_n to T_{n+1}/(2n+2) - T_{n-1}/(2n-2).
    antiderivative = np.zeros((len(series) + 1, series.shape[1]))
    antiderivative[1:] = series
    antiderivative[1] *= 2
    antiderivative[1:-2] -= series[2:]
    antiderivative[1:] /= 2 * np.arange(1, count + 2)[:, None]
    theta = np.deg2rad(np.array(windows).reshape(-1))
    basis = np.cos(theta[:, None] * np.arange(len(antiderivative)))
    return 2 * np.pi * ((basis[::2] - basis[1::2]) @ antiderivative)


def angular_windows(cases, curves, row):
    a, b = [curves[row[field]] for field in ("trial", "reference")]
    k = row["ka"]
    dense = curves[{80: "precise80y", 100: "precise100x"}.get(k, row["trial"])]
    windows = [(0, 180), (0, 10), (10, 90), (90, 140), (140, 160), (160, 175), (175, 180)]
    # The 4x4 squared Frobenius norm contains two M12 and two M34 terms.
    weights = np.array([1.0, 2.0, 1.0, 1.0, 2.0, 1.0])
    columns = np.column_stack(
        (
            a[:, 0],
            b[:, 0],
            b[:, 0] ** 2,
            (a[:, 5] - b[:, 5]) ** 2,
            ((a - b) ** 2) @ weights,
            (b**2) @ weights,
            ((dense - b) ** 2) @ weights,
            ((dense - a) ** 2) @ weights,
        )
    )
    sections = integrate(columns, windows)
    if np.any(sections[:, :3] <= 0):
        raise ValueError("non-positive power")
    np.testing.assert_allclose(sections[0], sections[1:].sum(axis=0), rtol=2e-8, atol=1e-10)
    for (lo, hi), values in zip(windows, sections):
        power, ref, norm, m44, diff, denom, diff_dense, refinement = values
        yield dict(
            ka=k,
            trial=row["trial"],
            reference=row["reference"],
            L=row["L"],
            nr=row["nr"],
            nt=row["nt"],
            theta_min=lo,
            theta_max=hi,
            csca_trial=power,
            csca_ref=ref,
            csca_rel=power / ref - 1,
            csca_ref_fraction=ref / sections[0, 1],
            m44_l2_over_m11=np.sqrt(max(0.0, m44) / norm),
            mueller_l2=np.sqrt(max(0.0, diff) / denom),
            dense_vs_ref_l2=np.sqrt(max(0.0, diff_dense) / denom),
            surface_refinement_l2=np.sqrt(max(0.0, refinement) / denom),
        )


def partition(record):
    a, b = np.array(record["left"]), np.array(record["right"])
    m11, m22 = a[-1, :2]
    base = (b[-1, 0] - b[-1, 1]) / (b[-1, 0] + b[-1, 1])
    targets = np.array(record["angles"])
    if targets[-1] != 180.0:
        raise ValueError("the last angle must be backscatter")
    for group, entries in record["groups"].items():
        if group == "total":
            continue
        # The independent global accumulator sums up to hundreds of millions
        # of floating point terms. Normalize each partition by its own sum.
        norm = math.fsum(data["squared_diff"] for data in entries.values())
        np.testing.assert_allclose(norm, record["total"]["squared_diff"], rtol=2e-10, atol=0)
        for code, data in sorted(entries.items(), key=lambda x: int(x[0])):
            k = len(targets) - 1
            da, db = data[f"M11_{k}"], data[f"M22_{k}"]
            # Exact finite difference of a ratio, additive in dM11,dM22.
            dldr = ((da - db) - base * (da + db)) / (m11 + m22)
            yield dict(
                group=group,
                bin=int(code),
                squared_t_share=data["squared_diff"] / norm,
                m44_at_peak=data["M44_0"],
                m44_at_180=data[f"M44_{k}"],
                m11_at_180=da,
                m22_at_180=db,
                ldr=dldr,
            )


def groups(records):
    for key, record in records.items():
        table = list(partition(record))
        requested = record["total"]["M44_0"]
        for name in {row["group"] for row in table}:
            part = [row for row in table if row["group"] == name]
            np.testing.assert_allclose(sum(r["squared_t_share"] for r in part), 1, atol=2e-10)
            np.testing.assert_allclose(sum(r["m44_at_peak"] for r in part), requested, atol=1.0e-10)
        for row in table:
            yield dict(case=key, ka=int(record["ka"]), theta=record["angles"][0], **row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DIRECTORY)
    parser.add_argument("--tables", action="store_true")
    args = parser.parse_args()
    base = args.directory
    data = read(base)
    rows = list(effects(*data))
    print(
        "ka  experiment                   max/M11    component    relative LDR     M44 at common angle"
    )
    for row in rows:
        print(
            f"{row['ka']:3d} {row['change']:<27} {row['max_over_m11']:11.6%}"
            f" {row['component']:>4} {row['theta_deg']:5.1f}°   {row['ldr_rel']:+11.6%}"
            f"   {row['fixed_m44_trial']:.6f}  {row['fixed_m44_reference']:.6f}"
        )
    report = base / "attribution.json"
    if args.tables:
        write_csv(base / "effects.csv", rows)
        series = list(order_series(*data))
        write_csv(base / "backscatter.csv", series)
        slices = [v for row in series if row["ka"] >= 80 for v in angular_windows(*data, row)]
        if slices:
            write_csv(base / "windows.csv", slices)
        checks = list(ldr_prediction(series))
        if checks:
            write_csv(base / "ldr_prediction.csv", checks)
        if report.is_file():
            g = list(groups(json.loads(report.read_text())))
            write_csv(base / "contributions.csv", g)
        controls = json.loads((base / "controls.json").read_text())
        cross = []
        for r in controls:
            if "bem_ldr" not in r:
                continue
            cross.append(
                dict(
                    ka=int(r["ka"]),
                    order=r["order"],
                    nr=r["nr"],
                    nt=r["nt"],
                    contract=r["contract"],
                    full_t_rel=r["full_error"],
                    surface_ldr=r["surface_ldr"],
                    iitm_ldr=r["iitm_ldr"],
                    bem_ldr=r["bem_ldr"],
                    surface_vs_iitm=r["difference"]["max_over_m11"],
                    surface_vs_bem=r["surface_vs_bem"]["max_over_m11"],
                    iitm_vs_bem=r["iitm_vs_bem"]["max_over_m11"],
                )
            )
        if cross:
            write_csv(base / "three_methods.csv", sorted(cross, key=lambda r: (r["ka"], r["order"])))


if __name__ == "__main__":
    main()
