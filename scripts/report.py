"""Recompute all angular errors from the small tables supplied with the guide.

Examples
--------
python3 -m scripts.report
python3 -m scripts.report --compare fast80 iitm80
python3 -m scripts.report --csv dense80 /tmp/dense80.csv
"""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

import numpy as np

from .cases import THETA, ELEMENTS, ldr
from .mean_surface import error
from .quadrature import interpolate

DIRECTORY = Path(__file__).resolve().parents[1] / "results" / "surface"


def read(directory=DIRECTORY):
    meta = json.loads((directory / "cases.json").read_text())
    cases = meta["cases"]
    with np.load(directory / "curves.npz", allow_pickle=False) as raw:
        np.testing.assert_array_equal(raw["elements"], ELEMENTS)
        np.testing.assert_allclose(raw["theta_deg"], THETA, atol=1.0e-12)
        curves = {k: raw[k] for k in cases}
    for k, data in curves.items():
        if data.shape != (len(THETA), 6) or np.any(data[:, 0] <= 0) or not np.isfinite(data).all():
            raise ValueError(f"not a Mueller table: {k}")
        np.testing.assert_allclose(ldr(data), cases[k]["ldr"], rtol=1.0e-11, atol=1.0e-14)
        np.testing.assert_allclose(data[-1, 0], cases[k]["m11_180"], rtol=1.0e-11)
    return cases, curves


def difference(cases, curves, trial, reference):
    u, v = cases[trial], cases[reference]
    if u["ka"] != v["ka"]:
        raise ValueError("the sizes must match")
    report = error(curves[trial], curves[reference])
    report.update(trial=trial, reference=reference, ka=u["ka"], ldr=u["ldr"], reference_ldr=v["ldr"])
    if u.get("csca") and v.get("csca"):
        report["csca_rel"] = u["csca"] / v["csca"] - 1
    return report


def pairs():
    for k in (20, 25, 30, 35, 40):
        yield f"prism{k}", f"bem{k}"
    for k in [
        80,
        85,
        90,
        95,
        100,
        105,
        110,
        120,
        140,
        160,
        180,
        190,
        200,
        220,
        230,
        240,
        250,
        260,
        280,
        300,
        301,
    ]:
        for other in ["dense", "standard", "iitm", "precise", "large_prism"]:
            if other == "precise":
                yield f"fast{k}", f"precise{k}x"
            else:
                yield f"fast{k}", f"{other}{k}"
        yield f"mixed{k}", f"fast{k}"
        for variant in ["timed", "block", "stream", "refine", "new", "test", "retry", "fine"]:
            yield f"{variant}{k}", f"fast{k}"
        yield f"large_prism{k}", f"large_iitm{k}"
        yield f"gauss_full{k}", f"large_iitm{k}"
        yield f"gauss_iitm{k}", f"iitm{k}"
        yield f"raw{k}", f"dense{k}"
        yield f"control{k}", f"fast{k}"
        for g in ("1", "3"):
            yield f"guard{g}_{k}", f"control{k}"
        yield f"dense{k}", f"extended{k}"
        yield f"iitm{k}", f"precise{k}x"
        yield f"dense{k}", f"precise{k}x"
    for k in ("near480", "near680", "near1280"):
        yield k, "fast80"
    yield "fast80", "published80"
    yield "cpu80", "fp64_80"
    yield "fast80", "cpu80"
    for k in ["202", "242", "288", "320", "320fine", "320b", "340"]:
        yield "fast80", "iitm80_L" + k
    for s in ("240", "245", "250", "270"):
        yield f"step{s}", "dense80"
    yield "fast80", "precise80y"
    yield "iitm80", "precise80y"
    yield "iitm80_L320fine", "precise80y"
    yield "precise80x", "precise80y"
    yield "fast100", "modes100L352"
    yield "precise100x", "modes100L352"


def differences(cases, curves):
    result = []
    for a, b in pairs():
        if a not in curves or b not in curves:
            continue
        d = difference(cases, curves, a, b)
        cols = dict(
            trial=a,
            reference=b,
            ka=d["ka"],
            max_over_m11=d["max_over_m11"],
            component=d["component"],
            theta_deg=round(d["theta_deg"], 1),
            m11_180_rel=d["m11_180_rel"],
            ldr_rel=d["ldr_rel"],
            csca_rel=d.get("csca_rel"),
            ldr=d["ldr"],
            reference_ldr=d["reference_ldr"],
        )
        cols.update(dict(zip(ELEMENTS, d["per_component"])))
        result.append(cols)
    return result


def timings(directory=DIRECTORY):
    rows = []
    for suite in json.loads((directory / "benchmark.json").read_text()):
        for x, stats in suite["medians"].items():
            data = [r for r in suite["timings"] if r["ka"] == int(x)]
            times = {}
            for name in ["surface", "iitm", "angular"]:
                group = [r for r in data if r["solver"] == name]
                if not group or len(group) != len(data) // 3:
                    raise ValueError(f"incomplete group {x} in {suite['series']}")
                if any((row["t_bytes"] == 0) != (name == "angular") for row in group):
                    raise ValueError(f"unexpected T output {x} {name}")
                for key in ["wall_s", "elapsed_s"]:
                    times[f"{name}_{key}"] = median(row[key] for row in group)
                    np.testing.assert_allclose(times[f"{name}_{key}"], stats[name][key], rtol=1e-12)
            speed = times["iitm_wall_s"] / times["surface_wall_s"]
            np.testing.assert_allclose(speed, stats["speedup"], rtol=1.0e-12)
            rows.append(
                dict(
                    series=suite["series"],
                    ka=int(x),
                    repeats=len(group),
                    threads=suite["machine"]["threads"],
                    speedup=speed,
                    process_speedup=times["iitm_elapsed_s"] / times["surface_elapsed_s"],
                    **times,
                )
            )
    return rows


def storage(directory=DIRECTORY):
    """Rebuild the storage comparison from alternating complete runs."""
    from .benchmark_storage import aggregate

    raw = json.loads((directory / "storage.json").read_text())
    results = aggregate(raw["timings"])
    if results != raw["medians"]:
        raise ValueError("storage benchmark summary differs from recorded pairs")
    rows = []
    for r in results:
        streamed, kept = r["stream"], r["resident"]
        rows.append(
            dict(
                ka=r["ka"],
                method=r["method"],
                repeats=r["repeat"],
                stream_uploads=streamed["geometry_uploads"],
                resident_uploads=kept["geometry_uploads"],
                stream_mib=streamed["geometry_transfer_bytes"] / 2**20,
                resident_mib=kept["geometry_transfer_bytes"] / 2**20,
                stream_assembly_s=streamed["assembly_s"],
                resident_assembly_s=kept["assembly_s"],
                assembly_speedup=r["assembly_speedup"],
                stream_wall_s=streamed["wall_s"],
                resident_wall_s=kept["wall_s"],
                wall_speedup=r["wall_speedup"],
                paired_speedup_min=min(r["paired_speedups"]),
                paired_speedup_max=max(r["paired_speedups"]),
                max_over_m11=r["max_over_m11"],
            )
        )
    return rows


def comparisons(directory=DIRECTORY):
    """Rebuild the paired one-setting studies, including quadrature planning."""
    from .benchmark_storage import aggregate, control

    rows = []
    for slug, alternative in [("grouped", "grouped"), ("pinned", "pinned"), ("quadrature", "gpu")]:
        path = directory / (slug + ".json")
        if not path.is_file():
            continue
        x = json.loads(path.read_text())
        results = aggregate(x["timings"], alternative)
        if results != x["medians"]:
            raise ValueError(f"{slug} medians differ from the paired timings")
        for r in results:
            baseline = control(alternative)
            a, b = r[baseline], r[alternative]
            row = dict(
                study=slug,
                ka=r["ka"],
                method=r["method"],
                baseline=baseline,
                alternative=alternative,
                repeats=r["repeat"],
                speedup=r["wall_speedup"],
                min_ratio=min(r["paired_speedups"]),
                max_ratio=max(r["paired_speedups"]),
                max_over_m11=r["max_over_m11"],
            )
            for name, data in [("before", a), ("after", b)]:
                for field in (
                    "wall_s",
                    "elapsed_s",
                    "near_s",
                    "assembly_s",
                    "solve_s",
                    "projection_s",
                    "product_plan_s",
                    "product_integrate_s",
                ):
                    row[name + "_" + field] = data[field]
                for field in (
                    "geometry_transfer",
                    "product_upload",
                    "product_download",
                    "lu_transfer_to_gpu",
                    "lu_transfer_from_gpu",
                    "gpu_peak",
                    "rss",
                ):
                    row[name + "_" + field + "_mib"] = data[field + "_bytes"] / 2**20
            rows.append(row)
    return rows


def postprocessing(directory=DIRECTORY):
    """Same IITM input blocks throughout each series, including I/O."""
    path = directory / "post_timings.json"
    if not path.is_file():
        return []
    result = []
    for study in json.loads(path.read_text()):
        record = dict(
            ka=study["ka"],
            L=study["order"],
            contract=study["contract"],
            iitm_average_s=study["iitm_average_s"],
            iitm_solve_s=study["iitm_solve_s"],
        )
        native = study.get("native", [study["iitm_average_s"]])
        np.testing.assert_allclose(median(native), record["iitm_average_s"], rtol=1e-13)
        record.update(input_bytes=study.get("input_bytes"), native_repeats=len(native))
        record["native_min_s"], record["native_max_s"] = min(native), max(native)
        for key in ["host", "device"]:
            group = [r for r in study["runs"] if r["packing"] == key]
            if "native" in study and len(group) != len(native):
                raise ValueError("unbalanced native and Gauss timings")
            for field, saved in study["medians"][key].items():
                value = median(r[field] for r in group)
                np.testing.assert_allclose(value, saved, rtol=1.0e-13)
                record[key + "_" + field] = value
            record[key + "_min_s"] = min(r["wall_s"] for r in group)
            record[key + "_max_s"] = max(r["wall_s"] for r in group)
        pairs = [r["device_vs_host"] for r in study["runs"] if "device_vs_host" in r]
        if len(pairs) * 2 != len(study["runs"]):
            raise ValueError("unpaired runs in postprocessing study")
        record.update(
            repeats=len(pairs),
            ratio=record["host_wall_s"] / record["device_wall_s"],
            speedup=record["iitm_average_s"] / record["device_wall_s"],
            max_over_m11=max(r["difference"]["max_over_m11"] for r in study["runs"]),
            pack_max_over_m11=max(r["max_over_m11"] for r in pairs),
        )
        result.append(record)
    return result


def completion(directory=DIRECTORY):
    """Reconstruct the loss of accuracy from the individual symmetry systems."""
    from .completion import summary

    raw = json.loads((directory / "completion.json").read_text())
    rows = []
    for data in raw.values():
        guards = data["guards"]
        replay = summary(data["systems"], [r["cut"] for r in guards])
        for item, saved in zip(replay, guards):
            for key, value in item.items():
                np.testing.assert_allclose(value, saved[key], rtol=2e-14)
            delta = saved.get("difference", {})
            rows.append(
                dict(
                    ka=data["ka"],
                    L=data["L"],
                    M=data["M"],
                    **{k: item[k] for k in ("cut", "inputs", "total", "saved_fraction", "t_error")},
                    projected_t_error=item.get("projected_t_error"),
                    max_over_m11=delta.get("max_over_m11"),
                    component=delta.get("component"),
                    theta_deg=delta.get("theta_deg"),
                    ldr_rel=delta.get("ldr_rel"),
                    m11_180_rel=delta.get("m11_180_rel"),
                )
            )
    return rows


def mbs(directory=DIRECTORY):
    """Interpolate our finite polynomial at the 65 published pilot angles."""
    data = np.loadtxt(directory.parent / "reference" / "mbs_ka80.csv", delimiter=",", skiprows=1)
    if data.shape != (65, 7) or data[0, 0] != 0 or data[-1, 0] != 180:
        raise ValueError("unexpected MBS pilot grid")
    with np.load(directory / "curves.npz", allow_pickle=False) as archive:
        coeff = archive["fast80_lobatto"]
        np.testing.assert_allclose(
            interpolate(coeff, THETA), archive["fast80"], rtol=1.0e-10, atol=1.0e-11
        )
    ref = data[:, 1:]
    at = interpolate(coeff, data[:, 0])
    d = np.abs(at - ref) / ref[:, :1]
    i, j = np.unravel_index(d.argmax(), d.shape)
    return dict(
        pilot=True,
        count=len(data),
        max_over_m11=float(d[i, j]),
        component=ELEMENTS[j],
        theta_deg=float(data[i, 0]),
        per_component=d.max(axis=0).tolist(),
        ldr=ldr(at),
        mbs_ldr=ldr(ref),
        ldr_rel=ldr(at) / ldr(ref) - 1,
        m11_180_rel=float(at[-1, 0] / ref[-1, 0] - 1),
    )


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def scaling(directory=DIRECTORY):
    """Reconstruct sizes and convert sampled GPU, RSS and board energy units."""
    meta = json.loads((directory / "cases.json").read_text())["cases"]
    result = []
    for r in json.loads((directory / "scaling.json").read_text()):
        if r["exit_code"]:
            continue
        n, L = r["largest_block"], r["order"]
        rows = [sum((l - s) // 6 - (-l - 1 - s) // 6 for l in range(1, L + 1)) for s in range(4)]
        if (
            r["points"] != 3 * n
            or r["unknowns"] != 12 * n
            or r["lu_bytes"] != 8 * r.get("factor_rows", n) ** 2
        ):
            raise ValueError(f"invalid prism dimensions at ka={r['ka']}")
        source = meta[r["case"]]
        np.testing.assert_allclose(
            [r["ka"], r["ldr_180"], r["csca"]],
            [source["ka"], source["ldr"], source["csca"]],
            rtol=1e-10,
        )
        if not (r["gpu_baseline_bytes"] <= r["gpu_peak_bytes"] <= r["gpu_total_bytes"]):
            raise ValueError("invalid NVML reading")
        method = (
            "block"
            if r.get("block_lu")
            else "stream"
            if r.get("schur_stream")
            else "schur"
            if r.get("schur")
            else "panels"
            if r.get("gpu_tile")
            else "direct"
        )
        result.append(
            dict(
                series=r["series"],
                case=r["case"],
                ka=r["ka"],
                preset=r["preset"],
                step=r["step"],
                method=method,
                points=r["points"],
                unknowns=r["unknowns"],
                L=L,
                M=r["max_m"],
                largest_block=n,
                factor_rows=r.get("factor_rows", n),
                lu_gib=r["lu_bytes"] / 2**30,
                wall_s=r["wall_s"],
                elapsed_s=r["elapsed_s"],
                rss_gib=r["rss_bytes"] / 2**30,
                gpu_gib=r["gpu_peak_bytes"] / 2**30,
                gpu_delta_gib=r["gpu_additional_bytes"] / 2**30,
                board_Wh=r["board_energy_j"] / 3600,
                scratch_gib=r.get("block_spill_bytes", 0) / 2**30,
                staged_gib=r.get("block_staged_bytes", 0) / 2**30,
                scratch_written_gib=r.get("block_written_bytes", 0) / 2**30,
                scratch_read_gib=r.get("block_read_bytes", 0) / 2**30,
                gpu_weights=r.get("gpu_weights"),
                direct_weights=r.get("direct_weights"),
                geometry_resident=r.get("geometry_resident"),
                geometry_grouped=r.get("geometry_grouped"),
                **{
                    f + "_mib": r[f + "_bytes"] / 2**20 if f + "_bytes" in r else None
                    for f in ("lu_pinned", "product_upload", "product_download")
                },
                **{
                    f + "_gib": r[f + "_bytes"] / 2**30 if f + "_bytes" in r else None
                    for f in ("lu_transfer_to_gpu", "lu_transfer_from_gpu")
                },
                geometry_uploads=r.get("geometry_uploads"),
                geometry_transfer_gib=r.get("geometry_transfer_bytes", 0) / 2**30
                if "geometry_transfer_bytes" in r
                else None,
                residual_sites=r.get("residual_sites"),
                residual_max=r.get("residual_max"),
                residual_s=r.get("residual_s"),
                output_mib=r["output_bytes"] / 2**20,
                optional_T_gib=32 * sum(q * q for q in rows) / 2**30,
                balance=r["balance"],
                csca=r["csca"],
                ldr=r["ldr_180"],
                integral_rel=r["integral_rel"],
                **{
                    k: r[k]
                    for k in (
                        "near_s",
                        "assembly_s",
                        "waves_s",
                        "solve_s",
                        "projection_s",
                        "pack_s",
                        "angular_s",
                    )
                },
            )
        )
    return result


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--directory", type=Path, default=DIRECTORY)
    parser.add_argument(
        "--tables", action="store_true", help="rebuild difference, timing and scaling tables"
    )
    parser.add_argument(
        "--scaling", action="store_true", help="show measured complete GPU runs without T output"
    )
    parser.add_argument("--list", action="store_true", help="show case names")
    parser.add_argument("--storage", action="store_true", help="show the geometry transfer timings")
    parser.add_argument("--post", action="store_true", help="show re-averaging of the same IITM files")
    parser.add_argument(
        "--completion", action="store_true", help="show time reversal reconstruction errors"
    )
    parser.add_argument("--mbs", action="store_true", help="compare at the published MBS pilot angles")
    parser.add_argument("--compare", nargs=2, metavar=("TRIAL", "REFERENCE"))
    parser.add_argument("--csv", nargs=2, metavar=("NAME", "OUTPUT"))
    args = parser.parse_args()
    base = args.directory
    cases, curves = read(base)
    if args.completion:
        print(" ka     cutoff   columns   total   saved    raw T     sym T     max/M11")
        for r in completion(base):
            extra = ""
            if r["projected_t_error"] is not None:
                extra = f"{r['projected_t_error']:10.4%}{r['max_over_m11']:11.4%}"
            print(
                f"{r['ka']:3g}  {r['cut']:9g} {r['inputs']:8} {r['total']:7} "
                f"{r['saved_fraction']:7.2%}{r['t_error']:9.3%}{extra}"
            )
        return
    if args.post:
        print(" ka   L  retained  native,s   host,s   device,s   native/device   max/M11")
        for r in postprocessing(base):
            print(
                f"{r['ka']:3d} {r['L']:3d} {r['contract']:8d} {r['iitm_average_s']:9.3f}"
                f" {r['host_wall_s']:8.3f} {r['device_wall_s']:10.3f} {r['speedup']:15.2f}"
                f" {r['max_over_m11']:9.3g}"
            )
        return
    if args.storage:
        print("ka path    geometry, MiB    assembly, s    total, s    speedup   range per pair")
        for r in storage(base):
            print(
                f"{r['ka']:>3} {r['method']:<6}{r['stream_mib']:7.1f} ->{r['resident_mib']:6.1f} "
                f"{r['stream_assembly_s']:5.3f} ->{r['resident_assembly_s']:6.3f} "
                f"{r['stream_wall_s']:6.2f} ->{r['resident_wall_s']:6.2f} "
                f"{r['wall_speedup']:6.2f}x   "
                f"{r['paired_speedup_min']:.2f}..{r['paired_speedup_max']:.2f}"
            )
        for r in comparisons(base):
            print(
                f"{r['ka']:>3} {r['method']} {r['baseline']} -> {r['alternative']}: "
                f"{r['before_wall_s']:.3f} -> {r['after_wall_s']:.3f} s, "
                f"{r['speedup']:.3f}x ({r['min_ratio']:.2f}..{r['max_ratio']:.2f}), "
                f"max/M11 {r['max_over_m11']:.3g}"
            )
        return
    if args.scaling:
        print(
            "Case              ka    method     time,s    GPU,GiB   RAM,GiB    Wh      T if saved,GiB"
        )
        for r in scaling(base):
            print(
                f"{r['case']:<15}{r['ka']:>5g}{r['method']:>10}{r['wall_s']:11.2f}"
                f"{r['gpu_gib']:11.2f}{r['rss_gib']:10.2f}{r['board_Wh']:9.2f}{r['optional_T_gib']:15.2f}"
            )
        return
    if args.mbs:
        print(json.dumps(mbs(base), indent=2, allow_nan=False))
        return
    if args.list:
        for name, c in cases.items():
            print(f"{name:<22} ka={c['ka']:>5g} LDR={c['ldr']:.8f} M11(180)={c['m11_180']:.8g}")
        return
    if args.compare or args.csv:
        for name in (args.compare or []) + (args.csv[:1] if args.csv else []):
            if name not in cases:
                parser.error(f"unknown case {name}, see --list")
        if args.compare:
            print(json.dumps(difference(cases, curves, *args.compare), indent=2, allow_nan=False))
        if args.csv:
            key, path = args.csv
            np.savetxt(
                path,
                np.column_stack([THETA, curves[key]]),
                delimiter=",",
                comments="",
                header="theta_deg," + ",".join(ELEMENTS),
            )
        return
    speed = timings(base)
    diffs = differences(cases, curves)
    if args.tables:
        write_csv(base / "timings.csv", speed)
        write_csv(base / "differences.csv", diffs)
        write_csv(base / "scaling.csv", scaling(base))
        write_csv(base / "storage.csv", storage(base))
        write_csv(base / "completion.csv", completion(base))
        for filename, rows in (("comparisons", comparisons(base)), ("post", postprocessing(base))):
            if rows:
                write_csv(base / (filename + ".csv"), rows)
        (base / "mbs.json").write_text(json.dumps(mbs(base), indent=2, allow_nan=False) + "\n")
    print("Series            ka runs   Prism s      IITM s     ratio   no T, s")
    for r in speed:
        print(
            f"{r['series']:<15}{r['ka']:>5d}{r['repeats']:5d}{r['surface_wall_s']:10.3f}"
            f"{r['iitm_wall_s']:12.3f}{r['speedup']:10.3f}{r['angular_wall_s']:10.3f}"
        )
    print("Trial              Reference             max/M11    peak at      M11 back      LDR")
    for d in diffs:
        print(
            f"{d['trial']:<19}{d['reference']:<19}{d['max_over_m11']:11.4%}  "
            f"{d['component']} {d['theta_deg']:5.1f}°{d['m11_180_rel']:+12.4%}{d['ldr_rel']:+11.4%}"
        )


if __name__ == "__main__":
    main()
