"""Paired Greek OBJ process timings including a full saved T and 1,801 scattering angles."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import tempfile

import numpy as np

from .benchmark_orientations import one
from .bem_cli import load_angles
from .compare_greek_iitm import check_cpu, environment_for_iitm, run_iitm
from .mesh import load_mesh
from .validate_shapes import ADDA


def measure(args, folder, x, order, nr, nt, sequence):
    root = Path(folder)
    body = root / "body.obj"
    mesh = load_mesh("greek", 1.0)
    mesh.write(body)
    env = environment_for_iitm(args)
    cmd = [
        "solve",
        "--shape",
        body,
        "--ka",
        x,
        "--index",
        "1.6+0.002i",
        "--wavelength",
        1.064,
        "--method",
        "facets",
        "--degree",
        args.degree,
        "--L",
        order,
        "--device",
        args.device,
        "--scratch",
        root,
        "-j",
        args.threads,
        "--save-t",
    ]
    if args.fp64:
        cmd.append("--fp64")
    first = ("BEM", "IITM") if sequence % 2 == 0 else ("IITM", "BEM")
    for which in first:
        if which == "BEM":
            bem = one(root, "bem", cmd)
        else:
            path, spent = run_iitm(args, root, env, x, order, nr, nt, single_packet=True)
            print("iitm", f"{spent:.4f}s", flush=True)
    t, a = load_angles(root / "bem")
    theta, b = load_angles(path)
    stats = json.loads((root / "bem" / "summary.json").read_text())
    np.testing.assert_allclose(t, theta, rtol=0, atol=5e-14)
    if stats["bits"] != (64 if args.fp64 else 32):
        raise ValueError("unexpected BEM precision")
    if t.size != 1801 or np.any(b[:, 0, 0] <= 0) or bem["order"] != order:
        raise ValueError("unexpected T order or angle table")
    payload = 16 * (2 * order * (order + 2)) ** 2
    size_a = (root / "bem/tmatrix.bin").stat().st_size
    size_b = sum(f.stat().st_size for f in path.glob("obj*.bin"))
    if size_a != payload or not payload <= size_b <= payload + 4096:
        raise ValueError(f"T size mismatch: {size_a}, {size_b}, expected {payload} bytes plus headers")
    d = 100 * abs(a - b) / b[:, :1, :1]
    k, i, j = map(int, np.unravel_index(d.argmax(), d.shape))
    data = dict(
        trial=sequence + 1,
        first=first[0],
        bem_s=bem["process_s"],
        iitm_s=spent,
        points=bem["points"],
        gpu_weights=stats.get("gpu_weights", False),
        assembly_s=stats["assembly_s"],
        solve_s=stats["solve_s"],
        iitm_cpu_percent=check_cpu(x, (order, nr, nt), theta, b),
        bem_bytes=size_a,
        iitm_bytes=size_b,
        shape_sha256=hashlib.sha256(body.read_bytes()).hexdigest(),
        max_percent=float(d.max()),
        theta_deg=float(theta[k]),
        element=f"M{i + 1}{j + 1}",
        intensity_percent=float(d[:, 0, 0].max()),
        m11_back_percent=float(100 * (a[-1, 0, 0] / b[-1, 0, 0] - 1)),
    )
    return data, a, b, theta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("iitm", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--emulate55", type=Path)
    parser.add_argument(
        "--mixed-lu", action="store_true", help="experimental IITM FP32 LU with refinement"
    )
    parser.add_argument("--ka", type=float, default=5.23)
    parser.add_argument("--degree", type=int, choices=(0, 1, 2), default=2)
    parser.add_argument("--fp64", action="store_true", help="use FP64 for the BEM solve as well")
    parser.add_argument("--case", type=int, nargs=3, required=True, metavar=("L", "NR", "NT"))
    parser.add_argument("-j", "--threads", type=int, default=8)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    if args.mixed_lu and args.device != "cuda":
        parser.error("--mixed-lu requires --device cuda")
    if args.emulate55 and (args.device != "cuda" or not args.emulate55.is_file()):
        parser.error("--emulate55 needs --device cuda and a readable libcublas.so.13")
    if min(*args.case, args.threads, args.repeat) < 1 or args.out.exists():
        parser.error("choose positive sizes and a new output file")
    with np.load(ADDA) as d:
        if args.ka not in d["ka"]:
            parser.error("choose a size from the three Greek reference cases")
    runs = []
    for rep in range(args.repeat):
        with tempfile.TemporaryDirectory(prefix="bem-pair-greek-", dir=args.scratch) as root:
            data, a, b, theta = measure(args, root, args.ka, *args.case, rep)
        if not runs:
            first_a, first_b = a, b
        data["bem_repeat_percent"] = float(np.max(100 * abs(a - first_a) / first_a[:, :1, :1]))
        data["iitm_repeat_percent"] = float(np.max(100 * abs(b - first_b) / first_b[:, :1, :1]))
        runs.append(data)
    med_b = median(r["bem_s"] for r in runs)
    med_i = median(r["iitm_s"] for r in runs)
    status = "verified"
    if any(r["iitm_cpu_percent"] is None for r in runs):
        status = "unverified"
    elif any(r["iitm_cpu_percent"] > 0.01 for r in runs):
        status = "mismatch"
    report = dict(
        ka=args.ka,
        case=args.case,
        device=args.device,
        degree=args.degree,
        bem_bits=64 if args.fp64 else 32,
        threads=args.threads,
        repeat=args.repeat,
        emulate55=bool(args.emulate55),
        mixed_lu=bool(args.mixed_lu),
        bem_s=med_b,
        iitm_s=med_i,
        cpu_control=status,
        ratio=med_i / med_b if status == "verified" else None,
        runs=runs,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as file:
        np.savez_compressed(
            file, theta_deg=theta, bem=first_a, iitm=first_b, report=json.dumps(report, allow_nan=False)
        )
    print(
        "BEM, IITM, CPU check, ratio, max %",
        med_b,
        med_i,
        status,
        report["ratio"],
        max(d["max_percent"] for d in runs),
    )


if __name__ == "__main__":
    main()
