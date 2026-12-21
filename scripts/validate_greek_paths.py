"""Independent direct and T-based orientation checks on the bundled Greek OBJ."""

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from .benchmark_orientations import difference, one
from .validate_shapes import ADDA


def check(x, angles, args):
    with tempfile.TemporaryDirectory(prefix="bem-greek-paths-", dir=args.scratch) as root:
        base = Path(root)
        path = base / "angles.txt"
        np.savetxt(path, angles, fmt="%.17g")
        common = ["-j", args.threads, "--angle-file", path]
        solve = [
            "solve",
            "--shape",
            "greek",
            "--index",
            "1.6+0.002i",
            "--wavelength",
            1.064,
            "--degree",
            2,
            "--ka",
            x,
            "--device",
            args.device,
            *common,
        ]
        beam = ["--incident", 52, 35, "--roll", 22]
        average = [*solve, "--task", "analytic-average"]
        direct = [*solve, "--task", "numeric-average", "--direct-angles"]
        ref = one(base, "analytic", [*average, "--save-t"])
        fixed = one(base, "fixed", [*solve, "--task", "fixed", *beam])
        projected = one(base, "projected", ["project", base / "analytic", *beam, *common])
        fixed["vs_projected"] = difference(base / "fixed", base / "projected")
        with (
            np.load(base / "fixed" / "mueller.npz") as a,
            np.load(base / "projected" / "mueller.npz") as b,
        ):
            r = b["jones_um"]
            fixed["complex_norm_ratio"] = float(np.linalg.norm(a["jones_um"] - r) / np.linalg.norm(r))
        raised = one(base, "expanded", [*average, "--L", ref["order"] + 4])
        ref["vs_expanded"] = difference(base / "analytic", base / "expanded")
        quadrature = one(base, "numeric", direct)
        euler = np.asarray(quadrature["euler"]) + np.array([16, 8, 8])
        fine = one(base, "finer", [*direct, "--euler", *euler])
        quadrature["vs_finer"] = difference(base / "numeric", base / "finer")
        for table, name in [(quadrature, "numeric"), (fine, "finer")]:
            table["vs_analytic"] = difference(base / name, base / "analytic")
            table["vs_expanded"] = difference(base / name, base / "expanded")
        return dict(
            ka=x,
            angles=len(angles),
            fixed=fixed,
            projected=projected,
            analytic=ref,
            expanded=raised,
            numeric=quadrature,
            finer=fine,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ka", type=float, nargs="+", default=[1.1, 3.03, 5.23])
    parser.add_argument("--threads", "-j", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--scratch", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output file")
    with np.load(ADDA) as data:
        angles = data["theta_deg"]
        allowed = set(data["ka"])
    if not set(args.ka) <= allowed:
        parser.error("expected a ka from the three Greek reference cases")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    records = []
    for x in args.ka:
        rec = check(x, angles, args)
        records.append(rec)
        print(f"ka={x:g}", rec["finer"]["vs_analytic"], rec["fixed"]["vs_projected"], flush=True)
    args.out.write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
