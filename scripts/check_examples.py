"""Replay only the documented bem commands in a temporary directory.

Plan large CUDA examples on CPU by default. To run the CUDA examples
supply --cuda and a short list of particle paths for the ensemble.
"""

import argparse
import json
from pathlib import Path
import re
import shlex
import subprocess
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs/manual/MANUAL.md"


def commands():
    blocks = re.findall(r"```bash\n(.*?)\n```", GUIDE.read_text(), re.DOTALL)
    for block in blocks:
        for line in block.replace("\\\n", " ").splitlines():
            if line.startswith("./bem "):
                yield shlex.split(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--particles", nargs="+", type=Path)
    parser.add_argument("--plans-only", action="store_true")
    args = parser.parse_args()
    if args.cuda and not args.particles:
        parser.error("--cuda needs example --particles paths")
    n = 0
    with tempfile.TemporaryDirectory(prefix="bem-guide-") as directory:
        for cmd in commands():
            if "particles/*.obj" in cmd:
                i = cmd.index("particles/*.obj")
                cmd[i : i + 1] = [
                    str(p.resolve()) for p in (args.particles or [ROOT / "examples/greek.obj"])
                ]
            has_cuda = "cuda" in cmd
            dry = args.plans_only or has_cuda and not args.cuda
            if dry:
                if cmd[1] in ("solve", "ensemble"):
                    cmd.append("--plan")
                elif cmd[1] not in ("plan", "mesh"):
                    continue
            command = [
                str(ROOT / "bem"),
                *(str(ROOT / p) if p.startswith("examples/") else p for p in cmd[1:]),
            ]
            print(shlex.join(cmd), flush=True)
            data = subprocess.check_output(command, cwd=directory, text=True)
            if dry or cmd[1] in ("mesh", "plan", "compare"):
                r = json.loads(data)
                if cmd[1] == "compare":
                    if not r["max_percent"] < 1.0:
                        raise ArithmeticError(data)
                    print("  maximum difference / M11 (%)", r["max_percent"])
                continue
            out = Path(directory) / cmd[cmd.index("-o") + 1]
            report = json.loads((out / "summary.json").read_text())
            if "--incident-file" in command and "--keep-members" in command:
                listing = np.loadtxt(command[command.index("--incident-file") + 1], ndmin=2)
                weights = listing[:, 3] if listing.shape[1] == 4 else np.ones(len(listing))
                weights = weights / weights.sum()
                with np.load(out / "mueller.npz") as f:
                    mean = f["mueller_um2_per_sr"]
                restored = np.zeros_like(mean)
                for i, weight in enumerate(weights):
                    with np.load(out / "members" / f"{i:05d}" / "mueller.npz") as f:
                        if (
                            f["jones_um"].shape != (len(mean), 2, 2)
                            or not np.isfinite(f["jones_um"]).all()
                        ):
                            raise ArithmeticError(f"invalid amplitude for orientation {i}")
                        restored += weight * f["mueller_um2_per_sr"]
                np.testing.assert_allclose(mean, restored, rtol=2.0e-11, atol=1.0e-14)
            if report["task"] != "tmatrix":
                if not (out / "mueller.npz").exists():
                    raise RuntimeError(f"missing result for {cmd}")
                if list(out.glob("s?p?.bin*")) or list(out.glob("tmatrix.bin*")):
                    raise RuntimeError("unexpected retained T blocks")
            n += 1
    print(n, "calculations, all files removed")


if __name__ == "__main__":
    main()
