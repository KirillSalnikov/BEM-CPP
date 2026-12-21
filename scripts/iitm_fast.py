"""Time the interpolation variant of KirillSalnikov/IITM at a fixed order.

Calls the published measure() function only. No queue manager is used.
Concurrent use of a GPU needs to be authorized by its owner.
"""

import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("iitm", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--ka", type=float, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--order", type=int)
    parser.add_argument("--nr", type=int)
    parser.add_argument("--nt", type=int)
    parser.add_argument("--contract", type=int)
    parser.add_argument("--keep-t", action="store_true", help="also retain the raw sector blocks")
    args = parser.parse_args()
    defaults = {80: (147, 256, 768), 100: (184, 328, 960)}
    n, r, t = defaults.get(args.ka, (None, None, None))
    args.order, args.nr, args.nt = args.order or n, args.nr or r, args.nt or t
    if not (args.order and args.nr and args.nt):
        parser.error("supply order, nr and nt for this size")
    args.build = args.iitm.resolve() / "build"
    args.angles = 1801
    args.grid = "dispersion"
    args.method = "spectral"
    args.device = "cuda"
    args.growth = True
    args.concentration = 1.0e-6
    args.interpolation = 1.0e-7
    args.inner = True
    args.integrated_pct = None if args.contract else 1.0
    sys.path.insert(0, str(args.iitm.resolve() / "experiments" / "radial_series"))
    from compare import measure

    args.folder.parent.mkdir(exist_ok=True, parents=True)
    if args.keep_t:
        result = measure(args, args.folder.resolve(), "0.001")
    else:
        args.folder.mkdir()
        with tempfile.TemporaryDirectory(dir=args.folder) as temp:
            trial = Path(temp).resolve() / args.folder.name
            result = measure(args, trial, "0.001")
            for f in trial.iterdir():
                if f.is_file() and f.suffix in (".log", ".json", ".csv", ".npz"):
                    shutil.move(f, args.folder / f.name)
    report = json.dumps(result, indent=2, allow_nan=False)
    (args.folder / "timing.json").write_text(report + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    main()
