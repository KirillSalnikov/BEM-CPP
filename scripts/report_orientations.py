"""Convert matched orientation benchmarks into a compact CSV file."""

import argparse
import csv
import json
from math import floor
from pathlib import Path
import sys


def row(record):
    stats = record["summary"]
    rows = [r for r in record["runs"] if r["stage"] == "numeric"]
    direct = rows[0]
    for key in ("euler", "rays", "rolls", "quadrature_orientations", "radiation_samples"):
        if not all(r[key] == direct[key] for r in rows):
            raise ValueError(f"{key} changed across repeats")
    if direct["euler"] != record["euler"]:
        raise ValueError("Euler grid mismatch")

    def elapsed(name):
        return stats[name]["process_s"] if name in stats else None

    fixed, reuse = elapsed("fixed"), elapsed("reuse")
    build, batch = elapsed("analytic"), elapsed("beams")
    numeric, stream = elapsed("numeric"), elapsed("stream")
    # Include the SO(3) mean in the build cost since that was actually measured.
    # The integer is the first N for which build + N*reuse < N*fixed.
    return dict(
        ka=record["ka"],
        device=record["device"],
        threads=record["threads"],
        repeats=record["repeat"],
        L=record["order"],
        mmax=record["mmax"],
        nphi=record["euler"][0],
        nbeta=record["euler"][1],
        npsi=record["euler"][2],
        grid=direct["quadrature_orientations"],
        rays=direct["rays"],
        rotations=direct["orientations"],
        radiation_samples=direct["radiation_samples"],
        angles=record["angles"],
        fixed_s=fixed,
        numeric_s=numeric,
        stream_s=stream,
        save_and_average_s=build,
        reuse_s=reuse,
        project_16_s=batch,
        full_s=elapsed("full"),
        project_grid_s=elapsed("quadrature"),
        numeric_over_stream=numeric / stream if stream else None,
        independent_break_even=floor(build / (fixed - reuse)) + 1 if fixed > reuse else None,
        fixed16_over_build_and_batch=16 * fixed / (build + batch) if batch else None,
        numeric_vs_saved_percent=stats["numeric"]["vs_t"],
        fixed_vs_projected_percent=stats["fixed"]["vs_t"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    records = [row(json.loads(p.read_text())) for p in args.files]
    writer = csv.DictWriter(sys.stdout, fieldnames=records[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(sorted(records, key=lambda x: (x["ka"], x["device"])))


if __name__ == "__main__":
    main()
