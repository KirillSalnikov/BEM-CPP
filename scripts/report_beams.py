"""Summarise the independent, one-factorisation and T projection runs."""

import argparse
import csv
import json
from pathlib import Path
import sys


def row(record):
    t = record["medians"]
    return dict(
        ka=record["ka"],
        device=record["device"],
        threads=record["threads"],
        repeats=record["repeat"],
        L=record["order"],
        mmax=record["mmax"],
        orientations=len(record["beams"]),
        angles=record["angles"],
        **t,
        independent_over_shared=t["independent_s"] / t["shared_s"],
        build_and_project_over_shared=t["total_t_s"] / t["shared_s"],
        shared_vs_single_percent=record["peaks"]["shared"]["percent"],
        project_vs_single_percent=record["peaks"]["project"]["percent"],
        project_vs_shared_mean_percent=max(r["mean_error"]["percent"] for r in record["runs"]),
        shared_vs_single_jones_norm=record["peaks"]["shared"]["relative_jones_norm"],
        project_vs_single_jones_norm=record["peaks"]["project"]["relative_jones_norm"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args()
    rows = [row(json.loads(p.read_text())) for p in args.reports]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(sorted(rows, key=lambda x: (x["ka"], x["device"])))


if __name__ == "__main__":
    main()
