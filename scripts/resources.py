"""Make the offline Russian resource planner from the reproducible tables."""

import csv
import json

from .report import DIRECTORY, scaling

DOC = DIRECTORY.parents[1] / "doc"
FIELDS = (
    "ka",
    "points",
    "n",
    "L",
    "M",
    "q",
    "matrix_gib",
    "t_payload_gib",
    "direct_floor_gib",
    "stream_floor_gib",
    "block_floor_gib",
    "tiled_ram_gib",
    "stream_ram_gib",
    "block_ram_gib",
    "block_spill_gib",
    "spill_ram_gib",
    "lu_tflop",
)


def payload():
    grids = {}
    with (DIRECTORY / "capacity.csv").open() as stream:
        for record in csv.DictReader(stream):
            grid = grids.setdefault(record["preset"], [])
            ka = int(float(record["ka"]))
            if ka != 80 + len(grid) or int(record["bits"]) != 32 or not int(record["reduced_weights"]):
                raise ValueError(f"unexpected grid entry {record}")
            grid.append(
                [int(record[k]) if k in FIELDS[:6] else round(float(record[k]), 5) for k in FIELDS]
            )
    timings = []
    for result in sorted(scaling(), key=lambda d: (d["ka"], d["preset"], d["wall_s"])):
        timings.append(
            {
                k: (round(v, 5) if isinstance(v, float) else v)
                for k, v in result.items()
                if k
                in (
                    "case",
                    "ka",
                    "step",
                    "method",
                    "preset",
                    "wall_s",
                    "elapsed_s",
                    "rss_gib",
                    "gpu_gib",
                    "board_Wh",
                    "scratch_gib",
                    "optional_T_gib",
                    "points",
                    "balance",
                )
            }
        )
    return dict(fields=FIELDS, grids=grids, timings=timings)


def main():
    data = json.dumps(payload(), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    src = (DOC / "resources.template.html").read_text()
    assert src.count("__DATA__") == 1 and "</" not in data
    (DOC / "resources.html").write_text(src.replace("__DATA__", data))


if __name__ == "__main__":
    main()
