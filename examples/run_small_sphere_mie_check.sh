#!/usr/bin/env bash
# A quick end-to-end accuracy check of the public, parallel CPU executable.
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 - "$@" <<'PY'
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
from scripts.sphere import mie
from scripts.facets import Result
from scripts.validate_shapes import errors

if len(sys.argv)>2:
    raise SystemExit("usage: examples/run_small_sphere_mie_check.sh [new-report.json]")
with tempfile.TemporaryDirectory(prefix="bem-mie-") as work:
    out=Path(work)/"sphere"
    cmd=["./bem","solve","--shape","sphere","--ref","1","--degree","2",
         "--index","1.5+0.01i","--ka","1","--wavelength","0.532","--device","cpu",
         "--fp64","--check","all","-j","2"]
    subprocess.run([*cmd,"-o",out],check=True,stdout=sys.stderr)
    report=json.loads((out/"summary.json").read_text())
    with np.load(out/"mueller.npz") as data:
        theta=data["theta_deg"]
        csca,cext,m=mie(1.,1.5+.01j,.532,theta)
        metrics=errors(Result(report,theta,data["mueller_um2_per_sr"]),m)
    record=dict(command=cmd,ka=1.,triangles=report["mesh"]["triangles"],
                points=report["points"],angles=len(theta),residual=report["residual_max"],
                csca_um2=report["csca"],mie_csca_um2=float(csca),cext_um2=report["cext"],
                mie_cext_um2=float(cext),csca_percent=100*float(report["csca"]/csca-1),
                cext_percent=100*float(report["cext"]/cext-1),
                worst_percent=metrics["max_percent"],element=metrics["element"],
                theta_deg=metrics["angle_deg"],residual_columns=report["residual_columns"])
    good=(abs(record["csca_percent"])<.3 and abs(record["cext_percent"])<.7
          and record["worst_percent"]<1 and record["residual"]<1.e-11
          and report["residual_columns"]==report["columns"]
          and not list(out.glob("*.bin*")) and len(theta)==1801)
    text=json.dumps(dict(record,passed=bool(good)),indent=2,allow_nan=False)+"\n"
    if len(sys.argv)==2:
        with Path(sys.argv[1]).open("x") as stream:
            stream.write(text)
    print(text,end="")
    if not good:
        raise SystemExit("Mie validation failed")
PY
