"""Reproduce the external Greek OBJ comparison using a separate IITM checkout."""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
from .facets import environment
from .mesh import load_mesh
from .validate_shapes import ADDA


def check_cpu(ka, case, theta, matrix):
    """Compare with the stored CPU IITM run on the identical geometry and grid."""
    L, nr, nt = case
    label = f"k{ka:g}_L{L}r{nr}t{nt}"
    archive = ADDA.with_name("curves.npz")
    if not archive.is_file():
        return None
    with np.load(archive) as d:
        if label not in d:
            return None
        axis = d["theta_deg"]
        rows = np.argmin(abs(theta[:, None] - axis[None, :]), axis=0)
        np.testing.assert_allclose(theta[rows], axis, atol=1e-12, rtol=0)
        ref = d[label]
    return float((100 * np.abs(matrix[rows] - ref) / ref[:, :1, :1]).max())


def environment_for_iitm(args):
    env = environment(args.threads)
    for key in list(env):
        if key.startswith(("IITM_", "CUBLAS_EMULAT", "CUBLAS_FIXEDPOINT_")):
            del env[key]
    if args.device == "cuda":
        env.update(
            IITM_MESH_GPU_ASSEMBLY="1",
            IITM_MESH_BATCH_LAYERS="1",
            IITM_MESH_SINGLE_LU="1",
        )
        if args.mixed_lu:
            env["IITM_CUDA_IRS"] = "1"
    if args.emulate55:
        env.update(
            IITM_CUBLAS13_PATH=str(args.emulate55.resolve()),
            CUBLAS_EMULATE_DOUBLE_PRECISION="1",
            CUBLAS_EMULATION_STRATEGY="eager",
            CUBLAS_FIXEDPOINT_EMULATION_MANTISSA_BIT_COUNT="55",
        )
    return env


def run_iitm(args, temp, env, x, order, nr, nt, single_packet=False):
    exe = args.iitm.resolve() / "iitm"
    run = temp / "test"
    cmd = [
        exe,
        "-k",
        x,
        "-w",
        1.064,
        "-n",
        "1.6+0.002i",
        "--shape",
        temp / "body.obj",
        "--symmetry",
        "none",
        "--case",
        order,
        nr,
        nt,
        "-d",
        args.device,
        "-j",
        args.threads,
        "-o",
        run,
    ]
    if args.device == "cuda" or single_packet:
        cmd.extend(["--checkpoint-every", nr, "--chunk", nr])
    start = time.monotonic()
    proc = subprocess.run(
        list(map(str, cmd)),
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if proc.returncode:
        raise RuntimeError(f"IITM {proc.returncode} {proc.stdout[-1000:]}")
    elapsed = time.monotonic() - start
    path = run / json.loads((run / "status.json").read_text())["output"]
    return path, elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("iitm", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--scratch", type=Path, help="directory for transient IITM output")
    parser.add_argument("--emulate55", type=Path, help="optional CUDA 13 libcuBLAS used by IITM")
    parser.add_argument(
        "--mixed-lu", action="store_true", help="experimental IITM FP32 LU with refinement"
    )
    parser.add_argument("--ka", type=float, nargs="+", default=[1.1, 3.03, 5.23])
    parser.add_argument("--case", type=int, nargs=3, action="append", metavar=("L", "NR", "NT"))
    parser.add_argument("-j", "--threads", type=int, default=2)
    args = parser.parse_args()
    if args.mixed_lu and args.device != "cuda":
        parser.error("--mixed-lu requires --device cuda")
    if args.emulate55 and (args.device != "cuda" or not args.emulate55.is_file()):
        parser.error("--emulate55 needs --device cuda and a readable libcublas.so.13")
    env = environment_for_iitm(args)
    args.out.mkdir(parents=True, exist_ok=True)
    with np.load(ADDA) as d:
        theta = d["theta_deg"]
        reference = d["mueller_um2_per_sr"]
        sizes = d["ka"]
    for order, nr, nt in args.case or [(12, 96, 128), (18, 136, 182), (24, 190, 256)]:
        for x in args.ka:
            if x not in sizes:
                parser.error("expected a ka from the three Greek reference cases")
            ref = reference[int(np.flatnonzero(sizes == x)[0])]
            tag = f"k{x:g}_L{order}r{nr}t{nt}"
            if args.device == "cuda":
                tag += "_em55" if args.emulate55 else "_cuda"
                tag += "_mixed" if args.mixed_lu else "_fp64lu"
            if (args.out / (tag + ".npz")).is_file():
                continue
            print(tag, flush=True)
            with tempfile.TemporaryDirectory(prefix="bem-check-iitm-", dir=args.scratch) as directory:
                temp = Path(directory)
                mesh = load_mesh("greek", 1.0)
                mesh.write(temp / "body.obj")
                path, elapsed = run_iitm(args, temp, env, x, order, nr, nt)
                with np.load(path / "mueller.npz") as data:
                    positions = np.rint(theta * 10.0).astype(int)
                    np.testing.assert_allclose(data["theta_deg"][positions], theta, atol=1.0e-12)
                    matrix = data["mueller_um2_per_sr"][positions]
                d = 100 * abs(matrix - ref) / ref[:, :1, :1]
                row = dict(
                    ka=x,
                    order=order,
                    nr=nr,
                    nt=nt,
                    threads=args.threads,
                    device=args.device,
                    emulate55=bool(args.emulate55),
                    mixed_lu=bool(args.mixed_lu),
                    cpu_max_percent=check_cpu(x, (order, nr, nt), theta, matrix),
                    elapsed_s=elapsed,
                    vs_adda_percent=float(d.max()),
                    m11_back=float(matrix[-1, 0, 0]),
                    ldr=float(
                        (matrix[-1, 0, 0] - matrix[-1, 1, 1]) / (matrix[-1, 0, 0] + matrix[-1, 1, 1])
                    ),
                )
                print(json.dumps(row), flush=True)
                if row["cpu_max_percent"] is not None and row["cpu_max_percent"] > 0.01:
                    print("WARNING: numerical discrepancy with IITM CPU, exclude from timings")
                np.savez_compressed(
                    args.out / (tag + ".npz"),
                    theta_deg=theta,
                    mueller_um2_per_sr=matrix,
                    report=json.dumps(row),
                )


if __name__ == "__main__":
    main()
