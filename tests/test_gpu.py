"""Small, deterministic CPU vs CUDA comparisons. Enable with make check-gpu."""

import os

import numpy as np
import pytest

from scripts import bem_cli

pytestmark = pytest.mark.skipif(
    os.environ.get("BEM_TEST_CUDA") != "1", reason="set BEM_TEST_CUDA=1 on a CUDA host"
)


def pair(out, common, cuda=(), tol=1.0e-4):
    results = []
    for device in ("cpu", "cuda"):
        work = out / device
        cmd = ["solve", "-j", "2", "--device", device, "-o", work, *common]
        if device == "cuda":
            cmd.extend(cuda)
        bem_cli.main(list(map(str, cmd)))
        meta = bem_cli.read(work / "summary.json")
        assert meta["device"] == device
        assert meta.get("residual_max", 0.0) < 5.0e-5
        assert not list(work.glob("s?p?.bin*"))
        assert not (work / "tmatrix.bin").exists()
        if meta["task"] == "backscatter":
            m = np.array([meta[k] for k in ("M11", "M22", "M44", "ldr")])
        else:
            _, m = bem_cli.load_angles(work)
            if meta["task"] == "fixed":
                with np.load(work / "mueller.npz") as file:
                    j = file["jones_um"]
                    if device == "cpu":
                        jref = j
                    else:
                        assert np.linalg.norm(j - jref) / np.linalg.norm(jref) < tol
        results.append(m)
    a, b = results
    error = np.max(abs(a - b) / (abs(a) if a.ndim == 1 else a[:, :1, :1]))
    print("relative to CPU, normalized by M11 for angular tables", error)
    assert error < tol


@pytest.mark.parametrize(
    "cuda",
    [
        ["--no-paired-assembly"],
        ["--gpu-weights"],
        ["--block-lu", "--weight-storage", "grouped", "--pinned-transfer"],
        ["--schur-stream"],
    ],
)
def test_column_average(tmp_path, cuda):
    pair(tmp_path, ["--ka", 3.5, "--angles", 0, 46, 89, 145, 180, "--check", "all"], cuda)


@pytest.mark.parametrize("fp64", [False, True])
def test_direct_oblique(tmp_path, fp64):
    options = ["--ka", 3.3, "--task", "fixed", "--incident", 62, 17, "--roll", 29, "--ntheta", 131]
    pair(
        tmp_path, options + (["--fp64"] if fp64 else []), ["--gpu-weights"], 2.0e-9 if fp64 else 2.0e-4
    )


@pytest.mark.parametrize("fp64", [False, True])
def test_explicit_orientation_grid(tmp_path, fp64):
    options = ["--ka", 2, "--task", "numeric-average", "--euler", 5, 11, 18, "--ntheta", 151]
    pair(
        tmp_path, options + (["--fp64"] if fp64 else []), ["--gpu-weights"], 2.0e-9 if fp64 else 5.0e-5
    )


def test_backscatter(tmp_path):
    pair(tmp_path, ["--ka", 4, "--task", "backscatter", "--azimuth-tail", 1.0e-7], ["--gpu-weights"])


@pytest.mark.parametrize(
    "options",
    [
        [
            "--shape",
            "sphere",
            "--ref",
            0,
            "--degree",
            2,
            "--task",
            "fixed",
            "--incident",
            76,
            37,
            "--fp64",
        ],
        [
            "--shape",
            "sphere",
            "--ref",
            0,
            "--degree",
            1,
            "--task",
            "numeric-average",
            "--euler",
            6,
            4,
            8,
        ],
        ["--shape", "prism", "--density", 0.65, "--padding", 1.3],
        ["--shape", "greek", "--degree", 0],
    ],
)
def test_general_mesh(tmp_path, options):
    pair(
        tmp_path,
        [
            "--ka",
            1.1,
            "--index",
            "1.6+0.002i",
            "--check",
            "all",
            "--angles",
            0,
            32,
            70,
            111,
            135,
            180,
            *options,
        ],
        tol=1.0e-10 if "--fp64" in options else 8.0e-5,
    )


@pytest.mark.parametrize("bits,loss", [(64, 0.0), (64, 0.009653489), (32, 0.002)])
def test_device_mapped_operator(tmp_path, bits, loss):
    from scripts import facets, mesh

    options = dict(
        bits=bits,
        index=1.465,
        loss=loss,
        density=0.72,
        padding=1.1,
        quad=5,
        reach=2.6,
        theta=[0.0, 15.0, 78.0, 124.0, 180.0],
        check=18,
        scratch=tmp_path,
    )
    with facets.Session(device="cuda", threads=2) as session:
        for shape, x in (("sphere", 1.0), ("prism", 3.2)):
            body = mesh.load_mesh(shape, x)
            a = session.solve(body, verify_gpu=True, **options)
            b = session.solve(body, gpu_weights=False, **options)
            assert a.report["gpu_weights"] and not b.report["gpu_weights"]
            assert a.report["gpu_waves"] and not b.report["gpu_waves"]
            assert a.report["waves_relative_error"] < (2.0e-12 if bits == 64 else 2.0e-7)
            assert a.report["residual_max"] < (2.0e-12 if bits == 64 else 1.0e-5)
            print(
                "mapped CUDA vs host geometry and waves",
                a.report["operator_relative_error"],
                a.report["waves_relative_error"],
            )
            assert a.report["near_samples"] > a.report["near_pairs"] > 0
            assert a.report["operator_relative_error"] < (3.0e-12 if bits == 64 else 2.0e-7)
            assert a.report["operator_max_component"] < (1.0e-10 if bits == 64 else 4.0e-7)
            assert np.max(abs(a.matrix - b.matrix) / b.matrix[:, :1, :1]) < (
                1.0e-10 if bits == 64 else 3.0e-5
            )


def test_overlap_orientation_average_on_gpu(tmp_path):
    from scripts import facets, mesh, ensemble

    kw = dict(
        index=1.6,
        loss=0.002,
        order=7,
        density=1.32,
        padding=1.6,
        theta=[0.0, 15.0, 89.0, 180.0],
        gpu_weights=True,
    )
    tasks = [
        (i, mesh.load_mesh(shape, x), kw)
        for i, (shape, x) in enumerate([("sphere", 1.0), ("prism", 1.3), ("sphere", 1.7)])
    ]
    for i, result in ensemble.iter_results(
        tasks, device="cuda", threads=2, angular_threads=2, scratch=tmp_path
    ):
        body = tasks[i][1]
        ref = facets.solve(
            body, **dict(kw, gpu_weights=False), threads=2, device="cpu", scratch=tmp_path
        )
        assert result.report["gpu_waves"] and result.report["overlapped"]
        err = abs(result.matrix - ref.matrix) / ref.matrix[:, :1, :1]
        assert err.max() < 5.0e-5
    assert not list(tmp_path.iterdir())
    assert not list(tmp_path.iterdir())
