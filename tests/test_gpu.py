"""Small, deterministic CPU vs CUDA comparisons. Enable with make check-gpu."""

import os
import re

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


def test_column_reaverage_compact_host(tmp_path):
    from scripts.average_t import process

    source = tmp_path / "source"
    bem_cli.main(list(map(str, [
        "solve", "--ka", 4, "--cavity-mu", 0.8, "--task", "tmatrix", "--device", "cpu",
        "--fp64", "--L", 29, "--mmax", 25, "-j", 2, "-o", source,
    ])))
    args = dict(device="cuda", mmax=23, threads=2, batch=4)
    a = process(source, tmp_path / "compact", packing="host", groups=3, **args)
    b = process(source, tmp_path / "resident", packing="panels", **args)
    assert a["compact_angular"] and not a["gpu_pack"]
    assert a["azimuth_batch"] == 3 and a["input_buffer_bytes"] <= 32 << 20
    assert a["angular_passes"] == 3 and b["angular_passes"] == 1
    assert 0 < a["angular_bytes"] < b["angular_bytes"]
    assert a["host_coefficient_bytes"] < a["host_array_estimate_bytes"]
    assert b["gpu_pack"] and b["panel_pack"] and not b["compact_angular"]
    with np.load(tmp_path / "compact/mueller.npz") as x, np.load(tmp_path / "resident/mueller.npz") as y:
        assert np.max(abs(x["matrix"] - y["matrix"]) / y["matrix"][:, :1, :1]) < 2e-5


@pytest.mark.parametrize("blocked", [False, True])
def test_reciprocal_axis(tmp_path, blocked):
    opts = [
        "--ka", 4.5, "--task", "fixed", "--incident", 180, 4, "--roll", 37, "--ntheta", 41,
        "--cavity-mu", 0.8, "--axial-reciprocity",
    ]
    extra = ["--block-lu", "--mixed-assembly"] if blocked else []
    pair(tmp_path, opts, ["--gpu-weights", *extra], tol=2.0e-4)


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


@pytest.mark.parametrize("degree,q", [(0, 7), (1, 8), (2, 13)])
@pytest.mark.parametrize("bits,loss", [(32, 0.0), (64, 0.002)])
def test_polynomial_quadrature_on_gpu(tmp_path, degree, q, bits, loss):
    from scripts import facets, mesh

    kw = dict(
        index=1.6,
        loss=loss,
        bits=bits,
        degree=degree,
        quad=q,
        reach=1.1,
        order=5,
        check=16,
        theta=[0.0, 55.0, 140.0, 176.0, 180.0],
        scratch=tmp_path,
    )
    with facets.Session(device="cuda", threads=2) as session:
        for name, x in [("sphere", 0.8), ("prism", 3.2)]:
            body = mesh.load_mesh(name, x)
            gpu = session.solve(body, verify_gpu=True, **kw)
            tiled = session.solve(body, gpu_tile=17, **kw)
            host = session.solve(body, gpu_weights=False, **kw)
            r = gpu.report
            assert r["gpu_weights"] and r["gpu_waves"] and not host.report["gpu_weights"]
            assert r["near_samples"] == q * r["near_strips"] > r["near_pairs"] > 0
            assert r["near_pairs"] < r["points"] * len(body.triangles)
            assert r["operator_relative_error"] < (3e-12 if bits == 64 else 2e-7)
            assert r["operator_max_component"] < (1e-10 if bits == 64 else 4e-7)
            assert r["waves_relative_error"] < (2e-12 if bits == 64 else 2e-7)
            for test in (gpu, tiled):
                assert test.report["residual_max"] < (2e-12 if bits == 64 else 1e-5)
                diff = np.max(abs(test.matrix - host.matrix) / host.matrix[:, :1, :1])
                assert diff < (1e-10 if bits == 64 else 3e-5)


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


def test_automatic_panel_budget(tmp_path):
    from scripts import facets, mesh

    body = mesh.load_mesh("sphere", 2.4, ref=2)
    opts = dict(order=32, theta=[0.0, 51.3, 92.5, 180.0], scratch=tmp_path)
    with facets.Session(device="cuda", threads=2) as session:
        full = session.solve(body, **opts)
        limited = session.solve(body, **opts, gpu_arrays_gib=0.7)
    r = limited.report
    assert full.report["gpu_tile"] is None and full.report["resources"]["gpu_array_gib"] > 0.7
    assert r["gpu_tile"] == 1024 and r["order"] == full.report["order"]
    assert r["gpu_array_bytes"] / 2**30 <= r["resources"]["gpu_array_gib"] <= 0.7
    gap = np.max(abs(full.matrix - limited.matrix) / full.matrix[:, :1, :1])
    print("automatic GPU panel", r["gpu_tile"], "relative angular difference", gap)
    assert gap < 2e-5 and r["residual_max"] < 2e-5
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("bits,check,width", [(64, -1, 13), (32, 19, 17), (32, 0, 1000)])
def test_mapped_gpu_panels_preserve_t(tmp_path, bits, check, width):
    """Include a ragged final panel and a width greater than the mode count."""
    from scripts import facets, mesh

    body = mesh.load_mesh("prism", 2.4)
    options = dict(
        index=1.465,
        loss=0.009653489,
        order=6,
        bits=bits,
        check=check,
        density=0.83,
        padding=1.2,
        reach=2.3,
        gpu_weights=True,
        theta=[0.0, 58.2, 107.0, 161.3, 180.0],
        scratch=tmp_path,
    )
    files = [tmp_path / f"part{i}.bin" for i in range(2)]
    with facets.Session(device="cuda", threads=2) as session:
        whole = session.solve(body, **options, save_t=files[0])
        tiled = session.solve(body, **options, gpu_tile=width, save_t=files[1])
    a, b = [np.fromfile(path, dtype="<c16") for path in files]
    for path in files:
        path.unlink()
    r = tiled.report
    tol = 1.0e-11 if bits == 64 else 2.0e-5
    q = 2 * 6 * 8
    assert r["gpu_tile"] == min(width, q) and r["gpu_waves"]
    assert r["residual_columns"] == (q if check < 0 else 2 if check else 0)
    assert r["residual_max"] < tol
    assert r["gpu_array_bytes"] <= r["resources"]["gpu_array_gib"] * 2**30
    assert a.size == b.size == q * q
    t_gap = np.linalg.norm(a - b) / np.linalg.norm(a)
    angular_gap = np.max(abs(tiled.matrix - whole.matrix) / whole.matrix[:, :1, :1])
    print("mapped wave panels", bits, r["gpu_tile"], "T", t_gap, "M", angular_gap)
    assert t_gap < tol and angular_gap < tol
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "extra", [[], ["--shape", "sphere", "--degree", 1, "--ref", 0, "--loss", 0.003]]
)
def test_batch_direct_fields(tmp_path, extra):
    # Include a zero-weight orientation whose field must still be written.
    rng = np.random.default_rng(1284)
    beams = rng.random((27, 4)) * [180, 360, 360, 1.0]
    beams[4, 3] = 0
    table = tmp_path / "beams.dat"
    np.savetxt(table, beams)
    args = [
        "--task",
        "fixed",
        "--ka",
        1.4,
        "--incident-file",
        table,
        "--keep-members",
        "--ntheta",
        1801,
        *extra,
    ]
    pair(tmp_path, args)
    for i in [0, 4, len(beams) - 1]:
        f = f"members/{i:05d}/mueller.npz"
        with np.load(tmp_path / "cpu" / f) as a, np.load(tmp_path / "cuda" / f) as b:
            j = a["jones_um"]
            assert np.linalg.norm(j - b["jones_um"]) < 1.0e-4 * np.linalg.norm(j)


@pytest.mark.parametrize("check,width", [(-1, None), (-1, 81), (32, None), (16, 608), (16, 1300)])
def test_tensor_lu_and_panels(tmp_path, check, width):
    """Include partial diagonal tiles, the two RHS widths and a full FP64 check."""
    from scripts import facets, mesh

    body = mesh.load_mesh("sphere", 2.4, ref=0 if check < 0 else 1)
    opts = dict(
        index=1.465,
        loss=0.009653489,
        order=8 if check < 0 else 26,
        check=check,
        theta=[0.0, 15.0, 89.0, 171.0, 180.0],
        scratch=tmp_path,
    )
    with facets.Session(device="cuda", threads=2) as session:
        reference = session.solve(body, **opts)
        result = session.solve(body, tensor_lu=True, gpu_tile=width, **opts)
    r = result.report
    assert r["tensor_lu_requested"] and r["gpu_waves"]
    assert r["tensor_lu"] != r["lu_fallback"]
    if r["tensor_lu"]:
        assert r["lu_block"] == 256
    assert r["factor_s"] > 0 and r["triangular_s"] > 0
    assert r["residual_max"] < 5e-5
    assert r["residual_columns"] == (r["columns"] if check < 0 else 2)
    assert r["gpu_array_bytes"] <= r["resources"]["gpu_array_gib"] * 2**30
    err = np.max(abs(result.matrix - reference.matrix) / reference.matrix[:, :1, :1])
    print("tensor LU", width, r["tensor_lu"], r["residual_max"], err)
    assert err < 5e-5
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("pin_gib,register,prefetch", [(0, 0, 0), (1, 0, 0), (1, 1, 1), (1, 0, 1)])
@pytest.mark.parametrize(
    "fast,check,bits",
    [(False, -1, 32), (True, 32, 32), (True, -1, 32), (True, 32, 22), (False, -1, 22), (True, -1, 22)],
)
def test_streamed_matches_resident_lu(tmp_path, fast, check, bits, monkeypatch, pin_gib, register, prefetch):
    """Cover both local LU variants and a partial final row block."""
    from scripts import facets, mesh

    body = mesh.load_mesh("sphere", 3.9, ref=0)
    monkeypatch.setenv("BEM_STREAM_PIN_GIB", str(pin_gib))
    monkeypatch.setenv("BEM_STREAM_REGISTER", str(register))
    monkeypatch.setenv("BEM_STREAM_PREFETCH", str(prefetch))
    opts = dict(
        index=1.465,
        loss=0.009653489,
        order=8,
        check=check,
        density=0.63,
        padding=1.0,
        reach=2.3,
        quad=5,
        gpu_weights=True,
        theta=[0.0, 15.0, 89.0, 171.0, 180.0],
        scratch=tmp_path,
    )
    files = [tmp_path / f"part{i}.bin" for i in range(2)]
    with facets.Session(device="cuda", threads=2) as session:
        full = session.solve(body, **opts, save_t=files[0])
        part = session.solve(
            body,
            stream_lu=True,
            stream_bits=bits,
            tensor_lu=fast,
            gpu_arrays_gib=0.2525,
            **opts,
            save_t=files[1],
        )
    a, b = [np.fromfile(f, dtype="<c16") for f in files]
    for f in files:
        f.unlink()
    r = part.report
    mem = r["resources"]
    assert r["stream_blocks"] == mem["stream_blocks"] > 2
    assert r["stream_bits"] == bits
    assert r["stream_upload_bytes"] > 0 and r["stream_download_bytes"] > 0
    assert r["stream_pin_limit_bytes"] == pin_gib * facets.GIB
    assert r["stream_pinned_bytes"] == (r["stream_upper_bytes"] if pin_gib else 0)
    assert r["stream_rhs_cache_rows"] == mem["stream_rhs_cache_rows"] > 0
    assert r["stream_rhs_upload_saved_bytes"] == mem["stream_rhs_upload_saved_bytes"]
    assert r["stream_rhs_download_saved_bytes"] == mem["stream_rhs_cache_bytes"]
    assert 0 <= r["stream_registered_bytes"] <= r["stream_pinned_bytes"]
    assert 0 <= r["stream_prefetch_bytes"] < r["stream_upload_bytes"]
    assert bool(r["stream_prefetch_bytes"]) == bool(prefetch)
    assert r["stream_drain_bytes"] == (r["stream_upper_bytes"] if prefetch else 0)
    np.testing.assert_allclose(r["stream_transfer_wait_s"], r["stream_send_s"] + r["stream_get_s"])
    assert r["stream_upper_bytes"] == mem["stream_upper_gib"] * facets.GIB
    assert r["gpu_array_bytes"] <= mem["gpu_array_gib"] * facets.GIB
    assert r["residual_max"] < 5.0e-5
    assert r["residual_columns"] == (r["columns"] if check < 0 else 2)
    assert a.size == b.size == r["columns"] ** 2
    assert np.linalg.norm(a - b) < 5.0e-5 * np.linalg.norm(a)
    err = np.max(abs(part.matrix - full.matrix) / full.matrix[:, :1, :1])
    print("streamed LU", fast, r["stream_blocks"], r["residual_max"], err)
    assert err < 5.0e-5
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(os.getenv("BEM_TEST_LARGE_CUDA") != "1", reason="needs 5 GiB of free GPU memory")
def test_streamed_three_products(tmp_path, monkeypatch):
    """Two unequal stripes, including a ragged solve, cache and adjoint projection."""
    from scripts import facets, mesh

    shape = mesh.load_mesh("sphere", 30, ref=0)
    kw = dict(device="cuda", threads=2, index=1.465, loss=.009653489, order=35, check=32,
              density=.55, quad=5, reach=2.3, stream_lu=True, stream_bits=22, tensor_lu=True,
              scratch=tmp_path, gpu_arrays_gib=4.2, theta=np.linspace(0., 180., 181))
    for key in ("PIN_GIB", "PREFETCH", "ASYNC_PIN", "BACK_PREFETCH"):
        monkeypatch.setenv("BEM_STREAM_" + key, "1")
    keys = ("GAUSS", "GAUSS_TRI", "GAUSS_BACK", "GAUSS_PROJECT")
    for key in keys:
        monkeypatch.setenv("BEM_STREAM_" + key, "0")
    ref = facets.solve(shape, **kw)
    if not ref.report["tensor_lu"]:
        pytest.skip("tensor LU unavailable")
    for key in keys:
        monkeypatch.setenv("BEM_STREAM_" + key, "1")
    for pinned in (True, False):
        monkeypatch.setenv("BEM_STREAM_PIN_GIB", str(int(pinned)))
        result = facets.solve(shape, lu_vram_gib=None if pinned else 0., **kw)
        r = result.report
        assert r["tensor_lu"] and not r["lu_fallback"] and r["stream_blocks"] == 2
        assert r["stream_gauss_width"] and r["stream_gauss_back"] and r["stream_gauss_project"]
        assert r["stream_gauss_tri"] is pinned
        assert r["stream_pinned_bytes"] == (r["stream_upper_bytes"] if pinned else 0)
        assert r["gpu_array_bytes"] <= r["resources"]["gpu_array_gib"] * facets.GIB
        assert r["residual_max"] < 5.e-5
        assert np.max(abs(result.matrix-ref.matrix) / ref.matrix[:, :1, :1]) < 1.e-4
        assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("bits", [22, 32])
def test_cached_back_substitution(tmp_path, bits, monkeypatch):
    from scripts import facets, mesh

    body = mesh.load_mesh("greek", 3.9)
    monkeypatch.setenv("BEM_STREAM_PIN_GIB", "1")
    monkeypatch.setenv("BEM_STREAM_PREFETCH", "0")
    opts = dict(index=1.465, loss=0.009653489, order=8, check=32, density=0.63, reach=2.3,
                quad=5, stream_lu=True, stream_bits=bits, tensor_lu=True, gpu_arrays_gib=0.58,
                scratch=tmp_path)
    with facets.Session(device="cuda", threads=2) as session:
        a = session.solve(body, lu_vram_gib=0, **opts)
    monkeypatch.setenv("BEM_STREAM_PREFETCH", "1")
    monkeypatch.setenv("BEM_STREAM_ASYNC_PIN", "1")
    monkeypatch.setenv("BEM_STREAM_BACK_PREFETCH", "1")
    with facets.Session(device="cuda", threads=2) as session:
        b = session.solve(body, **opts)
        c = session.solve(body, lu_vram_gib=0, **opts)
    x, y = a.report, b.report
    assert x["stream_rhs_cache_rows"] == 0 < y["stream_rhs_cache_rows"]
    assert x["stream_drain_bytes"] == 0 < y["stream_drain_bytes"] == y["stream_upper_bytes"]
    assert x["stream_download_bytes"] - y["stream_download_bytes"] == y["stream_rhs_download_saved_bytes"]
    assert x["stream_upload_bytes"] - y["stream_upload_bytes"] == y["stream_rhs_upload_saved_bytes"]
    assert x["residual_max"] == y["residual_max"]
    np.testing.assert_array_equal(a.matrix, b.matrix)
    assert x["residual_max"] == c.report["residual_max"]
    np.testing.assert_array_equal(a.matrix, c.matrix)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("loss,check", [(0.0, -1), (0.009653489, 32)])
@pytest.mark.parametrize("bank,period,block", [(0, 1, 0), (2, 1, 0), (0, 3, 0),
                                              (0, 1, 13), (2, 1, 32), (0, 3, 64)])
def test_matrix_free_two_polarizations(tmp_path, loss, check, bank, period, block):
    """Near correction and distant field, nonuniform angles and a true restart."""
    from scripts import facets, mesh

    body = mesh.load_mesh("sphere", 3.1, ref=0)
    opts = dict(
        index=1.465,
        loss=loss,
        task="fixed",
        check=check,
        density=0.72,
        padding=1.0,
        reach=1.5,
        quad=6,
        gpu_weights=True,
        theta=[0.0, 17.0, 75.0, 158.9, 180.0],
        incident=(51.0, 27.0, 8.0),
        scratch=tmp_path,
    )
    with facets.Session(device="cuda", threads=2) as session:
        full = session.solve(body, **opts)
        part = session.solve(body, krylov=True, gmres_restart=7, gmres_rtol=2.0e-6,
                             gmres_recycle=bank, gmres_check_period=period, gmres_block=block, **opts)
    r = part.report
    mem = r["resources"]
    assert r["gmres_cycles"] >= 2 and r["gmres_iterations"] > 7
    assert r["gmres_applications"] == r["gmres_cycles"] + r["gmres_iterations"] - r["gmres_estimated"]
    assert r["gmres_recycle_requested"] == bank and r["gmres_check_period_requested"] == period
    assert r["gmres_block_requested"] == block
    assert r["gmres_block_bytes"] == mem["gmres_block_bytes"]
    assert (r["gmres_block_setup_s"] > 0) == bool(block)
    assert r["gmres_reused"] <= bank * (r["gmres_cycles"] - 1)
    assert not r["gmres_estimated"] or period > 1
    assert 0 < r["gmres_near_pairs"] == mem["gmres_near_pairs"] < r["points"] ** 2
    assert r["gmres_storage_bytes"] == mem["gmres_near_gib"] * facets.GIB
    assert r["gpu_array_bytes"] <= mem["gpu_array_gib"] * facets.GIB
    assert r["gmres_residual"] <= 2.0e-6 and r["residual_max"] < 5.0e-5
    assert np.linalg.norm(full.jones - part.jones) < 5.0e-5 * np.linalg.norm(full.jones)
    err = np.max(abs(part.matrix - full.matrix) / full.matrix[:, :1, :1])
    print("GMRES", loss, r["gmres_iterations"], r["residual_max"], err)
    assert err < 2.0e-4
    assert not list(tmp_path.iterdir())


def test_unconverged_gmres_is_an_error(tmp_path):
    from scripts import facets, mesh

    body = mesh.load_mesh("sphere", 2.0, ref=0)
    with pytest.raises(RuntimeError, match="GMRES iteration limit"):
        facets.solve(
            body,
            task="fixed",
            device="cuda",
            density=0.58,
            krylov=True,
            gmres_limit=1,
            scratch=tmp_path,
            quiet=True,
        )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "reach,loss,fast", [(1.5, 0, True), (1.5, 0.009653489, True), (0.3, 0.01, False)]
)
def test_split_planar_corrections_and_phase(tmp_path, reach, loss, fast):
    """Sibling patches share a plane, but their tangent bases may differ."""
    from scripts import facets, mesh

    body = mesh.load_mesh("sphere", 3.1, ref=0)
    opts = dict(
        index=1.465,
        loss=loss,
        task="fixed",
        density=0.58,
        padding=1.0,
        check=-1,
        max_patch_edge=2.4,
        reach=reach,
        quad=6,
        gpu_weights=True,
        theta=[0.0, 17.0, 75.0, 158.9, 180.0],
        incident=(51.0, 27.0, 8.0),
        scratch=tmp_path,
    )
    with facets.Session(device="cuda", threads=2) as session:
        full = session.solve(body, **opts)
        part = session.solve(body, krylov=True, gmres_rtol=2.0e-6, **opts)
    r = part.report
    mem = r["resources"]
    assert full.report["points"] == r["points"] and r["surface_patches"] > len(body.corners)
    assert r["gmres_split_phase"] is fast
    assert r["gmres_planar_pairs"] == mem["gmres_planar_pairs"] > 0
    assert r["gmres_near_pairs"] == mem["gmres_near_pairs"] > r["gmres_planar_pairs"]
    assert r["gmres_storage_bytes"] == mem["gmres_near_gib"] * facets.GIB
    assert r["gpu_array_bytes"] <= mem["gpu_array_gib"] * facets.GIB
    assert r["residual_max"] < 5.0e-5
    assert np.linalg.norm(full.jones - part.jones) < 5.0e-5 * np.linalg.norm(full.jones)
    assert np.max(abs(part.matrix - full.matrix) / full.matrix[:, :1, :1]) < 2.0e-4
    assert not list(tmp_path.iterdir())


def test_krylov_partial_sums(tmp_path):
    """Cover two full far-field summation groups plus a nonempty tail."""
    from scripts import facets, mesh

    body = mesh.load_mesh("sphere", 17.0, ref=0)
    result = facets.solve(
        body,
        device="cuda",
        threads=2,
        task="fixed",
        krylov=True,
        index=1.21,
        loss=0.06,
        gmres_restart=36,
        density=0.76,
        padding=1.0,
        max_patch_edge=4.5,
        quad=5,
        reach=1.5,
        check=32,
        theta=[0.0, 54.0, 180.0],
        incident=(51.0, 27.0, 8.0),
        scratch=tmp_path,
    )
    r = result.report
    assert r["points"] > 16384 and r["points"] % 8192
    assert r["gmres_split_phase"] and r["residual_max"] < 5.0e-5
    assert r["gpu_array_bytes"] <= r["resources"]["gpu_array_gib"] * facets.GIB
    assert np.isfinite(result.matrix).all() and (result.matrix[:, 0, 0] > 0).all()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("rolls", [1, 8])
@pytest.mark.parametrize("block,period", [(0,1), ("auto",3), (64,1)])
def test_randomized_matrix_free(tmp_path, rolls, block, period):
    """The same 8 directions with an independent dense CPU matrix and shared GPU corrections."""
    from scripts import facets, mesh

    shape = mesh.load_mesh("prism", 3.04, aspect=1.46)
    opts = dict(
        task="numeric-average",
        index=1.465,
        loss=0.009653489,
        density=0.72,
        reach=1.6,
        quad=6,
        check=32,
        theta=[0.0, 15.0, 91.0, 106.1, 175.0, 180.0],
        rqmc=(4, 2, rolls),
        seed=132,
        scratch=tmp_path,
    )
    exact = facets.solve(shape, device="cpu", threads=2, bits=64, **opts)
    with facets.Session(device="cuda", threads=2) as session:
        full = session.solve(shape, gpu_weights=True, **opts)
        part = session.solve(shape, krylov=True, gmres_restart=7, gmres_rtol=2.0e-6,
                             gmres_block=block, gmres_check_period=period, **opts)
    r = part.report
    assert r["gmres_cycles"] >= 8 and r["rqmc_batches"] == 4 and not r["keep_t"]
    assert r["gmres_residual"] <= 2.0e-6 and r["residual_max"] <= 5.0e-5
    assert r["gmres_applications"] == r["gmres_cycles"] + r["gmres_iterations"] - r["gmres_estimated"]
    assert r["gmres_cycles"] - r["gmres_estimated"] >= 8
    assert r["gmres_block_requested"] == r["resources"]["gmres_block_size"]
    assert r["gpu_array_bytes"] <= r["resources"]["gpu_array_gib"] * facets.GIB
    for other in (full, part):
        for key in ("replica_means_um2_per_sr", "standard_error_um2_per_sr", "halfwidth95_um2_per_sr"):
            gap = np.max(abs(exact.orientation[key] - other.orientation[key]) / exact.matrix[:, :1, :1])
            assert gap < 2.0e-4
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("extra,sampled", [(1.0, False), (1.7, True), (24.0, False)])
@pytest.mark.parametrize("block", [0, 16])
def test_gmres_host_bands(tmp_path, extra, sampled, block):
    """Streaming whole corrected targets must preserve the discrete surface operator."""
    from scripts import facets, mesh

    shape = mesh.load_mesh("sphere", 5.7, ref=0)
    opts = dict(
        task="numeric-average" if sampled else "fixed",
        index=1.465,
        loss=0.009653489,
        density=0.58,
        reach=2.7,
        quad=6,
        check=32,
        max_patch_edge=4.0,
        krylov=True,
        gmres_restart=24,
        gmres_block=block,
        theta=[0.0, 25.0, 71.0, 177.0, 180.0],
        scratch=tmp_path,
    )
    if sampled:
        opts.update(rqmc=(4, 1, 6), seed=773)
    with facets.Session(device="cuda", threads=2) as session:
        full = session.solve(shape, **opts)
        budget = full.report["resources"]["gmres_fixed_gib"] + extra / 1024
        trial = session.solve(shape, **opts, gmres_window_mib=1, gpu_arrays_gib=budget)
    r = trial.report
    mem = r["resources"]
    assert r["gpu_array_bytes"] <= mem["gpu_array_gib"] * facets.GIB <= budget * facets.GIB
    assert r["gmres_storage_bytes"] == full.report["gmres_storage_bytes"]
    assert r["gmres_residual"] <= 3e-6 and r["residual_max"] < 5e-5
    assert r["gmres_upload_bytes"] == r["gmres_host_bytes"] * r["gmres_applications"]
    if extra == 1:
        assert r["gmres_host_bytes"] == r["gmres_storage_bytes"] and r["gmres_windows"] > 1
    elif sampled:
        assert 0 < r["gmres_host_bytes"] < r["gmres_storage_bytes"] and r["gmres_windows"] > 1
        np.testing.assert_array_equal(
            full.orientation["incident_frames_deg"], trial.orientation["incident_frames_deg"]
        )
        np.testing.assert_allclose(
            full.orientation["replica_means_um2_per_sr"],
            trial.orientation["replica_means_um2_per_sr"],
            rtol=2e-6,
            atol=1e-10,
        )
    else:
        assert r["gmres_host_bytes"] == r["gmres_windows"] == r["gmres_window_bytes"] == 0
    np.testing.assert_allclose(full.matrix, trial.matrix, rtol=2e-6, atol=1e-10)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("rolls", [5, 6])
def test_gmres_streamed_rays_against_full_audit(tmp_path, rolls):
    """The grouped quadrature cannot change when columns are consumed early."""
    from scripts import facets, mesh

    body = mesh.load_mesh("prism", 1.94, aspect=1.52)
    kw = dict(
        task="numeric-average",
        index=1.465,
        loss=0.009653489,
        density=0.58,
        reach=1.7,
        quad=5,
        krylov=True,
        gmres_restart=12,
        gmres_rtol=2e-6,
        theta=[0.0, 45.0, 178.1, 180.0],
        rqmc=(4, 4, rolls),
        seed=2345,
        scratch=tmp_path,
    )
    with facets.Session(device="cuda", threads=2) as session:
        pipe = session.solve(body, check=32, **kw)
        audit = session.solve(body, check=-1, **kw)
    a, b = pipe.report, audit.report
    assert a["gmres_ray_stream"] and not b["gmres_ray_stream"]
    assert a["gmres_rhs_columns"] == a["residual_columns"] == 2
    assert b["gmres_rhs_columns"] == b["residual_columns"] == a["columns"] == b["columns"] == 32
    assert a["gmres_iterations"] == b["gmres_iterations"]
    assert a["gmres_residual"] == b["gmres_residual"]
    assert 0.0 < max(a["residual_max"], b["residual_max"]) <= 5.0e-5
    assert a["gpu_array_bytes"] <= a["resources"]["gpu_array_gib"] * facets.GIB
    for key in pipe.orientation:
        np.testing.assert_allclose(
            pipe.orientation[key], audit.orientation[key], rtol=2e-10, atol=1e-14
        )
    np.testing.assert_allclose(pipe.matrix, audit.matrix, rtol=2e-10, atol=1e-14)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("task", ["fixed", "numeric-average", "backscatter", "analytic-average"])
def test_cavity_cuda_plane_wave_and_t_paths(tmp_path, task):
    opts = ["--shape", "prism", "--ka", 3.2, "--cavity-mu", 0.8, "--task", task]
    cuda = ["--gpu-weights"]
    if task != "backscatter":
        opts += ["--ntheta", 19]
        cuda += ["--block-lu", "--mixed-assembly", "--pinned-transfer"]
    if task == "fixed":
        opts += ["--incident", 49, 14, "--roll", 27]
    if task == "numeric-average":
        opts += ["--euler", 6, 8, 12]
        cuda += ["--lu-scratch", tmp_path / "scratch", "--lu-cache-gib", 0]
    pair(tmp_path, opts, cuda, tol=2.0e-4)


@pytest.mark.parametrize("mu", [0.0, 0.8])
def test_panel_fft_on_column(tmp_path, mu):
    options = [
        "--ka",
        4,
        "--cavity-mu",
        mu,
        "--task",
        "numeric-average",
        "--euler",
        6,
        8,
        12,
        "--ntheta",
        19,
        "--direct-angles",
    ]
    cuda = ["--block-lu", "--mixed-assembly", "--panel-fft", "--gpu-weights"]
    pair(tmp_path, options, cuda, tol=1.0e-4)
    assert bem_cli.read(tmp_path / "cuda" / "summary.json")["panel_fft"]


@pytest.mark.parametrize("cache", [0.0, 0.000753, 1.0])
def test_streamed_beams_match_in_memory_at_all_rotations(tmp_path, cache):
    """Stored sector coefficients and a running sum must yield the same result."""
    import json
    from scripts import direct_orientations as orient

    # More directions than the detector transfer group. Last group is partial.
    spec = dict(
        ka=5,
        index=1.3116,
        wavelength_um=0.532,
        aspect=1.65,
        cavity_mu=0.8,
        ntheta=19,
        rolls=16,
        preset="fast",
        threads=2,
        panel_fft=True,
        levels=[[16, 8]],
    )
    ids = orient.grid_ids(16, 8, (16, 8))
    for mode in (False, True):
        orient.batch(dict(spec, stream_currents=mode), tmp_path, ids, str(mode), cache=cache)
    with np.load(tmp_path / "False.npz") as ram, np.load(tmp_path / "True.npz") as stream:
        m = json.loads(str(stream["metadata"]))
        assert m["trace_scratch_bytes"] + m["trace_cached_bytes"] == 8 * m["points"] * 8 * len(ids)
        assert (m["trace_cached_bytes"] > 0) == bool(cache)
        assert m["panel_audit"]["max_percent"] < 0.003
        a, b = ram["values"], stream["values"]
        assert np.max(abs(a - b) / a[..., :1, :1]) < 3e-5
    assert not list(tmp_path.glob("stage-*"))


def test_periodic_roll_refinement_reuses_even_nodes(tmp_path):
    import json
    from scripts import direct_orientations as orient

    coarse = tmp_path / "coarse"
    fine = tmp_path / "fine"
    coarse.mkdir()
    fine.mkdir()
    spec = dict(
        ka=5,
        index=1.3116,
        wavelength_um=0.532,
        aspect=1.65,
        cavity_mu=0.8,
        ntheta=19,
        rolls=16,
        preset="fast",
        threads=2,
        panel_fft=True,
        levels=[[8, 4]],
        batch=45,
        rtol=0.01,
    )
    ids = orient.grid_ids(8, 4, (8, 4))
    (coarse / "job.json").write_text(json.dumps(spec))
    orient.batch(spec, coarse, ids, "batch-00-000000")
    doubled = dict(spec, rolls=32, stream_currents=True)
    (fine / "job.json").write_text(json.dumps(doubled))
    orient.double_rolls(coarse, fine, 0, cache=1)
    orient.batch(doubled, fine, ids, "all", cache=1)
    with np.load(fine / "batch-00-000000.npz") as joined, np.load(fine / "all.npz") as full:
        m = json.loads(str(joined["metadata"]))
        assert m["pole_gap_percent"] < 0.001
        a, b = joined["values"], full["values"]
        assert np.max(abs(a - b) / a[..., :1, :1]) < 3e-5
    info = orient.reduce_level(fine, 0)
    assert len(info["panel_audits"]) == 2 and info["rolls"] == 32


@pytest.mark.parametrize("mu,cache,rolls", [(0., 0., 8), (.8, .001, 24), (.97, 1., 40), (.8, .015, 72)])
def test_compressed_azimuth_reconstructs_both_polarizations(tmp_path, mu, cache, rolls):
    """The check RHS has zero weight. Test partial rings, both poles and all roll rules."""
    import json
    from scripts import direct_orientations as orient

    spec = dict(
        ka=5, index=1.3116, wavelength_um=.532, aspect=1.65, cavity_mu=mu,
        ntheta=21, rolls=rolls, preset="fast", threads=2, panel_fft=True,
        stream_currents=True, levels=[[4, 16]],
    )
    ids = orient.grid_ids(4, 16, (4, 16))
    ids = np.vstack([ids[:19], ids[34:44], ids[-17:]])
    orient.batch(spec, tmp_path, ids, "direct", cache=cache)
    quick = dict(spec, spectral_azimuth=True, fast_panel=True)
    orient.batch(quick, tmp_path, ids, "quick", cache=cache)
    with np.load(tmp_path / "direct.npz") as ref, np.load(tmp_path / "quick.npz") as trial:
        meta = json.loads(str(trial["metadata"]))
        assert meta["probes"] == len(ids)
        assert meta["solved_rays"] == meta["plan"]["solved_rays"] < len(ids)
        assert meta["azimuth_checks"] == meta["azimuth_rings"] == 3
        assert meta["azimuth_current_relative_l2"] < 2e-5
        assert meta["panel_audit"]["max_percent"] < .01
        assert meta["trace_scratch_bytes"] + meta["trace_cached_bytes"] == (
            8 * meta["points"] * 8 * meta["solved_rays"]
        )
        x, y = trial["values"], ref["values"]
        assert np.max(abs(x - y) / y[..., :1, :1]) < 3e-4
        np.testing.assert_array_equal(trial["rays"], ref["rays"])
    assert not list(tmp_path.glob("stage-*"))


@pytest.mark.parametrize("euler,spectral,fast,fold", [
    ((32, 8, 9), True, True, True),
    ((33, 7, 16), True, False, True),
    ((13, 5, 11), False, True, True),
    ((16, 4, 16), True, True, False),
    ((17, 7, 95), True, True, True),
])
def test_panel_weighted_gauss_legendre(tmp_path, euler, spectral, fast, fold):
    """The usual CLI grid has nonuniform weights and can have odd roll counts."""
    from scripts import direct

    opts = dict(device="cuda", ka=5, index=1.3116, cavity_mu=.8, theta=np.linspace(0, 180, 39),
                euler=euler, threads=2, fold=fold, scratch=tmp_path)
    ref = direct.column(**opts)
    result = direct.column(**opts, spectral_azimuth=spectral, fast_panel=fast,
                           lu_cache_gib=.001 if spectral else None)
    if spectral:
        assert result.report["solved_rays"] < result.report["rays"]
        assert result.report["azimuth_checks"] > 0
        assert result.report["azimuth_current_relative_l2"] < 2e-5
    if fast:
        assert result.report["panel_audit"]["max_percent"] < .01
    assert np.max(abs(result.matrix - ref.matrix) / ref.matrix[:, :1, :1]) < 3e-5
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("pfft,batch,backend", [(True, 2, None), ("bricks", 2, None),
                                               ("bricks", 1, None), (True, 1, "auto"),
                                               (True, 2, "auto"), (True, 1, "cufft")])
def test_pfft_with_host_window(tmp_path, pfft, batch, backend):
    """Reserve the FFT workspace before picking the GPU prefix of corrected targets."""
    from scripts import facets, mesh

    binary = facets.solver_binary("cuda", pfft=pfft)
    if not binary.is_file():
        pytest.skip(f"make build/{binary.name}")
    body = mesh.load_mesh("sphere", 5.7, ref=0)
    opts = dict(device="cuda", task="fixed", density=.58, reach=2.7, quad=6,
                check=32, max_patch_edge=4., krylov=True, gmres_restart=24,
                theta=[0., 25., 71., 177., 180.], scratch=tmp_path, threads=2)
    ref = facets.solve(body, **opts)
    opts.update(pfft_batch=batch, pfft_backend=backend, gmres_block=16 if backend else 0)
    if batch == 1:
        opts.update(pfft_step=1.36, pfft_width=14, pfft_radius=18.5)
    meta = facets.solve(body, pfft=pfft, plan=True, **opts).report["resources"]
    budget = meta["gmres_fixed_gib"] + 1.7 / 1024
    result = facets.solve(body, pfft=pfft, gmres_window_mib=1, gpu_arrays_gib=budget, **opts)
    r = result.report
    assert r["pfft_applications"] and r["gmres_windows"] > 1
    assert r["pfft_batch_used"] == batch
    assert r["pfft_width_used"] == opts.get("pfft_width", 12)
    assert r["pfft_radius_used"] == opts.get("pfft_radius", 14)
    assert r["pfft_grouped"] == (backend is not None)
    assert 0 <= r["pfft_fused_axes"] <= (2 if backend == "auto" else 0)
    assert 0 < r["gmres_host_bytes"] < r["gmres_storage_bytes"]
    assert r["gmres_upload_bytes"] == r["gmres_applications"] * r["gmres_host_bytes"]
    assert r["gpu_array_bytes"] <= r["resources"]["gpu_array_gib"] * facets.GIB <= budget * facets.GIB
    assert r["gmres_residual"] <= 3.e-6 and r["residual_max"] < 5.e-5
    assert np.max(abs(result.matrix-ref.matrix) / ref.matrix[:, :1, :1]) < 3e-4


@pytest.mark.parametrize("leaf,loss", [(16, 0.), (13, 0.), (13, .009653489)])
def test_compact_mlfma_with_host_window(tmp_path, leaf, loss):
    from scripts import facets, mesh

    if not facets.solver_binary("cuda", mlfma=True).is_file():
        pytest.skip("make build/facets_mlfma")
    body = mesh.load_mesh("prism", 11)
    kw = dict(device="cuda", density=.36, task="fixed", index=1.31, loss=loss, max_patch_edge=28,
              krylov=True, threads=2, scratch=tmp_path, check=32, theta=[0., 91., 180.])
    ref = facets.solve(body, **kw)
    kw["mlfma_leaf"] = leaf
    meta = facets.solve(body, plan=True, mlfma="compact", **kw).report["resources"]
    result = facets.solve(body, mlfma="compact", gmres_window_mib=1,
                          gpu_arrays_gib=meta["gmres_fixed_gib"] + 1.5 / 1024, **kw)
    r = result.report
    assert r["mlfma_compact"] and r["gmres_windows"] >= 2
    assert r["mlfma_leaf"] == leaf == meta["mlfma_leaf"]
    assert 0 <= r["mlfma_first_gap"] <= 1.e-4 and not r["mlfma_audit_rejected"]
    assert r["mlfma_probe_pairs"] in (1, 3) and r["direct_probe_s"] > 0
    assert r["points"] < 80000 and not r["mlfma_timed_audit"]
    if r["mlfma_timing_rejected"]:
        assert r["mlfma_applications"] == 1
    assert r["gmres_residual"] <= 3.e-6
    assert np.max(abs(result.matrix-ref.matrix) / ref.matrix[:, :1, :1]) < 3e-4


@pytest.mark.parametrize("ka,mu,intervals,cache", [(3., 0., 32, 0.), (5., .8, 48, .012), (8., .96, 64, 1.)])
def test_spectral_polar_interleaved_currents(tmp_path, ka, mu, intervals, cache):
    """Cover both pole reflections, wraparound of the GPU window and variable azimuth counts."""
    import json
    from scripts import direct_orientations as orient

    grid = (intervals, 24)
    spec = dict(
        ka=ka, index=1.3116, wavelength_um=.532, aspect=1.65, cavity_mu=mu,
        ntheta=13, rolls=16, preset="fast", threads=2, panel_fft=True,
        stream_currents=True, levels=[list(grid)], reduced_rings=True,
    )
    ids = orient.grid_ids(*grid, grid, reduced=True)
    orient.batch(spec, tmp_path, ids, "direct", cache=cache)
    quick = dict(spec, spectral_azimuth=True, spectral_polar=True, fast_panel=True,
                 rtol=.01, batch=len(ids))
    job = tmp_path / "input.json"
    job.write_text(json.dumps(quick))
    dest = tmp_path / "quick"
    cmd = ["orientations", str(dest), "--job", str(job), "--cache", str(cache)]
    bem_cli.main(cmd + ["--one"])
    bem_cli.main(cmd + ["--reduce"])
    assert (dest / "level-00" / "mueller.npz").is_file()
    assert json.loads((dest / "job.json").read_text()) == quick
    with np.load(tmp_path / "direct.npz") as ref, np.load(dest / "batch-00-000000.npz") as trial:
        meta = json.loads(str(trial["metadata"]))
        assert meta["probes"] == len(ids)
        assert meta["spectral_polar"] and 0 < meta["polar_incident_bound"] < 2e-6
        assert meta["solved_rays"] == meta["plan"]["solved_rays"] < len(ids)
        assert meta["azimuth_checks"] == meta["azimuth_rings"] == intervals + 1
        assert meta["azimuth_current_relative_l2"] < 4e-5
        assert meta["panel_audit"]["max_percent"] < .01
        x, y = trial["values"], ref["values"]
        assert np.max(abs(x - y) / y[..., :1, :1]) < 3e-4
        np.testing.assert_array_equal(trial["rays"], ref["rays"])
    assert not list(tmp_path.rglob("stage-*"))


@pytest.mark.parametrize("fp64", [False, True])
def test_device_lu_cached_and_spilled(tmp_path, fp64):
    """Split and unsplit sectors, odd slab sizes, both upload buffers and the tail."""
    common = ["solve", "--device", "cuda", "--shape", "sciice-column", "--ka", 3.2,
              "--cavity-mu", .8, "--preset", "standard", "--block-lu", "--low-memory",
              "--gpu-tile", 17, "--ntheta", 37, "--batch", 3, "--check", "all",
              "--pinned-transfer", "--weight-storage", "grouped", "--lu-scratch", tmp_path,
              "--lu-cache-gib", 0, "--engine", "gauss", "-j", 2]
    common += ["--fp64"] if fp64 else ["--mixed-assembly"]
    outputs = []
    runs = []
    unit = 2 if fp64 else 1
    for name, cap in [("none", 0), ("one", unit * .00005), ("reuse", unit * .00009), ("full", .5)]:
        path = tmp_path / name
        args = [*common, "--lu-vram-gib", cap, "--lu-gemm", "standard", "-o", path]
        bem_cli.main(list(map(str, args)))
        meta = bem_cli.read(path / "surface.json")
        assert meta["lu_extra_gpu_bytes"] <= cap * 2**30
        assert meta["lu_systems"] == 12 and meta["lu_3m_systems"] == 0
        if name != "full":
            assert meta["block_spill_bytes"] and meta["block_read_bytes"] and meta["block_written_bytes"]
        else:
            assert meta["block_spill_bytes"] == meta["lu_transfer_to_gpu_bytes"] == 0
            assert meta["lu_cached_upper_tiles"] == 32
            assert meta["max_schur_cross"] == pytest.approx(runs[0]["max_schur_cross"], rel=2e-6)
        assert meta["residual_max"] < (1e-10 if fp64 else 1e-4)
        assert not list(tmp_path.glob("prism-lu-*"))
        runs.append(meta)
        outputs.append(bem_cli.load_angles(path)[1])
    off, partial, reuse, full = runs
    assert off["lu_reused_rhs_tiles"] == full["lu_reused_rhs_tiles"] == 0
    assert reuse["lu_reused_rhs_tiles"] > 0
    assert reuse["lu_cached_rhs_tiles"] + reuse["lu_reused_rhs_tiles"] == 32
    assert off["lu_async_upload_bytes"] == off["lu_cached_rhs_tiles"] == 0
    assert 0 < partial["lu_cached_lower_tiles"] < full["lu_cached_lower_tiles"] == 20
    assert 0 < partial["lu_cached_rhs_tiles"] < full["lu_cached_rhs_tiles"] == 32
    assert partial["lu_overlap_systems"] > 0 and partial["lu_async_upload_bytes"] > 0
    assert full["lu_overlap_systems"] == 0
    assert full["block_spill_bytes"] < partial["block_spill_bytes"] < off["block_spill_bytes"]
    assert full["lu_transfer_to_gpu_bytes"] < partial["lu_transfer_to_gpu_bytes"] < off["lu_transfer_to_gpu_bytes"]
    for trial in outputs[1:]:
        assert np.max(abs(trial - outputs[0]) / outputs[0][:, :1, :1]) < (1e-10 if fp64 else 2e-5)


def test_spherical_lower_cache_traffic(tmp_path):
    common = ["solve", "--device", "cuda", "--shape", "sciice-column",
              "--ka", 8, "--cavity-mu", .8, "--preset", "fine", "--L", 46, "--mmax", 46,
              "--task", "analytic-average", "--save-t", "--batch", 1, "--ntheta", 181,
              "--check", "all", "-j", 2, "--lu-scratch", tmp_path,
              "--economy", "--gpu-arrays-gib", .7505]
    runs = []
    for tag, gib in (("disk", 0), ("lower", .0001)):
        folder = tmp_path / tag
        bem_cli.main(list(map(str, [*common, "--lu-cache-gib", gib, "-o", folder])))
        p = bem_cli.read(folder / "plan.json")
        r = bem_cli.read(folder / "surface.json")
        assert p["lu_lower_savings_bytes"] == r["lu_lower_savings_bytes"]
        assert r["residual_max"] < 1.e-4
        assert r["lu_weight_cache_bytes"] == 0
        assert r["lu_weight_read_bytes"] == 16*r["near_bytes"]
        assert r["lu_shared_used_bytes"] <= p["lu_shared_peak_bytes"]
        runs.append(r)
    disk, lower = runs
    avoided = sum(disk[k]-lower[k] for k in ("block_read_bytes", "block_written_bytes"))
    assert avoided >= lower["lu_lower_savings_bytes"] > 17*lower["block_staged_bytes"] > 0
    for sector in (tmp_path / "disk").glob("s?p?.bin"):
        assert sector.read_bytes() == (tmp_path / "lower" / sector.name).read_bytes()


@pytest.mark.parametrize("mu,raw", [(.8, False), (0., True)])
def test_spherical_economy_matches_saved_sectors(tmp_path, mu, raw, monkeypatch):
    """Split both wave axes, spill coefficients and replay the saved complex sectors."""
    from scripts.blocks import load
    from scripts.average_t import process

    common = ["solve", "--device", "cuda", "--task", "analytic-average",
              "--ka", 8, "--cavity-mu", mu, "--preset", "fine", "--L", 46, "--mmax", 46,
              "--batch", 1, "--ntheta", 181, "--check", "all", "-j", 2, "--lu-scratch", tmp_path]
    if raw:
        common += ["--raw"]
    baseline = ["--block-lu", "--mixed-assembly", "--gpu-weights", "--low-memory",
                "--weight-storage", "stream", "--pinned-transfer"]
    economy = ["--economy", "--gpu-arrays-gib", .7505, "--lu-cache-gib", 0]
    for name, flags in [("base", [*baseline, "--save-t"]), ("new", [*economy, "--save-t"]),
                        ("mean", economy)]:
        path = tmp_path / name
        bem_cli.main(list(map(str, [*common, *flags, "-o", path])))
        info = bem_cli.read(path / "surface.json")
        assert info["residual_max"] < 1.e-4
        if name != "base":
            assert info["lu_parts"] > 4 and info["factor_rows"] < 368
            assert info["lu_weight_scratch_bytes"] == info["near_bytes"] > 0
            assert info["lu_weight_read_bytes"] and info["block_read_bytes"]
            assert info["lu_deferred_average"] == int(name == "new")
            assert info["lu_panel_output"] == int(name == "new")
            if name == "new":
                expected = bem_cli.read(path / "plan.json")
                size = sum(p.stat().st_size for p in path.glob("s?p?.bin"))
                assert size <= info["lu_shared_used_bytes"] <= expected["lu_shared_peak_bytes"]
            assert info["gpu_array_bytes"] <= info["lu_economy_bytes"]
            assert info["angular_bytes"] <= info["lu_economy_bytes"]
    assert not list((tmp_path / "mean").glob("s?p?.bin*"))
    assert not list(tmp_path.glob("prism-lu-*"))
    files = sorted((tmp_path / "base").glob("s?p?.bin"))
    assert len(files) == 8
    for left in files:
        x = load(left, expected_mu=mu)[-1]
        y = load(tmp_path / "new" / left.name, expected_mu=mu)[-1]
        assert np.linalg.norm(x - y) < 1.e-4 * np.linalg.norm(x)
    again = process(tmp_path / "new", tmp_path / "post", device="cuda", packing="host",
                    threads=2, groups=4, batch=1, theta=np.arange(181.))
    assert again["reciprocal_storage"] == (not raw)
    ref = bem_cli.load_angles(tmp_path / "base")[1]
    for name in ("new", "mean"):
        got = bem_cli.load_angles(tmp_path / name)[1]
        assert np.max(abs(got - ref) / ref[:, :1, :1]) < 1.e-4
    with np.load(tmp_path / "post" / "mueller.npz") as post:
        assert np.max(abs(post["matrix"] - ref) / ref[:, :1, :1]) < 1.e-4
    # Force repeated reads on a small problem. Verify all Fourier bands,
    # including a nonzero starting index, for raw and reciprocal sectors.
    import subprocess
    trial = tmp_path / "bands"
    command = bem_cli.read(tmp_path / "new" / "summary.json")["command"]
    command[command.index("--angular-host-bytes") + 1] = str(2 << 20)
    command[command.index("--out") + 1] = str(trial)
    subprocess.run(command, check=True)
    m = bem_cli.read(trial / "surface.json")
    assert m["lu_host_bands"] >= 2 and m["host_coefficient_bytes"] <= 2 << 20
    left = np.fromfile(trial / "angular.bin", dtype=np.float64)
    right = np.fromfile(tmp_path / "new" / "angular.bin", dtype=np.float64)
    assert np.max(abs(left - right)) < 2.e-5 * np.max(abs(right))
    for path in files:
        assert (trial / path.name).read_bytes() == (tmp_path / "new" / path.name).read_bytes()
    # Reopening earlier sectors under the same high memory pressure must
    # neither double count power nor lose the raw (nonprojected) channels.
    monkeypatch.setattr("scripts.average_t.available", lambda: 5 << 20)
    compact = process(tmp_path / "new", tmp_path / "repeat", device="cuda", packing="auto",
                      threads=2, groups=4, batch=1, theta=np.arange(181.))
    assert compact["host_bands"] >= 2 and compact["host_coefficient_bytes"] < 3 << 20
    for name in ("cext", "csca"):
        assert compact[name] == pytest.approx(again[name], rel=1.e-10)
    with np.load(tmp_path / "repeat" / "mueller.npz") as post:
        assert np.max(abs(post["matrix"] - ref) / ref[:, :1, :1]) < 1.e-4


def test_lu_wide_pivoted_panels(tmp_path):
    """Reach the triangular update, including an incomplete final diagonal tile."""
    common = ["solve", "--device", "cuda", "--ka", 40, "--preset", "standard", "--cavity-mu", .8,
              "--block-lu", "--mixed-assembly", "--pinned-transfer", "--gpu-weights",
              "--gpu-tile", 231, "--ntheta", 37, "--check", 24, "-j", 2]
    results = []
    for mode in ("standard", "3m"):
        path = tmp_path / mode
        bem_cli.main(list(map(str, [*common, "--lu-gemm", mode, "-o", path])))
        info = bem_cli.read(path / "summary.json")
        assert info["residual_max"] < 1e-4
        assert bool(info["lu_triangular_panels"]) == (mode == "3m")
        assert bool(info["lu_3m_systems"]) == (mode == "3m")
        assert info["lu_3m_rhs_systems"] == info["lu_3m_systems"]
        results.append(bem_cli.load_angles(path)[1])
    assert np.max(abs(results[1] - results[0]) / results[0][:, :1, :1]) < 2e-5


def test_lu_streamed_directions_with_vram_cap(tmp_path):
    from scripts import direct

    opts = {"device": "cuda", "ka": 5, "index": 1.3116, "cavity_mu": .8,
            "theta": np.linspace(0, 180, 37), "euler": (17, 7, 17), "threads": 2,
            "scratch": tmp_path, "spectral_azimuth": True, "fast_panel": True, "lu_cache_gib": 0}
    ref = direct.column(**opts, lu_vram_gib=0, lu_gemm="standard")
    reused = direct.column(**opts, lu_vram_gib=.0002, lu_gemm="standard")
    trial = direct.column(**opts, lu_vram_gib=.5, lu_gemm="3m")
    assert ref.report["lu_cached_rhs_tiles"] == 0
    assert reused.report["lu_reused_rhs_tiles"] > 0
    assert reused.report["lu_cached_rhs_tiles"] + reused.report["lu_reused_rhs_tiles"] == 32
    assert reused.report["lu_transfer_to_gpu_bytes"] < ref.report["lu_transfer_to_gpu_bytes"]
    assert np.max(abs(reused.matrix - ref.matrix) / ref.matrix[:, :1, :1]) < 3e-5
    assert trial.report["lu_cached_rhs_tiles"] == 32 and trial.report["lu_3m_systems"] == 12
    assert trial.report["azimuth_checks"] > 0 and trial.report["lu_3m_rhs_systems"] == 0
    assert trial.report["azimuth_current_relative_l2"] < 2e-5
    assert trial.report["block_spill_bytes"] < ref.report["block_spill_bytes"]
    assert trial.report["panel_audit"]["max_percent"] < .01
    assert np.max(abs(trial.matrix - ref.matrix) / ref.matrix[:, :1, :1]) < 3e-5
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("beta,cache,gib", [
    (60, 0, .75032), (0, .003, .7509), (50, .1, 1.), (0, 0, .75008)
])
def test_fixed_economy_panels(tmp_path, beta, cache, gib):
    from scripts import direct

    opts = dict(ka=12, device="cuda", incident=(beta, 15, 0), cavity_mu=.8, preset="fine",
                theta=np.linspace(0, 180, 181), threads=2, block_lu=True, gpu_weights=True,
                mixed_assembly=True, low_memory=True, pinned_transfer=True,
                axial_reciprocity=beta == 0, scratch=tmp_path)
    ref = direct.column(**opts, lu_cache_gib=.1)
    got = direct.column(**opts, lu_cache_gib=cache, economy_gpu_gib=gib)
    r = got.report
    assert r["grid"] == ref.report["grid"]
    assert r["lu_parts"] == r["resources"]["lu_parts"]
    assert r["lu_systems"] == (2 if not beta else 12)
    assert r["residual_sites"] == 32
    assert 0 < r["residual_max"] < 5e-5
    assert len(r["residual"]["systems"]) == r["lu_systems"]
    if gib < 1:
        assert r["lu_parts"] > 4
        assert r["weight_scratch_bytes"] > 0 and r["weight_read_bytes"] > 0
    if not cache:
        assert r["lu_parts"] >= 12 and r["block_spill_bytes"] > 0
    if gib == .75008:
        assert r["lu_parts"] == 26 and r["lu_tile_rows"] < r["solved_rays"]
    assert r["weight_scratch_bytes"] == r["weight_written_bytes"]
    assert r["block_spill_bytes"] <= r["resources"]["block_scratch_bytes"]
    assert 0 < r["gpu_array_bytes"] <= gib * 2**30
    assert np.max(abs(got.matrix - ref.matrix) / ref.matrix[:, :1, :1]) < 2e-4
    assert np.linalg.norm(got.jones - ref.jones) / np.linalg.norm(ref.jones) < 1.e-5
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("ka,mu,index,ray", [
    (7, .8, 1.3116, (90, 0, 45)),
    (8, 0., 1.53, (0, 0, 0)),
])
def test_fixed_economy_symmetry_residual(tmp_path, ka, mu, index, ray):
    from scripts import direct

    opts = dict(ka=ka, cavity_mu=mu, index=index, incident=ray, preset="fine",
                theta=np.linspace(0, 180, 181), threads=2, low_memory=True)
    reference = direct.column(**opts, device="cpu", bits=64)
    device = dict(device="cuda", block_lu=True, gpu_weights=True, mixed_assembly=True,
                  pinned_transfer=True, lu_cache_gib=0, economy_gpu_gib=.750056, scratch=tmp_path)
    plain = direct.column(**opts, **device, checks=0)
    checked = direct.column(**opts, **device, checks=2**31 - 1)
    residual = checked.report["residual"]
    assert residual["sites"] == residual["total_sites"]
    assert any(any(s["rephased"]) for s in residual["systems"])
    assert 0 < residual["max_relative"] < 5.e-5
    np.testing.assert_array_equal(plain.jones, checked.jones)
    assert np.max(abs(checked.matrix - reference.matrix) / reference.matrix[:, :1, :1]) < 1.e-4
    assert not list(tmp_path.iterdir())


def test_fixed_economy_scratch_limited_solve(tmp_path):
    from scripts import direct

    opts = dict(ka=12, device="cuda", incident=(60, 15, 0), cavity_mu=.8, preset="fine",
                theta=np.linspace(0, 180, 181), threads=2, block_lu=True, gpu_weights=True,
                mixed_assembly=True, low_memory=True, pinned_transfer=True, scratch=tmp_path,
                lu_cache_gib=0, lu_vram_gib=0, economy_gpu_gib=1)
    control = direct.column(**opts)
    got = direct.column(**opts, scratch_gib=19/1024)
    r = got.report
    assert r["lu_parts"] == 14 and control.report["lu_parts"] == 4
    assert r["lu_volume_0_peak_bytes"] == r["block_spill_bytes"] + r["weight_scratch_bytes"]
    assert r["lu_volume_0_peak_bytes"] <= 19 * 2**20
    assert r["residual_max"] < 5e-5
    assert np.max(abs(got.matrix - control.matrix) / control.matrix[:, :1, :1]) < 2e-4
    with pytest.raises(OSError, match="scratch"):
        direct.column(**opts, scratch_gib=0)
    assert not list(tmp_path.iterdir())


def test_fixed_economy_lower_cache(tmp_path):
    from scripts import direct

    opts = dict(ka=12, device="cuda", incident=(60, 15, 0), cavity_mu=.8, preset="fine",
                theta=np.linspace(0, 180, 181), threads=2, block_lu=True, gpu_weights=True,
                mixed_assembly=True, low_memory=True, pinned_transfer=True,
                scratch=tmp_path, lu_vram_gib=0, economy_gpu_gib=.75032)
    uncached = direct.column(**opts, lu_cache_gib=0)
    cached = direct.column(**opts, lu_cache_gib=.0017)
    a,b = uncached.report, cached.report
    assert a["lu_host_lower_reserve_bytes"] == 0 < b["lu_host_lower_reserve_bytes"]
    assert b["block_read_bytes"] < a["block_read_bytes"]
    assert b["block_written_bytes"] < a["block_written_bytes"]
    assert b["lu_volume_0_peak_bytes"] <= b["resources"]["temporary_gib"] * 2**30
    np.testing.assert_array_equal(cached.jones, uncached.jones)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("pfft,mu,loss", [(True, .8, 0.), ("bricks", 0., .003)])
def test_pfft_d6h_equivalence(tmp_path, pfft, mu, loss):
    from scripts import facets, mesh

    binary = facets.solver_binary("cuda", pfft=pfft)
    if not binary.is_file():
        pytest.skip(f"make build/{binary.name}")
    body = mesh.load_mesh("sciice-column", 6.3, aspect=1.65, cavity_mu=mu)
    opts = dict(device="cuda", density=.88, reach=3.7, quad=8, index=1.3116, loss=loss,
                task="fixed", krylov=True, pfft=pfft, max_patch_edge=9., check=32,
                incident=(53., 17., 11.), theta=np.arange(181.), threads=2, scratch=tmp_path)
    ref = facets.solve(body, pfft_d6h="mesh", **opts)
    grouped = facets.solve(body, pfft_d6h="mesh", gmres_coarse=16, gmres_block=32,
                           gmres_panels="gemm", **opts)
    assert grouped.report["gmres_panel_applications"] > 0
    assert grouped.report["gmres_coarse_sites"] > 0
    assert grouped.report["residual_max"] < 5e-5
    assert np.max(abs(grouped.matrix - ref.matrix) / ref.matrix[:, :1, :1]) < 3e-4
    for mode in ("near", "lists"):
        sol = facets.solve(body, pfft_d6h=mode, **opts)
        m = sol.report
        assert m["pfft_near_group"] == 24 and m["pfft_d6h"] == mode
        assert m["gmres_residual"] <= 3e-6 and m["residual_max"] < 5e-5
        assert m["gmres_storage_bytes"] * 24 == ref.report["gmres_storage_bytes"]
        assert m["gmres_near_pairs"] == ref.report["gmres_near_pairs"]
        assert m["gmres_host_bytes"] == 0 and m["gmres_upload_bytes"] == 0
        assert m["pfft_correction_group"] == (24 if mode == "lists" else 1)
        if mode == "lists":
            # Round-off in the smooth radial cut can give zero weight to
            # individual sources on the cutoff sphere.
            assert 0 < m["pfft_correction_pairs"] <= ref.report["pfft_correction_pairs"] / 23
        assert m["gpu_array_bytes"] <= m["resources"]["gpu_array_gib"] * facets.GIB
        assert np.linalg.norm(sol.jones-ref.jones) / np.linalg.norm(ref.jones) < 3e-6
        assert np.max(abs(sol.matrix-ref.matrix) / ref.matrix[:, :1, :1]) < 3e-4
    assert not list(tmp_path.iterdir())


def test_automatic_temporary_t_and_cleanup(tmp_path):
    """Same Gauss coefficients with and without a temporary sector pass."""
    base = ["solve", "--device", "cuda", "--task", "analytic-average", "--ka", "30",
            "--cavity-mu", ".8", "--L", "60", "--mmax", "all", "--ntheta", "181",
            "--economy", "--lu-cache-gib", "0", "--gpu-arrays-gib", "2", "-j", "2"]
    matrices = []
    for gib, replay in [("1.01", True), ("4", False)]:
        out = tmp_path / gib
        bem_cli.main([*base, "--memory-gib", gib, "-o", str(out)])
        r = bem_cli.read(out / "summary.json")
        assert r["optimization"]["temporary_t"] == r["t_blocks_written"] == replay
        assert not r["keep_t"] and not list(out.glob("s?p?.bin*"))
        assert r["order"] == r["max_m"] == 60 and r["residual_max"] < 1e-4
        matrices.append(bem_cli.load_angles(out)[1])
    a, b = matrices
    assert a.shape == b.shape == (181, 4, 4)
    assert np.max(abs(a - b) / b[:, :1, :1]) < 2e-5


@pytest.mark.parametrize("task", ["fixed", "analytic-average"])
def test_block_policy_matches_explicit_flags(tmp_path, task, monkeypatch):
    from scripts import tuning

    monkeypatch.setattr(tuning, "BLOCK_POINTS", 1)
    args = ["solve", "--device", "cuda", "--ka", "8", "--cavity-mu", ".8",
            "--ntheta", "31", "--task", task, "-j", "2"]
    if task == "fixed":
        args += ["--incident", "60", "15"]
    manual = ["--no-auto-tune", "--block-lu", "--mixed-assembly", "--low-memory",
              "--gpu-weights", "--pinned-transfer", "--check", "128"]
    matrices = []
    for suffix, extra in [("auto", []), ("manual", manual)]:
        out = tmp_path / suffix
        bem_cli.main([*args, *extra, "-o", str(out)])
        r = bem_cli.read(out / "summary.json")
        assert r["optimization"]["profile"] == "block-lu"
        assert r["residual_max"] < 1.e-4 and r["lu_systems"] == 12
        matrices.append(bem_cli.load_angles(out)[1])
    a, b = matrices
    assert np.max(abs(a - b) / b[:, :1, :1]) < 2e-6


@pytest.mark.parametrize("mu,beta,phi,options", [
    (.8, 60., 15., ["--gmres-block", 32, "--gmres-pair", "mirror", "--gmres-panels", "gemm",
                    "--gmres-restart", 5, "--gmres-recycle", 2, "--gmres-check-period", 2]),
    (.8, 90., 0., ["--pfft", "--gmres-block", -1, "--gmres-panels", "gemm", "--pfft-backend", "cufft"]),
    (0., 0., 13., ["--pfft", "--gmres-block", 0, "--gmres-restart", 16, "--gmres-recycle", 14]),
    (.8, 41., 31., ["--pfft", "--gmres-block", -1, "--gmres-restart", 6, "--gmres-recycle", 5]),
    (.8, 60., 15., ["--pfft", "--pfft-batch", 1, "--gmres-panels", "compact-tensor",
                    "--gmres-check-kernel", "orbit",
                    "--gmres-block", 32, "--gmres-pair", "mirror", "--gmres-restart", 8, "--gmres-recycle", 4]),
    (.8, 60., 15., ["--pfft", "--gmres-panels", "compact", "--gmres-block", 32,
                    "--gmres-pair", "mirror", "--gmres-restart", 8, "--gmres-recycle", 4]),
    (.8, 60., 15., ["--pfft", "--gmres-panels", "compact-tensor", "--gmres-block", 32,
                    "--gmres-pair", "mirror", "--gmres-restart", 8, "--gmres-recycle", 4]),
    (.6, 180., 47., ["--gmres-block", 32, "--gmres-pair", "opposite"]),
    (0., 49., 28., ["--pfft", "--gmres-block", 0, "--gmres-sectors", "off",
                    "--gmres-restart", 8, "--gmres-recycle", 2]),
    (.8, 52., 17., ["--gmres-restart", 10, "--gmres-block", 0, "--gmres-coarse", 1]),
])
def test_fixed_column_krylov(tmp_path, mu, beta, phi, options):
    if not (bem_cli.ROOT / "build/column_fft").is_file():
        pytest.skip("make build/column_fft")
    pair(tmp_path,
         ["--ka", 8, "--task", "fixed", "--preset", "standard", "--cavity-mu", mu,
          "--incident", beta, phi, "--roll", 12, "--ntheta", 181],
         ["--krylov", "--check", 23, *options], tol=6.e-4)
    info = bem_cli.read(tmp_path / "cuda/summary.json")
    assert info["krylov"] and info["points"] == info["resources"]["points"]
    assert info["gmres_residual"] <= info["gmres_rtol"]
    assert info["gmres_applications"] > info["pfft_applications"]
    assert info["gmres_orbit_checks"] < info["gmres_applications"] - info["pfft_applications"]
    if "orbit" in options:
        assert info["gmres_orbit_checks"] > 0
    assert info["gpu_array_bytes"] <= info["gpu_arrays_gib"] * (1 << 30)
    assert info["residual"]["physical_sites"] == 24 * 23
    assert info["residual"]["systems"][0]["basis"] == "physical"
    assert info["residual_max"] < 1.e-5
    if "--pfft" in options:
        assert info["pfft_applications"] > 0
        assert info["pfft_batch"] == (1 if "--pfft-batch" in options else 2)
    if "compact" in options or "compact-tensor" in options:
        r = info["resources"]
        assert r["panel_host_bytes"] == 2*r["panel_compact_bytes"] > 0
    if "--gmres-coarse" in options:
        assert info["gmres_iterations"] <= 2
    if "--gmres-recycle" in options and beta not in (0., 180.):
        assert info["gmres_reused"] > 0
    if "--gmres-check-period" in options:
        assert info["gmres_estimated"] > 0
        assert info["sector_gmres"]
    if beta in (0., 180.):
        assert not info["sector_gmres"]


@pytest.mark.parametrize("beta,mu,options", [
    (60, .8, ["--pfft", "--pfft-batch", 1, "--gmres-panels", "compact-tensor"]),
    (0, 0, ["--gmres-block", 32, "--gmres-pair", "mirror"]),
])
def test_fixed_column_krylov_refinement(tmp_path, beta, mu, options):
    if not (bem_cli.ROOT / "build/column_fft").is_file():
        pytest.skip("make build/column_fft")
    pair(tmp_path,
         ["--ka", 6, "--task", "fixed", "--preset", "standard", "--cavity-mu", mu,
          "--incident", beta, 15, "--roll", 19, "--ntheta", 181],
         ["--krylov", "--check", 10000, "--gmres-refine", "--gmres-rtol", 1.e-4, *options], tol=5.e-4)
    m = bem_cli.read(tmp_path / "cuda/summary.json")
    assert m["gmres_refine"] and m["accumulation_bits"] == 64
    assert m["correction_iterations"] > 0
    assert 0 < m["correction_relative"] <= m["correction_rtol"]
    assert m["defect_sites"] == m["points"] == m["residual"]["physical_sites"]
    assert m["residual_max"] < .01 * m["defect_relative"]


@pytest.mark.parametrize("mu", [0., .8])
def test_fixed_column_krylov_first_product(tmp_path, capfd, mu):
    if not (bem_cli.ROOT / "build/column_fft").is_file():
        pytest.skip("make build/column_fft")
    # Compare the first direct product before different rounding errors
    # change the restarted iterates. Convergence alone cannot test this.
    first = {}
    for kernel in ("warp", "orbit"):
        out = tmp_path / kernel
        args = ["solve", "--task", "fixed", "--device", "cuda", "--ka", 8,
                "--preset", "standard", "--incident", 59, 23, "--cavity-mu", mu,
                "--krylov", "--pfft", "--gmres-restart", 6, "--gmres-check-kernel", kernel,
                "--gmres-block", 32, "--check", 8, "--ntheta", 13, "-j", 2, "-o", out]
        bem_cli.main(list(map(str, args)))
        line = re.search(r"sector GMRES 6 relative residual ([0-9.e+-]+)", capfd.readouterr().err)
        assert line
        first[kernel] = float(line[1])
        m = bem_cli.read(out / "summary.json")
        assert bool(m["gmres_orbit_checks"]) == (kernel == "orbit")
    assert abs(first["orbit"] - first["warp"]) < 2.e-6


def test_column_krylov_refuses_unverified_exit(tmp_path):
    if not (bem_cli.ROOT / "build/column_fft").is_file():
        pytest.skip("make build/column_fft")
    output = tmp_path / "failed"
    args = ["solve", "--task", "fixed", "--device", "cuda", "--ka", "5", "--incident", "60", "15",
            "--krylov", "--pfft", "--gmres-limit", "1", "-o", str(output)]
    with pytest.raises(SystemExit):
        bem_cli.main(args)
    assert not (output / "mueller.npz").exists()


@pytest.mark.parametrize("loss", [0., .009653489])
def test_facets_coarse_identity(tmp_path, loss):
    """For singleton groups RAP is the full normalized operator, including distant pairs."""
    from scripts import facets, mesh

    shape = mesh.load_mesh("prism", 3.04, aspect=1.46)
    opts = dict(task="fixed", index=1.465, loss=loss, density=.58, reach=1.1, quad=6,
                theta=np.linspace(0, 180, 19), incident=(51., 27., 8.), check=-1, scratch=tmp_path)
    exact = facets.solve(shape, device="cpu", threads=2, bits=64, **opts)
    result = facets.solve(shape, device="cuda", threads=2, krylov=True,
                          gmres_coarse=1, gmres_block=0, **opts)
    r = result.report
    assert r["gmres_coarse_sites"] == r["points"]
    assert 0 < r["gmres_planar_pairs"] < r["gmres_near_pairs"] < r["points"]**2
    assert r["gmres_iterations"] <= 2 and r["gmres_residual"] <= 3.e-6
    assert r["residual_max"] < 5.e-5 and r["residual_columns"] == 2
    assert np.max(abs(exact.matrix - result.matrix) / exact.matrix[:, :1, :1]) < 2.e-4
    assert np.max(abs(exact.jones - result.jones)) / np.max(abs(exact.jones)) < 2.e-5
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("mode", ["warp", "gemm", "tensor", "compact", "compact-tensor"])
@pytest.mark.parametrize("sampled", [False, True])
def test_facets_batched_panels_and_refinement(tmp_path, mode, sampled):
    """All panel products still have an independent, uncompressed CPU FP64 reference."""
    from scripts import facets, mesh

    shape = mesh.load_mesh("prism", 3.04, aspect=1.46)
    opts = dict(task="numeric-average" if sampled else "fixed", index=1.465, loss=.009653489,
                density=.58, reach=2.1, quad=6, max_patch_edge=4., theta=np.linspace(0, 180, 7),
                check=32 if sampled else -1, scratch=tmp_path)
    if sampled:
        opts.update(rqmc=(4, 1, 6), seed=773)
    exact = facets.solve(shape, device="cpu", threads=2, bits=64, **opts)
    extra = dict(krylov=True, gmres_panels=mode, gmres_restart=12, gmres_coarse=7,
                 gmres_block=16, gmres_window_mib=1, gmres_quadrature="mixed")
    mem = facets.solve(shape, device="cuda", threads=2, plan=True, **extra, **opts).report["resources"]
    with facets.Session(device="cuda", threads=2) as session:
        try:
            result = session.solve(shape, **opts, **extra, gmres_refine=True,
                                   gpu_arrays_gib=mem["gmres_fixed_gib"] + 1/1024)
        except RuntimeError as err:
            if "TF32 panels need" in str(err):
                pytest.skip("CUDA architecture lacks TF32")
            raise
    r = result.report
    assert r["gmres_host_bytes"] == r["gmres_storage_bytes"] and r["gmres_windows"] > 1
    assert r["gmres_panel_mode"] == ("warp", "gemm", "tensor", "compact", "compact-tensor").index(mode)
    assert bool(r["gmres_panel_tiles"]) == bool(r["gmres_panel_applications"]) == (mode != "warp")
    if mode != "warp":
        rows, tiles = r["resources"]["gmres_intervals"], r["gmres_panel_tiles"]
        assert tiles < rows <= 8 * tiles
        assert r["gmres_panel_bytes"] == r["resources"]["gmres_panel_bytes"] - 32 * (rows - tiles)
    assert r["gpu_array_bytes"] <= r["resources"]["gpu_array_gib"] * facets.GIB
    assert r["accumulation_bits"] == 64 and r["gmres_mixed_quadrature"]
    assert r["defect_sites"] == r["points"] and r["defect_rays"] == (4 if sampled else 1)
    assert 0 < r["correction_relative"] <= r["correction_rtol"] and r["correction_iterations"] > 0
    assert r["residual_max"] < .02 * r["defect_relative"]
    assert np.max(abs(exact.matrix - result.matrix) / exact.matrix[:, :1, :1]) < 1.e-6
    if sampled:
        for key in ("incident_frames_deg", "replica_means_um2_per_sr"):
            np.testing.assert_allclose(result.orientation[key], exact.orientation[key], rtol=2e-6, atol=1e-10)
    else:
        assert np.max(abs(exact.jones - result.jones))/np.max(abs(exact.jones)) < 1.e-7
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("tensor", [False, True])
def test_auto_stream_incident_grid_and_storage(tmp_path, tensor):
    """Streaming should be exactly the requested FP32 path on the same panels."""
    from scripts import facets, mesh

    body = mesh.load_mesh("sphere", 3.9, ref=0)
    opts = dict(index=1.465, loss=.009653489, order=8, density=.63, check=32, reach=2.3, quad=5,
                theta=np.arange(181.), tensor_lu=tensor, gpu_arrays_gib=.2525, scratch=tmp_path)
    with facets.Session(device="cuda", threads=2) as session:
        auto = session.solve(body, **opts, auto_stream=True)
        explicit = session.solve(body, **opts, stream_lu=True, stream_bits=32)
    assert auto.report["auto_stream_reason"] == "gpu_arrays" and auto.report["stream_bits"] == 32
    assert auto.report["resources"] == explicit.report["resources"]
    assert auto.report["residual_max"] < 5.e-5
    np.testing.assert_array_equal(auto.matrix, explicit.matrix)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("loss,reach", [(0., 0.), (.009653489, 1.5)])
def test_tuned_mlfma_planar_preconditioner(tmp_path, loss, reach):
    """Include child pairs outside the correction radius, with rotated tangent frames."""
    from scripts import facets, mesh

    if not facets.solver_binary("cuda", mlfma="tuned").is_file():
        pytest.skip("make build/facets_mlfma")
    body = mesh.load_mesh("sphere", 5.2, ref=0)
    kw = dict(device="cuda", density=.61, task="fixed", index=1.465, loss=loss, reach=reach,
              max_patch_edge=3.1, threads=2, scratch=tmp_path, check=32, theta=np.linspace(0, 180, 51),
              incident=(51., 27., 8.), krylov=True, gmres_block=32, gmres_rtol=3e-6)
    ref = facets.solve(body, **kw)
    result = facets.solve(body, mlfma="tuned", mlfma_leaf=13, **kw)
    r = result.report
    assert r["mlfma_tuned"] and r["mlfma_compact"]
    assert r["gmres_blocks"] < ref.report["gmres_blocks"]
    assert r["gmres_near_pairs"] == ref.report["gmres_near_pairs"]
    assert r["gmres_residual"] <= 3e-6 and r["residual_max"] < 5e-5
    assert 0 <= r["mlfma_early_checks"] <= 1
    assert np.linalg.norm(result.jones - ref.jones) < 5e-5 * np.linalg.norm(ref.jones)
    assert np.max(abs(result.matrix - ref.matrix) / ref.matrix[:, :1, :1]) < 3e-4


@pytest.mark.parametrize("block", [64, 320])
def test_mlfma_schur_cached_operator(tmp_path, block):
    """Reuse the discretization only. Every new incident wave gets independent checks."""
    from scripts import facets, mesh

    if not facets.solver_binary("cuda", mlfma="tuned").is_file():
        pytest.skip("make build/facets_mlfma")
    body = mesh.load_mesh("sphere", 5.2, ref=0)
    other = mesh.load_mesh("sphere", 5.21, ref=0)
    kw = dict(density=.61, task="fixed", index=1.465, loss=.009653489, reach=1.5,
              max_patch_edge=3.1, scratch=tmp_path, check=32, theta=np.linspace(0, 180, 51),
              incident=(51., 27., 8.), krylov=True, gmres_block=block, gmres_rtol=3e-6,
              gmres_schur=True, mlfma_leaf=13)
    with facets.Session(device="cuda", threads=2, mlfma="tuned") as session:
        def run(mode, reuse, surface=body, **option):
            sol = session.solve(surface, gmres_operator=mode, **{**kw, **option})
            r = sol.report
            assert r["gmres_operator_reused"] is reuse
            assert r["gmres_operator_retained"] == (mode == "keep")
            assert (r["gmres_block_setup_s"] == 0) == reuse
            assert (r["near_integrate_s"] == r["near_plan_s"] == 0) == reuse
            assert r["gmres_schur_used"] and r["gmres_residual"] <= 3e-6
            assert r["residual_max"] < 5e-5 and r["mlfma_first_gap"] >= 0
            return sol

        run("keep", False, incident=(18., 23., 0.))
        hit = run("consume", True)
        fresh = run("consume", False)
        np.testing.assert_array_equal(hit.jones, fresh.jones)
        np.testing.assert_array_equal(hit.matrix, fresh.matrix)
        if block == 64:
            run("keep", False, other)
            run("keep", False)
            run("keep", False, loss=0.)
            run("keep", False, loss=0., mlfma_leaf=14)
            run("keep", False, loss=0., mlfma_leaf=14, gmres_block=96)
            run("keep", True, loss=0., mlfma_leaf=14, gmres_block=96)
            run(None, False, loss=0., mlfma_leaf=14, gmres_block=96)
            run("consume", False, loss=0., mlfma_leaf=14, gmres_block=96)
    ref = facets.solve(body, device="cuda", threads=2, **{**kw, "gmres_block": 32,
                       "gmres_schur": False, "mlfma_leaf": 16})
    assert np.max(abs(ref.matrix - hit.matrix) / ref.matrix[:, :1, :1]) < 3e-4
    assert np.linalg.norm(hit.jones - ref.jones) < 5e-5 * np.linalg.norm(ref.jones)
    assert not list(tmp_path.iterdir())


def test_mlfma_schur_joined_regions(tmp_path):
    """Include shared edges, both current frames, and cache invalidation."""
    from scripts import facets, mesh

    if not facets.solver_binary("cuda", mlfma="tuned").is_file():
        pytest.skip("make build/facets_mlfma")
    body = mesh.load_mesh("prism", 5.2)
    kw = dict(density=.61, task="fixed", index=1.465, loss=.009653489, reach=1.5,
              max_patch_edge=3.1, scratch=tmp_path, check=32, theta=np.linspace(0, 180, 51),
              incident=(51., 27., 8.), krylov=True, gmres_block=64, gmres_rtol=3e-6,
              gmres_schur=True, mlfma_leaf=13)
    with facets.Session(device="cuda", threads=2, mlfma="tuned") as session:
        baseline = session.solve(body, gmres_operator="keep", **kw)
        for angle, count, reused in [(.1, 8, False), (.1, 8, True), (180, 1, False), (180, 1, True)]:
            sol = session.solve(body, gmres_operator="keep", gmres_join_angle=angle, **kw)
            r = sol.report
            assert r["gmres_joined_regions"] == count == r["resources"]["gmres_region_count"]
            assert r["gmres_operator_reused"] is reused
            assert r["gmres_residual"] <= 3e-6 and r["residual_max"] < 5.e-5
            assert r["gmres_near_pairs"] == baseline.report["gmres_near_pairs"]
            assert r["gmres_planar_pairs"] == baseline.report["gmres_planar_pairs"]
            assert np.linalg.norm(sol.jones - baseline.jones) < 5.e-5 * np.linalg.norm(baseline.jones)
            assert np.max(abs(sol.matrix - baseline.matrix) / baseline.matrix[:, :1, :1]) < 3.e-4
        fresh = session.solve(body, gmres_operator="consume", **kw)
        assert not fresh.report["gmres_operator_reused"]
        np.testing.assert_array_equal(fresh.matrix, baseline.matrix)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("loss", [0., .009653489])
def test_mlfma_surface_interpolation(tmp_path, loss):
    from scripts import facets, mesh

    if not facets.solver_binary("cuda", mlfma="tuned").is_file():
        pytest.skip("make build/facets_mlfma")
    body = mesh.load_mesh("sphere", 5.2, ref=0)
    other = mesh.load_mesh("sphere", 5.3, ref=0)
    kw = dict(index=1.465, loss=loss, reach=2.3, max_patch_edge=4., krylov=True,
              gmres_block=64, gmres_schur=True, gmres_rtol=3e-6, scratch=tmp_path, check=32,
              theta=np.linspace(0, 180, 51), task="numeric-average", rqmc=(8, 1, 16), seed=731)
    with facets.Session(device="cuda", threads=2, mlfma="tuned") as session:
        def solve(density, mode, reused, surface=body, **change):
            sol = session.solve(surface, density=density, gmres_seed=mode, **{**kw, **change})
            r = sol.report
            assert r["gmres_residual"] <= 3e-6 and r["residual_max"] < 5e-5
            assert r["gmres_applications"] == r["gmres_iterations"] + r["gmres_cycles"] + 8 * reused
            assert r.get("gmres_initial_products", 0) == 8 * reused
            assert r.get("gmres_seed_retained", False) == (mode == "keep")
            assert not r["gmres_operator_reused"]
            if reused:
                assert r["gmres_interpolate_s"] > 0 and not r["gmres_initial_rejected"]
            return sol

        a = solve(.91, "keep", False)
        b = solve(.66, "keep", True)
        c = solve(.43, "consume", True)
        assert a.report["points"] != b.report["points"] != c.report["points"]
        for d, earlier in ((.66, b), (.43, c)):
            cold = solve(d, "consume", False)
            np.testing.assert_array_equal(earlier.orientation["incident_frames_deg"],
                                          cold.orientation["incident_frames_deg"])
            assert np.max(abs(earlier.matrix - cold.matrix) / cold.matrix[:, :1, :1]) < 3e-4
        solve(.91, "keep", False)
        solve(.66, "keep", False, seed=732)
        solve(.91, "keep", False, seed=732, surface=other)
        solve(.66, "keep", False, seed=732, surface=other, index=1.47)
        solve(.91, None, False)
        solve(.66, "consume", False)


@pytest.mark.parametrize("loss", [0., .009653489])
def test_mlfma_paired_incidence(tmp_path, loss):
    from scripts import facets, mesh

    if not facets.solver_binary("cuda", mlfma="tuned").is_file():
        pytest.skip("make build/facets_mlfma")
    body = mesh.load_mesh("sphere", 5.2, ref=0)
    kw = dict(index=1.465, loss=loss, reach=2.3, max_patch_edge=4., krylov=True,
              gmres_block=64, gmres_schur=True, gmres_rtol=3e-6, scratch=tmp_path, check=32,
              theta=np.linspace(0, 180, 51), task="numeric-average", rqmc=(8, 1, 16),
              gmres_restart=4, seed=731)
    with facets.Session(device="cuda", threads=2, mlfma="tuned") as session:
        def chain(pairs):
            return [session.solve(body, gmres_ray_pairs=pairs, density=d, gmres_seed=mode, **kw)
                    for d, mode in ((.91, "keep"), (.66, "consume"))]

        for j, (single, both) in enumerate(zip(chain(False), chain(True))):
            a, b = single.report, both.report
            assert b["gmres_paired_bytes"] == b["resources"]["gmres_paired_work_bytes"] > 0
            assert b["gmres_initial_products"] == 8 * j
            assert b["gmres_residual"] <= 3e-6 and b["residual_max"] < 5e-5
            assert b["gpu_array_bytes"] <= b["resources"]["gpu_array_gib"] * (1 << 30)
            assert b["gmres_applications"] == b["gmres_cycles"] + b["gmres_iterations"] + 8 * j
            assert b["gmres_cycles"] > 8
            for key in ("incident_frames_deg", "replica_means_um2_per_sr"):
                np.testing.assert_array_equal(single.orientation[key], both.orientation[key])
            np.testing.assert_array_equal(single.matrix, both.matrix)
            for key in ("gmres_iterations", "gmres_cycles", "gmres_residual"):
                assert a[key] == b[key]
    assert not list(tmp_path.iterdir())


def test_mlfma_long_local_lists(tmp_path):
    """Force an all-local tree beyond the single partial-sum cutoff."""
    from scripts import facets, mesh

    if not facets.solver_binary("cuda", mlfma="tuned").is_file():
        pytest.skip("make build/facets_mlfma")
    body = mesh.load_mesh("sphere", 15., ref=0)
    options = dict(device="cuda", task="fixed", threads=2, index=1.21, loss=.02, krylov=True,
                   density=.6, padding=1., max_patch_edge=4.5, quad=5, reach=1.5, gmres_restart=36,
                   check=32, theta=[0., 54., 180.], incident=(51., 27., 8.), scratch=tmp_path)
    direct = facets.solve(body, **options)
    result = facets.solve(body, mlfma="tuned", mlfma_leaf=32, **options)
    r = result.report
    assert 8192 < r["points"] < 16384 and r["mlfma_local_pairs"] == r["points"]**2
    assert r["gmres_split_phase"] and r["mlfma_first_gap"] < 1e-6
    assert r["gmres_residual"] <= 3e-6 and r["residual_max"] < 5e-5
    assert np.linalg.norm(result.jones - direct.jones) < 5e-5 * np.linalg.norm(direct.jones)


def test_mlfma_surface_seed_deferred_checks(tmp_path):
    from scripts import facets, mesh

    if not facets.solver_binary("cuda", mlfma="tuned").is_file():
        pytest.skip("make build/facets_mlfma")
    body = mesh.load_mesh("sphere", 5.2, ref=0)
    kw = dict(index=1.465, loss=0., reach=2.3, max_patch_edge=4., krylov=True,
              gmres_block=64, gmres_schur=True, gmres_rtol=3e-6, scratch=tmp_path, check=32,
              theta=[0., 15., 89., 120., 160., 180.], task="fixed", incident=(51., 27., 8.),
              gmres_restart=4, gmres_check_period=2)
    with facets.Session(device="cuda", threads=2, mlfma="tuned") as session:
        baseline = session.solve(body, density=.66, **kw)
        first = session.solve(body, density=.66, gmres_seed="keep", **kw)
        second = session.solve(body, density=.43, gmres_seed="consume", **kw)
        ref = session.solve(body, density=.43, **kw)
    np.testing.assert_array_equal(first.matrix, baseline.matrix)
    assert first.report["gmres_estimated"] > 0
    for initial, sol in enumerate((first, second)):
        r = sol.report
        assert r["gmres_initial_products"] == initial
        assert r["gmres_residual"] <= 3e-6 and r["residual_max"] < 5e-5
        assert r["gmres_applications"] == (r["gmres_iterations"] + r["gmres_cycles"]
                                           - r["gmres_estimated"] + initial)
    assert np.max(abs(second.matrix - ref.matrix) / ref.matrix[:, :1, :1]) < 3e-4
