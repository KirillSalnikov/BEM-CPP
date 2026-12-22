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


@pytest.mark.parametrize(
    "fast,check,bits",
    [(False, -1, 32), (True, 32, 32), (True, -1, 32), (True, 32, 22), (False, -1, 22), (True, -1, 22)],
)
def test_streamed_matches_resident_lu(tmp_path, fast, check, bits):
    """Cover both local LU variants and a partial final row block."""
    from scripts import facets, mesh

    body = mesh.load_mesh("sphere", 3.9, ref=0)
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


@pytest.mark.parametrize("loss,check", [(0.0, -1), (0.009653489, 32)])
def test_matrix_free_two_polarizations(tmp_path, loss, check):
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
        part = session.solve(body, krylov=True, gmres_restart=7, gmres_rtol=2.0e-6, **opts)
    r = part.report
    mem = r["resources"]
    assert r["gmres_cycles"] >= 2 and r["gmres_iterations"] > 7
    assert r["gmres_applications"] == r["gmres_cycles"] + r["gmres_iterations"]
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
def test_randomized_matrix_free(tmp_path, rolls):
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
        part = session.solve(shape, krylov=True, gmres_restart=7, gmres_rtol=2.0e-6, **opts)
    r = part.report
    assert r["gmres_cycles"] >= 8 and r["rqmc_batches"] == 4 and not r["keep_t"]
    assert r["gmres_residual"] <= 2.0e-6 and r["residual_max"] <= 5.0e-5
    assert r["gmres_applications"] == r["gmres_cycles"] + r["gmres_iterations"]
    assert r["gpu_array_bytes"] <= r["resources"]["gpu_array_gib"] * facets.GIB
    for other in (full, part):
        for key in ("replica_means_um2_per_sr", "standard_error_um2_per_sr", "halfwidth95_um2_per_sr"):
            gap = np.max(abs(exact.orientation[key] - other.orientation[key]) / exact.matrix[:, :1, :1])
            assert gap < 2.0e-4
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("extra,sampled", [(1.0, False), (1.7, True), (24.0, False)])
def test_gmres_host_bands(tmp_path, extra, sampled):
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
