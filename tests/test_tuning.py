"""Dry runs use the native CPU planners even on a host without CUDA."""

import json
from types import SimpleNamespace

import pytest

from scripts import bem_cli, facets, tuning


@pytest.fixture
def plan(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(tuning, "free_gpu_gib", lambda: 23.5)
    monkeypatch.setattr(facets, "available", lambda: 64 * 2**30)

    def run(*args, brief=False):
        opts = ["plan", "-o", str(tmp_path / "not-created"), "--memory-gib", "49"]
        if brief:
            opts.append("--brief")
        bem_cli.main(opts + list(map(str, args)))
        text = capsys.readouterr().out
        assert not list(tmp_path.iterdir())
        return text if brief else json.loads(text)

    return run


def test_implicit_device_and_overrides(plan, monkeypatch):
    original = tuning.os.access
    monkeypatch.setattr(tuning.os, "access",
                        lambda p, mask: str(p).endswith("_cuda") or original(p, mask))
    for k, task, expected in [(20, "analytic-average", "cpu"), (30, "tmatrix", "cuda"),
                              (40, "fixed", "cpu"), (45, "fixed", "cuda")]:
        r = plan("--ka", k, "--task", task)
        assert r["device"] == expected
    hollow = ["--cavity-mu", .8, "--preset", "standard"]
    off_axis = ["--task", "fixed", "--incident", 60, 15]
    assert plan("--ka", 25, *off_axis)["device"] == "cpu"
    assert plan("--ka", 30, *off_axis)["device"] == "cuda"
    assert plan("--ka", 25, *hollow, *off_axis)["gpu_weights"]
    assert plan("--ka", 25, *hollow, "--task", "tmatrix")["device"] == "cuda"
    assert plan("--ka", 30, *hollow, "--task", "fixed")["device"] == "cpu"
    assert plan("--ka", 40, *hollow, "--task", "fixed")["device"] == "cuda"
    assert plan("--ka", 30, "--task", "fixed", "--orientation", 0, 180, 90)["device"] == "cpu"
    assert plan("--ka", 30, "--task", "fixed", "--orientation", 0, 60, 90)["device"] == "cuda"
    assert plan("--ka", 10, "--gpu-weights")["device"] == "cuda"
    assert plan("--ka", 80, "--no-auto-tune")["device"] == "cpu"
    assert plan("--ka", 80, "--device", "cpu")["device"] == "cpu"
    assert plan("--ka", 80, "--fp64")["device"] == "cpu"
    assert plan("--ka", 2, "--device", "auto")["device"] == "cuda"
    monkeypatch.setattr(tuning, "free_gpu_gib", lambda: .75)
    assert plan("--ka", 80)["device"] == "cpu"
    monkeypatch.setattr(tuning, "free_gpu_gib", lambda: None)
    assert plan("--ka", 80)["device"] == "cpu"
    gpu = plan("--ka", 80, "--device", "cuda")
    assert gpu["device"] == "cuda" and gpu["optimization"]["gpu_budget_gib"] == 20


def test_usable_gpu_memory(monkeypatch):
    monkeypatch.setattr(tuning.shutil, "which", lambda _: "nvidia-smi")
    monkeypatch.setattr(tuning.subprocess, "check_output",
                        lambda *a, **k: "GPU-aa, 12288\nGPU-bb, 24576\n")
    for visible, size in [("", None), ("-1", None), ("2", None), ("0,1", 12), ("GPU-bb", 24)]:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
        assert tuning.free_gpu_gib() == size


def test_threads_by_task_and_affinity(plan, monkeypatch):
    monkeypatch.setattr(tuning.os, "sched_getaffinity", lambda _: set(range(32)), raising=False)
    assert plan("--ka", 10, "--device", "cpu")["threads"] == 8
    assert plan("--ka", 20, "--device", "cpu")["threads"] == 16
    assert plan("--ka", 60, "--device", "cuda", "--task", "tmatrix")["threads"] == 16
    assert plan("--ka", 60, "--device", "cuda", "--task", "fixed")["threads"] == 8
    assert plan("--ka", 80, "--device", "cuda", "--task", "fixed")["threads"] == 16
    monkeypatch.setattr(tuning.os, "sched_getaffinity", lambda _: {0, 1})
    assert plan("--ka", 80, "--device", "cuda")["threads"] == 2


@pytest.mark.parametrize("task", ["fixed", "analytic-average", "tmatrix"])
def test_size_and_selected_physics(plan, task):
    args = ["--device", "cuda", "--cavity-mu", .8, "--task", task, "--preset", "standard"]
    small = plan(*args, "--ka", 80)
    assert small["optimization"]["profile"] == "paired"
    large = plan(*args, "--ka", 120)
    assert large["optimization"]["profile"] == "block-lu"
    assert {"--gpu-weights", "--pinned-transfer", "--mixed-assembly", "--low-memory",
            "--block-lu", "--lu-gemm", "--check"} <= set(large["optimization"]["flags"])
    control = plan(*args, "--ka", 120, "--no-auto-tune", "-j", large["threads"])
    assert control["optimization"]["profile"] == "paired"
    assert "--no-auto-tune" in control["optimization"]["flags"]
    assert control.get("resources", control)["points"] == large.get("resources", large)["points"]
    if task != "fixed":
        assert control["parameters"] == large["parameters"]
    paired = plan(*args, "--ka", 120, "--paired-assembly", "-j", 3)
    assert paired["optimization"]["profile"] == "paired" and paired["threads"] == 3
    manual = plan(*args, "--ka", 80, "--block-lu", "--lu-gemm", "standard", "--check", 7)
    assert "standard" in manual["optimization"]["flags"]
    assert "7" in manual["optimization"]["flags"]


def test_gpu_pressure_selects_economy_without_changing_preset(plan, monkeypatch):
    args = ["--device", "cuda", "--ka", 200, "--cavity-mu", .8, "--task", "fixed"]
    regular = plan(*args)
    assert regular["optimization"]["profile"] == "block-lu"
    monkeypatch.setattr(tuning, "free_gpu_gib", lambda: 6.)
    small = plan(*args)
    assert small["economy"] and small["gpu_arrays_gib"] == 5
    assert small["resources"]["gpu_min_gib"] <= 5
    assert small["grid"] == regular["grid"] and small["preset"] == "fast"
    assert plan(*args, "--economy")["preset"] == "fine"
    assert plan(*args, "--economy", "--gpu-arrays-gib", 11)["gpu_arrays_gib"] == 11


def test_large_order_and_temporary_sectors(plan):
    args = ["--device", "cuda", "--ka", 350, "--cavity-mu", .8, "--preset", "fine",
            "--mmax", "all", "--ntheta", 181, "-j", 16]
    saved = plan(*args, "--save-t")
    temp = plan(*args)
    assert saved["order"] == saved["max_m"] == 589
    assert saved["keep_t"] and not temp["keep_t"]
    assert saved["optimization"]["profile"] == temp["optimization"]["profile"] == "economy"
    assert not saved["optimization"]["temporary_t"] and temp["optimization"]["temporary_t"]
    assert saved["t_disk_gib"] == temp["t_disk_gib"] > 400
    assert saved["disk"]["same_volume"] and saved["disk"]["output_peak_gib"] == temp["shared_peak_gib"]
    assert temp["estimated_peak_gib"] < temp["budget_gib"]
    assert temp["lu_host_bands"] >= 2 and "--skip-t-files" not in temp["native_command"]
    assert "--economy" in plan(*args, brief=True)
    assert plan("--ka", 2, "--L", 13, "--mmax", "all")["max_m"] == 13


def test_cache_under_host_pressure(plan):
    args = ["--device", "cuda", "--ka", 200, "--cavity-mu", .8, "--preset", "standard",
            "--save-t", "--L", 341, "--mmax", "all"]
    r = plan(*args)
    assert r["optimization"]["profile"] == "block-lu"
    assert r["estimated_peak_gib"] <= 49 and 0 < r["scratch_gib"] < 6
    assert "--lu-cache-gib" in r["optimization"]["flags"]
    assert 45 < r["t_disk_gib"] < 46
    spill = plan(*args, "--lu-cache-gib", 0)
    assert spill["scratch_gib"] > r["scratch_gib"] and "--lu-scratch" in spill["native_command"]


def test_scratch_shortage_in_both_tasks(plan, tmp_path, monkeypatch):
    assert "МиБ (сохранить)" in plan("--ka", 20, "--task", "tmatrix", "--mmax", "all", brief=True)
    monkeypatch.setattr(tuning.shutil, "disk_usage", lambda p: SimpleNamespace(free=1))
    args = ["--ka", 100, "--device", "cuda", "--block-lu", "--lu-cache-gib", 0]
    direct = plan(*args, "--task", "fixed", "--lu-scratch", tmp_path / "unused")
    assert direct["resources"]["temporary_gib"] > 0 and not direct["resources"]["scratch_fits"]
    sectors = plan(*args, "--save-t", "--lu-scratch", tmp_path)
    assert sectors["disk"]["output_peak_gib"] > 0 and not sectors["disk"]["fits"]
    assert "Недостаточно места" in plan(*args, "--save-t", "--lu-scratch", tmp_path, brief=True)


def test_panel_selection_and_pfft_controls(plan):
    args = ["--ka", 40, "--device", "cuda", "--task", "numeric-average", "--ntheta", 181]
    assert not plan(*args, "--euler", 10, 18, 24)["panel_fft"]
    assert plan(*args, "--euler", 16, 24, 96)["panel_fft"]
    off = plan(*args, "--euler", 16, 24, 96, "--no-panel-fft")
    assert not off["panel_fft"] and "--no-panel-fft" in off["optimization"]["flags"]
    assert not plan(*args, "--euler", 1, 1, 1, "--ntheta", 9001)["panel_fft"]
    args = ["--ka", 4, "--device", "cuda", "--method", "facets", "--task", "fixed",
            "--krylov", "--density", .7]
    for fft in ("--pfft", "--pfft-bricks"):
        assert plan(*args, fft)["pfft_d6h"] == "lists"
        assert plan(*args, fft, "--pfft-d6h", "mesh")["pfft_d6h"] == "mesh"
        for flags in (["--gmres-block", 32], ["--gmres-coarse", 8], ["--gmres-panels", "gemm"]):
            assert "pfft_d6h" not in plan(*args, fft, *flags)
            assert plan(*args, fft, *flags, "--pfft-d6h", "mesh")["pfft_d6h"] == "mesh"
        for flags in (["--pfft-d6h", "off"], ["--no-auto-tune"], ["--ref", 1], ["--shape", "sphere"]):
            assert "pfft_d6h" not in plan(*args, fft, *flags)
    assert "pfft_d6h" not in plan(*args)


def test_irregular_gmres_budget_keeps_near_rows(plan):
    args = ["--ka", 36, "--device", "cuda", "--shape", "sphere", "--ref", 0,
            "--task", "fixed", "--krylov", "--density", .58, "--max-patch-edge", 36,
            "--gmres-restart", 512, "--index", 1.465]
    off = plan(*args, "--no-auto-tune")
    large = plan(*args)
    assert large["gmres_block"] in (32, 64, 128)
    assert large["resources"]["gmres_block_auto"]
    assert "--gmres-block" in large["optimization"]["flags"]
    assert off["gmres_block"] == 0 and not off["resources"]["gmres_block_auto"]
    assert plan(*args, "--gmres-block", 0)["gmres_block"] == 0
    cap = off["resources"]["gpu_array_gib"]
    assert large["resources"]["gpu_array_gib"] > cap
    tight = plan(*args, "--gmres-window-mib", 1, "--gpu-arrays-gib", cap)
    assert tight["gmres_block"] == 0 and tight["resources"]["gmres_windows"] == 0
    manual = plan(*args, "--gmres-block", 32, "--gmres-window-mib", 1, "--gpu-arrays-gib", cap)
    assert manual["gmres_block"] == 32 and manual["resources"]["gmres_windows"] > 0
    for rec in (tight, manual):
        flags = rec["optimization"]["flags"]
        assert {"--gmres-window-mib", "--gpu-arrays-gib", "--max-patch-edge"} <= set(flags)
        replay = plan("--ka", 36, "--shape", "sphere", "--ref", 0, "--task", "fixed",
                      "--density", .58, "--index", 1.465, "--no-auto-tune", *flags)
        assert replay["points"] == rec["points"]
        assert replay["gmres_block"] == rec["gmres_block"]
        for key in ("gmres_windows", "gmres_near_pairs", "gpu_array_gib"):
            assert replay["resources"][key] == rec["resources"][key]
    opts = plan(*args, "--gmres-rtol", "1e-5", "--gmres-limit", 1024)
    assert {"--gmres-limit", "--gmres-rtol"} <= set(opts["optimization"]["flags"])
    dense = plan("--ka", 5, "--device", "cuda", "--shape", "sphere", "--ref", 0,
                 "--task", "tmatrix", "--gpu-tile", 128)
    assert "--gpu-tile" in dense["optimization"]["flags"]
    for rec in (off, large, tight, manual):
        assert rec["points"] == off["points"]
        assert rec["resources"]["gmres_near_pairs"] == off["resources"]["gmres_near_pairs"]


def test_fixed_native_krylov_plan_and_memory(plan):
    common = ["--task", "fixed", "--ka", 200, "--cavity-mu", .8, "--incident", 60, 15,
              "--ntheta", 1801, "--device", "cuda", "--preset", "standard"]
    direct = plan(*common)
    fast = plan(*common, "--krylov", "--pfft")
    assert fast["optimization"]["profile"] == "d6h-pfft"
    assert fast["method"] == "d6h" and not fast["block_lu"]
    assert fast["grid"] == direct["grid"]
    assert fast["gmres_sectors"] == "on" and fast["gmres_recycle"] > 0
    assert fast["gmres_block"] == -1 and fast["gmres_pair"] == "none"
    r = fast["resources"]
    assert r["points"] == direct["resources"]["points"] == 210696
    assert r["unknowns"] == 4 * r["points"]
    assert r["residual_sites"] == 128
    assert r["gpu_fits_estimate"] and r["pfft_gpu_gib"] < r["gpu_estimate_gib"]
    assert len(r["pfft_grid"]) == 3 and all(k % 2 == 0 for k in r["pfft_grid"])
    smaller = plan(*common, "--krylov", "--pfft", "--gpu-arrays-gib", 12)
    assert smaller["grid"] == direct["grid"]
    assert smaller["resources"]["gpu_fits_estimate"]
    assert smaller["gmres_block"] > 0 and smaller["gmres_pair"] == "mirror"
    tight = plan(*common, "--krylov", "--pfft", "--gpu-arrays-gib", 8)
    assert tight["grid"] == fast["grid"] and tight["resources"]["gpu_fits_estimate"]
    assert tight["gmres_panels"] == "warp" and tight["gmres_recycle"] == fast["gmres_recycle"]
    assert tight["pfft_batch"] == 1 and fast["pfft_batch"] == 2
    wide = plan(*common, "--krylov", "--pfft", "--gpu-arrays-gib", 8, "--pfft-batch", 2)
    assert wide["pfft_batch"] == 2 and wide["resources"]["gpu_fits_estimate"]
    assert wide["gmres_recycle"] < tight["gmres_recycle"]
    assert tight["resources"]["pfft_gpu_gib"] < wide["resources"]["pfft_gpu_gib"]
    assert tight["resources"]["pfft_grid"] == wide["resources"]["pfft_grid"]
    locked = plan(*common, "--krylov", "--pfft", "--gpu-arrays-gib", 8,
                  "--gmres-panels", "gemm", "--gmres-recycle", 30)
    assert locked["gmres_panels"] == "gemm" and locked["gmres_recycle"] == 30
    assert not locked["resources"]["gpu_fits_estimate"]
    low = plan(*common, "--krylov", "--pfft", "--gpu-arrays-gib", 1)
    assert not low["resources"]["gpu_fits_estimate"]
    kept = plan(*common, "--krylov", "--pfft", "--gpu-arrays-gib", 12, "--gmres-block", -1)
    assert not kept["resources"]["gpu_fits_estimate"] and kept["gmres_block"] == -1
    replay = plan(*common, "--no-auto-tune", *fast["optimization"]["flags"])
    assert [f for f in replay["optimization"]["flags"] if f != "--no-auto-tune"] == fast["optimization"]["flags"]
    assert replay["resources"]["gpu_solver_bytes_min"] == r["gpu_solver_bytes_min"]


def test_large_column_uses_separate_setup_and_iteration_budgets(plan):
    p = plan("--task", "fixed", "--ka", 250, "--cavity-mu", .8, "--device", "cuda",
             "--preset", "standard", "--krylov", "--pfft", "--gpu-arrays-gib", 20)
    r = p["resources"]
    assert r["points"] == 325128 and r["gpu_fits_estimate"]
    assert p["gmres_block"] == 128 and p["gmres_recycle"] == 30
    assert r["gmres_basis_bytes"] < 2.7 * 2**30
    assert r["gpu_solver_bytes_min"] <= 20 * 2**30


def test_native_krylov_modes(plan):
    common = ["--device", "cuda", "--task", "fixed", "--ka", 15, "--krylov"]
    r = plan(*common, "--gmres-block", 32, "--gmres-pair", "opposite",
             "--gmres-recycle", 2, "--gmres-coarse", 4, "--gmres-sectors", "off")
    assert not r["pfft"] and r["gmres_pair"] == "opposite" and r["gmres_block"] == 32
    assert r["optimization"]["profile"] == "d6h-gmres"
    assert 0 < r["resources"]["coarse_sites"] < r["resources"]["points"]
    assert "--pfft-step" not in r["optimization"]["flags"]
    assert "--gmres-check-kernel" not in r["optimization"]["flags"]
    assert "--gmres-recycle" in r["optimization"]["flags"]
    assert "--gmres-refine" not in r["optimization"]["flags"]
    refined = plan(*common, "--gmres-refine", "--pfft", "--gmres-check-kernel", "orbit")
    rf = refined["optimization"]["flags"]
    assert "--gmres-refine" in rf and rf[rf.index("--gmres-check-kernel")+1] == "orbit"
    assert refined["resources"]["fp64_defect_sites"] == refined["resources"]["points"]


def test_native_auto_panels_check_both_budgets(plan):
    args = ["--device", "cuda", "--task", "fixed", "--ka", 300, "--cavity-mu", .8,
            "--incident", 60, 15, "--preset", "standard", "--krylov", "--pfft",
            "--gpu-arrays-gib", 20]
    fast = plan(*args, "--memory-gib", 49)
    assert fast["resources"]["gpu_fits_estimate"] and fast["resources"]["points"] == 463944
    assert fast["gmres_panels"] == "compact-tensor" and fast["pfft_batch"] == 1
    assert fast["gmres_block"] == 128 and fast["gmres_recycle"] == 15
    assert fast["pfft_step"] == pytest.approx(1.977) and fast["pfft_width"] == 16
    assert "ОЗУ" in fast["optimization"]["reason"]
    small = plan(*args, "--memory-gib", 20)
    assert small["gmres_panels"] == "warp" and not small["resources"]["gpu_fits_estimate"]
    assert fast["grid"] == small["grid"]
    fixed = plan(*args, "--memory-gib", 49, "--gmres-panels", "gemm", "--pfft-width", 12)
    assert fixed["gmres_panels"] == "gemm" and fixed["pfft_width"] == 12
    assert not fixed["resources"]["gpu_fits_estimate"]


def test_native_compact_panels(plan):
    args = ["--device", "cuda", "--task", "fixed", "--ka", 300, "--cavity-mu", .8,
            "--incident", 60, 15, "--preset", "standard", "--krylov", "--pfft",
            "--pfft-step", 2.03, "--gpu-arrays-gib", 21.75, "--memory-gib", 49,
            "--gmres-block", 128, "--gmres-recycle", 15]
    packed = plan(*args, "--gmres-panels", "compact")
    fast = plan(*args, "--gmres-panels", "compact-tensor")
    dense = plan(*args, "--gmres-panels", "gemm")
    r, d = packed["resources"], dense["resources"]
    assert r["gpu_fits_estimate"] and not d["gpu_fits_estimate"]
    assert r["points"] == d["points"] and r["pfft_grid"] == d["pfft_grid"]
    assert r["panel_host_bytes"] == 2*r["panel_compact_bytes"] == 4*r["near_bytes"]//3
    assert r["array_bytes"] - d["array_bytes"] == r["panel_host_bytes"]
    assert "compact" in packed["optimization"]["flags"]
    assert fast["resources"]["gpu_fits_estimate"]
    assert fast["resources"]["gpu_estimate_gib"] > r["gpu_estimate_gib"]
    streamed = plan(*args, "--gmres-panels", "compact-tensor", "--pfft-batch", 1)
    assert streamed["pfft_batch"] == 1 and fast["pfft_batch"] == 2
    assert streamed["resources"]["pfft_grid"] == r["pfft_grid"]
    assert streamed["resources"]["gpu_estimate_gib"] < r["gpu_estimate_gib"] - 2


def test_irregular_gmres_multilevel_replay(plan):
    body = ["--ka", 5, "--shape", "sphere", "--task", "fixed", "--density", .58]
    for panels in ("warp", "gemm", "tensor", "compact", "compact-tensor"):
        report = plan(*body, "--device", "cuda", "--krylov", "--gmres-panels", panels,
                      "--gmres-block", 32, "--gmres-quadrature", "mixed", "--gmres-coarse", 8,
                      "--gmres-refine", "--gmres-window-mib", 1)
        flags = report["optimization"]["flags"]
        assert {"--gmres-block", "--gmres-coarse", "--gmres-panels", "--gmres-quadrature",
                "--gmres-refine", "--gmres-window-mib"} <= set(flags)
        replay = plan(*body, *flags)
        assert replay["gmres_panels"] == panels
        assert replay["gmres_coarse"] == 8 and replay["gmres_quadrature"] == "mixed"
        assert replay["gmres_refine"]
        info = report["resources"]
        assert replay["resources"]["gpu_array_gib"] == info["gpu_array_gib"]
        assert (info["gmres_panel_bytes"] > 0) == (panels != "warp")
        if panels.startswith("compact"):
            assert info["gmres_windows"] > 1 and info["gmres_resident_gib"] == 0
            assert info["gmres_host_near_gib"] == info["gmres_near_gib"]


def test_irregular_gmres_unsupported_modes(plan):
    opts = ["--ka", 5, "--method", "facets", "--shape", "prism", "--task", "fixed",
            "--device", "cuda", "--density", .58]
    for extra in (["--gmres-coarse", 8], ["--gmres-refine"], ["--gmres-panels", "warp"],
                  ["--gmres-quadrature", "double"],
                  ["--krylov", "--gmres-coarse", 8, "--pfft", "--pfft-d6h", "lists"],
                  ["--krylov", "--gmres-panels", "gemm", "--pfft", "--pfft-d6h", "near"]):
        with pytest.raises(SystemExit):
            plan(*opts, *extra)


def test_automatic_stream_uses_identical_patches_and_precision(plan):
    common = ["--task", "analytic-average", "--ka", 4, "--density", .6, "--L", 10, "--device", "cuda",
              "--loss", .009653489, "--index", 1.465, "--shape", "sphere", "--check", 32]
    for algo in ([], ["--tensor-lu"]):
        resident = plan(*common, *algo, "--gpu-arrays-gib", 2)
        assert not resident["stream_rows"] and "auto_stream_reason" not in resident
        stream = plan(*common, *algo, "--gpu-arrays-gib", .26)
        assert stream["auto_stream_reason"] == "gpu_arrays"
        assert stream["resources"]["gpu_array_gib"] <= .26
        assert stream["stream_bits"] == 32 and stream["stream_rows"] > 0
        assert stream["tensor_lu_requested"] == bool(algo)
        assert all(stream[k] == resident[k] for k in ("points", "mesh", "degree", "order", "columns", "bits"))
        assert "Потоковый LU" in plan(*common, *algo, "--gpu-arrays-gib", .26, brief=True)
        flags = stream["optimization"]["flags"]
        assert {"--stream-lu", "--stream-bits", "--gpu-arrays-gib"} <= set(flags)
        replay = plan(*common, *flags)
        assert stream["resources"] == replay["resources"]
        assert "auto_stream_reason" not in replay
        with pytest.raises(SystemExit):
            plan(*common, *algo, "--gpu-arrays-gib", .26, "--no-auto-tune")
    with pytest.raises(SystemExit):
        plan(*common, "--gpu-arrays-gib", .26, "--check", 8)
    with pytest.raises(SystemExit):
        plan(*common, "--gpu-arrays-gib", .26, "--fp64")
    with pytest.raises(SystemExit):
        plan(*common, "--gpu-arrays-gib", .26, "--gpu-tile", 128)
    with pytest.raises(SystemExit):
        plan(*common, "--gpu-arrays-gib", .2)
    forced = plan(*common, "--gpu-arrays-gib", 2, "--stream-lu", "--stream-bits", 22)
    assert forced["stream_bits"] == 22 and "auto_stream_reason" not in forced


def test_auto_stream_tensor_row_limit_and_wave_tiles(plan):
    data = ["--device", "cuda", "--shape", "sphere", "--density", .92, "--L", 10, "--ka", 36,
            "--gpu-arrays-gib", 64, "--task", "tmatrix"]
    direct = plan(*data)
    assert direct["unknowns"] > 65535 and direct["stream_rows"] is None
    blocked = plan(*data, "--tensor-lu")
    assert blocked["auto_stream_reason"] == "tensor_rows"
    assert 0 < blocked["stream_rows"] < 65535 and direct["points"] == blocked["points"]
    # When full waves do not fit, a panel is preferred over a host LU.
    tiled = plan("--device", "cuda", "--shape", "sphere", "--density", .6, "--L", 65, "--ka", 8,
                 "--gpu-arrays-gib", .5, "--task", "tmatrix")
    assert tiled["gpu_tile"] and not tiled["stream_rows"]
    assert tiled["resources"]["gpu_array_gib"] <= .5


@pytest.mark.parametrize("mode", ["compact", "tuned"])
def test_mlfma_profile_replay(plan, mode):
    body = ["--ka", 8, "--shape", "sphere", "--task", "fixed", "--density", .51]
    first = plan(*body, "--device", "cuda", "--krylov", "--mlfma-" + mode,
                 "--mlfma-leaf", 13, "--gmres-block", 32)
    flags = first["optimization"]["flags"]
    assert "--mlfma-" + mode in flags and "--mlfma-leaf" in flags
    replay = plan(*body, *flags)
    assert replay["mlfma_mode"] == mode and replay["mlfma_leaf"] == 13
    assert replay["resources"]["mlfma_tree"] == first["resources"]["mlfma_tree"]


def test_paired_incidence_profile_replay(plan):
    body = ["--ka", 21, "--shape", "prism", "--task", "numeric-average",
            "--rqmc", 8, 2, 48, "--density", .54]
    first = plan(*body, "--device", "cuda", "--method", "facets", "--check", 64,
                 "--mlfma-tuned", "--mlfma-leaf", 13, "--krylov", "--gmres-restart", 80,
                 "--gmres-block", 512, "--gmres-schur", "--gmres-join-angle", .1, "--gmres-ray-pairs")
    flags = first["optimization"]["flags"]
    assert flags.count("--gmres-ray-pairs") == 1
    replay = plan(*body, *flags)
    assert first["gmres_ray_pairs"] and replay["gmres_ray_pairs"]
    for field in ("gmres_paired_work_bytes", "gpu_array_gib"):
        assert replay["resources"][field] == first["resources"][field] > 0
