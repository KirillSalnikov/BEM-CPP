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
        for flags in (["--pfft-d6h", "off"], ["--no-auto-tune"], ["--ref", 1], ["--shape", "sphere"]):
            assert "pfft_d6h" not in plan(*args, fft, *flags)
    assert "pfft_d6h" not in plan(*args)
