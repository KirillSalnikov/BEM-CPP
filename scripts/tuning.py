"""Default execution policy of ./bem solve and plan. Never coarsen a discretization."""

import os
import shlex
import shutil
import subprocess
from copy import copy

from . import facets, prism

GIB = facets.GIB
# The largest LU tiles have about points/12 rows. From 4096 rows the
# mixed CUDA path can use 3M, and the measured crossover is close to this.
BLOCK_POINTS = 12 * 4096
OFFLINE_GPU_GIB = 20.0


def free_gpu_gib():
    """Conservative when CUDA and nvidia-smi use different GPU ordinals."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible in ("", "-1") or not shutil.which("nvidia-smi"):
        return None
    try:
        rows = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid,memory.free", "--format=csv,noheader,nounits"],
            text=True, timeout=4, stderr=subprocess.DEVNULL,
        )
        devices = {uid.strip(): float(free) / 1024
                   for uid, free in (r.split(",") for r in rows.splitlines())}
        if visible:
            first = visible.split(",")[0].strip()
            if first.startswith("GPU-"):
                devices = {k: v for k, v in devices.items() if k.startswith(first)}
            elif not first.isdecimal() or int(first) >= len(devices):
                return None
        return min(devices.values(), default=None)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def cuda_threshold(a):
    """Empirical CPU crossover. Axial illumination uses only one sector pair."""
    axial = False
    if a.task == "fixed" and not a.incident_file:
        beta = a.orientation[1] if a.orientation else (a.incident or [0])[0]
        axial = beta in (0., 180.)
    # A deep double cavity requires more quadrature sites at equal volume.
    deep = a.cavity_mu >= .5 and a.preset in ("standard", "fine")
    return (45 if axial else 30) - (5 if deep else 0)


def hardware(a):
    """Use CUDA only when its matching executable is already installed."""
    a.gpu_free_gib = None
    a.device_reason = ""
    if a.device == "cpu":
        return
    if a.device == "cuda":
        if a.auto_tune and not a.generic and a.task != "backscatter":
            a.gpu_free_gib = free_gpu_gib()
        return
    explicit = a.device == "auto"
    a.device = "cpu"
    if not explicit:
        if not a.auto_tune or a.fp64:
            return
        if a.generic and not (a.krylov or a.tensor_lu or a.stream_lu):
            return
        if not a.generic and not (a.krylov or a.economy or a.block_lu or a.panel_fft or a.spectral_azimuth
                                  or a.fast_panel or a.schur_stream or a.lu_scratch
                                  or a.lu_cache_gib is not None or a.mixed_assembly or a.gpu_weights
                                  or a.gpu_tile is not None or a.paired_assembly or a.weight_storage):
            threshold = cuda_threshold(a)
            if a.ka < threshold:
                a.device_reason = f"ka < {threshold}, малая задача"
                return
    if a.generic:
        binary = facets.solver_binary("cuda", a.pfft, a.mlfma)
    else:
        name = "prism" if a.harmonic else "backscatter" if a.task == "backscatter" else "fixed"
        binary = prism.ROOT / "build" / ("column_fft" if a.krylov else name + "_cuda")
    if os.access(binary, os.X_OK):
        a.gpu_free_gib = free_gpu_gib()
    if not a.gpu_free_gib:
        a.device_reason = "нет доступного устройства или исполняемого файла CUDA"
        return
    if not explicit and not a.generic and a.gpu_free_gib <= 1.:
        a.device_reason = "свободно не более 1 ГиБ GPU, нужен запас для CUDA"
        return
    a.device = "cuda"
    a.device_reason = "доступны NVIDIA и сборка CUDA"


def eligible(a):
    """Explicit solver and precision settings keep their original meaning."""
    return (
        a.auto_tune and not a.generic and not a.krylov and a.device == "cuda" and a.task != "backscatter"
        and not a.fp64 and .8 <= a.index <= 2 and abs(a.index - 1) >= .02
        and not (a.economy or a.schur_stream or a.mixed_assembly or a.spectral_azimuth
                 or a.low_memory or a.pinned_transfer or a.gpu_tile is not None
                 or a.weight_storage or a.paired_assembly is not None or a.gpu_weights is False)
        and a.engine != "mstm"
    )


def gpu_budget(a):
    # Leave space for the CUDA context, library workspaces and display.
    return OFFLINE_GPU_GIB if a.gpu_free_gib is None else max(0., a.gpu_free_gib - 1.)


def scratch(a):
    """Existing output volume, without creating an output directory during plan."""
    return next(p for p in a.out.resolve().parents if p.is_dir())


def use_block(a):
    a.block_lu = a.low_memory = a.mixed_assembly = a.pinned_transfer = a.gpu_weights = True
    a.paired_assembly = False
    if a.task != "numeric-average" and a.check is None:
        a.check = 128


def economy(a):
    a.economy = True
    a.gpu_arrays_gib = min(OFFLINE_GPU_GIB, gpu_budget(a))
    if a.gpu_arrays_gib <= 0:
        raise MemoryError("Недостаточно свободной видеопамяти для CUDA")
    if a.lu_scratch is None:
        a.lu_scratch = scratch(a)
    if a.harmonic:
        a.weight_storage = "stream"


def needs_ram(plan):
    r = plan.get("resources", plan)
    peak = r.get("estimated_peak_gib", r.get("approx_ram_gib"))
    budget = r.get("budget_gib", r.get("host_budget_gib"))
    return budget is not None and peak > budget


def cache_limit(a, sizes):
    """Space left for staging on top of a plan with the host cache disabled."""
    limit = sizes.get("budget_gib", sizes.get("host_budget_gib"))
    live = sizes.get("estimated_peak_gib", sizes.get("approx_ram_gib"))
    # direct.column adds a 10% margin to all host arrays.
    spare = max(0., (limit or 0.) - live - .75) / (1. if a.harmonic else 1.1)
    return min(int(spare * 16) / 16, sizes["block_scratch_bytes"] / GIB)


def choose(a, run):
    """Probe only with the native CPU planners and reuse the final plan."""
    if not a.tune_d6h:
        return None

    def probe():
        trial = copy(a)
        trial.plan = True
        return run(trial)

    def deferred(reason):
        a.tune_reason = reason
        use_block(a)
        economy(a)
        return probe()

    if a.harmonic:
        order = a.order or prism.parameters(a.ka, a.aspect, a.index, a.preset, a.cavity_mu)["lmax"]
        if order > prism.NATIVE_MAX_DEGREE:
            raise ValueError(f"Для D6h требуется L={order}, поддерживается максимум {prism.NATIVE_MAX_DEGREE}")
        if order > 440:
            if a.forced_block:
                raise ValueError(f"L={order} требует --economy, уберите принудительный --block-lu")
            return deferred(f"L={order} превышает 440")

    budget = gpu_budget(a)
    if a.block_lu:
        a.tune_reason = "заданы параметры блочного LU"
    else:
        paired = probe()
        r = paired.report.get("resources", paired.report)
        if r["points"] >= BLOCK_POINTS:
            a.tune_reason = f"{r['points']} узлов, порог блочного LU {BLOCK_POINTS}"
        elif 1.5 * r["gpu_solver_bytes_min"] / GIB > budget or needs_ram(paired.report):
            a.tune_reason = "недостаточно памяти для парной сборки с запасом на LU"
        else:
            a.tune_reason = f"{r['points']} узлов, парная сборка помещается в память"
            return paired

    use_block(a)
    block = probe()
    r = block.report.get("resources", block.report)
    required = max(r["gpu_solver_bytes_min"], r.get("gpu_angular_bytes_min", 0),
                   r["lu_preferred_gpu_bytes"] - r["lu_preferred_extra_bytes"]) / GIB
    can_split = not a.forced_block and a.task != "numeric-average"
    if can_split and required > budget:
        return deferred(f"для обычного LU нужно {required:.2f} ГиБ GPU, доступно {budget:.2f} ГиБ")

    # An explicit scratch path without a RAM limit starts at zero host
    # storage. Otherwise first try to keep the whole cache in RAM.
    explicit_cache = a.lu_cache_gib is not None
    if not explicit_cache and (a.lu_scratch is not None or needs_ram(block.report)):
        if a.lu_scratch is None:
            a.lu_scratch = scratch(a)
            block = probe()
            r = block.report.get("resources", block.report)
        a.lu_cache_gib = cache_limit(a, r)
        block = probe()
    if can_split and needs_ram(block.report):
        if not explicit_cache:
            a.lu_cache_gib = None
        return deferred("для обычного LU недостаточно ОЗУ")
    return block


def describe(a, report):
    """Describe the effective algorithm in the same form in plan and summary."""
    flags = ["--device", a.device, "-j", str(a.threads), "--preset", a.preset]
    if not a.auto_tune:
        flags.append("--no-auto-tune")
    if a.fp64:
        flags.append("--fp64")
    profile = a.device
    if a.generic:
        profile = "facets"
        flags.extend(["--method", "facets"])
        if a.krylov:
            profile = "krylov"
            flags.append("--krylov")
        for key in ("gmres_restart", "gmres_limit", "gmres_rtol", "gmres_window_mib",
                    "gmres_recycle", "gmres_check_period", "gmres_block", "gmres_coarse", "gmres_join_angle",
                    "gmres_quadrature", "gmres_panels", "lu_vram_gib",
                    "stream_bits", "gpu_arrays_gib", "gpu_tile", "max_patch_edge"):
            if getattr(a, key, None) is not None:
                flags += ["--" + key.replace("_", "-"), str(getattr(a, key))]
        for key in ("stream_lu", "tensor_lu", "gmres_refine", "gmres_ray_pairs"):
            if getattr(a, key, False):
                flags.append("--" + key.replace("_", "-"))
        if getattr(a, "gmres_schur", False):
            flags.append("--gmres-schur")
        if a.mlfma:
            flags.append(f"--mlfma-{a.mlfma}" if isinstance(a.mlfma, str) else "--mlfma")
            if getattr(a, "mlfma_leaf", None) is not None:
                flags += ["--mlfma-leaf", str(a.mlfma_leaf)]
        if a.pfft:
            profile = "pfft-bricks" if a.pfft == "bricks" else "pfft"
            flags += ["--" + profile, "--pfft-d6h", a.pfft_d6h or "off"]
            for key in ("pfft_batch", "pfft_backend", "pfft_radius", "pfft_width", "pfft_step"):
                if getattr(a, key, None) is not None:
                    flags += ["--" + key.replace("_", "-"), str(getattr(a, key))]
    elif a.native_gmres:
        profile = "d6h-pfft" if a.pfft else "d6h-gmres"
        flags += ["--method", "d6h", "--krylov"]
        if a.pfft:
            flags.append("--pfft")
        for key, v in a.native_gmres.items():
            if key == "gmres_refine":
                if v:
                    flags.append("--gmres-refine")
            elif key == "gmres_check_kernel" and (not a.pfft or a.native_gmres["gmres_sectors"] != "on"):
                continue
            elif not key.startswith("pfft_") or a.pfft:
                flags += ["--" + key.replace("_", "-"), str(v)]
    elif a.device == "cuda":
        if a.economy:
            profile = "economy"
            flags += ["--economy", "--gpu-arrays-gib", str(a.gpu_arrays_gib)]
        elif a.block_lu:
            profile = "block-lu"
            flags.append("--block-lu")
        elif a.schur_stream:
            profile = "schur-stream"
            flags.append("--schur-stream")
        elif a.paired_assembly:
            profile = "paired"
            flags.append("--paired-assembly")
        elif not (a.mixed_assembly or a.fp64):
            flags.append("--no-paired-assembly")
        for key in ("mixed_assembly", "gpu_weights", "pinned_transfer", "low_memory",
                    "panel_fft", "spectral_azimuth", "fast_panel"):
            if getattr(a, key):
                flags.append("--" + key.replace("_", "-"))
        if a.gpu_weights is False and not a.fp64:
            flags.append("--no-gpu-weights")
        if a.task == "numeric-average" and not a.panel_fft and not a.auto_panel:
            flags.append("--no-panel-fft")
        if a.block_lu:
            flags += ["--lu-gemm", a.lu_gemm or "auto"]
        for key in ("gpu_tile", "lu_scratch", "lu_cache_gib", "lu_vram_gib", "weight_storage"):
            v = getattr(a, key)
            if v is not None:
                flags.extend(["--" + key.replace("_", "-"), str(v)])
        if a.economy and a.lu_cache_gib is None:
            cmd = report.get("native_command", report.get("command", []))
            if "--lu-cache-bytes" in cmd:
                cache = int(cmd[cmd.index("--lu-cache-bytes") + 1]) / GIB
            else:
                cache = report.get("lu_cache_gib")
            if cache is not None:
                flags.extend(["--lu-cache-gib", str(cache)])
    if a.check is not None:
        flags.extend(["--check", "all" if a.check == 2**31 - 1 else str(a.check)])
    reasons = [s for s in (a.device_reason, a.tune_reason) if s]
    if a.native_gmres:
        block = a.native_gmres["gmres_block"]
        if block == -1:
            reasons.append("предобуславливание на целых гранях")
        elif block:
            reasons.append(f"участки до {block} узлов, связь {a.native_gmres['gmres_pair']}")
        else:
            reasons.append("без локальных блоков")
        if a.native_gmres["gmres_panels"] in ("compact", "compact-tensor"):
            reasons.append("копия весов FP32 в ОЗУ, сжатые веса на GPU")
        if a.native_gmres["pfft_batch"] == 1:
            reasons.append("общая решётка БПФ для двух поляризаций по очереди")
    if a.auto_panel and a.panel_fft:
        reasons.append("густая сетка детектора, БПФ по граням")
    if not reasons:
        reasons.append("явные параметры или штатный режим выбранного метода")
    info = dict(profile=profile, reason=", ".join(reasons), flags=flags)
    if a.native_gmres:
        info.update(gpu_free_gib=a.gpu_free_gib, gpu_budget_gib=a.native_gmres["gpu_arrays_gib"])
    if a.tune_d6h or a.economy:
        info["gpu_free_gib"] = a.gpu_free_gib
        info["gpu_budget_gib"] = a.gpu_arrays_gib if a.economy else gpu_budget(a)
    if a.harmonic and not a.generic:
        info["temporary_t"] = bool(not report["keep_t"] and
                                   (report.get("lu_deferred_average") or report.get("engine") == "mstm"))
        if info["temporary_t"]:
            info["reason"] += ", временные сектора будут удалены после усреднения"
    return info


def size_label(gib):
    """Keep the small nonzero footprints of low-order runs visible."""
    if 0 < gib < .001:
        return f"{gib * 2**20:.1f} КиБ"
    if 0 < gib < .1:
        return f"{gib * 1024:.2f} МиБ"
    return f"{gib:.2f} ГиБ"


def brief(report):
    """Short human-readable view. Leave the default plan stream machine-readable."""
    info = report["optimization"]
    r = report.get("resources", report)
    modes = dict.fromkeys((report["task"], report["method"], report["device"], info["profile"]))
    lines = ["  ·  ".join(modes) + f"  ·  ka={report['ka']:g}", info["reason"]]
    if "points" in r:
        grid = f"Сетка  {report['preset']}, {r['points']} узлов"
        if r.get("lu_parts"):
            grid += f", частей LU {r['lu_parts']}"
        lines.append(grid)
    if report.get("order"):
        modes = f"L={report['order']}"
        if "max_m" in report:
            modes += f", |m| ≤ {report['max_m']}"
        lines.append("T-матрица  " + modes)
    host = r.get("estimated_peak_gib", r.get("approx_ram_gib"))
    budget = r.get("budget_gib", r.get("host_budget_gib"))
    if host is not None:
        lines.append(f"ОЗУ  {host:.2f} ГиБ" + (f" из {budget:.2f} ГиБ" if budget is not None else ""))
        if budget is not None and host > budget:
            lines.append("Недостаточно ОЗУ. " + (
                "Проверьте --spectral-azimuth или уменьшите пакет ориентаций."
                if report["task"] == "numeric-average" else "Проверьте --memory-gib и --lu-cache-gib."
            ))
    if report["device"] == "cuda":
        minimum = max(r.get("gpu_solver_bytes_min", 0), r.get("gpu_angular_bytes_min", 0),
                      r.get("gpu_panel_bytes_estimate", 0)) / GIB
        if minimum:
            label = "оценка массивов" if "gpu_estimate_gib" in r else "минимум массивов"
            line = f"GPU  {label} {size_label(minimum)}"
            if info.get("gpu_budget_gib") is not None:
                label = "бюджет" if info["profile"] == "economy" else "ориентир"
                line += f", {label} {info['gpu_budget_gib']:.2f} ГиБ"
                if info.get("gpu_free_gib") is None:
                    line += " (свободная память неизвестна)"
            lines.append(line)
            if info.get("gpu_budget_gib") is not None and minimum > info["gpu_budget_gib"]:
                lines.append("Минимум массивов превышает доступный бюджет GPU. "
                             "Проверьте свободную память и параметры разбиения.")
            if r.get("lu_preferred_gpu_gib", 0) > minimum:
                lines.append(f"С полным кэшем LU  {r['lu_preferred_gpu_gib']:.2f} ГиБ, "
                             "кэш сокращается по доступной памяти")
        elif "gpu_array_gib" in r:
            lines.append(f"GPU  массивы {r['gpu_array_gib']:.2f} ГиБ")
            if r.get("stream_blocks"):
                lines.append(f"Потоковый LU  {r['stream_blocks']} полос по ≤{r['stream_rows']} строк, "
                             f"верхние блоки в ОЗУ {r['stream_upper_gib']:.2f} ГиБ, "
                             f"{report['stream_bits']} бит")
    disk = report.get("disk")
    if disk:
        if report["t_disk_gib"]:
            keep = "сохранить" if report["keep_t"] else "временно"
            lines.append(f"Сектора  {size_label(report['t_disk_gib'])} ({keep})")
        label = "Пик на диске" if disk["same_volume"] else "Том результата"
        lines.append(f"{label}  {size_label(disk['output_peak_gib'])}, свободно {size_label(disk['output_free_gib'])}")
        if not disk["same_volume"]:
            lines.append(f"Том LU  {disk['scratch_peak_gib']:.2f} ГиБ, свободно {disk['scratch_free_gib']:.2f} ГиБ")
        if not disk["fits"]:
            lines.append("Недостаточно места. Проверьте -o и --lu-scratch.")
    elif "scratch_fits" in r:
        lines.append(f"Временные файлы  {size_label(r['temporary_gib'])} из {size_label(r['scratch_usable_gib'])}")
        if not r["scratch_fits"]:
            lines.append("Недостаточно места. Проверьте --lu-scratch и --lu-overflow.")
    lines.append("Настройки  " + shlex.join(info["flags"]))
    return "\n".join(lines)
