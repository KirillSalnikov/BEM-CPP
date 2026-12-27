"""One fixed plane wave on the same D6h panels as the direct solver."""

import itertools
import math

GIB = 2 ** 30
PAIRS = ("none", "opposite", "mirror")
CHECK_KERNELS = ("auto", "warp", "orbit")
PANELS = ("warp", "gemm", "tensor", "compact", "compact-tensor")


def arguments(p, positive):
    group = p.add_argument_group("Одна ориентация D6h с --krylov на CUDA")
    group.add_argument("--gmres-block", type=int,
                       help="узлов на участок, 0 без блоков, -1 разложить целые грани")
    group.add_argument("--gmres-sectors", choices=("on", "off"),
                       help="блочный GMRES по симметриям или единый для двух поляризаций")
    group.add_argument("--gmres-pair", choices=PAIRS, help="присоединить противоположный или зеркальный участок")
    group.add_argument("--gmres-quadrature", choices=("double", "mixed"),
                       help="формирование весов FP64 либо с короткими суммами FP32, хранение FP32")
    group.add_argument("--gmres-panels", choices=PANELS,
                       help="warp по точкам, gemm по панелям, tensor с TF32, compact с весами FP16 "
                            "для pFFT, compact-tensor также упаковывает вход GEMM в FP16. "
                            "Прямые проверки используют исходные веса FP32")
    group.add_argument("--gmres-coarse", type=int, help="сколько узлов объединять во втором уровне, 0 отключает его")
    group.add_argument("--gmres-recycle", type=int, help="число сохраняемых блоков медленных мод, 0 отключает перенос")
    group.add_argument("--gmres-check-period", type=int, help="максимум циклов между прямыми проверками")
    group.add_argument("--gmres-check-kernel", choices=CHECK_KERNELS,
                       help="промежуточная проверка в секторном pFFT. orbit переиспользует ядро для 24 "
                            "положений, warp суммирует по всем точкам. Последняя проверка всегда warp")
    group.add_argument("--gmres-refine", action="store_true", default=None,
                       help="после сходимости пересчитать все строки в FP64 на CPU и решить поправку на GPU. "
                            "Для проверки точности, заметно увеличивает время")
    group.add_argument("--pfft-backend", choices=("auto", "cufft"),
                       help="БПФ на подходящих осях совмещать с переносом и умножением или оставить cuFFT")
    group.add_argument("--pfft-batch", type=int, choices=(1, 2),
                       help="поляризаций на решётке БПФ одновременно. При 1 решётка используется дважды")
    group.add_argument("--pfft-radius", type=positive, help="радиус сглаживания ядра в единицах 1/k")
    group.add_argument("--pfft-width", type=int, help="чётная ширина интерполяции pFFT от 4 до 24")
    group.add_argument("--pfft-step", type=positive, help="шаг вспомогательной решётки в единицах 1/k, требует --pfft")


def options(a):
    names = ("gmres_block", "gmres_pair", "gmres_panels", "gmres_coarse",
             "gmres_recycle", "gmres_check_period", "gmres_check_kernel", "gmres_refine", "gmres_sectors", "pfft_step",
             "pfft_width", "pfft_radius", "pfft_backend", "pfft_batch", "gmres_quadrature")
    if not (a.krylov and not a.generic):
        if any(getattr(a, k) is not None for k in names):
            raise ValueError("параметры итерационного решателя D6h требуют --krylov на призме")
        return None
    if (a.device != "cuda" or a.fp64 or a.task != "fixed" or a.action == "ensemble"
            or a.incident_file or a.mlfma or a.pfft == "bricks" or a.pfft_d6h is not None
            or a.gmres_window_mib is not None or a.index > 3 or a.ka >= 500):
        raise ValueError("D6h --krylov требует одно падение, fixed, CUDA FP32, ka < 500 и n ≤ 3, "
                         "без --mlfma, --pfft-bricks и параметров треугольных сеток")
    if (a.block_lu or a.paired_assembly or a.gpu_weights is False or a.economy or a.low_memory
            or a.mixed_assembly or a.pinned_transfer or a.axial_reciprocity or a.lu_scratch
            or a.lu_cache_gib is not None):
        raise ValueError("D6h --krylov использует веса GPU и несовместим с параметрами прямого LU")
    if a.near is not None and a.near < .51:
        raise ValueError("D6h --krylov требует --near ≥ 0.51")
    if not a.pfft and any(v is not None for v in (
            a.pfft_step, a.pfft_width, a.pfft_radius, a.pfft_backend, a.pfft_batch)):
        raise ValueError("параметры вспомогательной решётки и --pfft-backend требуют --pfft")
    if a.check is None:
        a.check = 128
    a.gpu_weights = True
    block = a.gmres_block
    if block is None and (not a.pfft or a.ka < 60 or a.gmres_pair is not None):
        block = 0 if a.ka < 20 and a.gmres_pair is None else 64 if a.ka < 60 else 128
    pair = a.gmres_pair or ("mirror" if block and block > 0 else "none")
    coarse = a.gmres_coarse if a.gmres_coarse is not None else 0
    panels = a.gmres_panels
    if panels is None and (a.ka < 60 or not a.pfft):
        panels = "warp" if a.ka < 60 else "gemm"
    sectors = a.gmres_sectors or "on"
    if a.gmres_check_kernel is not None and (not a.pfft or sectors != "on"):
        raise ValueError("--gmres-check-kernel требует --pfft и --gmres-sectors on")
    recycle_default = a.pfft and a.ka >= 60 and sectors == "on"
    restart = a.gmres_restart
    if restart is None:
        restart = (28 if a.ka <= 120 else 40) if recycle_default else 64
    limit = a.gmres_limit if a.gmres_limit is not None else 1536
    tol = a.gmres_rtol if a.gmres_rtol is not None else 3e-6
    recycle = a.gmres_recycle
    if recycle is None and not recycle_default:
        recycle = 0
    period = a.gmres_check_period if a.gmres_check_period is not None else 1
    if recycle and period > 1 and sectors == "off":
        raise ValueError("в общем GMRES перенос поправок требует прямой проверки каждого перезапуска")
    # On a large grid a wider stencil with a slightly larger step saves
    # FFT workspace without thinning the physical surface discretisation.
    large_grid = a.ka >= 280 and a.pfft_step is None and a.pfft_width is None and a.pfft
    grid_step = 1.77 if a.ka <= 120 else (1.977 if large_grid else 1.905)
    step = (a.pfft_step or grid_step * 1.3116 / max(a.index, 1.3116)) if a.pfft else 0.
    width = a.pfft_width if a.pfft_width is not None else (16 if large_grid else 14)
    radius = a.pfft_radius or (42. if a.ka <= 120 else 40.)
    if not (8 <= radius <= 80 and 4 <= width <= 24 and not width % 2 and
            max(a.index, 1.) * step < math.pi):
        raise ValueError("для pFFT нужны 8 ≤ радиус ≤ 80, чётная ширина 4…24 и шаг < π/max(1,n)")
    if a.gpu_arrays_gib is None:
        available = 20. if a.gpu_free_gib is None else a.gpu_free_gib - 1
        a.gpu_arrays_gib = min(20., available)
    if not 0 < a.gpu_arrays_gib < 2**30:
        raise ValueError("требуется положительный бюджет GPU для D6h GMRES")
    if not (1 <= restart <= 1024 and 0 < limit < 1_000_000 and 0 < tol < 1
            and (block is None or -1 <= block <= 1024) and 0 <= coarse <= 256
            and (recycle is None or 0 <= recycle <= (restart if sectors == "on" else restart // 2))
            and 1 <= period <= 32 and 0 <= step < 4):
        raise ValueError("недопустимые параметры GMRES на сетке D6h")
    if pair != "none" and (block is None or block <= 0):
        raise ValueError("--gmres-pair требует положительный --gmres-block")
    if panels in ("tensor", "compact", "compact-tensor") and not a.pfft:
        raise ValueError(f"--gmres-panels {panels} применяется только внутри --pfft")
    return dict(gmres_block=block, gmres_pair=pair, gmres_panels=panels,
                gmres_coarse=coarse, gmres_restart=restart, gmres_limit=limit,
                gmres_rtol=tol, gmres_recycle=recycle, gmres_check_period=period,
                gmres_sectors=sectors, gmres_quadrature=a.gmres_quadrature or "mixed",
                gmres_check_kernel=a.gmres_check_kernel or "auto",
                gmres_refine=bool(a.gmres_refine),
                pfft_step=step, pfft_radius=radius, pfft_backend=a.pfft_backend or "auto",
                pfft_width=width, pfft_batch=a.pfft_batch if a.pfft else 2, gpu_arrays_gib=a.gpu_arrays_gib)


def _smooth(n):
    while True:
        t = n
        for d in (2, 3, 5, 7):
            while t % d == 0:
                t //= d
        if t == 1:
            return n
        n += 1


def resources(mesh, kw, checks, memory_gib=None):
    """Estimate by simultaneous live arrays. The native solver checks actual allocations."""
    if "patch_sites" not in mesh:
        raise RuntimeError("пересоберите планировщик командой make build/fixed")
    n, near, sites = mesh["points"], mesh["near_bytes"], mesh["patch_sites"]
    b, span = kw["gmres_block"], kw["gmres_coarse"]
    r, keep = kw["gmres_restart"], kw["gmres_recycle"]
    if b is None or keep is None or kw["gmres_panels"] is None or kw["pfft_batch"] is None:
        # Preserve the recycling space if possible. In particular, streaming
        # two FFTs can avoid losing the preconditioner or the spectral modes.
        # Do not change a user-specified value or the physical surface grid.
        blocks = [(b, kw["gmres_pair"])]
        if b is None:
            blocks = [(-1, "none")] if max(sites) <= 22000 else []
            blocks += [(128, "mirror"), (64, "mirror"), (0, "none")]
        panels = [kw["gmres_panels"]] if kw["gmres_panels"] else ["gemm", "warp"]
        # If FP32 weights alone occupy half the GPU budget, consider
        # host-backed panels before dropping the local preconditioner.
        # A forced panel type and a tight host limit take precedence.
        compress = (kw["pfft_step"] and not kw["gmres_panels"] and memory_gib is not None
                    and 2 * near >= kw["gpu_arrays_gib"] * GIB)
        if compress:
            panels.insert(1, "compact-tensor")
        preferred = min(r - 1, 24 if r <= 28 else 30)
        history = [keep] if keep is not None else sorted({preferred, preferred // 2, 0}, reverse=True)
        batches = [kw["pfft_batch"]] if kw["pfft_batch"] else [2, 1]
        candidates = itertools.product(history, panels, blocks, batches)
        if compress:
            candidates = sorted(candidates, key=lambda v: v[2][0] == 0)
        for saved, mode, (block, pair), batch in candidates:
            trial = dict(kw, gmres_block=block, gmres_pair=pair,
                         gmres_recycle=saved, gmres_panels=mode, pfft_batch=batch)
            plan = resources(mesh.copy(), trial, checks)
            if compress and mode == "compact-tensor" and 1.1 * plan["array_bytes"]/GIB + .16 > memory_gib:
                continue
            if plan["gpu_fits_estimate"]:
                break
        kw.update(trial)
        mesh.update(plan)
        return mesh
    paired = int(kw["gmres_pair"] != "none") + 1
    arnoldi = n * 64 * (r + 3 + 3 * keep + int(keep > 0) + int(bool(b or span)))
    if kw["gmres_sectors"] == "on":
        capacity = r + 1 + 3 * keep + int(keep > 0 or kw["gmres_check_period"] > 1)
        if capacity * 32 * (n // 24) > 2**31 - 1:
            raise MemoryError("уменьшите --gmres-restart и --gmres-recycle")
        arnoldi = n * 64 * (capacity + 4 + int(bool(b or span)))
        arnoldi += 8 * (96 * capacity * 33 + 64 * keep * (2 * (r + keep) + 1)) + 24**2 * 4
    elif kw["gmres_check_period"] > 1 and (b or span):
        arnoldi += n * 64
    base = near + n * 600 + (96 << 20)
    peak = base + (384 << 20)
    if b == -1:
        wall, cap = sites
        if max(sites) > 22000:
            raise ValueError("слишком большая грань, задайте --gmres-block 128")
        base += 8 * (12 * (2 * wall**2 + cap**2) + 3 * max(48 * wall, 96 * cap))
        peak = max(peak, base + 64 * max(sites)**2 + (8 << 20))
    elif b:
        pieces = sum(math.ceil(x / b) for x in sites)
        if pieces * paired > 65535:
            raise ValueError("слишком много участков, увеличьте --gmres-block")
        blocks = 8 * (pieces * paired * (4*b)**2 + 384 * pieces * b)
        base += blocks
        peak = max(peak, base + blocks)
    if span:
        q = sum(math.ceil(x / span) for x in sites)
        if q > 4096:
            raise ValueError("увеличьте --gmres-coarse для уменьшения грубой системы")
        mesh["coarse_sites"] = q * 24
        base += 8 * (24 * (4*q)**2 + 48 * 27 * 4*q)
        peak = max(peak, base + 8 * 36 * (4*q)**2)
    host = n * 1856 + (384 << 20)
    if kw["gmres_refine"]:
        # Two complex FP64 currents on the physical grid while the GPU
        # preconditioner and optional host panel weights are still live.
        host += n * 2 * 8 * 16
        mesh["fp64_defect_sites"] = n
    if kw["gmres_panels"] != "warp":
        dense = near * 4 // 3
        work = 384 * 4 * (max(4*sites[0], 2*sites[1]) + sum(sites))
        if kw["gmres_panels"] in ("compact", "compact-tensor"):
            # Only one full FP32 slab is live on the device. The FP16 copy
            # is allocated after the original quadrature weights are released.
            work += min(64 << 20, dense)
            if kw["gmres_panels"] == "compact-tensor":
                work += 384 * 2 * max(4*sites[0], 2*sites[1])
            host += dense
            mesh.update(panel_host_bytes=dense, panel_compact_bytes=dense // 2)
            peak = max(peak, base + work)
            base += work + dense // 2 - near
        else:
            peak = max(peak, base + dense + work)
            base += dense + work - near
    if kw["gmres_sectors"] == "on":
        host += 16 * (96 * (r + keep + 1)**2 + 192 * keep * (r + keep + 1))
    else:
        host += 16 * (r + keep + 1)**2
    h = kw["pfft_step"]
    if h:
        width = kw["pfft_width"]
        if max(mesh["extent_k"]) / h >= 100000:
            raise MemoryError("слишком маленький шаг pFFT")
        a, b, c = (_smooth(int(x/h)+width) for x in mesh["extent_k"])
        cells = 8*a*b*c
        if cells > 2**31 - 1:
            raise MemoryError("слишком много ячеек pFFT для 32-битных индексов")
        octant = (a+1)*(b+1)*(c+1)
        # Grouped native FFT omits the optional FP64 host diagnostic buffers.
        # Both polarizations use one spectrum. Only the working grid, tile
        # and six complex fields per polarization depend on the batch size.
        fft = 96 * octant + 48 * kw["pfft_batch"] * (cells//4 + 32*b*c + n)
        fft += n * (224 + 12 * width) + (192 << 20)
        # CSR search list for writing the gridded sources without atomic adds.
        cubes = math.prod((x+3)//4 for x in (a,b,c))
        stencil = n * ((width + 6)//4)**3
        if stencil > 2**31 - 1:
            raise MemoryError("слишком много пар для переноса токов на pFFT")
        fft += 4 * (cubes + 1 + stencil)
        host += 4 * (2*cubes + 1 + stencil)
        mesh.update(pfft_grid=[2*a, 2*b, 2*c], pfft_gpu_gib=fft/GIB)
        host += 120 * octant + n * 320
        base += fft
    peak = max(peak, base + arnoldi)
    mesh.update(array_bytes=host, gpu_solver_bytes_min=peak, gmres_basis_bytes=arnoldi,
                gpu_estimate_gib=peak/GIB, gpu_array_budget_gib=kw["gpu_arrays_gib"],
                gpu_fits_estimate=peak <= kw["gpu_arrays_gib"]*GIB,
                rays=1, solved_rays=1, residual_sites=min(checks, n//24))
    return mesh


def command(binary, params, mu, kw, checks, work):
    return [binary, *map(str, [*params[:8], mu, params[11], kw["gmres_restart"],
                               kw["gmres_limit"], kw["gmres_rtol"], kw["pfft_step"],
                               int(kw["gpu_arrays_gib"] * GIB), checks, work,
                               kw["gmres_block"], PAIRS.index(kw["gmres_pair"]),
                               kw["gmres_recycle"], kw["gmres_check_period"],
                               PANELS.index(kw["gmres_panels"]), kw["gmres_coarse"], 1.,
                               kw["pfft_radius"], kw["pfft_width"],
                               min(3.12, max(2.26, 1.015 * max(params[1], 1.) * kw["pfft_step"])),
                               int(kw["gmres_sectors"] == "on"),
                               int(kw["gmres_quadrature"] == "mixed"),
                               int(kw["pfft_backend"] == "auto"), kw["pfft_batch"],
                               CHECK_KERNELS.index(kw["gmres_check_kernel"]), int(kw["gmres_refine"])])]
