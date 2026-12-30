"""Solver for one homogeneous, orientable boundary of arbitrary shape."""

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import numpy as np

from .cases import THETA, WAVE

ROOT = Path(__file__).resolve().parents[1]
GIB = 1 << 30
ELEMENTS16 = [f"M{i}{j}" for i in range(1, 5) for j in range(1, 5)]


@dataclass
class Result:
    report: dict
    theta: np.ndarray
    matrix: np.ndarray | None = None
    jones: np.ndarray | None = None
    orientation: dict | None = None


def solver_binary(device, pfft=False, mlfma=False):
    if mlfma not in (False, True, "compact", "tuned"):
        raise ValueError("invalid MLFMA mode")
    if mlfma:
        if pfft or device != "cuda":
            raise ValueError("MLFMA requires CUDA and cannot be combined with pFFT")
        return ROOT / "build" / "facets_mlfma"
    if pfft not in (False, True, "bricks"):
        raise ValueError("invalid pFFT mode")
    if pfft and device != "cuda":
        raise ValueError("pFFT requires CUDA")
    name = "facets_cuda" if device == "cuda" else "facets"
    if pfft:
        name = "facets_bricks" if pfft == "bricks" else "facets_pfft"
    return ROOT / "build" / name


class Session:
    """Run a sequence of surfaces in one process with a shared CUDA context.

    By default every job releases its arrays. With tuned resident MLFMA,
    gmres_operator="keep" retains one prepared operator for the next job.
    "consume" uses a matching entry once and releases it. Any other input
    surface, material, solver policy, or omitted flag discards the old entry.
    gmres_seed="keep" caches currents in host RAM to seed a different
    quadrature on the same triangles and incidences. "consume" releases
    them. A cache miss starts normally. No currents are written to disk.
    Use one client thread per session. Exiting the block frees all resources.
    """

    def __init__(self, device="cpu", threads=1, *, pfft=False, mlfma=False):
        self.pfft = pfft
        self.mlfma = mlfma
        if device not in ("cpu", "cuda") or not 1 <= threads <= 1024:
            raise ValueError("invalid device or thread count")
        self.device = device
        self.threads = threads
        self.process = None

    def __enter__(self):
        if self.process is not None:
            raise RuntimeError("session is already running")
        binary = solver_binary(self.device, self.pfft, self.mlfma)
        self.process = subprocess.Popen(
            [binary, "--batch"],
            env=environment(self.threads),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        return self

    def execute(self, path):
        p = self.process
        if p is None or p.poll() is not None:
            raise RuntimeError("no active solver session")
        location = str(path.resolve())
        if "\n" in location or "\r" in location:
            raise ValueError("a batch scratch path must fit on one line")
        p.stdin.write(location + "\n")
        p.stdin.flush()
        messages = []
        for line in p.stdout:
            if line.strip() == "BEM_JOB_COMPLETE":
                return
            messages.append(line.rstrip())
        raise RuntimeError(f"batch solver exited with {p.wait()} — {' '.join(messages[-6:])}")

    def solve(self, mesh, **kwargs):
        kwargs.setdefault("pfft", self.pfft)
        kwargs.setdefault("mlfma", self.mlfma)
        return solve(mesh, session=self, device=self.device, threads=self.threads, **kwargs)

    def __exit__(self, kind, value, traceback):
        p = self.process
        self.process = None
        if kind is not None and p.poll() is None:
            p.terminate()
        try:
            p.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill()
            p.communicate()
        if p.returncode and kind is None:
            raise RuntimeError(f"batch solver exited with status {p.returncode}")


def available():
    """Bytes of RAM available to this process, including a cgroup cap."""
    limits = []
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                limits.append(int(line.split()[1]) * 1024)
    except OSError:
        pass
    try:
        group = Path("/sys/fs/cgroup")
        cap = int((group / "memory.max").read_text())
        limits.append(max(0, cap - int((group / "memory.current").read_text())))
    except (OSError, ValueError):
        pass
    return min(limits, default=None)


def environment(threads, blas=True):
    return dict(
        os.environ,
        OMP_NUM_THREADS=str(threads),
        OMP_DYNAMIC="FALSE",
        OPENBLAS_NUM_THREADS=str(threads if blas else 1),
        GOTO_NUM_THREADS=str(threads if blas else 1),
        MKL_NUM_THREADS=str(threads if blas else 1),
        BLIS_NUM_THREADS=str(threads if blas else 1),
    )


def beams(incidences):
    """Validate a table of incident frames in degrees and normalize its weights."""
    table = np.asarray(incidences, dtype=float)
    if table.ndim != 2 or len(table) < 1 or table.shape[1] not in (3, 4):
        raise ValueError("в каждой строке задайте углы бета, фи, поворот и при необходимости вес")
    if not np.isfinite(table).all() or np.any((table[:, 0] < 0) | (table[:, 0] > 180)):
        raise ValueError("задайте конечные параметры и полярный угол от 0 до 180°")
    weights = table[:, 3] if table.shape[1] == 4 else np.ones(len(table))
    if np.min(weights) < 0.0 or np.max(weights) <= 0.0:
        raise ValueError("веса ориентаций должны быть неотрицательными, хотя бы один положительным")
    weights = weights / weights.max()
    weights /= weights.sum()
    return table[:, :3], weights


def grid(incident, euler=None):
    """Incident rays (theta,phi,polarization,weight) and rolls, in radians."""
    if euler is None:
        angles, weights = beams(np.atleast_2d(incident))
        if len(angles) > 250000:
            raise ValueError("не более 250000 направлений на прямой расчёт")
        return np.column_stack((np.deg2rad(angles), weights)), np.zeros(1)
    np_, nb, ng = euler
    if min(np_, nb, ng) < 1 or np_ * nb > 250000 or ng > 100000:
        raise ValueError("invalid or excessive Euler grid")
    from scipy.special import roots_legendre

    nodes, weights = roots_legendre(nb)
    rays = np.zeros((np_ * nb, 4))
    rays[:, 0] = np.repeat(np.arccos(nodes), np_)
    rays[:, 1] = np.tile(np.arange(np_) * (2 * np.pi / np_), nb)
    rays[:, 3] = np.repeat(weights / (2 * np_), np_)
    return rays, np.arange(ng) * (2 * np.pi / ng)


def save_grid(path, theta, rays, rolls, *, explicit=False, members=None, replicas=1):
    with path.open("w") as file:
        flags = [int(members is not None)] if explicit else []
        if replicas > 1:
            flags = ["rqmc", replicas]
        print(len(rays), len(theta), len(rolls), *flags, file=file)
        for array in (rays, np.deg2rad(theta), rolls):
            np.savetxt(file, array, fmt="%.17g")


def describe_beams(report, incident, rays, members):
    """Single incidence has a Jones matrix. Its incoherent mean does not."""
    angles = np.atleast_2d(incident)[:, :3].astype(float)
    if len(rays) == 1:
        report["incident_deg"] = angles[0].tolist()
    else:
        report.update(
            task="weighted-average", incidents_deg=angles.tolist(), weights=rays[:, 3].tolist()
        )
    report["keep_members"] = members is not None


def check_member_space(work, members, nt, nr):
    """Reserve the native Jones table, NumPy outputs and per-beam metadata."""
    dst = Path(members).absolute()
    if dst.exists() and (not dst.is_dir() or any(dst.iterdir())):
        raise FileExistsError(f"выберите новый или пустой каталог, {dst} уже занят")
    while not dst.exists():
        dst = dst.parent
    temp = 64 * nt * nr
    saved = nr * (208 * nt + 16384)
    if dst.stat().st_dev == work.stat().st_dev:
        temp += saved
    if shutil.disk_usage(work).free < temp + (16 << 20) or shutil.disk_usage(dst).free < saved:
        raise OSError("insufficient free disk space for individual plane-wave fields")


def fixed_output(work, report, theta, members):
    """Use one native LU for an explicit list. Stream each field out to its own folder."""
    count = report["rays"]
    if count > 1 and members is None:
        return None
    shape = (count, len(theta), 2, 2)
    if report.get("no_contrast"):
        fields = np.broadcast_to(np.zeros((), complex), shape)
    else:
        path = work / "jones.bin"
        if path.stat().st_size != np.prod(shape) * 16:
            raise ArithmeticError("unexpected number of complex amplitudes")
        fields = np.memmap(path, mode="r", dtype="<c16", shape=shape)
    if members is not None:
        from .direct_so3 import mueller

        common = (
            "method",
            "device",
            "bits",
            "ka",
            "wavelength_um",
            "index",
            "loss",
            "aspect",
            "points",
        )
        for i, j in enumerate(fields):
            if not np.isfinite(j).all():
                raise ArithmeticError("invalid complex amplitude")
            incident = report["incidents_deg"][i] if count > 1 else report["incident_deg"]
            info = {k: report[k] for k in common if k in report}
            info.update(
                task="fixed",
                incident_deg=incident,
                weight=report["weights"][i] if count > 1 else 1.0,
                theta_count=len(theta),
            )
            save(Result(info, theta, mueller(j), j), Path(members) / f"{i:05d}", csv=False)
    return fields[0].copy() if count == 1 else None


def tiled_so3():
    mode = os.environ.get("BEM_SO3_TILED", "0")
    if mode not in ("0", "1"):
        raise ValueError("BEM_SO3_TILED must be 0 or 1")
    return mode == "1"


def native_so3():
    mode = os.environ.get("BEM_SO3_NATIVE_T", "0")
    if mode not in ("0", "1"):
        raise ValueError("BEM_SO3_NATIVE_T must be 0 or 1")
    return mode == "1" and tiled_so3()


def angular(work, L, wavelength, theta, threads, native=False):
    """Haar average without imposing any plane of symmetry."""
    tfile = work / "t.bin"
    if tfile.stat().st_size != (8 if native else 16) * (2 * L * (L + 2)) ** 2:
        raise ValueError("invalid dense T size")
    np.deg2rad(theta).tofile(work / "theta.bin")
    subprocess.run(
        [
            ROOT / "build/compact_so3",
            str(L),
            str(len(theta)),
            tfile,
            work / "theta.bin",
            work / "mean.bin",
            "1",
            "dense-tiled-c64" if native else "dense-tiled" if tiled_so3() else "compact",
        ],
        env=environment(threads, False),
        check=True,
    )
    table = np.fromfile(work / "mean.bin", "<f8").reshape(4, 4, len(theta), order="F")
    return table.transpose(2, 0, 1) * (0.5 * (wavelength / (2 * np.pi)) ** 2)


def mean_from_t(tfile, L, wavelength, theta=THETA, threads=1):
    theta = angles_array(theta)
    with tempfile.TemporaryDirectory(prefix="bem-mean-") as name:
        work = Path(name)
        (work / "t.bin").symlink_to(Path(tfile).resolve())
        return angular(work, L, wavelength, theta, threads)


def angles_array(theta):
    angles = np.asarray(theta, dtype=np.float64)
    if (
        angles.ndim != 1
        or not 1 <= len(angles) <= 100000
        or not np.isfinite(angles).all()
        or (angles.min() < 0 or angles.max() > 180)
    ):
        raise ValueError("scattering angles must be a non-empty vector in [0,180]")
    return angles


def angle_indices(reference, requested):
    """Match every requested angle to exactly one tabulated reference row."""
    ref = angles_array(reference)
    angles = angles_array(requested)
    order = np.argsort(ref)
    grid = ref[order]
    # The tolerance covers round-off between radians and degrees only.
    tol = 1.0e-10
    lo = np.searchsorted(grid, angles - tol, side="left")
    hi = np.searchsorted(grid, angles + tol, side="right")
    missing = np.flatnonzero(lo == hi)
    if len(missing):
        raise ValueError(f"reference angles missing {angles[missing[0]]:g} degrees")
    ambiguous = np.flatnonzero(hi - lo > 1)
    if len(ambiguous):
        raise ValueError(f"ambiguous reference angles at {angles[ambiguous[0]]:g} degrees")
    return order[lo]


def estimate(
    points, q, L, bits, threads, average, nt, full_residual=False, mapped_cuda=False, verify=False
):
    n = 4 * points
    matrix = (n * n + (2 if L else 1) * n * q + (q * q if L else 0)) * (bits // 4)
    work = 16 * (256 * n + 4 * n + nt * (threads + 1) * 8)
    # CUDA assembly goes straight to the resident LU buffer.
    # For harmonic solves without a full host audit we synthesize both
    # rectangular operands on the device from the same O(points*L) seeds.
    host = matrix if not mapped_cuda else matrix - n * n * (bits // 4) + (384 << 20)
    if mapped_cuda and L and not full_residual:
        if not verify:
            host -= 2 * n * q * (bits // 4)
        host += (72 + 48 * (L + 1)) * points + 16 * (q + (L + 1) * (L + 2) // 2)
    audit = ((2 if L else 1) * n * q * (bits // 4) + 16 * (2 * n * q + 256 * q)) if full_residual else 0
    so3 = (
        32 * q * q + 192 * L**2 * (2 * L + 3) + 4096 * L * (2 * L + 3) + 8 * (2 * L + 1) ** 2 * L
        if L and average
        else 0
    )
    if so3 and tiled_so3():
        # Only the packed table and a bounded column tile are resident.
        so3 -= max(0, 16 * q * q - (32 << 20))
    return dict(
        points=points,
        unknowns=n,
        columns=q,
        matrix_gib=matrix / GIB,
        approx_ram_gib=(max(max(host, audit) + work, so3) * 1.12 + (160 << 20)) / GIB,
        full_residual=full_residual,
        so3_arrays_gib=so3 / GIB,
        temporary_t_gib=(16 * q * q / GIB if L else 0),
    )


def _device_arrays(resources, points, L, bits, check, gpu_weights, width, budget, tensor_lu=False):
    """Choose storage without changing the surface or the set of T modes.

    Library workspace, the driver and other clients are outside this model.
    The assembly and wave stages are successive, so take their maximum.
    """
    n = 4 * points
    size = bits // 4
    assembly = n * n * size / GIB + (0.25 if gpu_weights else 0.0)
    full = max(assembly, resources["matrix_gib"])
    if gpu_weights and L:
        q = 2 * L * (L + 2)
        pairs = (L + 1) * (L + 2) // 2
        seeds = (72 + 48 * (L + 1) + 8 * pairs) * points + 16 * (q + pairs)
        if tensor_lu:
            # During LU the mode tables have been released. Tiled solves
            # borrow the observer for updates after releasing LU scratch.
            block = 128 if n >= 40000 else 256
            scratch = 36 * n * block + 4 * (1 + (n + block - 1) // block)
            resources["tensor_scratch_gib"] = scratch / GIB
            assembly = max(assembly, (n * n * size + scratch) / GIB)
            codes = 32 * (n + q) if check > 0 else 0
            full = max(full, ((n * n + 2 * n * q) * size + scratch + codes) / GIB)
        if check >= 0 or tensor_lu:
            full = max(full, ((n * n + 2 * n * q) * size + seeds) / GIB)

        def panel(w):
            # One LU, two n-by-w wave panels and q-by-w output.
            # The full T is assembled on the host.
            arrays = n * n + (2 * n + q) * w
            extra = 4 * (n + 1) + (32 * (n + w) if check > 0 else 0)
            return max(assembly, (arrays * size + seeds + extra) / GIB)

        if width is not None:
            return width, panel(width)
        if budget is not None and full > budget:
            for w in (2048, 1024, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1):
                if w < q and panel(w) <= budget:
                    return w, panel(w)
            raise MemoryError(
                f"--gpu-arrays-gib {budget:g} too small for {points} nodes, L={L}. "
                f"Need at least {min(full, panel(1)):.6f} GiB for main arrays, plus CUDA workspace."
            )
    return None, full


def _stream_arrays(resources, points, L, check, budget, storage=32, lu_vram_gib=None):
    """Choose row count for a left-looking factorization with host upper blocks."""
    n = 4 * points
    q = 2 * L * (L + 2)
    pairs = (L + 1) * (L + 2) // 2
    if points < 2:
        raise ValueError("streamed LU needs at least two surface points")
    cap = budget if budget is not None else 12.0

    def need(w):
        seeds = (72 + 48 * (L + 1) + 8 * pairs) * (w // 4) + 16 * (q + pairs)
        extra = seeds + 4 * (w + 32) + 32 * (w + q)
        # One stripe, the diagonal, the transfer panel and tensor scratch.
        # Reserve scratch even with cuSOLVER so that both modes use the same cuts.
        scratch = 36 * w * (128 if w >= 40000 else 256)
        front = 8 * (w * (n + q) + 2 * w * w) + scratch + (256 << 20)
        back = 8 * (w * w + 2 * w * q + q * q) + scratch
        if storage == 22:
            extra += 4 + min(8 << 20, w * max(w, q)) * storage // 4
        return (max(front, back) + extra) / GIB

    # Prefer few equally sized rows. Each row cut is at a whole site.
    minimum = need(4)
    if minimum > cap:
        raise MemoryError(f"streamed LU needs at least {minimum:.3f} GiB GPU arrays, budget {cap:g}")
    for blocks in range(2, points + 1):
        m = (points + blocks - 1) // blocks
        w = 4 * m
        if w > 65532 or need(w) > cap:
            continue
        # Tensor updates repeatedly use the same leading dimension. Keep
        # complete row blocks aligned, leaving only one short final stripe.
        if w >= 1024:
            for quantum in (256, 128, 64, 32, 16, 8):
                aligned = (w + quantum - 1) // quantum * quantum
                if aligned <= 65532 and aligned < n and need(aligned) <= cap and n % aligned >= w // 2:
                    w = aligned
                    break
        chunks = (n + w - 1) // w
        last = n - w * (chunks - 1)
        cells = (n * n - (chunks - 1) * w * w - last * last) // 2 + n * q
        upper = storage * cells // 4
        # Reuse the front allocation envelope after the last row expires.
        # Keep only complete solutions in reverse order of reuse count.
        released = 8 * (w * (n + q) + 2 * w * w - (w + q) ** 2)
        remain = max(0, released)
        if lu_vram_gib is not None:
            remain = min(remain, int(lu_vram_gib * GIB))
        cache = avoided = rows = 0
        for i in range(chunks - 1, 0, -1):
            length = min(w, n - i * w) * q * storage // 4
            if length > remain:
                break
            remain -= length
            cache += length
            avoided += i * length
            rows += 1
        waves = (72 + 48 * (L + 1)) * (w // 4) + 16 * (q + pairs)
        extra = 8 * n * q if check < 0 else 64 * n
        resources.update(
            stream_rows=w,
            stream_blocks=chunks,
            stream_upper_gib=upper / GIB,
            stream_rhs_cache_bytes=cache,
            stream_rhs_cache_rows=rows,
            stream_rhs_upload_saved_bytes=avoided,
            gpu_array_gib=need(w),
            gpu_array_budget_gib=cap,
        )
        resources["approx_ram_gib"] = max(
            resources["approx_ram_gib"], (1.12 * (upper + extra + waves) + (448 << 20)) / GIB
        )
        return w
    raise MemoryError("no valid streamed LU row layout")


def patch_layout(corners, density, padding, edge, split_smooth=False):
    """Collapse each triangle toward the vertex opposite its shortest side."""
    from scipy.special import roots_legendre

    if not (0 < density <= 100 and 0 <= padding <= 250 and 1 <= edge <= 32):
        raise ValueError("invalid patch parameters")
    lengths = np.linalg.norm(corners - np.roll(corners, -1, axis=1), axis=2)
    order = lengths.argmin(1)[:, None] + np.arange(3)
    corners = np.take_along_axis(corners, order[:, :, None] % 3, axis=1)
    nv = np.maximum(2, np.ceil(density * lengths.max(1) + padding))
    if nv.max() > 2048:
        raise ValueError("excessive quadrature order, subdivide the mesh")
    cache = {}
    layouts = []
    total = 0
    max_width = 0
    for n, b in zip(nv.astype(int), lengths.min(1)):
        if n not in cache:
            beta = 1.0 / np.cosh(edge / n)
            cache[n] = 0.5 * (1.0 - np.arcsin(beta * roots_legendre(n)[0]) / np.arcsin(beta))
        nu = np.maximum(1, np.ceil(density * b * cache[n] + padding)).astype(int)
        max_width = max(max_width, int(nu.max()))
        layouts.append(" ".join(map(str, [n, *nu])))
        total += int(nu.sum())
    text = f"{total} {edge} {int(split_smooth)}\n" + "\n".join(layouts) + "\n"
    return corners, total, text, (max_width, int(nv.max()), float(lengths.max()))


def solve(
    mesh,
    *,
    task="analytic-average",
    index=1.3116,
    loss=0.0,
    wavelength=WAVE,
    degree=2,
    order=None,
    quad=8,
    reach=1.1,
    threads=1,
    bits=32,
    check=16,
    device="cpu",
    theta=THETA,
    incident=(54.0, 13.0, 23.0),
    euler=None,
    rqmc=None,
    seed=0,
    sample_skip=0,
    output_count=None,
    members=None,
    density=None,
    padding=1.0,
    edge=6.0,
    split_smooth=False,
    gpu_weights=None,
    gpu_tile=None,
    gpu_arrays_gib=None,
    tensor_lu=False,
    stream_lu=False,
    auto_stream=False,
    stream_bits=None,
    lu_vram_gib=None,
    max_patch_edge=None,
    krylov=False,
    pfft=False,
    pfft_d6h=None,
    pfft_batch=None,
    pfft_backend=None,
    pfft_step=None,
    pfft_width=None,
    pfft_radius=None,
    mlfma=False,
    mlfma_leaf=16,
    gmres_restart=96,
    gmres_block=0,
    gmres_schur=False,
    gmres_join_angle=None,
    gmres_operator=None,
    gmres_seed=None,
    gmres_ray_pairs=False,
    gmres_coarse=0,
    gmres_quadrature="double",
    gmres_panels="warp",
    gmres_refine=False,
    gmres_recycle=0,
    gmres_check_period=1,
    gmres_limit=1536,
    gmres_rtol=3.0e-6,
    gmres_window_mib=None,
    verify_gpu=False,
    save_t=None,
    scratch=None,
    memory_gib=None,
    plan=False,
    quiet=False,
    session=None,
    _ensemble_t=False,
):
    """Run a dense collocation solve. Only an explicit save_t retains a large file."""
    start = time.monotonic()
    if type(mlfma_leaf) is not int or not 8 <= mlfma_leaf <= 32 or (
        mlfma_leaf != 16 and mlfma not in ("compact", "tuned")
    ):
        raise ValueError("a custom MLFMA leaf requires compact MLFMA and an integer from 8 to 32")
    if mlfma:
        solver_binary(device, pfft, mlfma)
        if not krylov:
            raise ValueError("--mlfma requires --krylov")
        if not 0.8 <= index <= 2 or not 0 <= loss <= 0.025:
            raise ValueError("MLFMA requires 0.8 <= index <= 2 and 0 <= loss <= 0.025")
    if session is not None and getattr(session, "mlfma", False) != mlfma:
        raise ValueError("MLFMA mode must agree with the session")
    if pfft_batch is not None and (not pfft or type(pfft_batch) is not int or pfft_batch not in (1, 2)):
        raise ValueError("--pfft-batch needs --pfft or --pfft-bricks and a value of 1 or 2")
    if pfft_backend is not None and (pfft is not True or pfft_backend not in ("auto", "cufft")):
        raise ValueError("--pfft-backend needs --pfft and auto or cufft")
    custom_fft = any(k is not None for k in (pfft_step, pfft_width, pfft_radius))
    pfft_step = 1.18 if pfft_step is None else pfft_step
    pfft_width = 12 if pfft_width is None else pfft_width
    pfft_radius = 14.0 if pfft_radius is None else pfft_radius
    if custom_fft and (
        not pfft or type(pfft_width) is not int or pfft_width % 2 or not 4 <= pfft_width <= 24
        or not 8 <= pfft_radius <= 80 or not 0 < pfft_step * max(1., index) < np.pi
    ):
        raise ValueError("pFFT grid requires --pfft, even width 4..24, radius 8..80, step < pi/max(1,n)")
    if pfft_d6h is not None and (not pfft or pfft_d6h not in ("mesh", "near", "lists")):
        raise ValueError("--pfft-d6h requires pFFT and mesh, near or lists")
    if pfft and not krylov:
        raise ValueError("--pfft requires --krylov")
    if session is not None and getattr(session, "pfft", False) != pfft:
        raise ValueError("pFFT mode must agree with the session")
    if session is not None and (session.device != device or session.threads != threads):
        raise ValueError("device and threads must agree with the session")
    theta = angles_array(theta)
    material = [index, loss, wavelength, reach]
    if not (
        np.isfinite(material).all()
        and index > 0
        and loss >= 0
        and wavelength > 0
        and reach >= 0
        and 1 <= threads <= 1024
        and check >= -1
        and bits in (32, 64)
        and 2 <= quad <= 64
        and degree in (0, 1, 2)
        and device in ("cpu", "cuda")
    ):
        raise ValueError("invalid material or discretization parameters")
    if task not in ("analytic-average", "numeric-average", "fixed", "tmatrix"):
        raise ValueError("unknown task")
    harmonic = task in ("analytic-average", "tmatrix")
    if members is not None and task != "fixed":
        raise ValueError("individual fields require a list of fixed incident waves")
    if not harmonic and (save_t is not None or order is not None):
        raise ValueError("a direct plane-wave calculation does not use a T-matrix")
    if task == "tmatrix" and not plan and save_t is None:
        raise ValueError("task tmatrix requires an output T-matrix path")
    # Explicitly retained T files always use the public complex128 format.
    native_t = bits == 32 and native_so3() and (
        (task == "analytic-average" and save_t is None) or (task == "tmatrix" and _ensemble_t)
    )
    rays, rolls = None, None
    replicas = 1
    if rqmc is not None:
        from . import orientation

        if task != "numeric-average" or euler is not None:
            raise ValueError("use --rqmc with numeric-average, without --euler")
        replicas, directions, turns = orientation.settings(rqmc, seed, sample_skip)
        if output_count is not None and (type(output_count) is not int or output_count < len(theta)):
            raise ValueError("invalid output angle count for randomized quadrature")
        if krylov and replicas * directions > 4096:
            raise ValueError("--krylov accepts at most 4096 RQMC rays per solve")
    elif seed or sample_skip or output_count is not None:
        raise ValueError("seed and sample_skip require randomized quadrature")
    L = 0
    if harmonic:
        x = mesh.report["radius_k"]
        L = math.ceil(x + 3.5 * x ** (1 / 3) + 2) if order is None else order
        if L < 1 or (not plan and L > 256):
            raise ValueError(f"angular order L={L} outside 1..256")
        q = 2 * L * (L + 2)
    elif rqmc is not None:
        rays, rolls = orientation.grid(rqmc, seed, sample_skip)
        q = 2 * len(rays)
    else:
        if euler is None and task == "numeric-average":
            euler = (16, 8, 12)
        rays, rolls = grid(incident, euler if task == "numeric-average" else None)
        q = 2 * len(rays)
    faces = len(mesh.triangles)
    corners = mesh.corners
    panel_modes = ("warp", "gemm", "tensor", "compact", "compact-tensor")
    if (gmres_panels not in panel_modes or
            (gmres_panels != "warp" and (not krylov or pfft_d6h in ("near", "lists")))):
        raise ValueError("--gmres-panels requires --krylov with uncompressed intervals")
    panel_mode = panel_modes.index(gmres_panels)
    if panel_mode >= 3 and gmres_window_mib is None:
        gmres_window_mib = 64
    if gmres_window_mib is not None and (
        not krylov or type(gmres_window_mib) is not int or not 1 <= gmres_window_mib <= 8192
    ):
        raise ValueError("--gmres-window-mib needs --krylov and an integer in 1..8192")
    if (type(gmres_coarse) is not int or not 0 <= gmres_coarse <= 256
            or (gmres_coarse and (not krylov or pfft_d6h in ("near", "lists")))):
        raise ValueError("--gmres-coarse requires --krylov, 0..256 and uncompressed intervals")
    if not isinstance(gmres_refine, bool) or (gmres_refine and not krylov):
        raise ValueError("--gmres-refine needs --krylov")
    if gmres_quadrature not in ("double", "mixed") or (gmres_quadrature != "double" and not krylov):
        raise ValueError("--gmres-quadrature requires --krylov and double or mixed")
    if (not (type(gmres_block) is int and 0 <= gmres_block <= 1024
             or type(gmres_block) is str and gmres_block == "auto")
            or (gmres_block and (not krylov or pfft_d6h in ("near", "lists")))):
        raise ValueError("--gmres-block requires --krylov, 0..1024 or auto and uncompressed intervals")
    if type(gmres_schur) is not bool or (gmres_schur and (
        mlfma != "tuned" or type(gmres_block) is not int or gmres_block % 32 or
        not 64 <= gmres_block <= 512 or gmres_coarse or gmres_refine or
        gmres_window_mib is not None or panel_mode
    )):
        raise ValueError("--gmres-schur needs tuned MLFMA, an explicit multiple of 32 in 64..512, "
                         "resident warp panels and no coarse or defect solve")
    if gmres_join_angle is not None and (
        not gmres_schur or type(gmres_join_angle) not in (int, float) or not 0 < gmres_join_angle <= 180
    ):
        raise ValueError("--gmres-join-angle requires --gmres-schur and an angle in (0, 180] degrees")
    if type(gmres_ray_pairs) is not bool or (gmres_ray_pairs and (
        not gmres_schur or rqmc is None or q % 4 or check <= 0 or gmres_recycle or gmres_check_period != 1
    )):
        raise ValueError("--gmres-ray-pairs needs --gmres-schur, even --rqmc rays, sampled checks, "
                         "no recycling and a restart check period of one")
    if gmres_seed is not None and (
        gmres_seed not in ("keep", "consume") or (session is None and not plan)
        or not gmres_schur or gmres_operator is not None
    ):
        raise ValueError("gmres_seed needs keep or consume in a Schur session without gmres_operator")
    if gmres_operator is not None and (
        gmres_operator not in ("keep", "consume") or (session is None and not plan)
        or not krylov or mlfma != "tuned" or panel_mode or gmres_coarse or gmres_refine
        or gmres_window_mib is not None
    ):
        raise ValueError("gmres_operator needs keep or consume in a resident tuned MLFMA session")
    if (type(gmres_recycle) is not int or type(gmres_check_period) is not int
            or not 1 <= gmres_check_period <= 32 or gmres_recycle < 0
            or (gmres_recycle and gmres_check_period != 1)
            or (not krylov and (gmres_recycle or gmres_check_period != 1))):
        raise ValueError("--krylov needs a check period of 1..32 and period 1 for recycling")
    if krylov:
        if (
            (rqmc is None and (task != "fixed" or q != 2))
            or bits != 32
            or device != "cuda"
            or density is None
            or gpu_weights is False
            or verify_gpu
            or split_smooth
            or (0 <= check < 16)
            or not (2 <= gmres_restart <= 1024 and 1 <= gmres_limit <= 100000)
            or not 1e-8 <= gmres_rtol <= 2e-5
            or not isinstance(gmres_restart, int)
            or gmres_recycle > gmres_restart // 2
            or not isinstance(gmres_limit, int)
        ):
            raise ValueError(
                "--krylov needs one fixed wave or --rqmc on CUDA FP32 with --density, "
                "--check >=16 or all, restart 2..1024, recycle <= restart/2, limit 1..100000 and rtol 1e-8..2e-5"
            )
        gpu_weights = True
    if max_patch_edge is not None and density is None:
        raise ValueError("--max-patch-edge requires --density")
    if density is not None:
        if pfft_d6h:
            from .krylov import column_orbit

            corners, parents, npnt, layout, dims = column_orbit(
                mesh, density, padding, edge, max(1.0, abs(complex(index, loss))), max_patch_edge
            )
            faces = len(corners)
        else:
            if krylov or stream_lu or max_patch_edge is not None:
                from .krylov import subdivide_patches

                corners, parents = subdivide_patches(
                    corners,
                    density,
                    padding,
                    max(1.0, abs(complex(index, loss))),
                    max_edge=max_patch_edge,
                    with_parents=True,
                )
                faces = len(corners)
            corners, npnt, layout, dims = patch_layout(corners, density, padding, edge, split_smooth)
        nu, nv, length = dims
        gpu_ok = (
            device == "cuda"
            and not split_smooth
            and (krylov or npnt <= 65535)
            and nu <= 32
            and nv <= 128
            and length * max(1.0, abs(complex(index, loss))) <= 128
        )
        degree = 3
    else:
        npnt = faces * (degree + 1) * (degree + 2) // 2
        gpu_ok = device == "cuda" and npnt <= 65535
    if stream_bits is not None and (
        not stream_lu or stream_bits not in (22, 32) or type(stream_bits) is not int
    ):
        raise ValueError("--stream-bits requires --stream-lu and 22 or 32")
    if lu_vram_gib is not None and (not stream_lu or type(lu_vram_gib) not in (int, float)
                                    or not 0 <= lu_vram_gib < 2**30):
        raise ValueError("--lu-vram-gib requires --stream-lu and a finite nonnegative cache limit")
    # A fallback changes the LU storage only. Explicit streams, custom
    # tiles and checks outside the streaming backend keep their own rules.
    if type(auto_stream) is not bool:
        raise ValueError("auto_stream requires a boolean")
    allow_stream = (
        auto_stream and not stream_lu and gpu_arrays_gib is not None and gpu_ok
        and harmonic and bits == 32 and density is not None and padding < 32
        and gpu_weights is not False and not verify_gpu and gpu_tile is None
        and (check < 0 or check >= 16)
    )
    if stream_lu:
        if (
            not gpu_ok
            or not harmonic
            or bits != 32
            or density is None
            or gpu_weights is False
            or verify_gpu
            or gpu_tile is not None
            or (0 <= check < 16)
        ):
            raise ValueError(
                "--stream-lu needs a harmonic FP32 CUDA patch solve with GPU quadrature, "
                "--check >=16 or all, without --gpu-tile or verify_gpu"
            )
        gpu_weights = True
    if tensor_lu:
        if (
            device != "cuda"
            or not harmonic
            or bits != 32
            or gpu_weights is False
            or verify_gpu
            or not gpu_ok
            or (not (stream_lu or allow_stream) and 4 * npnt > 65535)
            or (0 <= check < 16)
        ):
            raise ValueError(
                "--tensor-lu requires a harmonic FP32 CUDA solve with GPU quadrature, "
                "<=65535 rows per block, --check >=16 or all, and no verify_gpu"
            )
        gpu_weights = True
    if gpu_arrays_gib is not None:
        if (
            not math.isfinite(gpu_arrays_gib)
            or gpu_arrays_gib <= 0
            or gpu_tile is not None
            or device != "cuda"
            or (not harmonic and not krylov)
            or gpu_weights is False
            or verify_gpu
        ):
            raise ValueError(
                "--gpu-arrays-gib needs a positive budget, GPU quadrature and a harmonic CUDA or "
                "GMRES solve without --gpu-tile or verify_gpu"
            )
        gpu_weights = True
    if verify_gpu:
        gpu_weights = True
    if gpu_tile is not None:
        if (
            not isinstance(gpu_tile, int)
            or isinstance(gpu_tile, bool)
            or not 1 <= gpu_tile <= 65535
            or device != "cuda"
            or not harmonic
            or split_smooth
            or gpu_weights is False
            or verify_gpu
        ):
            raise ValueError(
                "--gpu-tile needs a width in 1..65535, CUDA, GPU quadrature "
                "and a harmonic solve without verify_gpu"
            )
        gpu_weights = True
        gpu_tile = min(gpu_tile, q)
    if gpu_weights is None:
        gpu_weights = gpu_ok and npnt >= 256
    if gpu_weights and not gpu_ok:
        raise ValueError(
            "GPU quadrature requires CUDA and <=65535 sites. With --density use no split, "
            "triangle orders <=32 by 128 and max(1,|m|) k D <=128. "
            "Subdivide the mesh or disable --gpu-weights and --gpu-tile."
        )
    resources = estimate(
        npnt,
        q,
        L,
        bits,
        threads,
        task == "analytic-average",
        len(theta),
        check < 0,
        gpu_weights,
        verify_gpu,
    )
    if native_t:
        resources["temporary_t_gib"] *= 0.5
    stream_rows = None
    stream_reason = None
    if allow_stream:
        if tensor_lu and 4 * npnt > 65535:
            stream_reason = "tensor_rows"
        else:
            # Probe a copy, so a rejected plan cannot leak resident-only
            # scratch estimates into the selected streaming plan.
            trial = resources.copy()
            try:
                gpu_tile, trial["gpu_array_gib"] = _device_arrays(
                    trial, npnt, L, bits, check, gpu_weights, None, gpu_arrays_gib, tensor_lu
                )
            except MemoryError:
                stream_reason = "gpu_arrays"
            else:
                resources = trial
                resources["gpu_array_budget_gib"] = gpu_arrays_gib
        if stream_reason:
            if max_patch_edge is None:
                from .krylov import subdivide_patches

                # Explicit --stream-lu must reproduce this exact grid,
                # including the triangle order and the computed quadrature.
                compatible = subdivide_patches(mesh.corners, density, padding, max(1., abs(complex(index, loss))))
                if len(compatible) != faces:
                    raise MemoryError("automatic streamed LU would change the surface grid. "
                                      "Set --max-patch-edge explicitly and recheck the grid.")
            stream_lu = True
    if krylov:
        from .krylov import block_regions, host_memory, memory

        regions = None if gmres_join_angle is None else block_regions(
            mesh.triangles, mesh.vertices, parents, gmres_join_angle
        )

        resources["gpu_array_budget_gib"] = gpu_arrays_gib or 12.0
        resources.update(
            memory(
                corners,
                layout,
                edge,
                reach,
                gmres_restart,
                parents,
                budget=resources["gpu_array_budget_gib"],
                recycle=gmres_recycle,
                block=gmres_block, coarse=gmres_coarse, panels=gmres_panels, schur=gmres_schur, regions=regions,
                check_period=gmres_check_period,
                window_mib=gmres_window_mib,
                pfft=pfft,
                pfft_d6h=pfft_d6h,
                pfft_batch=pfft_batch or 2,
                pfft_grouped=pfft_backend is not None,
                pfft_step=pfft_step, pfft_width=pfft_width, pfft_radius=pfft_radius,
                ml_index=index if mlfma else None,
                ml_compact=mlfma in ("compact", "tuned"),
                ml_tuned=mlfma == "tuned",
                ml_leaf=mlfma_leaf,
            )
        )
        resources["gmres_refine"] = gmres_refine
        resources["gmres_block_auto"] = gmres_block == "auto"
        gmres_block = resources["gmres_block_size"]
        resources["dense_equivalent_gib"] = resources.pop("matrix_gib")
        resources["approx_ram_gib"] = host_memory(resources, faces, q, check) + resources.get(
            "pfft_host_gib", 0
        )
        if mlfma:
            resources["approx_ram_gib"] += resources["mlfma_host_gib"]
        if gmres_ray_pairs:
            # One extra basis plus private source currents and preconditioner
            # scratch for the other incident direction. The wave arena is shared.
            words = 8 * npnt * (gmres_restart + 6) + gmres_restart
            words += 16 * resources["gmres_blocks"] * gmres_block
            resources["gmres_paired_work_bytes"] = words * 8
            resources["gpu_array_gib"] += words * 8 / GIB
            resources["approx_ram_gib"] += (npnt * 192 + 16 * gmres_restart * (gmres_restart + 8)) / GIB
        if gmres_seed is not None:
            # One bounded previous seed plus a possible replacement. Include
            # interpolation axes, a single output pair and direction keys.
            seed_bytes = (512 + 32 * q) * npnt
            if seed_bytes > 512 << 20:
                raise MemoryError("GMRES surface seed exceeds 512 MiB")
            resources["gmres_seed_gib"] = (
                (512 << 20) + (seed_bytes if gmres_seed == "keep" else 0)
                + 64 * npnt + (64 << 20)
            ) / GIB
            resources["approx_ram_gib"] += resources["gmres_seed_gib"]
        if resources["gpu_array_gib"] > resources["gpu_array_budget_gib"] and not plan:
            raise MemoryError(f"GMRES needs about {resources['gpu_array_gib']:.2f} GiB GPU arrays")
    elif stream_lu:
        stream_rows = _stream_arrays(
            resources, npnt, L, check, gpu_arrays_gib, stream_bits or 32, lu_vram_gib
        )
    elif device == "cuda" and not allow_stream:
        gpu_tile, resources["gpu_array_gib"] = _device_arrays(
            resources, npnt, L, bits, check, gpu_weights, gpu_tile, gpu_arrays_gib, tensor_lu
        )
        if gpu_arrays_gib is not None:
            resources["gpu_array_budget_gib"] = gpu_arrays_gib
    gpu_waves = bool(gpu_weights and L and (check >= 0 or gpu_tile or tensor_lu or stream_lu))
    if members is not None:
        extra = 64 * len(theta) * len(rays) / GIB
        resources["approx_ram_gib"] += 1.1 * extra
        resources["temporary_jones_gib"] = extra
    if rqmc is not None:
        # CPU thread partials and the native output are live together. In
        # Python the sample variance and NPZ export need separate work arrays.
        extent = 128 * len(theta) * replicas
        native = extent * (threads + 1 if device == "cpu" else 1)
        host = 128 * (output_count or len(theta)) * replicas * 5
        if output_count and output_count > len(theta):
            host += min(512, output_count) * len(theta) * 32
        resources["approx_ram_gib"] += (1.12 * max(native, host) + 96 * len(rays)) / GIB
        resources["temporary_rqmc_gib"] = extent / GIB
    budget = available()
    if memory_gib is not None:
        if not math.isfinite(memory_gib) or memory_gib <= 0:
            raise ValueError("memory limit must be finite and positive")
        budget = min(memory_gib * GIB, budget if budget is not None else math.inf)
    elif budget is not None:
        budget *= 0.82
    report = dict(
        method="facets",
        points=npnt,
        unknowns=4 * npnt,
        columns=q,
        ka=mesh.report.get("ka"),
        keep_t=save_t is not None,
        gpu_weights=gpu_weights,
        gpu_waves=gpu_waves,
        gpu_tile=gpu_tile,
        tensor_lu_requested=tensor_lu,
        stream_rows=stream_rows,
        task=task,
        device=device,
        threads=threads,
        bits=bits,
        degree=degree,
        order=L,
        quadrature=quad,
        reach=reach,
        index=index,
        loss=loss,
        wavelength_um=wavelength,
        theta_count=len(theta) if task != "tmatrix" else 0,
        mesh=mesh.report,
        resources=resources,
        host_budget_gib=budget / GIB if budget is not None else None,
        angular_order_supported=L <= 256,
    )
    if stream_reason:
        report["auto_stream_reason"] = stream_reason
    if krylov or stream_lu or max_patch_edge is not None:
        if stream_lu:
            report["stream_bits"] = stream_bits or 32
            report["lu_vram_gib"] = lu_vram_gib
        report["surface_patches"] = faces
        report["max_patch_edge"] = max_patch_edge
    if krylov:
        report.update(
            krylov=True, gmres_restart=gmres_restart, gmres_limit=gmres_limit, gmres_rtol=gmres_rtol,
            gmres_recycle=gmres_recycle, gmres_check_period=gmres_check_period, gmres_block=gmres_block,
            gmres_coarse=gmres_coarse, gmres_quadrature=gmres_quadrature, gmres_refine=gmres_refine,
            gmres_schur=gmres_schur, gmres_operator=gmres_operator, gmres_seed=gmres_seed,
            gmres_panels=gmres_panels,
        )
        if gmres_ray_pairs:
            report["gmres_ray_pairs"] = True
        if gmres_join_angle is not None:
            report["gmres_join_angle"] = gmres_join_angle
        if pfft_d6h:
            report["pfft_d6h"] = pfft_d6h
        if pfft:
            report.update(pfft_batch=pfft_batch or 2, pfft_backend=pfft_backend or "classic",
                          pfft_step=pfft_step, pfft_width=pfft_width, pfft_radius=pfft_radius)
        if mlfma:
            report["mlfma_mode"] = mlfma if isinstance(mlfma, str) else "standard"
            report["mlfma_leaf"] = mlfma_leaf
        if gmres_window_mib is not None:
            report["gmres_window_mib"] = gmres_window_mib
    if density is not None:
        report.update(
            method="patches",
            density=density,
            padding=padding,
            edge=edge,
            degree=None,
            split_smooth=split_smooth,
        )
    if not harmonic:
        report.update(rays=len(rays), rolls=len(rolls), orientations=len(rays) * len(rolls))
        if task == "fixed":
            describe_beams(report, incident, rays, members)
        elif rqmc is not None:
            report.update(
                rqmc=list(rqmc),
                seed=seed,
                sample_skip=sample_skip,
                quadrature_rule="scrambled Sobol and randomly shifted uniform rolls",
            )
        else:
            report["euler"] = list(euler)
    if plan:
        return Result(report, theta)
    if budget is not None and resources["approx_ram_gib"] * GIB > budget:
        raise MemoryError(
            f"need approximately {resources['approx_ram_gib']:.2f} GiB host RAM, "
            f"budget {budget / GIB:.2f} GiB"
        )
    scratch = Path(scratch or tempfile.gettempdir())
    scratch.mkdir(parents=True, exist_ok=True)
    needed = (resources["temporary_t_gib"] + resources.get("temporary_jones_gib", 0.0)) * GIB
    needed += resources.get("temporary_rqmc_gib", 0.0) * GIB
    if save_t is not None:
        save_t = Path(save_t)
        if save_t.exists():
            raise FileExistsError(save_t)
        save_t.parent.mkdir(parents=True, exist_ok=True)
        if save_t.parent.stat().st_dev != scratch.stat().st_dev and shutil.disk_usage(
            save_t.parent
        ).free < needed + (16 << 20):
            raise OSError("insufficient free disk space for saved T")
    if shutil.disk_usage(scratch).free < needed + mesh.corners.nbytes + (16 << 20):
        raise OSError("insufficient temporary disk space")
    matrix, jones, sampling = None, None, None
    with tempfile.TemporaryDirectory(prefix="bem-facets-", dir=scratch) as name:
        work = Path(name)
        if members is not None:
            check_member_space(work, members, len(theta), len(rays))
        options = [index, loss, wavelength, faces, degree, L, quad, reach, threads, bits, check]
        (work / "options").write_text(" ".join(map(str, options)) + "\n", encoding="ascii")
        np.ascontiguousarray(corners, dtype="<f8").tofile(work / "corners.bin")
        if density is not None:
            (work / "patches").write_text(layout)
        if gpu_weights:
            (work / "gpu_weights").touch()
        if krylov:
            capacity = int(resources["gpu_array_budget_gib"] * GIB)
            (work / "krylov").write_text(
                f"{gmres_restart} {gmres_limit} {gmres_rtol} {capacity}\n"
                + (f"policy {gmres_recycle} {gmres_check_period} {gmres_block}\n"
                   if gmres_recycle or gmres_check_period != 1 or gmres_block else "")
                + ("schur\n" if gmres_schur else "")
                + ("unite-rays\n" if gmres_ray_pairs else "")
                + (f"levels {gmres_coarse} {int(gmres_quadrature == 'mixed')}\n"
                   if gmres_coarse or gmres_quadrature == "mixed" else "")
                + ("refine\n" if gmres_refine else "")
                + (f"batches {panel_mode}\n" if panel_mode else "")
                + (f"fft {pfft_batch or 2} {(None, 'cufft', 'auto').index(pfft_backend)} "
                   f"{pfft_step} {pfft_width} {pfft_radius}\n"
                   if pfft_batch == 1 or pfft_backend or custom_fft else "")
                + (f"d6h-{pfft_d6h} " if pfft_d6h in ("near", "lists") else "")
                + ("adjacent " + " ".join(map(str, regions)) + "\n" if regions is not None else "")
                + " ".join(map(str, parents))
                + "\n",
                encoding="ascii",
            )
            if gmres_seed is not None:
                (work / "gmres_seed").write_text(gmres_seed + "\n", encoding="ascii")
            if gmres_operator is not None:
                (work / "gmres_operator").write_text(gmres_operator + "\n", encoding="ascii")
            if mlfma in ("compact", "tuned"):
                (work / "mlfma_compact").touch()
                if mlfma == "tuned":
                    (work / "mlfma_tuned").touch()
                if mlfma_leaf != 16:
                    (work / "mlfma_leaf").write_text(f"{mlfma_leaf}\n", encoding="ascii")
            if gmres_window_mib is not None:
                # The exact cuFFT work area is known only after making the
                # plans. Use the same conservative byte count on both sides
                # so the row cuts and host allocation match the preflight.
                reserve = f" {round(resources['pfft_gpu_gib'] * GIB)}" if pfft else ""
                (work / "gmres_window").write_text(f"{gmres_window_mib}{reserve}\n", encoding="ascii")
        if stream_rows:
            (work / "stream_lu").write_text(
                f"{stream_rows} {stream_bits or 32} {resources['stream_rhs_cache_bytes']}\n",
                encoding="ascii",
            )
        if tensor_lu:
            (work / "tensor_lu").touch()
        if native_t:
            (work / "native_t").touch()
        if gpu_tile:
            (work / "gpu_tile").write_text(f"{gpu_tile}\n", encoding="ascii")
        if verify_gpu:
            (work / "verify_gpu").touch()
        if not harmonic:
            save_grid(
                work / "directions",
                theta,
                rays,
                rolls,
                explicit=task == "fixed",
                members=members,
                replicas=replicas,
            )
        binary = solver_binary(device, pfft, mlfma)
        if index == 1 and loss == 0:
            report.update(no_contrast=True, points=npnt, unknowns=4 * npnt, columns=q, total_s=0.0)
            if harmonic:
                report.update(csca=0.0, cext=0.0, reciprocity=0.0, column_defect=0.0)
                if save_t is not None:
                    with (work / "t.bin").open("xb") as file:
                        file.truncate((8 if native_t else 16) * q * q)
            if task != "tmatrix":
                if rqmc is not None:
                    samples = np.zeros((replicas, len(theta), 4, 4))
                else:
                    matrix = np.zeros((len(theta), 4, 4))
        else:
            if session is not None:
                session.execute(work)
            else:
                process = subprocess.run(
                    [binary, work],
                    env=environment(threads),
                    stderr=subprocess.PIPE if quiet else None,
                    text=True,
                )
                if process.returncode:
                    raise RuntimeError(
                        f"{binary.name} exited with {process.returncode} {process.stderr or ''}"
                    )
            report.update(json.loads((work / "solver.json").read_text()))
            if mlfma and (
                not report.get("mlfma_applications")
                or report.get("mlfma_compact", False) != (mlfma in ("compact", "tuned"))
                or report.get("mlfma_tuned", False) != (mlfma == "tuned")
                or report.get("mlfma_leaf", 16) != mlfma_leaf
                or report["mlfma_local_pairs"] != resources["mlfma_local_pairs"]
                or report["mlfma_bytes"] != round(resources["mlfma_gpu_gib"] * GIB)
            ):
                raise RuntimeError(
                    "MLFMA tree does not match the plan "
                    f"(local pairs {report.get('mlfma_local_pairs')}/{resources['mlfma_local_pairs']}, "
                    f"bytes {report.get('mlfma_bytes')}/{round(resources['mlfma_gpu_gib'] * GIB)}, "
                    f"applications {report.get('mlfma_applications')})"
                )
            if pfft and (
                not report.get("pfft_applications")
                or report.get("pfft_batch_used", 2) != (pfft_batch or 2)
                or report.get("pfft_width_used", 12) != pfft_width
                or not math.isclose(report.get("pfft_step_used", 1.18), pfft_step)
                or not math.isclose(report.get("pfft_radius_used", 14.), pfft_radius)
                or bool(report.get("pfft_grouped")) != (pfft_backend is not None)
                or (pfft_backend != "auto" and report.get("pfft_fused_axes", 0))
            ):
                raise RuntimeError("rebuild facets_pfft for hybrid GMRES")
            if pfft_d6h in ("near", "lists") and (
                report.get("pfft_near_group") != 24
                or report.get("pfft_correction_group") != (24 if pfft_d6h == "lists" else 1)
                or report.get("gmres_storage_bytes") != round(resources["gmres_near_gib"] * GIB)
                or report.get("gmres_near_pairs") != resources["gmres_near_pairs"]
                or report.get("gmres_upload_bytes") != 0
            ):
                raise RuntimeError("pFFT D6h orbit storage differs from the plan")
            if krylov and panel_mode:
                # The planner allows one tile per interval. Execution packs
                # up to eight rows with the same source patch into a tile.
                rows, tiles = resources["gmres_intervals"], report.get("gmres_panel_tiles", 0)
                if (not tiles <= rows <= 8 * tiles or report.get("gmres_panel_bytes") !=
                        resources["gmres_panel_bytes"] - 32 * (rows - tiles)):
                    raise RuntimeError("inconsistent GMRES panel allocation")
            if krylov and (
                "gmres_planar_pairs" not in report
                or report.get("gmres_ray_stream") != resources["gmres_ray_stream"]
                or report.get("gmres_rhs_columns") != resources["gmres_rhs_columns"]
                or report.get("gmres_recycle_requested", 0) != gmres_recycle
                or report.get("gmres_check_period_requested", 1) != gmres_check_period
                or report.get("gmres_block_requested", 0) != gmres_block
                or report.get("gmres_schur_used", False) != gmres_schur
                or report.get("gmres_joined_regions", 0) != resources.get("gmres_region_count", 0)
                or (gmres_ray_pairs and (
                    report.get("gmres_paired_bytes") not in (0, resources["gmres_paired_work_bytes"])
                    or not 0 <= 2 * report.get("gmres_paired_products", -1) <= report["gmres_iterations"]
                    or (not report["gmres_paired_bytes"] and report["gmres_paired_products"])
                    or report["gmres_applications"] != (report["gmres_iterations"] + report["gmres_cycles"]
                                                        + report.get("gmres_initial_products", 0))))
                or (not gmres_ray_pairs and "gmres_paired_bytes" in report)
                or (gmres_seed is not None and (
                    report.get("gmres_seed_retained") != (gmres_seed == "keep")
                    or report.get("gmres_initial_products") not in (0, q // 2)
                    or not 0 <= report.get("gmres_initial_rejected", -1) <= report["gmres_initial_products"]
                    or not 0 <= report.get("gmres_interpolate_s", -1)
                    or report["gmres_applications"] != (report["gmres_iterations"] + report["gmres_cycles"]
                                                        + report["gmres_initial_products"])))
                or (gmres_seed is None and report.get("gmres_initial_products", 0))
                or (gmres_operator is not None and (
                    report.get("gmres_operator_retained") != (gmres_operator == "keep")
                    or type(report.get("gmres_operator_reused")) is not bool))
                or (gmres_operator is None and report.get("gmres_operator_reused", False))
                or report.get("gmres_panel_mode", 0) != panel_mode
                or (panel_mode and not 0 < report.get("gmres_panel_applications", 0) < report["gmres_applications"])
                or report.get("gmres_coarse_requested", 0) != gmres_coarse
                or report.get("gmres_mixed_quadrature", False) != (gmres_quadrature == "mixed")
                or (gmres_refine and (report.get("accumulation_bits") != 64
                    or report.get("defect_sites") != npnt or report.get("defect_rays") != q // 2
                    or report.get("correction_rtol") != 1.e-4
                    or not 0 <= report.get("correction_relative", -1) <= report["correction_rtol"]))
                or any(report.get(key, 0) != resources[key] for key in
                       ("gmres_blocks", "gmres_block_bytes", "gmres_block_setup_bytes",
                        "gmres_coarse_sites", "gmres_coarse_bytes", "gmres_coarse_setup_bytes"))
            ):
                raise RuntimeError("rebuild facets_cuda to enable --krylov and streamed rays")
            if gmres_window_mib is not None and (
                report.get("gmres_windows") != resources["gmres_windows"]
                or report.get("gmres_host_bytes") != round(resources["gmres_host_near_gib"] * GIB)
                or report.get("gmres_window_bytes") != round(resources["gmres_window_gib"] * GIB)
                or report.get("gmres_storage_bytes") != round(resources["gmres_near_gib"] * GIB)
                or report.get("gmres_upload_bytes")
                != (report["gmres_applications"] - (report.get("gmres_panel_applications", 0)
                    if panel_mode >= 3 else 0)) * report["gmres_host_bytes"]
            ):
                raise RuntimeError("inconsistent GMRES storage plan, check the facets_cuda build")
            if stream_lu and (
                report.get("stream_blocks") != resources["stream_blocks"]
                or report.get("stream_upper_bytes") != round(resources["stream_upper_gib"] * GIB)
                or report.get("stream_rhs_cache_request_bytes") != resources["stream_rhs_cache_bytes"]
                or not 0 <= report.get("stream_rhs_cache_bytes", -1) <= resources["stream_rhs_cache_bytes"]
                or not 0 <= report.get("stream_rhs_cache_rows", -1) <= resources["stream_rhs_cache_rows"]
                or not 0 <= report.get("stream_rhs_upload_saved_bytes", -1) <= resources["stream_rhs_upload_saved_bytes"]
            ):
                raise RuntimeError("rebuild facets_cuda to enable --stream-lu")
            if tensor_lu and not (report.get("tensor_lu") or report.get("lu_fallback")):
                raise RuntimeError("rebuild facets_cuda to enable --tensor-lu")
            if native_t and report.get("native_t_bytes") != 8 * q * q:
                raise RuntimeError("rebuild facets to enable native T scratch")
            if task == "analytic-average":
                before = time.monotonic()
                matrix = angular(work, L, wavelength, theta, threads, native_t)
                report["so3_s"] = time.monotonic() - before
            elif rqmc is not None:
                if report.get("rqmc_batches") != replicas:
                    raise RuntimeError("rebuild facets to enable randomized quadrature")
                samples = np.fromfile(work / "mean.bin", "<f8").reshape(replicas, len(theta), 4, 4)
            elif not harmonic:
                matrix = np.fromfile(work / "mean.bin", "<f8").reshape(len(theta), 4, 4)
        if rqmc is not None:
            matrix, report["orientation_error"], sampling = orientation.estimate(samples, theta)
            sampling["incident_frames_deg"] = np.rad2deg(rays[:, :3]).reshape(replicas, directions, 3)
        if task == "fixed":
            jones = fixed_output(work, report, theta, members)
        if jones is not None:
            forward = np.flatnonzero(theta == 0.0)
            if len(forward):
                report["cext_um2"] = (2 * wavelength * jones[forward[0]].diagonal().imag).tolist()
        if matrix is not None:
            if not np.isfinite(matrix).all() or np.min(matrix[:, 0, 0]) < 0:
                raise ArithmeticError("invalid Mueller output")
            at180 = np.flatnonzero(theta == 180.0)
            if len(at180):
                back = matrix[at180[0]]
                report["m11_back"] = float(back[0, 0])
                denom = back[0, 0] + back[1, 1]
                if denom > 0 and task != "fixed":
                    report["ldr"] = float((back[0, 0] - back[1, 1]) / denom)
        if save_t is not None:
            shutil.move(work / "t.bin", save_t)
            report["t_file"] = save_t.name
            dtype = "complex64" if native_t else "complex128"
            report["t_layout"] = f"{dtype}-little-endian-column-major-l-m-NM"
    report["wall_s"] = time.monotonic() - start
    return Result(report, theta, matrix, jones, sampling)


def save(result, folder, *, csv=True):
    """Compact arrays first, manifest last so interrupted output is detectable."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if result.matrix is not None:
        data = dict(
            theta_deg=result.theta,
            mueller_um2_per_sr=result.matrix,
            wavelength_um=result.report["wavelength_um"],
        )
        if result.jones is not None:
            data["jones_um"] = result.jones
        if result.orientation is not None:
            data.update(result.orientation)
        with (folder / "mueller.npz.tmp").open("wb") as file:
            np.savez_compressed(file, **data)
        (folder / "mueller.npz.tmp").replace(folder / "mueller.npz")
        if csv:
            names = ["theta_deg"] + ELEMENTS16
            np.savetxt(
                folder / "mueller.csv.tmp",
                np.column_stack((result.theta, result.matrix.reshape(-1, 16))),
                delimiter=",",
                header=",".join(names),
                comments="",
            )
            (folder / "mueller.csv.tmp").replace(folder / "mueller.csv")
            if result.orientation is not None:
                uncertainty = result.orientation
                names = ["theta_deg"]
                arrays = [result.theta]
                for key in ("standard_error", "halfwidth95"):
                    names.extend(f"{label}_{key}_um2_per_sr" for label in ELEMENTS16)
                    arrays.append(uncertainty[f"{key}_um2_per_sr"].reshape(-1, 16))
                np.savetxt(
                    folder / "orientation_error.csv.tmp",
                    np.column_stack(arrays),
                    delimiter=",",
                    header=",".join(names),
                    comments="",
                )
                (folder / "orientation_error.csv.tmp").replace(folder / "orientation_error.csv")
    (folder / "summary.json.tmp").write_text(
        json.dumps(result.report, indent=2, allow_nan=False) + "\n"
    )
    (folder / "summary.json.tmp").replace(folder / "summary.json")
