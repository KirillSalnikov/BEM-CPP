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


class Session:
    """Run a sequence of surfaces in one process with a shared CUDA context.

    All matrices and job directories are local to a single solve. The context
    and OpenMP threads are torn down on exiting the with block. Use one client
    thread per session and avoid concurrent calls to the same worker.
    """

    def __init__(self, device="cpu", threads=1):
        if device not in ("cpu", "cuda") or not 1 <= threads <= 1024:
            raise ValueError("invalid device or thread count")
        self.device = device
        self.threads = threads
        self.process = None

    def __enter__(self):
        if self.process is not None:
            raise RuntimeError("session is already running")
        binary = ROOT / "build" / ("facets_cuda" if self.device == "cuda" else "facets")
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


def grid(incident, euler=None):
    """Incident rays (theta,phi,polarization,weight) and rolls, in radians."""
    if euler is None:
        beta, phi, psi = incident
        if not (0 <= beta <= 180 and np.isfinite(incident).all()):
            raise ValueError("invalid incident angles, the polar angle must be in [0,180]")
        return np.array([[*np.deg2rad(incident), 1.0]]), np.zeros(1)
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


def save_grid(path, theta, rays, rolls):
    with path.open("w") as file:
        print(len(rays), len(theta), len(rolls), file=file)
        for array in (rays, np.deg2rad(theta), rolls):
            np.savetxt(file, array, fmt="%.17g")


def angular(work, L, wavelength, theta, threads):
    """Haar average without imposing any plane of symmetry."""
    tfile = work / "t.bin"
    if tfile.stat().st_size != 16 * (2 * L * (L + 2)) ** 2:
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
            "compact",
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


def estimate(
    points, q, L, bits, threads, average, nt, full_residual=False, mapped_cuda=False, verify=False
):
    n = 4 * points
    matrix = (n * n + (2 if L else 1) * n * q + (q * q if L else 0)) * (bits // 4)
    work = 16 * (256 * n + 4 * n + nt * (threads + 1) * 8)
    # Mapped CUDA assembly goes straight to the resident LU buffer.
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
    for n, b in zip(nv.astype(int), lengths.min(1)):
        if n not in cache:
            beta = 1.0 / np.cosh(edge / n)
            cache[n] = 0.5 * (1.0 - np.arcsin(beta * roots_legendre(n)[0]) / np.arcsin(beta))
        nu = np.maximum(1, np.ceil(density * b * cache[n] + padding)).astype(int)
        layouts.append(" ".join(map(str, [n, *nu])))
        total += int(nu.sum())
    return corners, total, f"{total} {edge} {int(split_smooth)}\n" + "\n".join(layouts) + "\n"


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
    density=None,
    padding=1.0,
    edge=6.0,
    split_smooth=False,
    gpu_weights=None,
    verify_gpu=False,
    save_t=None,
    scratch=None,
    memory_gib=None,
    plan=False,
    quiet=False,
    session=None,
):
    """Run a dense collocation solve. Only an explicit save_t retains a large file."""
    start = time.monotonic()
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
    if not harmonic and (save_t is not None or order is not None):
        raise ValueError("a direct plane-wave calculation does not use a T-matrix")
    if task == "tmatrix" and not plan and save_t is None:
        raise ValueError("task tmatrix requires an output T-matrix path")
    rays, rolls = None, None
    L = 0
    if harmonic:
        x = mesh.report["radius_k"]
        L = math.ceil(x + 3.5 * x ** (1 / 3) + 2) if order is None else order
        if L < 1 or (not plan and L > 256):
            raise ValueError(f"angular order L={L} outside 1..256")
        q = 2 * L * (L + 2)
    else:
        if euler is None and task == "numeric-average":
            euler = (16, 8, 12)
        rays, rolls = grid(incident, euler if task == "numeric-average" else None)
        q = 2 * len(rays)
    faces = len(mesh.triangles)
    corners = mesh.corners
    if density is not None:
        corners, npnt, layout = patch_layout(corners, density, padding, edge, split_smooth)
        degree = 3
    else:
        npnt = faces * (degree + 1) * (degree + 2) // 2
    if verify_gpu:
        gpu_weights = True
    if gpu_weights is None:
        gpu_weights = False
        if device == "cuda" and density is not None and not split_smooth and npnt >= 256:
            lengths = np.linalg.norm(corners - np.roll(corners, -1, axis=1), axis=2)
            gpu_weights = bool(
                npnt <= 65535
                and lengths.max() * max(1.0, abs(complex(index, loss))) <= 128
                and density * lengths.max() + padding <= 128
                and density * lengths.min(1).max() + padding <= 32
            )
    if gpu_weights and (device != "cuda" or density is None or split_smooth):
        raise ValueError("mapped GPU quadrature needs --device cuda and a variable-order mesh")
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
    gpu_waves = bool(gpu_weights and L and check >= 0)
    if device == "cuda":
        resources["gpu_array_gib"] = max(
            resources["matrix_gib"],
            (4 * npnt) ** 2 * (bits // 4) / GIB + (0.25 if gpu_weights else 0.0),
        )
        if gpu_waves:
            pairs = (L + 1) * (L + 2) // 2
            seeds = (72 + 48 * (L + 1) + 8 * pairs) * npnt + 16 * (q + pairs)
            arrays = (4 * npnt) ** 2 + 8 * npnt * q
            resources["gpu_array_gib"] = max(
                resources["gpu_array_gib"], (arrays * (bits // 4) + seeds) / GIB
            )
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
            report["incident_deg"] = list(incident)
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
    needed = resources["temporary_t_gib"] * GIB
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
    matrix, jones = None, None
    with tempfile.TemporaryDirectory(prefix="bem-facets-", dir=scratch) as name:
        work = Path(name)
        options = [index, loss, wavelength, faces, degree, L, quad, reach, threads, bits, check]
        (work / "options").write_text(" ".join(map(str, options)) + "\n", encoding="ascii")
        np.ascontiguousarray(corners, dtype="<f8").tofile(work / "corners.bin")
        if density is not None:
            (work / "patches").write_text(layout)
        if gpu_weights:
            (work / "gpu_weights").touch()
        if verify_gpu:
            (work / "verify_gpu").touch()
        if not harmonic:
            save_grid(work / "directions", theta, rays, rolls)
        binary = ROOT / "build" / ("facets_cuda" if device == "cuda" else "facets")
        if index == 1 and loss == 0:
            report.update(no_contrast=True, points=npnt, unknowns=4 * npnt, columns=q, total_s=0.0)
            if harmonic:
                report.update(csca=0.0, cext=0.0, reciprocity=0.0, column_defect=0.0)
                if save_t is not None:
                    with (work / "t.bin").open("xb") as file:
                        file.truncate(16 * q * q)
            if task != "tmatrix":
                matrix = np.zeros((len(theta), 4, 4))
            if task == "fixed":
                jones = np.zeros((len(theta), 2, 2), dtype=complex)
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
            if task == "analytic-average":
                before = time.monotonic()
                matrix = angular(work, L, wavelength, theta, threads)
                report["so3_s"] = time.monotonic() - before
            elif not harmonic:
                matrix = np.fromfile(work / "mean.bin", "<f8").reshape(len(theta), 4, 4)
                if task == "fixed" and (work / "jones.bin").exists():
                    jones = np.fromfile(work / "jones.bin", "<c16").reshape(len(theta), 2, 2)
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
            report["t_layout"] = "complex128-little-endian-column-major-l-m-NM"
    report["wall_s"] = time.monotonic() - start
    return Result(report, theta, matrix, jones)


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
    (folder / "summary.json.tmp").write_text(
        json.dumps(result.report, indent=2, allow_nan=False) + "\n"
    )
    (folder / "summary.json.tmp").replace(folder / "summary.json")
