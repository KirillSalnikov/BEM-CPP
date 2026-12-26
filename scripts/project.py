"""Fixed particle orientation from a stored T, reading each block once.

Interleaved regular-wave indices are 2*(l*(l+1)+m-1)+1-p.
Use incoming and outgoing transverse bases independently of the surface solve.
"""

import json
import mmap
from pathlib import Path
import subprocess
import tempfile
import time
import numpy as np
from scipy.special import sph_harm_y_all
from threadpoolctl import threadpool_limits

from . import blocks, facets, prism
from .direct_so3 import mueller


class Harmonics:
    def __init__(self, order):
        self.order = order
        self.l = np.repeat(np.arange(1, order + 1), 2 * np.arange(1, order + 1) + 1)
        self.m = np.arange(len(self.l)) + 1 - self.l * (self.l + 1)
        self.scale = 1j ** (-self.l) * np.sqrt(4 * np.pi / (self.l * (self.l + 1)))

    def angles(self, d):
        """Return normalized (gradient-theta, gradient-phi) and frame."""
        x, y, z = d.T
        phi = np.arctan2(y, x)
        theta = np.arctan2(np.hypot(x, y), z)
        t = np.clip(theta, 1e-12, np.pi - 1.0e-12)
        _, grad = sph_harm_y_all(self.order, self.order, t, phi, diff_n=1)
        e = np.stack([z * np.cos(phi), z * np.sin(phi), -np.sin(theta)], axis=-1)
        h = np.stack([-np.sin(phi), np.cos(phi), np.zeros_like(phi)], axis=-1)
        g = grad[self.l, self.m, :, 0].T * self.scale
        f = grad[self.l, self.m, :, 1].T * (self.scale / np.sin(t)[:, None])
        return g, f, e, h

    def incident(self, d, a, b):
        if abs(d[2]) == 1.0 and np.hypot(*d[:2]) <= np.finfo(float).eps:
            # At either pole only |m|=1 has a nonzero transverse gradient.
            # Take the exact limit before choosing the polarization basis.
            # sin(pi) is nonzero in floating point. The meridian with phi=0
            # is convenient since a and b already contain the chosen roll.
            z = d[2]
            e, h = np.array([[z, 0., 0.]]), np.array([[0., 1., 0.]])
            live = abs(self.m) == 1
            g = np.zeros((1, len(self.l)), complex)
            ell, m = self.l[live], self.m[live]
            phase = np.array([1., -1j * z, -1., 1j * z])[ell % 4]
            g[0, live] = -.5 * m * phase * np.sqrt(2 * ell + 1)
            f = 1j * z * self.m * g
        else:
            g, f, e, h = self.angles(d[None])
        src = np.empty((2 * len(self.l), 2), complex)
        for j, t in enumerate((a, b)):
            u, v = e[0] @ t, h[0] @ t
            src[::2, j] = g[0] * u + f[0] * v
            src[1::2, j] = 1j * (g[0] * v - f[0] * u)
        return src.conj()

    def outgoing_batch(self, frames, theta, vectors, threads):
        executable = facets.ROOT / "build/far"
        if not executable.is_file():
            for axes, v in zip(frames, vectors):
                yield self.outgoing(*axes, theta, v, threads, native=False)
            return
        with tempfile.TemporaryDirectory(prefix="bem-project-") as name:
            work = Path(name)
            with (work / "outgoing.bin").open("wb") as file:
                for axes, v in zip(frames, vectors):
                    np.asarray(axes, dtype="<f8").tofile(file)
                    np.ascontiguousarray(v, dtype="<c16").tofile(file)
                np.deg2rad(theta).tofile(file)
            subprocess.run(
                [executable, work, str(self.order), str(threads), str(len(theta)), str(len(frames))],
                check=True,
                env=facets.environment(threads),
            )
            data = np.fromfile(work / "detected.bin", dtype="<c16").reshape(
                len(frames), len(theta), 2, 2
            )
        yield from data

    def outgoing(self, d, a, b, theta, vector, threads=1, native=True):
        if native:
            return next(self.outgoing_batch([(d, a, b)], theta, [vector], threads))
        result = np.empty((len(theta), 2, 2), complex)
        n = max(1, min(256, 750000 // len(self.l)))
        for start in range(0, len(theta), n):
            span = slice(start, start + n)
            t = np.deg2rad(theta[span])[:, None]
            s = d * np.cos(t) + a * np.sin(t)
            p = a * np.cos(t) - d * np.sin(t)
            g, f, e, h = self.angles(s)
            u = g @ vector[::2] - 1j * (f @ vector[1::2])
            v = f @ vector[::2] + 1j * (g @ vector[1::2])
            for i, polar in enumerate((p, b)):
                result[span, i] = (
                    u * np.sum(polar * e, axis=1)[:, None] + v * np.sum(polar * h, axis=1)[:, None]
                )
        return result


def _dense_product(table, rhs, width, out):
    """Read each large Fortran slab once, overlapping NVMe requests with BLAS."""
    import os
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor

    rows, cols = table.shape
    count = (cols + width - 1) // width
    workers = min(16, count - 1) if hasattr(os, "preadv") else 1
    # Keep one buffer for the product plus one per read. The variable-length
    # sector header need not align complex128. Aligned slabs also avoid a
    # hidden full-sector copy before BLAS. Each worker writes its own buffer.
    buffers = [np.empty((rows, width), dtype=table.dtype, order="F") for _ in range(workers + 1)]
    with open(table.filename, "rb", buffering=0) as stream, ThreadPoolExecutor(workers) as reader:
        def fetch(i):
            block = buffers[i % len(buffers)][:, : min(width, cols - i * width)]
            data = memoryview(block.T).cast("B")
            offset = table.offset + i * width * rows * table.itemsize
            while data:
                if hasattr(os, "preadv"):
                    n = os.preadv(stream.fileno(), [data], offset)
                else:
                    stream.seek(offset)
                    n = stream.readinto(data)
                if not n:
                    raise ValueError("short read in stored T matrix")
                data = data[n:]
                offset += n
            return block

        queue = deque(reader.submit(fetch, i) for i in range(workers))
        for i, first in enumerate(range(0, cols, width)):
            # i + workers uses the slot of the PREVIOUS, completed product.
            # Consume in column order even when reads finish out of order.
            if i + workers < count:
                queue.append(reader.submit(fetch, i + workers))
            block = queue.popleft().result()
            out += block @ rhs[first : first + width]


def apply_columns(table, rhs, *, slab_bytes=4 << 20):
    """Apply a column-major mapped T once, skipping exactly zero input rows.

    The packed disk header need not align complex128. Bound any alignment
    copy and the active file pages, even if a sector is larger than RAM.
    """
    rows, cols = table.shape
    if len(rhs) != cols or rhs.ndim != 2 or slab_bytes <= 0:
        raise ValueError("invalid T product")
    width = max(1, slab_bytes // (rows * table.dtype.itemsize))
    nonzero = np.flatnonzero(np.any(rhs, axis=1))
    out = np.zeros((rows, rhs.shape[1]), dtype=np.complex128)
    if 2 * len(nonzero) < cols:
        # In particular, axial illumination reads only O(L) columns.
        for first in range(0, len(nonzero), width):
            ids = nonzero[first : first + width]
            out += table[:, ids] @ rhs[ids]
    elif (
        cols > width
        and isinstance(table, np.memmap)
        and table.mode == "r"
        and table.filename is not None
        and table.flags.f_contiguous
        and isinstance(table.base, mmap.mmap)
    ):
        _dense_product(table, rhs, width, out)
    else:
        for first in range(0, cols, width):
            part = slice(first, first + width)
            out += table[:, part] @ rhs[part]
    return out


def response(source, meta, src):
    order = meta["order"]
    if meta.get("t_file") == "tmatrix.bin":
        file = source / "tmatrix.bin"
        if file.stat().st_size != src.shape[0] ** 2 * 16:
            raise ValueError("invalid dense T size")
        t = np.memmap(file, dtype="<c16", mode="r", shape=(len(src), len(src)), order="F")
        return apply_columns(t, src)
    out = np.zeros_like(src)
    key = None
    for s in range(4):
        for h in range(2):
            spec, l, m, t = blocks.load(
                source / f"s{s}p{h}.bin", expected_mu=meta.get("cavity_mu", 0.0)
            )
            if key is None:
                key = spec[:3]
            if spec[:3] != key or spec[3:] != (s, h) or l[-1] != order:
                raise ValueError(f"inconsistent sector s{s}p{h}")
            p = (l + m + h) % 2
            # The +s and -s partners share the same disk block. Form
            # a single wider product so both use each page on the first pass.
            plus = 2 * (l * (l + 1) + m - 1) + 1 - p
            if s in (1, 2):
                minus = 2 * (l * (l + 1) - m - 1) + 1 - p
                phase = (1 - 2 * p)[:, None]
                rhs = np.column_stack((src[plus], phase * src[minus]))
                pair = apply_columns(t, rhs)
                out[plus] = pair[:, : src.shape[1]]
                out[minus] = phase * pair[:, src.shape[1] :]
            else:
                out[plus] = apply_columns(t, src[plus])
            del t
    return out


def meridian(harmonic, d, a, b, theta, vector, threads, direct=False):
    """The rotating detector frame is a single SO(2) subgroup of SO(3).

    Each outgoing degree l in this frame has frequencies -l,...,l, even
    when the incident ray is oblique. Sample the full circle at 2*L+1
    nodes, before forming quadratic Mueller elements. A half circle alone
    would mix odd and even contributions at a fixed particle orientation.
    """
    n = 2 * harmonic.order + 1
    if direct or len(theta) <= n:
        return harmonic.outgoing(d, a, b, theta, vector, threads), len(theta)
    grid = 360.0 * np.arange(n) / n
    values = harmonic.outgoing(d, a, b, grid, vector, threads)
    return fourier(values, theta), n


def fourier(values, theta):
    """Trigonometric polynomial on an odd grid spanning the whole circle."""
    n = len(values)
    L = n // 2
    tail = values.shape[1:]
    coeff = np.fft.fft(values, axis=0) / n
    if np.array_equal(theta, np.linspace(0.0, 180.0, len(theta))):
        count = 2 * (len(theta) - 1)
        full = np.zeros((count, *tail), complex)
        full[: L + 1], full[-L:] = coeff[: L + 1], coeff[-L:]
        return np.fft.ifft(full, axis=0, norm="forward")[: len(theta)]
    freq = np.rint(n * np.fft.fftfreq(n))
    out = np.empty((len(theta), *tail), complex)
    for first in range(0, len(theta), 512):
        loc = slice(first, first + 512)
        phase = np.exp(1j * np.deg2rad(theta[loc, None]) * freq)
        out[loc] = (phase @ coeff.reshape(n, -1)).reshape(-1, *tail)
    return out


def frame(incident):
    rays, _ = facets.grid(incident)
    beta, phi, psi, _ = rays[0]
    d = np.array([np.sin(beta) * np.cos(phi), np.sin(beta) * np.sin(phi), np.cos(beta)])
    v = np.array([-np.sin(phi), np.cos(phi), 0.0])
    a = np.cross(v, d) * np.cos(psi) + v * np.sin(psi)
    return d, a, np.cross(d, a)


def metadata(source):
    meta = json.loads((source / "summary.json").read_text())
    if (source / "s0p0.bin").is_file():
        cfg = json.loads((source / "surface.json").read_text())
        meta.update(
            order=cfg["order"],
            wavelength_um=cfg["wavelength"],
            method="d6h",
            ka=cfg["ka"],
            index=cfg["index"],
            aspect=cfg["aspect"],
            cavity_mu=cfg.get("cavity_mu", 0.0),
        )
    elif meta.get("t_file") != "tmatrix.bin":
        raise ValueError("нет T-матрицы, добавьте --save-t или --task tmatrix")
    if not 1 <= meta["order"] <= prism.NATIVE_MAX_DEGREE:
        raise ValueError("invalid stored order")
    return meta


def evaluate_many(source, incidences, theta, threads=1, *, direct=False, members=None, batch=16):
    """Apply the same T to one or more beams, with optional orientation weights."""
    start = time.monotonic()
    source = Path(source)
    meta = metadata(source)
    theta = facets.angles_array(theta)
    table, weights = facets.beams(incidences)
    if not 1 <= batch <= 16:
        raise ValueError("batch must be in 1..16")
    # For a weighted set we can accumulate Mueller elements on a
    # 4L+1 point lattice, then interpolate the sum only once.
    aggregate = len(table) > 1 and members is None
    n = (4 if aggregate else 2) * meta["order"] + 1
    reconstruct = not direct and len(theta) > n
    grid = 360.0 * np.arange(n) / n if reconstruct else theta
    ns = len(grid)
    result = np.zeros((ns if aggregate else len(theta), 4, 4))
    common = {
        k: meta[k]
        for k in (
            "wavelength_um",
            "order",
            "method",
            "ka",
            "index",
            "loss",
            "shape",
            "radius_um",
            "aspect",
            "cavity_mu",
        )
        if k in meta
    }
    common.update(device="cpu", threads=threads, source=str(source))
    projection = 0.0
    radiation = 0.0
    reads = 0
    with threadpool_limits(threads):
        harmonic = Harmonics(meta["order"])
        for begin in range(0, len(table), batch):
            subset = table[begin : begin + batch]
            frames = [frame(row[:3]) for row in subset]
            # Roll only changes the polarization basis at incidence.
            # Multiply T by each distinct beam direction just once per batch.
            idx = {}
            cols = []
            angles = []
            for row, axes in zip(subset, frames):
                key = tuple(row[:2])
                if key not in idx:
                    idx[key] = len(cols), row[2]
                    cols.append(harmonic.incident(*axes))
                k, base = idx[key]
                angles.append((2 * k, np.deg2rad(row[2] - base)))
            src = np.column_stack(cols)
            mid = time.monotonic()
            vectors = response(source, meta, src)
            projection += time.monotonic() - mid
            reads += 1
            tick = time.monotonic()

            def rotated():
                for offset, psi in angles:
                    v = vectors[:, offset : offset + 2]
                    if psi == 0.0:
                        yield v
                    else:
                        c, s = np.cos(psi), np.sin(psi)
                        yield v @ np.array([[c, -s], [s, c]])

            for i, out in enumerate(harmonic.outgoing_batch(frames, grid, rotated(), threads), begin):
                if reconstruct and not aggregate:
                    out = fourier(out, theta)
                j = -1j * (meta["wavelength_um"] / (2 * np.pi)) * out
                m = mueller(j)
                result += weights[i] * m
                radiation += time.monotonic() - tick
                if members is not None:
                    row = dict(
                        **common,
                        task="fixed",
                        incident_deg=table[i, :3].tolist(),
                        weight=float(weights[i]),
                        radiation_samples=ns,
                        theta_count=len(theta),
                    )
                    facets.save(facets.Result(row, theta, m, j), Path(members) / f"{i:05d}", csv=False)
                tick = time.monotonic()
    if reconstruct and aggregate:
        result = fourier(result, theta).real
    r = dict(
        **common,
        task="fixed" if len(table) == 1 else "weighted-average",
        orientations=len(table),
        projection_s=projection,
        radiation_s=radiation,
        radiation_samples=ns,
        batches=reads,
        wall_s=time.monotonic() - start,
    )
    if len(table) == 1:
        r.update(incident_deg=table[0, :3].tolist())
    else:
        r.update(weights=weights.tolist(), incidents_deg=table[:, :3].tolist())
    return facets.Result(r, theta, result, j if len(table) == 1 else None)


def evaluate(source, incident, theta, threads=1, *, direct=False):
    return evaluate_many(source, [incident], theta, threads, direct=direct)
