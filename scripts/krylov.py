"""Geometry and memory planning for large CUDA surface solves."""

import numpy as np


def subdivide_patches(corners, density, padding, scale, *, max_edge=None, with_parents=False):
    """Bisect only unsupported facets in their original plane, preserving winding."""
    if not (0 < density <= 100 and 0 <= padding < 32):
        raise ValueError("invalid CUDA patch density or padding")
    if len(corners) > 1000000:
        raise ValueError("too many triangles")
    if max_edge is not None and not (max_edge > 0.0 and np.isfinite(max_edge)):
        raise ValueError("the patch edge bound must be positive and finite")
    pending = list(enumerate(corners))
    pending.reverse()
    result = []
    parents = []
    while pending:
        parent, t = pending.pop()
        lengths = np.linalg.norm(t - t[[1, 2, 0]], axis=1)
        if (
            (max_edge is None or lengths.max() <= max_edge)
            and lengths.max() * scale <= 128.0
            and lengths.max() * density + padding <= 128
            and lengths.min() * density + padding <= 32
        ):
            result.append(t)
            parents.append(parent)
        else:
            if len(result) + len(pending) + 2 > 1000000 or lengths.max() <= 1.0e-14:
                raise ValueError("excessive CUDA patch subdivision")
            a, b, c = np.roll(t, -lengths.argmax(), axis=0)
            mid = (a + b) * 0.5
            pending.extend([(parent, np.array([mid, b, c])), (parent, np.array([a, mid, c]))])
    if with_parents:
        return np.array(result), np.array(parents, dtype=np.int32)
    return np.array(result)


def bands(rows, capacity, window):
    """Keep a prefix on device and stream whole target rows through one window.

    All arguments are in bytes. Use the same greedy cuts as the native solver.
    """
    ends = np.cumsum(rows, dtype=np.int64)
    total = int(ends[-1])
    if total <= capacity:
        return total, 0, 0
    largest = int(np.max(rows))
    if largest > window:
        raise ValueError(f"--gmres-window-mib must hold a complete target row ({largest} bytes)")
    first = int(np.searchsorted(ends, max(0, capacity - window), side="right"))
    resident = int(ends[first - 1]) if first else 0
    start = resident
    peak = count = 0
    while start < total:
        last = int(np.searchsorted(ends, start + window, side="right"))
        stop = int(ends[last - 1])
        peak = max(peak, stop - start)
        count += 1
        start = stop
    return resident, peak, count


def surface_bricks(xyz, dims):
    """Count the union of 12³ stencils in a directory of 4³ bricks."""
    shape = tuple((d + 3) // 4 for d in dims)
    directory = np.zeros(tuple(d + 1 for d in shape), dtype=np.int32)
    origin = ((xyz - xyz.min(axis=0)) / 1.18).astype(np.int64)
    lo, hi = origin // 4, (origin + 11) // 4 + 1
    for side in np.ndindex(2, 2, 2):
        index = tuple((hi if bit else lo)[:, i] for i, bit in enumerate(side))
        np.add.at(directory, index, (-1) ** sum(side))
    for axis in range(3):
        directory.cumsum(axis=axis, out=directory)
    return int(np.count_nonzero(directory)), int(np.prod(shape))


def memory(corners, layout, edge, reach, restart, parents, *, budget=12.0, window_mib=None, pfft=False, ml_index=None, ml_compact=False):
    """Count near intervals via a ball query and exact point-triangle distances."""
    from scipy.special import roots_legendre
    from scipy.spatial import cKDTree

    cache = {}

    def axis(k):
        if k not in cache:
            beta = 1.0 / np.cosh(edge / k)
            cache[k] = 0.5 * (1.0 + np.arcsin(beta * roots_legendre(k)[0]) / np.arcsin(beta))
        return cache[k]

    rules = [np.fromstring(line, sep=" ", dtype=int) for line in layout.splitlines()[1:]]
    counts = [int(rule[1:].sum()) for rule in rules]
    n = sum(counts)
    if n > 10000000:
        raise ValueError("too many surface sites for matrix-free CUDA")
    xyz = np.empty((n, 3))
    start = 0
    for (a, b, c), rule in zip(corners, rules):
        for v, m in zip(axis(rule[0]), rule[1:]):
            xyz[start : start + m] = a + v * (c - a) + (1 - v) * axis(m)[:, None] * (b - a)
            start += m
    if ml_index is not None:
        from .mlfma import Tree

        waves = Tree(xyz)
    tree = cKDTree(xyz)
    site_parent = np.repeat(parents, counts)
    near = packed = intervals = start = planar = 0
    by_target = np.repeat(np.asarray(counts, dtype=np.int64), counts) if window_mib else None
    for tri, count, parent in zip(corners, counts, parents):
        a, b, c = tri
        center = tri.mean(axis=0)
        radius = np.linalg.norm(tri - center, axis=1).max() + reach
        rows = np.array(tree.query_ball_point(center, radius + 1e-10), dtype=int)
        # Discard self, which is always corrected, even at zero reach.
        rows = rows[(rows < start) | (rows >= start + count)]
        pts = xyz[rows]
        start += count
        normal = np.cross(b - a, c - a)
        normal /= np.linalg.norm(normal)
        inside = np.ones(len(pts), dtype=bool)
        gap = np.full(len(pts), np.inf)
        for i in range(3):
            d = pts - tri[i]
            e = tri[(i + 1) % 3] - tri[i]
            inside &= (d @ np.cross(normal, e)) >= 0.0
            vec = d - np.clip((d @ e) / (e @ e), 0.0, 1.0)[:, None] * e
            gap = np.minimum(gap, np.einsum("ij,ij->i", vec, vec))
        gap[inside] = ((pts[inside] - a) @ normal) ** 2
        mask = gap < reach**2
        close = int(np.count_nonzero(mask))
        targets = rows[mask]
        if ml_index is not None:
            waves.panel(start - count, start, targets)
        flat = site_parent[targets] == parent
        same = int(np.count_nonzero(flat))
        if by_target is not None:
            by_target[targets] += count * np.where(flat, 1, 3)
        planar += count * (same + count)
        intervals += close + count
        near += count * (close + count)
        packed += count * (3 * close - 2 * same + count) * 32
    tables = n * (40 + 24) + 12 * intervals
    basis = 8 * ((restart + 3) * n * 8 + restart) + n * 128
    # Reserve quadrature work plus the per-patch interpolation tables. The
    # Arnoldi vectors and the quadrature scratch space are never live together.
    maps = sum(
        32 + 16 * int(rule[1]) + 8 * int(rule[1]) * int(rule[1:][rule[1:] != rule[1]].sum())
        for rule in rules
    )
    fixed = tables + max(basis, (256 << 20) + maps)
    # The tree owns memory for the whole GMRES solve, including streamed bands.
    extra = {}
    if ml_index is not None:
        extra = waves.plan(ml_index, compact=ml_compact)
        fixed += round(extra["mlfma_gpu_gib"] * 2**30)
    resident, stage, windows = packed, 0, 0
    if by_target is not None:
        by_target *= 32
        if int(by_target.sum()) != packed:
            raise ArithmeticError("inconsistent GMRES row lengths")
        resident, stage, windows = bands(by_target, int(budget * 2**30) - fixed, window_mib << 20)
    if pfft:

        def smooth(k):
            while True:
                x = k
                for d in (2, 3, 5, 7):
                    while x % d == 0:
                        x //= d
                if x == 1:
                    return k
                k += 1

        # Match experiments/pfft/native.cpp. Count a conservative union of
        # corrected panels and radius neighbours without building a pair list.
        a, b, c = (smooth(int(extent / 1.18) + 12) for extent in np.ptp(xyz, axis=0))
        cells = 8 * a * b * c
        arrays = 96 * ((a + 1) * (b + 1) * (c + 1) + cells // 4 + 32 * b * c)
        if pfft == "bricks":
            a = 4 * smooth((a + 3) // 4)
            if 8 * a * b * c > 2**31 - 1:
                raise MemoryError("pFFT indexing limit")
            used, total = surface_bricks(xyz, (a, b, c))
            arrays = 96 * ((a + 1) * (b + 1) * (c + 1) + 128 * used + 16 * b * c)
            arrays += 4 * (total + a * a)
            extra.update(pfft_bricks=used, pfft_total_bricks=total)
        pairs = near + int(tree.query_ball_point(xyz, 14.0, return_length=True).sum())
        fft = arrays + 8 * pairs + n * 768 + (128 << 20)
        extra.update(
            pfft_grid=[2 * a, 2 * b, 2 * c],
            pfft_gpu_gib=fft / 2**30,
            pfft_host_gib=(120 * (a + 1) * (b + 1) * (c + 1) + 24 * pairs + 256 * n) / 2**30,
        )
        fixed += fft
    return dict(
        **extra,
        gmres_near_pairs=near,
        gmres_planar_pairs=planar,
        gmres_near_gib=packed / 2**30,
        gmres_intervals=intervals,
        gmres_maps_bytes=maps,
        gmres_fixed_gib=fixed / 2**30,
        gmres_resident_gib=resident / 2**30,
        gmres_window_gib=stage / 2**30,
        gmres_host_near_gib=(packed - resident) / 2**30,
        gmres_windows=windows,
        gmres_vectors_gib=basis / 2**30,
        gpu_array_gib=(fixed + resident + stage) / 2**30,
    )


def host_memory(resources, patches, q, check):
    """Approximate host peak over assembly, solve, FP64 audit and radiation."""
    n = resources["points"]
    # Input / solution block, host geometry, patch axes, incoming FP64 probes.
    # For sampled GMRES, phase-coded checks and angular projection consume
    # a single ray at a time. Full checks retain the entire solution matrix.
    stream = check > 0 and q > 2
    columns = 2 if stream else q
    resources.update(gmres_ray_stream=stream, gmres_rhs_columns=columns)
    common = n * (32 * columns + 512) + patches * 1536 + resources["gmres_maps_bytes"]
    # Reuse the near list memory by releasing each band after assembly.
    prepare = 160 * resources["gmres_intervals"] + n * 96
    solve = round(resources["gmres_host_near_gib"] * 2**30)
    if stream:
        # Two coded source and solution columns in FP64 plus detector geometry.
        solve += n * (2 * 2 * 4 * 16 + 80) + (16 << 20)
    # Krylov checks run in batches of at most eight sites, after the operator
    # and its host coefficient cache have been released.
    checked = q if check < 0 else 2
    audit = 16 * (32 * 4 * n + 8 * n * checked + 32 * checked)
    return (1.10 * (common + max(prepare, solve, audit)) + (512 << 20)) / 2**30
