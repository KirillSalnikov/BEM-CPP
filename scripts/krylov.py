"""Geometry and memory planning for large CUDA surface solves."""

import math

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


def column_orbit(mesh, density, padding, edge, scale, max_edge):
    """Tile one side quadrant and one half of a cap facet under D6h.

    Transform the final subdivision and its quadrature orders together.
    Re-triangulating equivalent faces independently would break node orbits.
    """
    from .facets import patch_layout
    from .prism import column_width

    report = mesh.report
    if (
        report.get("name") not in ("sciice-column", "prism")
        or report.get("sha256") is not None or report.get("ref", 0)
        or len(mesh.triangles) != 24
    ):
        raise ValueError("--pfft-d6h requires a built-in prism or sciice-column with --ref 0")
    mu = report.get("cavity_mu", 0.0)
    span = np.ptp(mesh.vertices, axis=0)
    aspect = report.get("aspect", span[2] / span[1])
    width = column_width(report["ka"], aspect, mu)
    radius = width / np.sqrt(3.0)
    half = 0.5 * width * aspect
    x, y = 0.5 * radius, -0.5 * width
    mid, corner = (0, y, 0), (x, y, 0)
    rim, tip = (0, y, half), (x, y, half)
    apex = (0, 0, (1 - mu) * half)
    seed = np.array([[mid, corner, tip], [mid, tip, rim], [apex, rim, tip]])
    sector = subdivide_patches(seed, density, padding, scale, max_edge=max_edge)
    sector, n, rule, dims = patch_layout(sector, density, padding, edge)
    if n * 24 > 10_000_000 or len(sector) * 24 > 1_000_000:
        raise ValueError("too many product patches or sites for --pfft-d6h")
    pieces = []
    for angle in np.arange(6) * (np.pi / 3):
        c, s = np.cos(angle), np.sin(angle)
        rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        for sy, sz in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            triangles = sector @ (rot @ np.diag([1, sy, sz])).T
            if sy * sz < 0:
                # Swap base endpoints. In the native solver the Gauss row
                # is then reversed, giving an exact permutation of sources.
                triangles = triangles[:, [1, 0, 2]]
            pieces.append(triangles)
    tri = np.concatenate(pieces)
    def volume(t):
        return np.sum(t[:, 0] * np.cross(t[:, 1], t[:, 2])) / 6

    if not (np.allclose(np.ptp(tri, axis=(0, 1)), span, rtol=1e-12, atol=1e-12)
            and np.isclose(volume(tri), volume(mesh.corners), rtol=1e-12, atol=0)):
        raise ValueError("--pfft-d6h changed the mesh volume or extent")
    # Keep every physical plane contiguous for the compact flat part.
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    planes, parent = np.unique(np.round(normal, 10), axis=0, return_inverse=True)
    if len(planes) != (18 if mu else 8):
        raise ValueError("could not separate D6h prism planes")
    parent = parent.ravel()
    order = np.argsort(parent, kind="stable")
    rows = rule.splitlines()[1:] * 24
    layout = f"{24*n} {edge} 0\n" + "\n".join(rows[j] for j in order) + "\n"
    return tri[order], parent[order].astype(np.int32), n * 24, layout, dims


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


def surface_bricks(xyz, dims, step=1.18, width=12):
    """Count the union of interpolation stencils in a directory of 4³ bricks."""
    shape = tuple((d + 3) // 4 for d in dims)
    directory = np.zeros(tuple(d + 1 for d in shape), dtype=np.int32)
    origin = ((xyz - xyz.min(axis=0)) / step).astype(np.int64)
    lo, hi = origin // 4, (origin + (width - 1)) // 4 + 1
    for side in np.ndindex(2, 2, 2):
        index = tuple((hi if bit else lo)[:, i] for i, bit in enumerate(side))
        np.add.at(directory, index, (-1) ** sum(side))
    for axis in range(3):
        directory.cumsum(axis=axis, out=directory)
    return int(np.count_nonzero(directory)), int(np.prod(shape))


def block_regions(triangles, vertices, parents, degrees):
    """Label edge-connected triangles of similar normal, only for the right inverse.

    The threshold is local to each edge. Name each region by the first
    child of its lowest input triangle in the subdivided list.
    """
    n = len(triangles)
    rank = list(range(n))
    edge_map = {}
    coords = np.asarray(vertices, dtype=float)[triangles]
    normal = np.cross(coords[:, 1] - coords[:, 0], coords[:, 2] - coords[:, 0])
    length = np.linalg.norm(normal, axis=1)
    if not (np.isfinite(length) & (length > 0)).all():
        raise ValueError("invalid normal for Schur region")
    normal /= length[:, None]
    cutoff = math.cos(math.radians(degrees))

    def root(i):
        while i != rank[i]:
            rank[i] = rank[rank[i]]
            i = rank[i]
        return i

    for j, tri in enumerate(triangles):
        for k in range(3):
            u, v = int(tri[k - 1]), int(tri[k])
            i = edge_map.setdefault((min(u, v), max(u, v)), j)
            if i != j and (degrees == 180 or normal[i] @ normal[j] >= cutoff):
                a, b = root(i), root(j)
                rank[max(a, b)] = min(a, b)
    # Bisection emits consecutive children. Input labels and child indices
    # differ as soon as the first triangle has been subdivided.
    roots = np.asarray([root(i) for i in range(n)], dtype=np.int32)
    return np.searchsorted(parents, roots[parents]).astype(np.int32)


def block_workspace(counts, n, steps, recycle, check_period, block, coarse=0, schur=False):
    """Bytes for Arnoldi plus a bounded setup of the two planar systems."""
    vectors = steps + 3 + 2 * recycle + int(recycle > 0)
    blocks = block_bytes = setup = 0
    if block or coarse:
        vectors += 1 + int(check_period > 1)
    basis = 8 * (vectors * n * 8 + steps) + n * 128
    if block:
        blocks = sum((count + block - 1) // block for count in counts)
        if blocks * block * 8 > 2147483392:
            raise MemoryError("local block indexing limit exceeded")
        width = 2 * block
        matrix = width**2 * 8
        block_bytes = 2 * blocks * matrix + blocks * block * (16 * 8 + 4)
        chunk = min(2 * blocks, (32 << 20) // matrix)
        if schur:
            if block % 32 or not 64 <= block <= 512 or blocks > 65535:
                raise ValueError("unsupported Schur block layout")
            block_bytes -= blocks * matrix
            matrix *= 2  # Batched assembly and Schur workspace before Arnoldi.
            if block == 512:
                # The basis does not coexist with the setup workspace.
                room = min(basis, 256 << 20) // (matrix + 4 * (width + 1) + 16)
                chunk = min(2 * blocks, max(chunk, room))
            chunk -= chunk % 2
        setup = block_bytes + chunk * (matrix + 4 * (width + 1) + 16)
    return basis, blocks, block_bytes, setup


def memory(
    corners, layout, edge, reach, restart, parents, *,
    budget=12.0, window_mib=None, pfft=False, ml_index=None, ml_compact=False, pfft_d6h=None, recycle=0,
    block=0, coarse=0, panels="warp", check_period=1, pfft_batch=2, pfft_grouped=False,
    pfft_step=1.18, pfft_width=12, pfft_radius=14., ml_leaf=16, ml_tuned=False, schur=False, regions=None,
):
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

        waves = Tree(xyz, leaf=ml_leaf)
    tree = cKDTree(xyz)
    site_parent = np.repeat(parents, counts)
    near = packed = intervals = start = planar = 0
    compressed = panels in ("compact", "compact-tensor")
    if compressed and window_mib is None:
        window_mib = 64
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
    # Each tile owns up to 8 corrected target rows from one source
    # patch. Budget the worst case, including every incomplete group.
    panel_bytes = 0 if panels == "warp" else (32 + 8 * 8) * intervals
    if compressed:
        panel_bytes += packed // 2 + 4 * intervals
    tables = n * (40 + 24) + 12 * intervals + panel_bytes
    # Arnoldi basis, two work vectors, pairs of corrections and their
    # operator images, plus the saved incoming residual when recycling.
    steps = restart + recycle
    # Reserve quadrature work plus the per-patch interpolation tables. The
    # Arnoldi vectors and the quadrature scratch space are never live together.
    maps = sum(
        32 + 16 * int(rule[1]) + 8 * int(rule[1]) * int(rule[1:][rule[1:] != rule[1]].sum())
        for rule in rules
    )
    fixed = tables
    # The tree owns memory for the whole GMRES solve, including streamed bands.
    extra = {}
    if ml_index is not None:
        extra = waves.plan(ml_index, compact=ml_compact, tuned=ml_tuned)
        fixed += round(extra["mlfma_gpu_gib"] * 2**30)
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
        lengths = np.ptp(xyz, axis=0) / pfft_step
        if np.max(lengths) >= 100000:
            raise MemoryError("pFFT indexing limit, use a larger step")
        a, b, c = (smooth(int(x) + pfft_width) for x in lengths)
        if pfft == "bricks":
            a = 4 * smooth((a + 3) // 4)
        # Grid indices are signed 32-bit on both paths. Offsets in the
        # separate list of corrections are 64-bit, included in n * 768.
        cells = 8 * a * b * c
        if cells > 2**31 - 1:
            raise MemoryError("pFFT indexing limit")
        if pfft == "bricks":
            used, total = surface_bricks(xyz, (a, b, c), pfft_step, pfft_width)
            arrays = 96 * (a + 1) * (b + 1) * (c + 1) + 48 * pfft_batch * (128 * used + 16 * b * c)
            arrays += 4 * (total + a * a)
            extra.update(pfft_bricks=used, pfft_total_bricks=total)
        else:
            arrays = 96 * (a + 1) * (b + 1) * (c + 1) + 48 * pfft_batch * (cells // 4 + 32 * b * c)
            if pfft_grouped:
                # Count the largest possible list before building it.
                cubes = ((a + 3) // 4) * ((b + 3) // 4) * ((c + 3) // 4)
                stencil = n * ((pfft_width + 6) // 4) ** 3
                if stencil > 2**31 - 1:
                    raise MemoryError("pFFT scatter list indexing limit")
                arrays += 4 * (cubes + 1 + stencil) + 16 * (b + c)
        pairs = near + int(tree.query_ball_point(xyz, pfft_radius, return_length=True).sum())
        # One signed 32-bit source index per correction. On the host,
        # allow capacity growth of a factor of two plus the packed copy.
        if pfft_d6h == "lists":
            # Round outwards. Allow for a last-bit difference in the radius
            # test when a translated or reflected source lands on the cut.
            pairs = (pairs + 23) // 24 + n
        metadata = 768 + 12 * max(0, pfft_width - 12)
        fft = arrays + 4 * pairs + n * metadata + (128 << 20)
        extra.update(
            pfft_grid=[2 * a, 2 * b, 2 * c],
            pfft_gpu_gib=fft / 2**30,
            pfft_host_gib=(120 * (a + 1) * (b + 1) * (c + 1) + 12 * pairs + (metadata - 512) * n) / 2**30,
        )
        if pfft_grouped:
            extra["pfft_host_gib"] += 4 * (2 * cubes + 1 + stencil) / 2**30
        fixed += fft
    # Keep whole target rows on the GPU only after accounting for *all*
    # long-range data. cuFFT workspace and the correction list are live
    # while the near window is being reused on every Krylov application.
    if pfft_d6h in ("near", "lists"):
        if n % 24 or packed % (24 * 32):
            raise ValueError("near rows do not form complete D6h orbits")
        if packed // (24 * 32) > 2**31 - 1:
            raise ValueError("compressed D6h near interactions exceed signed row indexing")
        # A signed row-reversal map for the local coefficients, optionally
        # 24 source permutations and one representative per FFT target.
        orbit_bytes = 4 * n + (100 * n if pfft_d6h == "lists" else 0)
        extra.update(d6h_near_full_gib=packed / 2**30, d6h_map_bytes=orbit_bytes)
        fixed += orbit_bytes
        packed //= 24
        # A representative may occur anywhere in the target order.
        # The compressed table must stay resident, including with a window.
        by_target = None
    # Evaluate alternatives without repeating the spatial search or the
    # FFT/MLFMA plan. Never evict a single near row for an automatic block.
    # Very small patches should not pay for padding out to a large inverse.
    coarse_sites = coarse_bytes = coarse_setup = 0
    if coarse:
        coarse_sites = sum((count + coarse - 1) // coarse for count in counts)
        if coarse_sites > 4096:
            raise MemoryError("increase --gmres-coarse to reduce the coarse system (max 4096 groups)")
        w = 4 * coarse_sites
        matrix = 8 * w * w
        coarse_bytes = coarse_sites * coarse * 8 + matrix + 6 * w * 8
        coarse_setup = coarse_bytes + 2 * matrix + 4 * (w + 1)
    full_near = min(window_mib << 20, packed) if compressed else packed
    # The tuned preconditioner can cut across children of one face.
    # Coarse groups and quadrature above still use per-triangle counts.
    block_counts = counts
    if regions is not None:
        block_counts = np.bincount(regions, weights=counts).astype(np.int64)
        block_counts = block_counts[block_counts > 0].tolist()
        extra["gmres_region_count"] = len(block_counts)
    elif ml_tuned:
        first = np.r_[0, np.flatnonzero(np.diff(parents)) + 1]
        block_counts = np.add.reduceat(counts, first).tolist()
    auto = block == "auto"
    for candidate in ((128, 64, 32, 0) if auto else (block,)):
        basis, blocks, block_bytes, setup = block_workspace(
            block_counts, n, steps, recycle, check_period, candidate, coarse, schur
        )
        scratch = max(coarse_bytes + max(basis + block_bytes, setup), coarse_setup, (256 << 20) + maps)
        if auto and candidate and (
            blocks * candidate > 2 * n or fixed + scratch + full_near > int(budget * 2**30)
        ):
            continue
        fixed += scratch
        break
    resident, stage, windows = packed, 0, 0
    if by_target is not None:
        by_target *= 32
        if int(by_target.sum()) != packed:
            raise ArithmeticError("inconsistent GMRES row lengths")
        capacity = 0 if compressed else int(budget * 2**30) - fixed
        resident, stage, windows = bands(by_target, capacity, window_mib << 20)
    return dict(
        **extra,
        gmres_panel_bytes=panel_bytes,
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
        gmres_blocks=blocks,
        gmres_block_size=candidate,
        gmres_block_bytes=block_bytes,
        gmres_block_setup_bytes=setup,
        gmres_coarse_sites=coarse_sites,
        gmres_coarse_bytes=coarse_bytes,
        gmres_coarse_setup_bytes=coarse_setup,
        gpu_array_gib=(fixed + resident + stage) / 2**30,
    )


def valid_product_counts(report, check_period):
    """Count GMRES products including seeds, FP64 refinement and deferred checks."""
    counts = [report.get("gmres_" + k) for k in ("iterations", "cycles", "estimated", "applications")]
    initial = report.get("gmres_initial_products", 0)
    correction = report.get("correction_iterations", 0)
    if any(type(n) is not int or n < 0 for n in (*counts, initial, correction)):
        return False
    iterations, cycles, estimated, applications = counts
    verified = cycles - estimated
    # Every active solve verifies both the first and the final cycle. At most
    # check_period - 1 projected restarts may separate successive verifications.
    return (cycles <= iterations + correction and bool(cycles) == bool(iterations + correction)
            and (verified > 0 or cycles == 0)
            and estimated <= max(0, verified - 1) * (check_period - 1)
            and applications == iterations + correction + verified + initial)


def check_execution(report, resources, binary, *, rays, check_period, rtol, seeded, refine):
    """Check the actual solver output against its independently computed plan."""
    for key in ("gmres_blocks", "gmres_block_bytes", "gmres_block_setup_bytes",
                "gmres_coarse_sites", "gmres_coarse_bytes", "gmres_coarse_setup_bytes"):
        if report.get(key) != resources[key]:
            raise RuntimeError(f"{binary}: {key}={report.get(key)}, expected {resources[key]}. "
                               "Rebuild the solver from the same sources as the planner.")
    initial = report.get("gmres_initial_products", None if seeded else 0)
    rejected = report.get("gmres_initial_rejected", None if seeded else 0)
    if (not valid_product_counts(report, check_period)
            or initial not in ((0, rays) if seeded else (0,))
            or type(rejected) is not int or not 0 <= rejected <= initial
            or report["gmres_cycles"] < rays - initial + rejected
            or ("correction_iterations" in report) != refine):
        keys = ("gmres_applications", "gmres_iterations", "gmres_cycles", "gmres_estimated",
                "gmres_initial_products", "gmres_initial_rejected", "correction_iterations")
        counts = {k: report.get(k) for k in keys}
        raise RuntimeError(f"{binary}: inconsistent GMRES product counts {counts}")
    residual = report.get("gmres_residual")
    if type(residual) not in (int, float) or not 0 <= residual <= rtol:
        raise RuntimeError(f"{binary}: GMRES residual {residual} outside [0, {rtol}]")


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
    prepare = (224 if resources.get("gmres_panel_bytes") else 160) * resources["gmres_intervals"] + n * 96
    if n >= 8192:
        # mapped::Engine keeps one pinned host window during sparse assembly.
        prepare += 24 << 20
    if "d6h_map_bytes" in resources:
        prepare += resources["d6h_map_bytes"] + n + patches * 24 * 4
    solve = round(resources["gmres_host_near_gib"] * 2**30)
    if resources.get("gmres_refine", False):
        # FP64 combined solution, both incident columns, their initial
        # solution and the same 8-target slab as the independent CPU audit.
        common += 16 * 4 * n * (columns + 4)
        solve += 16 * (32 * 4 * n + 32 * 2)
    if stream:
        # Two coded source and solution columns in FP64 plus detector geometry.
        solve += n * (2 * 2 * 4 * 16 + 80) + (16 << 20)
    # Krylov checks run in batches of at most eight sites, after the operator
    # and its host coefficient cache have been released.
    checked = q if check < 0 else 2
    audit = 16 * (32 * 4 * n + 8 * n * checked + 32 * checked)
    return (1.10 * (common + max(prepare, solve, audit)) + (512 << 20)) / 2**30
