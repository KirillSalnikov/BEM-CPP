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


def memory(corners, layout, edge, reach, restart, parents):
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
    tree = cKDTree(xyz)
    site_parent = np.repeat(parents, counts)
    near = packed = intervals = start = planar = 0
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
        same = int(np.count_nonzero(site_parent[rows[mask]] == parent))
        planar += count * (same + count)
        intervals += close + count
        near += count * (close + count)
        packed += count * (3 * close - 2 * same + count) * 32
    tables = packed + n * (40 + 24) + 12 * intervals
    basis = 8 * ((restart + 3) * n * 8 + restart) + n * 128
    return dict(
        gmres_near_pairs=near,
        gmres_planar_pairs=planar,
        gmres_near_gib=packed / 2**30,
        gmres_vectors_gib=basis / 2**30,
        gpu_array_gib=(tables + max(basis, 256 << 20)) / 2**30,
    )
