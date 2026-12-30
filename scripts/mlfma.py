"""Surface octree planning for the optional CUDA plane-wave operator."""

import math

import numpy as np
from scipy.spatial import cKDTree


class Tree:
    def __init__(self, xyz, leaf=16):
        if type(leaf) is not int or not 8 <= leaf <= 32:
            raise ValueError("MLFMA leaf edge must be an integer from 8 to 32")
        self.leaf = leaf
        self.xyz = xyz
        # The C++ and SciPy quadratures round symmetric nodes independently.
        # Snap the box index only. Physical positions and phases are unchanged.
        scaled = xyz / self.leaf
        face = np.rint(scaled)
        scaled = np.where(np.abs(scaled - face) <= 1e-11, face, scaled)
        self.cells, owner = np.unique(np.floor(scaled).astype(np.int64), axis=0, return_inverse=True)
        self.owner = owner.ravel()
        self.forced = set()

    def panel(self, start, end, targets):
        src = np.unique(self.owner[start:end])
        dst = np.union1d(src, self.owner[targets])
        self.forced.update((int(i), int(j)) for i in dst for j in src)

    def plan(self, index, *, compact=False, tuned=False):
        if tuned and not compact:
            raise ValueError("tuned waves require compact MLFMA")
        guard, taps, margin, extra = (5, 10, 2.6, 0) if compact else (8, 16, 3.4, 3)
        if tuned:
            margin = 1.5
        extent_limit = 5 if tuned else 4
        cells, owner, forced = self.cells, self.owner, self.forced
        levels = []
        while True:
            if len(cells) > 65535:
                raise MemoryError("MLFMA exceeds kernel limits")
            near = cKDTree(cells).query_ball_tree(cKDTree(cells), math.sqrt(guard - 0.5))
            near = [set(row) for row in near]
            for i, j in forced:
                near[i].add(j)
            levels.append((cells, owner, near))
            if cells.min() >= -extent_limit and cells.max() < extent_limit:
                break
            if len(levels) >= 6:
                raise MemoryError("MLFMA tree too deep")
            cells, owner = np.unique(cells // 2, axis=0, return_inverse=True)
            owner = owner.ravel()
            forced = {(int(owner[i]), int(owner[j])) for i, j in forced}

        counts = np.bincount(self.owner)
        local = np.array([counts[list(js)].sum() for js in levels[0][2]])
        direct = int(counts @ local)
        tables = 4 * (int(local.sum()) + len(counts) + 1)
        workspace = intermediate = extent = phase_bytes = 0
        data = []
        for h, (cells, owner, near) in enumerate(levels):
            if h + 1 < len(levels):
                _, parent, neighbors = levels[h + 1]
                sons = [[] for _ in neighbors]
                for i, j in enumerate(parent):
                    sons[j].append(i)
                lists = [set(t for j in row for t in sons[j]) for row in neighbors]
            else:
                parent = np.zeros(len(cells), dtype=int)
                lists = [set(range(len(cells)))]
            shifts = set()
            pairs = 0
            for i, js in enumerate(near):
                if not js <= lists[parent[i]]:
                    raise ArithmeticError("inconsistent MLFMA neighbors")
                far = list(lists[parent[i]] - js)
                pairs += len(far)
                if far:
                    shifts.update(map(tuple, np.abs(cells[far] - cells[i])))
            data.append(dict(boxes=len(cells), links=pairs, shifts=len(shifts), polar=[]))
        for k in (1, index):
            size = child = 0
            for h, ((cells, owner, _), row) in enumerate(zip(levels, data)):
                x = math.sqrt(3) * (self.leaf << h) * k
                n = math.ceil(x + margin * x ** (1 / 3) + 2) + extra
                if n > 1024:
                    raise MemoryError("MLFMA angular grid limit")
                row["polar"].append(n)
                d = 2 * n * n
                words = 4 * len(cells) * d
                # The GPU stores the three reflection flags in the source offset.
                tables += 8 * (len(cells) + 1) + 20 * len(owner) + 8 * row["links"]
                tables += 16 * d + 8 * d * row["shifts"]
                if h:
                    # All child-to-parent displacement phases on this grid.
                    tables += 8 * d * 8
                    phase_bytes += 8 * d * 8
                    low = data[h - 1]["polar"][-1]
                    temp = 4 * len(owner) * low * n
                    # Original code kept both polarizations in scratch and
                    # two whole trees. Retain that baseline for diagnostics.
                    intermediate = max(intermediate, 2 * temp)
                    # Stage one polarization before emitting its parent.
                    # During descent both polarizations share the same
                    # scratch by processing a bounded range of boxes.
                    workspace = max(workspace, size + temp + max(child, words))
                    # Longitude taps and their transpose are padded by row.
                    # The widest transposed row covers ceil(taps*n/low) samples.
                    width = (taps * n + low - 1) // low
                    tables += 4 * (3 * (low + n) + 2) + 8 * (4 * taps * n + 2 * low * width)
                size += words
                child = words
                workspace = max(workspace, size + words)
            extent = max(extent, size)
        size = tables + 8 * workspace
        return dict(
            mlfma_tree=data,
            mlfma_compact=bool(compact),
            mlfma_tuned=bool(tuned),
            mlfma_order_margin=margin,
            mlfma_root_extent=extent_limit,
            mlfma_leaf=self.leaf,
            mlfma_interpolation_taps=taps,
            mlfma_min_distance_squared=guard,
            mlfma_local_pairs=direct,
            mlfma_gpu_gib=size / 2**30,
            mlfma_workspace_bytes=8 * workspace,
            mlfma_phase_bytes=phase_bytes,
            mlfma_workspace_saved_bytes=8 * (2 * extent + intermediate - workspace),
            # Keep the allowance for unpacked host links and their upload copy.
            mlfma_host_gib=(tables + 8 * sum(row["links"] for row in data) + 256 * len(self.owner)) / 2**30,
        )
