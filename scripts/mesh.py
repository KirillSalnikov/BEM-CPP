"""Read, check and scale a closed orientable dielectric boundary.

OBJ polygons are triangulated in their own plane. Exact duplicate positions
are merged, repeated-index zero-area faces are recorded, and existing faces
are oriented consistently. Holes, touching shells and intersections are not
silently patched. Source files are never modified.
"""

from collections import defaultdict, deque
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import math
import struct

import numpy as np

from .cases import ASPECT

ROOT = Path(__file__).resolve().parents[1]
GREEK = ROOT / "examples/greek.obj"


@dataclass
class Mesh:
    vertices: np.ndarray
    triangles: np.ndarray
    report: dict

    @property
    def corners(self):
        return self.vertices[self.triangles]

    def write(self, path):
        with Path(path).open("x", encoding="utf-8") as file:
            file.write("# BEM-CPP normalized boundary, coordinates in 1/k0\n")
            np.savetxt(file, self.vertices, fmt="v %.17g %.17g %.17g")
            np.savetxt(file, self.triangles + 1, fmt="f %d %d %d")


def _triangulate(points, polygon):
    """Ears, with winding preserved. Concave planar polygons are allowed."""
    if len(polygon) == 3:
        return [polygon]
    if polygon[0] == polygon[-1]:
        polygon = polygon[:-1]
    if len(polygon) < 3 or len(set(polygon)) != len(polygon):
        raise ValueError("polygon has repeated vertices")
    xyz = np.asarray([points[k] for k in polygon])
    xyz -= xyz[0].copy()
    diameter = np.linalg.norm(xyz, axis=1).max()
    if not diameter > 0:
        raise ValueError("polygon has zero diameter")
    xyz /= diameter
    n = np.cross(xyz, np.roll(xyz, -1, axis=0)).sum(axis=0)
    if np.linalg.norm(n) < 1e-14:
        raise ValueError("polygon is degenerate or self-intersecting")
    if np.max(np.abs(xyz @ n)) > 1e-9 * np.linalg.norm(n):
        raise ValueError("non-planar polygon, supply explicit triangles")
    axis = int(np.argmax(np.abs(n)))
    xy = xyz[:, [(axis + 1) % 3, (axis + 2) % 3]]
    sign = np.sign(n[axis])

    def turn(a, b, p):
        x, y = xy[b] - xy[a]
        u, v = xy[p] - xy[a]
        return sign * (x * v - y * u)

    triangles = []
    todo = list(range(len(xy)))
    while len(todo) > 3:
        for i, b in enumerate(todo):
            a, c = todo[i - 1], todo[(i + 1) % len(todo)]
            if turn(a, b, c) <= 1e-14:
                continue
            if any(
                min(turn(a, b, q), turn(b, c, q), turn(c, a, q)) >= -1e-14
                for q in todo
                if q not in (a, b, c)
            ):
                continue
            triangles.append([polygon[a], polygon[b], polygon[c]])
            del todo[i]
            break
        else:
            raise ValueError("non-simple polygon cannot be triangulated")
    triangles.append([polygon[i] for i in todo])
    return triangles


def read_obj(raw):
    points, faces, count = [], [], 0
    for line_no, row in enumerate(raw.decode("utf-8-sig").replace("\\\n", " ").splitlines(), 1):
        fields = row.partition("#")[0].split()
        if not fields:
            continue
        try:
            if fields[0] == "v":
                if len(fields) < 4:
                    raise ValueError("vertex must contain x y z")
                point = list(map(float, fields[1:4]))
                if len(fields) == 5:
                    weight = float(fields[4])
                    if not weight:
                        raise ValueError("vertex at infinity")
                    point = [p / weight for p in point]
                if not all(map(math.isfinite, point)):
                    raise ValueError("nonfinite coordinate")
                points.append(point)
            elif fields[0] == "f":
                if len(fields) < 4:
                    raise ValueError("face must contain at least three indices")
                ids = [int(item.split("/")[0]) for item in fields[1:]]
                if not all(index and -len(points) <= index <= len(points) for index in ids):
                    raise ValueError("missing vertex or zero OBJ index")
                ids = [k - 1 if k > 0 else len(points) + k for k in ids]
                faces.extend(_triangulate(points, ids))
                count += 1
        except ValueError as exc:
            raise ValueError(f"OBJ line {line_no}: {exc}") from exc
    return np.asarray(points, float), np.asarray(faces, int), count


def read_stl(raw):
    number = struct.unpack_from("<I", raw, 80)[0] if len(raw) >= 84 else 0
    if number and len(raw) == 84 + 50 * number:
        fmt = np.dtype([("n", "<3f4"), ("v", "<f4", (3, 3)), ("padding", "<u2")])
        points = np.frombuffer(raw, dtype=fmt, count=number, offset=84)["v"].astype(float)
        points = points.reshape(-1, 3)
    else:
        try:
            rows = [r.split() for r in raw.decode("ascii").splitlines()]
            points = np.array([r[1:] for r in rows if r and r[0].lower() == "vertex"], float)
        except (ValueError, UnicodeError) as exc:
            raise ValueError("invalid or truncated STL") from exc
    if not len(points) or points.shape[1:] != (3,) or len(points) % 3:
        raise ValueError("incomplete STL triangles")
    return points, np.arange(len(points)).reshape(-1, 3), len(points) // 3


def read_dat(raw):
    """MBS facet list, zero symmetry flags and blank-separated polygons."""
    lines = raw.decode("utf-8-sig").splitlines()
    header = []
    vertices = []
    faces = []
    polygon = []
    count = 0
    for line_no, line in enumerate(lines + [""], 1):
        if line.lstrip().startswith("#"):
            continue
        fields = line.partition("#")[0].split()
        if len(header) < 3:
            if fields:
                header.append(list(map(float, fields)))
                if len(header) == 3 and (
                    header[:2] != [[0.0], [0.0]]
                    or len(header[2]) != 2
                    or not np.isfinite(header[2]).all()
                ):
                    raise ValueError("MBS DAT needs a full surface with header 0, 0, two angles")
            continue
        if fields:
            if len(fields) != 3:
                raise ValueError(f"DAT line {line_no} needs x, y and z")
            polygon.append(len(vertices))
            vertices.append(tuple(map(float, fields)))
        elif polygon:
            if vertices[polygon[0]] == vertices[polygon[-1]]:
                polygon.pop()
            if len(polygon) < 3:
                raise ValueError(f"incomplete DAT face {count + 1}")
            faces.extend(_triangulate(vertices, polygon))
            count += 1
            polygon = []
    return np.asarray(vertices, float), np.asarray(faces, int), count


def icosahedron():
    t = (1 + math.sqrt(5)) / 2
    v = np.array(
        [
            [-1, t, 0],
            [1, t, 0],
            [-1, -t, 0],
            [1, -t, 0],
            [0, -1, t],
            [0, 1, t],
            [0, -1, -t],
            [0, 1, -t],
            [t, 0, -1],
            [t, 0, 1],
            [-t, 0, -1],
            [-t, 0, 1],
        ],
        float,
    )
    f = np.array(
        [
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ]
    )
    return v / np.linalg.norm(v[0]), f, len(f)


def column(aspect, cavity_mu=0.0):
    if not 0 <= cavity_mu < 1:
        raise ValueError("--cavity-mu must be in [0,1)")
    # Horizontal distance across flats is sqrt(3), circumradius is one.
    a = np.arange(6) * (np.pi / 3)
    ring = np.stack((np.cos(a), np.sin(a), np.zeros_like(a)), axis=1)
    h = np.array([0.0, 0.0, math.sqrt(3) * aspect / 2])
    # Moving only the two central vertices preserves both sets of rim edges.
    apex = h * (1 - cavity_mu)
    vertices = np.vstack((ring - h, ring + h, -apex, apex))
    faces = []
    for i in range(6):
        j = (i + 1) % 6
        faces.extend([[i, j, j + 6], [i, j + 6, i + 6], [12, j, i], [13, i + 6, j + 6]])
    return vertices, np.array(faces), 18 if cavity_mu else 8


def subdivide(vertices, faces, sphere=False):
    a, b, c = faces.T
    edges = np.stack((faces, np.roll(faces, -1, axis=1)), axis=-1).reshape(-1, 2)
    edges, inverse = np.unique(np.sort(edges, axis=1), return_inverse=True, axis=0)
    d, e, f = (inverse.reshape(-1, 3) + len(vertices)).T
    midpoints = vertices[edges].mean(axis=1)
    if sphere:
        midpoints *= np.linalg.norm(vertices[0]) / np.linalg.norm(midpoints, axis=1)[:, None]
    return np.vstack((vertices, midpoints)), np.vstack(
        (np.c_[a, d, f], np.c_[b, e, d], np.c_[c, f, e], np.c_[d, e, f])
    )


def orient(vertices, faces):
    """Walk the dual graph and require a single disk-like fan at every vertex."""
    edge = defaultdict(list)
    incident = defaultdict(set)
    for i, face in enumerate(faces.tolist()):
        for a, b in zip(face, [face[1], face[2], face[0]]):
            edge[min(a, b), max(a, b)].append((i, a > b))
            incident[a].add(i)
    neighbors = [[] for _ in faces]
    for e, links in edge.items():
        if len(links) != 2:
            raise ValueError(f"expected a closed two-manifold, edge {e} has {len(links)} faces")
        (i, p), (j, q) = links
        neighbors[i].append((j, p == q))
        neighbors[j].append((i, p == q))
    for v, fan in incident.items():
        start = next(iter(fan))
        todo, visited = [start], {start}
        while todo:
            for j, _ in neighbors[todo.pop()]:
                if j in fan and j not in visited:
                    todo.append(j)
                    visited.add(j)
        if visited != fan:
            raise ValueError(f"nonmanifold vertex {v}, multiple disconnected fans")
    flip = np.full(len(faces), -1, int)
    components = []
    for first in range(len(faces)):
        if flip[first] != -1:
            continue
        flip[first] = 0
        queue = deque([first])
        component = []
        while queue:
            i = queue.popleft()
            component.append(i)
            for j, same in neighbors[i]:
                new = flip[i] ^ int(same)
                if flip[j] == -1:
                    flip[j] = new
                    queue.append(j)
                elif flip[j] != new:
                    raise ValueError("non-orientable surface")
        t = vertices[faces[component]]
        weights = np.where(flip[component], -1, 1)
        if np.sum(np.cross(t[:, 1], t[:, 2]) * t[:, 0] * weights[:, None]) < 0:
            flip[component] ^= 1
        components.append(component)
    if len(components) != 1:
        raise ValueError(f"expected one connected closed boundary, found {len(components)}")
    output = faces.copy()
    change = flip.astype(bool)
    output[change] = output[change][:, [0, 2, 1]]
    return output, int(change.sum()), len(edge)


def check_intersections(vertices, faces):
    """Separating-axis tests, including the coplanar edge normals.

    Pairs sharing an edge cannot intersect elsewhere unless the triangles
    overlap in their common plane. For a common vertex, discard just the
    infinitesimal contact before testing the closed triangles.
    """
    t = vertices[faces]
    lo, hi = t.min(1), t.max(1)
    axis = np.argmax(np.ptp(vertices, axis=0))
    order = np.argsort(lo[:, axis])
    sorted_x = lo[order, axis]
    candidates = []
    eps = 2.0e-13
    for j, i in enumerate(order):
        end = np.searchsorted(sorted_x, hi[i, axis] + eps, side="right")
        test = order[j + 1 : end]
        ids = test[np.all(hi[test] >= lo[i] - eps, axis=1) & np.all(lo[test] <= hi[i] + eps, axis=1)]
        candidates.extend((i, k) for k in ids)
    for offset in range(0, len(candidates), 1024):
        ids = np.array(candidates[offset : offset + 1024])
        a, b = t[ids[:, 0]].copy(), t[ids[:, 1]].copy()
        same = faces[ids[:, 0], :, None] == faces[ids[:, 1], None, :]
        # Trimming both triangles by the same small homothety also removes
        # shared edges, while coplanar interior overlap is still detected.
        shared = same.any(axis=(1, 2))
        for mesh in (a, b):
            mesh[shared] += 1.0e-8 * (mesh[shared].mean(1, keepdims=True) - mesh[shared])
        u, w = np.roll(a, -1, axis=1) - a, np.roll(b, -1, axis=1) - b
        x, y = np.cross(u[:, 0], u[:, 1])[:, None], np.cross(w[:, 0], w[:, 1])[:, None]
        normals = np.concatenate(
            (
                x,
                y,
                np.cross(x, u),
                np.cross(y, w),
                np.cross(u[:, :, None], w[:, None]).reshape(-1, 9, 3),
            ),
            axis=1,
        )
        norms = np.linalg.norm(normals, axis=2)
        p, q = (np.einsum("nik,njk->nij", r, normals) for r in (a, b))
        separated = (p.max(1) < q.min(1) - eps * norms) | (q.max(1) < p.min(1) - eps * norms)
        bad = np.flatnonzero(~separated.any(1))
        if len(bad):
            i, j = ids[bad[0]]
            raise ValueError(
                f"self-intersection or unresolved contact between faces {i + 1} and {j + 1}"
            )


def load_mesh(shape, ka, *, aspect=ASPECT, ref=0, strict=False, cavity_mu=0.0):
    if not (math.isfinite(ka) and ka > 0 and math.isfinite(aspect) and aspect > 0):
        raise ValueError("size and aspect ratio must be finite and positive")
    name = str(shape)
    path = None
    if cavity_mu and name not in ("prism", "sciice-column"):
        raise ValueError("--cavity-mu requires a built-in prism or sciice-column")
    if name == "sphere":
        vertices, faces, nfaces = icosahedron()
    elif name in ("sciice-column", "prism"):
        vertices, faces, nfaces = column(aspect, cavity_mu)
    else:
        path = GREEK if name == "greek" else Path(shape)
        raw = path.read_bytes()
        readers = {".obj": read_obj, ".stl": read_stl, ".dat": read_dat}
        if path.suffix.lower() not in readers:
            raise ValueError("provide a closed OBJ, STL or MBS DAT file")
        vertices, faces, nfaces = readers[path.suffix.lower()](raw)
    if not len(vertices) or not len(faces) or not np.isfinite(vertices).all():
        raise ValueError("mesh is empty or contains nonfinite coordinates")
    count, triangles = len(vertices), len(faces)
    unique, inverse = np.unique(vertices, axis=0, return_inverse=True)
    faces = inverse.reshape(-1)[faces]
    origin = unique.min(0) + np.ptp(unique, axis=0) / 2
    size = float(np.max(np.ptp(unique, axis=0)))
    if not size > 0 or not math.isfinite(size):
        raise ValueError("invalid object diameter")
    vertices = (unique - origin) / size
    a, b, c = vertices[faces].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    degenerate = np.flatnonzero(area == 0)
    if strict and len(degenerate):
        raise ValueError(f"input contains {len(degenerate)} zero-area triangles")
    faces = faces[area > 0]
    if not len(faces):
        raise ValueError("all faces have zero area")
    if len(np.unique(np.sort(faces, axis=1), axis=0)) != len(faces):
        raise ValueError("duplicate faces")
    used, ids = np.unique(faces.ravel(), return_inverse=True)
    faces = ids.reshape(-1, 3)
    vertices = vertices[used]
    faces, reversed_count, edges = orient(vertices, faces)
    if strict and reversed_count:
        raise ValueError("inconsistent or inward normals under --strict-mesh")
    check_intersections(vertices, faces)
    if ref < 0 or len(faces) * 4 ** min(16, ref) > 2_000_000:
        raise ValueError("unreasonable subdivision count")
    for _ in range(ref):
        vertices, faces = subdivide(vertices, faces, name == "sphere")
    t = vertices[faces]
    volume_terms = np.einsum("ij,ij->i", np.cross(t[:, 1], t[:, 2]), t[:, 0]) / 6
    volume = math.fsum(volume_terms)
    if not volume > 0:
        raise ValueError("positive enclosed volume required")
    center = (volume_terms[:, None] * t.sum(1)).sum(0) / (4 * volume)
    radius = np.cbrt(3 * volume / (4 * np.pi))
    vertices = (vertices - center) * (ka / radius)
    t = vertices[faces]
    tangent = t[:, 1] - t[:, 0]
    areas = np.linalg.norm(np.cross(tangent, t[:, 2] - t[:, 0]), axis=1) / 2
    max_edge = np.linalg.norm(t - np.roll(t, -1, axis=1), axis=2).max(1)
    report = dict(
        ka=float(ka),
        name=path.name if path else name,
        sha256=sha256(raw).hexdigest() if path else None,
        input_vertices=count,
        input_faces=nfaces,
        input_triangles=triangles,
        merged_vertices=count - len(unique),
        removed_triangles=(degenerate + 1).tolist(),
        reoriented_triangles=reversed_count,
        euler_characteristic=len(used) - edges + triangles - len(degenerate),
        ref=ref,
        vertices=len(vertices),
        triangles=len(faces),
        volume_input=volume * size**3,
        center_input=(origin + size * center).tolist(),
        equivalent_radius_input=radius * size,
        volume_k3=4 * np.pi / 3 * ka**3,
        area_k2=float(areas.sum()),
        radius_k=float(np.linalg.norm(vertices, axis=1).max()),
        max_edge_k=float(max_edge.max()),
        rms_edge_k=float(np.sqrt((max_edge**2).mean())),
        min_height_over_edge=float((2 * areas / max_edge**2).min()),
    )
    if cavity_mu:
        report.update(cavity_mu=cavity_mu, pit_depth_k=float(np.ptp(vertices[:, 2]) * cavity_mu / 2))
    return Mesh(vertices, faces, report)
