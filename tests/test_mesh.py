"""Checks for topology, orientation, parsing and physical scaling."""

import struct
import numpy as np
import pytest

from scripts import mesh

TETRA = """v 0 0 0
v 1.3 0 0
v .17 1.14 0
v .04 .2 1.41
f 1 3 2
f 1/5/7 2/6/4 4
f 2 3 4
f -2 -4 -1
"""


def test_public_example_and_strict(tmp_path):
    sha = mesh.sha256(mesh.GREEK.read_bytes()).hexdigest()
    greek = mesh.load_mesh("greek", 1.1)
    r = greek.report
    assert (r["vertices"], r["triangles"], r["euler_characteristic"]) == (403, 802, 2)
    assert r["reoriented_triangles"] == 802 and len(r["removed_triangles"]) == 4
    assert r["sha256"] == sha and r["equivalent_radius_input"] == pytest.approx(123.37284, abs=0.00002)
    with pytest.raises(ValueError, match="zero-area"):
        mesh.load_mesh(mesh.GREEK, 1.1, strict=True)
    file = tmp_path / "clean.obj"
    greek.write(file)
    restored = mesh.load_mesh(file, 1.1, strict=True)
    np.testing.assert_allclose(restored.corners, greek.corners, atol=2.0e-15)
    with pytest.raises(FileExistsError):
        greek.write(file)
    assert mesh.sha256(mesh.GREEK.read_bytes()).hexdigest() == sha


def test_polygon_ear_clipping_and_winding(tmp_path):
    path = tmp_path / "concave.obj"
    base = [(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)]
    vertices = [f"v {x} {y} {z}" for z in (0, 1) for x, y in base]
    f = ["f 6 5 4 3 2 1", "f 7 8 9 10 11 12"]
    for i in range(6):
        j = (i + 1) % 6
        f.append(f"f {i + 1} {j + 1} {j + 7} {i + 7}")
    path.write_text("\n".join(vertices + f))
    shape = mesh.load_mesh(path, 2.4, strict=True)
    assert shape.report["volume_input"] == pytest.approx(3.0)
    assert shape.report["input_faces"] == 8 and shape.report["triangles"] == 20
    a, b, c = shape.corners.transpose(1, 0, 2)
    assert np.einsum("ij,ij->", np.cross(a, b), c) / 6 == pytest.approx(4 * np.pi * 2.4**3 / 3)


def test_equivalent_input_formats(tmp_path):
    src = tmp_path / "tetra.obj"
    src.write_text(TETRA)
    example = mesh.load_mesh(src, 0.8, strict=True)
    stream = bytearray(b"solid" + b" " * 75 + struct.pack("<I", 4))
    ascii_stl = ["solid tetra"]
    dat = ["0", "0", "180 360", ""]
    for v in example.corners:
        stream.extend(struct.pack("<12fH", 0.0, 0.0, 0.0, *v.ravel(), 0))
        ascii_stl += ["facet normal 0 0 0", "outer loop"]
        for p in v:
            dat.append(" ".join(map(str, p)))
            ascii_stl.append("vertex " + dat[-1])
        ascii_stl += ["endloop", "endfacet"]
        dat.append("")
    ascii_stl.append("endsolid tetra")
    for filename, raw in [
        ("binary.stl", stream),
        ("ascii.STL", "\n".join(ascii_stl).encode()),
        ("shape.dat", "\n".join(dat).encode()),
    ]:
        file = tmp_path / filename
        file.write_bytes(raw)
        copy = mesh.load_mesh(file, 0.8, strict=True)
        np.testing.assert_allclose(copy.corners, example.corners, atol=6.0e-8)
        assert copy.report["merged_vertices"] == 8
    dense = mesh.load_mesh(src, 0.8, ref=2)
    assert len(dense.triangles) == 64
    assert dense.report["area_k2"] == pytest.approx(example.report["area_k2"])


@pytest.mark.parametrize(
    "data,reason",
    [
        (TETRA + "f 1 2 3\n", "duplicate"),
        (TETRA.replace("f 1 3 2", ""), "two-manifold"),
        (TETRA.replace("f 1 3 2", "f 1 3 0"), "index"),
        (TETRA.replace(".17", "NaN"), "nonfinite"),
        (TETRA.replace("1.41", "0"), "volume|degenerate|self-intersection"),
        (TETRA.replace("f 1 3 2", "f 1 2 3 4"), "non-planar"),
    ],
)
def test_bad_files(tmp_path, data, reason):
    file = tmp_path / "bad.obj"
    file.write_text(data)
    with pytest.raises(ValueError, match=reason):
        mesh.load_mesh(file, 1.0)


def test_intersections_and_contact():
    v = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.2, 0.2, -0.2], [0.4, 0.4, 0.2], [0, 0.4, 0.1]], float
    )
    faces = np.arange(6).reshape(2, 3)
    with pytest.raises(ValueError, match="intersection"):
        mesh.check_intersections(v, faces)
    v[3:, 2] = 0
    with pytest.raises(ValueError, match="intersection"):
        mesh.check_intersections(v, faces)
    v[3:, 2] = 0.05
    mesh.check_intersections(v, faces)


def test_reorient_tetra(tmp_path):
    file = tmp_path / "mixed.obj"
    file.write_text(TETRA.replace("1 3 2", "1 2 3"))
    with pytest.raises(ValueError, match="normals"):
        mesh.load_mesh(file, 1.0, strict=True)
    assert mesh.load_mesh(file, 1.0).report["reoriented_triangles"] == 1
