"""Interrupt the real ensemble reducer between member commits and resume it."""

import json

import numpy as np
import pytest

from scripts import bem_cli
from scripts.ensemble_checkpoint import Checkpoint, locked


def call(path, *extra):
    command = [
        "ensemble",
        "--shapes",
        "sphere",
        "prism",
        "sphere",
        "--ka",
        0.9,
        "--index",
        "1.465+0.009i",
        "--ref",
        0,
        "--degree",
        1,
        "-j",
        1,
        "--ntheta",
        19,
        "--out",
        path,
        "--scratch",
        path.parent / "scratch",
        *extra,
    ]
    bem_cli.main(list(map(str, command)))


def fail(*args):
    with pytest.raises(SystemExit) as exc:
        call(*args)
    assert exc.value.code != 0


def interrupt(monkeypatch, path, count, *options):
    original = Checkpoint.commit

    def stop_after_commit(self, i, result):
        original(self, i, result)
        if i == count - 1:
            raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(Checkpoint, "commit", stop_after_commit)
        with pytest.raises(KeyboardInterrupt):
            call(path, "--keep-members", *options)
    assert len(list((path / "members").glob("*/member.sha256"))) == count
    assert not (path / "summary.json").exists()
    assert not list(path.parent.rglob("*.bin"))
    assert not list((path.parent / "scratch").iterdir())


@pytest.mark.parametrize("so3,n", [(0, 1), (1, 2), (1, 3)])
def test_resumed_average_is_identical(monkeypatch, tmp_path, so3, n):
    path = tmp_path / "повтор расчёта"
    options = ["--so3-threads", so3]
    interrupt(monkeypatch, path, n, *options)
    first = path / "members/00000/summary.json"
    initial = first.stat().st_mtime_ns
    fail(path, "--keep-members", *options)
    for mismatch in (
        ["--L", 10],
        ["--ntheta", 20],
        ["--index", 1.4],
        ["--fp64"],
        ["--shapes", "sphere", "sphere", "prism"],
    ):
        fail(path, "--resume", *options, *mismatch)
    with locked(path, True):
        fail(path, "--resume", *options)
    call(path, "--resume", *options)
    assert first.stat().st_mtime_ns == initial
    result = json.loads((path / "summary.json").read_text())
    assert result["reused_members"] == n and result["calculated_members"] == 3 - n
    fail(path, "--resume", *options)
    whole = tmp_path / "whole"
    call(whole, *options)
    assert not list(tmp_path.rglob("*.bin"))
    a, b = [bem_cli.load_angles(x) for x in (path, whole)]
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])
    other = json.loads((whole / "summary.json").read_text())
    for key in ("csca", "cext", "ldr", "m11_back"):
        assert result[key] == other[key]


@pytest.mark.parametrize("file", ["summary.json", "mueller.npz", "member.sha256"])
def test_resume_verifies_completed_results(monkeypatch, tmp_path, file):
    path = tmp_path / "partial"
    interrupt(monkeypatch, path, 1)
    target = path / "members/00000" / file
    data = target.read_bytes() + b"bad"
    target.write_bytes(data)
    fail(path, "--resume")
    assert target.read_bytes() == data
    assert not (path / "members/00001").exists()


def test_resume_does_not_replace_an_unrelated_directory(tmp_path):
    other = tmp_path / "mueller.npz"
    other.write_bytes(b"other")
    fail(tmp_path, "--resume")
    assert other.read_bytes() == b"other"
    assert list(tmp_path.iterdir()) == [other]


@pytest.mark.parametrize("direct", [True, False])
def test_resume_scrambled_ensemble(monkeypatch, tmp_path, direct):
    from scipy.stats import t as student
    from scripts import orientation

    args = ["--rqmc", 8, 2, 8, "--seed", 7, "--fp64", "--ntheta", 181]
    if direct:
        args += ["--direct-angles"]
    path = tmp_path / "nested"
    interrupt(monkeypatch, path, 2, *args)
    fail(path, "--resume", *args, "--seed", 8)
    fail(path, "--resume", *args, "--rqmc", 8, 4, 8)
    fail(path, "--resume", *args, "--so3-threads", 1)
    if not direct:
        fail(path, "--resume", *args, "--direct-angles")
    call(path, "--resume", *args)
    full = tmp_path / "full"
    call(full, *args)
    meta = json.loads((path / "summary.json").read_text())
    assert meta["reused_members"] == 2 and meta["calculated_members"] == 1
    assert meta["member_seeds"] == [orientation.member_seed(7, i) for i in range(3)]
    assert len(set(meta["member_seeds"])) == 3 and not meta["keep_t"]
    assert meta["orientations"] == 3 * 8 * 2 * 8 and meta["task"] == "numeric-average"
    assert meta["interpolated"] != direct
    assert all(row["interpolated"] != direct for row in meta["particles"])
    assert "csca" not in meta and "cext" not in meta
    assert not list(tmp_path.rglob("*.bin"))
    members = []
    for i, seed in enumerate(meta["member_seeds"]):
        with np.load(path / f"members/{i:05d}/mueller.npz") as f:
            members.append(f["replica_means_um2_per_sr"])
            frames = orientation.grid((8, 2, 8), seed)[0][:, :3]
            np.testing.assert_array_equal(np.rad2deg(frames).reshape(8, 2, 3), f["incident_frames_deg"])
    with np.load(path / "mueller.npz") as f, np.load(full / "mueller.npz") as g:
        assert set(f.files) == set(g.files)
        for key in f.files:
            np.testing.assert_array_equal(f[key], g[key])
        x = sum(members) / 3.0
        err = np.sqrt(sum((r - x.mean(axis=0)) ** 2 for r in x) / (8 * 7))
        np.testing.assert_allclose(f["replica_means_um2_per_sr"], x, rtol=0, atol=1e-16)
        np.testing.assert_allclose(f["mueller_um2_per_sr"], x.mean(axis=0), rtol=0, atol=1e-16)
        np.testing.assert_allclose(f["standard_error_um2_per_sr"], err, rtol=1e-10, atol=1e-18)
        np.testing.assert_allclose(
            f["halfwidth95_um2_per_sr"], student.isf(0.025, 7) * err, rtol=1e-10, atol=1e-18
        )
        data = np.loadtxt(path / "orientation_error.csv", delimiter=",", skiprows=1)
        assert data.shape == (181, 33)
        np.testing.assert_array_equal(data[:, 0], f["theta_deg"])
        np.testing.assert_array_equal(data[:, 1:17], f["standard_error_um2_per_sr"].reshape(-1, 16))
        np.testing.assert_array_equal(data[:, 17:], f["halfwidth95_um2_per_sr"].reshape(-1, 16))
    assert meta["orientation_error"]["replicas"] == 8
    assert meta["orientation_error"]["pointwise"] and not meta["orientation_error"]["simultaneous"]


def test_scrambled_plan_and_comparison(tmp_path, capsys):
    opts = ["--rqmc", 4, 1, 8, "--seed", 19]
    path = tmp_path / "sample"
    call(path, *opts, "--plan")
    sizes = json.loads(capsys.readouterr().out)["resources"]
    assert sizes["temporary_t_gib"] == 0 and sizes["temporary_rqmc_gib"] > 0
    assert not path.exists()
    call(path, *opts, "--keep-members")
    ref = tmp_path / "analytic"
    call(ref, "--keep-members")
    capsys.readouterr()
    bem_cli.main(["compare", str(path), str(ref), "--per-shape"])
    diff = json.loads(capsys.readouterr().out)
    assert diff["members"] == 3 and diff["direct_mean_percent"] > 0
    # Subtracting ensemble means and summing member differences round separately.
    assert diff["max_percent"] + 1.e-12 >= diff["direct_mean_percent"]
    assert diff["absolute_before_mean"]


def test_paired_ensemble_uncertainty(tmp_path, capsys):
    from scipy.stats import t as student

    def compare(first, last):
        capsys.readouterr()
        bem_cli.main(["compare", str(first), str(last), "--per-shape"])
        return json.loads(capsys.readouterr().out)

    a, b, c = [tmp_path / tag for tag in ("initial", "finer", "other")]
    args = ["--rqmc", 8, 4, 8, "--keep-members", "--fp64"]
    call(a, *args, "--seed", 123)
    call(b, *args, "--seed", 123, "--degree", 2)
    call(c, *args, "--seed", 124)
    assert "paired_orientation_error" not in compare(a, c)
    assert compare(a, a)["paired_orientation_error"]["max_halfwidth95_percent_m11"] == 0
    stats = compare(a, b)["paired_orientation_error"]
    assert stats["replicas"] == 8 and stats["pointwise"] and not stats["simultaneous"]
    with np.load(a / "mueller.npz") as f, np.load(b / "mueller.npz") as g:
        x, y = [z["replica_means_um2_per_sr"] for z in (f, g)]
        critical = student.isf(0.025, 7)
        expected = (
            100
            * critical
            * (x - y).std(axis=0, ddof=1)
            / np.sqrt(8)
            / g["mueller_um2_per_sr"][:, :1, :1]
        )
        np.testing.assert_allclose(
            stats["per_element_halfwidth95_percent_m11"], expected.max(axis=0), rtol=1.0e-10
        )

        def ldr(z, k):
            m = np.delete(z, k, axis=0).mean(axis=0)[-1]
            return (m[0, 0] - m[1, 1]) / (m[0, 0] + m[1, 1])

        leave = [ldr(x, k) - ldr(y, k) for k in range(8)]
        expect = 100 * critical * np.std(leave) * np.sqrt(7)
        np.testing.assert_allclose(stats["ldr_halfwidth95_pp"], expect, rtol=1.0e-10, atol=1.0e-13)

    path = a / "members/00000/mueller.npz"
    with np.load(path) as f:
        invalid = {k: f[k] for k in f.files}
    invalid["incident_frames_deg"][0, 0, 1] += 5
    np.savez(path, **invalid)
    with pytest.raises(SystemExit):
        compare(a, b)
