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
