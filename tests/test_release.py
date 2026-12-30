"""The GPU audit and the shipped MLFMA solver must refer to the same sources."""

import io
import shutil
import tarfile

import pytest

from scripts import release_checks as release


@pytest.mark.parametrize("file", [".github/workflows/ci.yml", "docs/manual/MANUAL.md", "docs/RELEASE.md",
                                  "CITATION.cff", "CHANGELOG.md"])
def test_stale_release_version(tmp_path, monkeypatch, file):
    for path in (".github/workflows/ci.yml", "docs/manual/MANUAL.md", "docs/RELEASE.md",
                 "CITATION.cff", "CHANGELOG.md"):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(release.ROOT / path, tmp_path / path)
    monkeypatch.setattr(release, "ROOT", tmp_path)
    release.verify_versions()
    stale = tmp_path / file
    stale.write_text(stale.read_text().replace(release.VERSION, "0.0.0"))
    with pytest.raises(SystemExit, match="update"):
        release.verify_versions()


def test_gpu_audit_binds_mlfma_sources(tmp_path, monkeypatch):
    headers = {"experiments/mlfma/" + name for name in ("tree.hpp", "waves.cuh", "check.py")}
    assert headers <= {p.relative_to(release.ROOT).as_posix() for p in release.source_files()}
    header = tmp_path / "waves.cuh"
    header.write_text("before")
    monkeypatch.setattr(release, "ROOT", tmp_path)
    monkeypatch.setattr(release, "source_files", lambda: [header])
    log = tmp_path / "GPU.txt"
    receipt = f"Source SHA256 {release.fingerprint()}\nBEM-CPP {release.VERSION} --gpu passed\n"
    log.write_text(receipt)
    with pytest.raises(SystemExit, match="GPU audit"):
        release.verify_gpu(log)
    log.write_text(receipt.replace("\nBEM-CPP", "\nMLFMA direct comparison passed\nBEM-CPP"))
    release.verify_gpu(log)
    header.write_text("after")
    with pytest.raises(SystemExit, match="GPU audit"):
        release.verify_gpu(log)


def test_cuda_archive_checks_mlfma_and_permissions(tmp_path, monkeypatch):
    wave = tmp_path / "experiments/mlfma/waves.cuh"
    wave.parent.mkdir(parents=True)
    wave.write_bytes(b"checked")
    monkeypatch.setattr(release, "ROOT", tmp_path)
    monkeypatch.setattr(release, "source_files", lambda: [wave])
    receipt = tmp_path / "results/SHA256SUMS"
    monkeypatch.setattr(release, "RECEIPT", receipt)
    for name in ("CITATION.cff", "README.md", "CHANGELOG.md", "docs/RELEASE.md",
                 "docs/manual/MANUAL.pdf", "results/audit/GPU.txt"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(b"checked")
    receipt.write_text(release.snapshot())
    path = tmp_path / "BEM-CPP-linux-x86_64-cuda.tar.gz"
    names = ("bem prism VERSION README.md LICENSE NOTICE docs/manual/MANUAL.pdf examples/beams.txt "
             "vendor/iitm/LICENSE vendor/iitm/mstm/LICENSE examples/greek.obj results/SHA256SUMS "
             "experiments/mlfma/waves.cuh CITATION.cff CHANGELOG.md docs/RELEASE.md PREBUILT.txt "
             "results/audit/GPU.txt").split()
    names += ["build/" + x for x in ("prism facets backscatter fixed post far compact_so3 prism_cuda "
                                     "facets_cuda backscatter_cuda fixed_cuda post_cuda").split()]

    def make(kind):
        with tarfile.open(path, "w:gz") as archive:
            for name in names + ["build/facets_mlfma"] + (["build/old"] if kind == "extra" else []):
                info = tarfile.TarInfo(f"BEM-CPP-{release.VERSION}/{name}")
                info.mode = 0o755
                if name == "build/facets_mlfma":
                    if kind == "absent":
                        continue
                    if kind == "directory":
                        info.type = tarfile.DIRTYPE
                    if kind == "permission":
                        info.mode = 0o644
                data = receipt.read_bytes() if name == "results/SHA256SUMS" else b"checked"
                if kind == "empty" and name == "build/facets_mlfma":
                    data = b""
                if (kind == "changed" and name.endswith(".cuh")) or (kind == "stale" and name.endswith("GPU.txt")):
                    data = b"changed"
                if not info.isdir():
                    info.size = len(data)
                archive.addfile(info, io.BytesIO(data))

    make("valid")
    release.archive(path)
    for kind, reason in (("absent", "missing archive files"), ("directory", "missing archive files"),
                         ("permission", "missing executable permission"), ("changed", "content differs"),
                         ("stale", "content differs"), ("empty", "empty executable"),
                         ("extra", "unexpected binary")):
        make(kind)
        with pytest.raises(SystemExit, match=reason):
            release.archive(path)
