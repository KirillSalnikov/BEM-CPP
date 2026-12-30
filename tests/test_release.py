"""The GPU audit and the shipped MLFMA solver must refer to the same sources."""

import io
import tarfile

import pytest

from scripts import release_checks as release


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
    monkeypatch.setattr(release, "RECEIPT", wave)
    path = tmp_path / "BEM-CPP-linux-x86_64-cuda.tar.gz"
    names = ("bem prism VERSION README.md LICENSE NOTICE docs/manual/MANUAL.pdf examples/beams.txt "
             "vendor/iitm/LICENSE vendor/iitm/mstm/LICENSE examples/greek.obj results/SHA256SUMS "
             "experiments/mlfma/waves.cuh").split()
    names += ["build/" + x for x in ("prism facets backscatter fixed post far compact_so3 prism_cuda "
                                     "facets_cuda backscatter_cuda fixed_cuda post_cuda").split()]

    def make(kind):
        with tarfile.open(path, "w:gz") as archive:
            for name in names + ["build/facets_mlfma"]:
                info = tarfile.TarInfo(f"BEM-CPP-{release.VERSION}/{name}")
                info.mode = 0o755
                if name == "build/facets_mlfma":
                    if kind == "absent":
                        continue
                    if kind == "directory":
                        info.type = tarfile.DIRTYPE
                    if kind == "permission":
                        info.mode = 0o644
                data = b"changed" if kind == "changed" and name.endswith(".cuh") else b"checked"
                if not info.isdir():
                    info.size = len(data)
                archive.addfile(info, io.BytesIO(data))

    make("valid")
    release.archive(path)
    for kind, reason in (("absent", "missing archive files"), ("directory", "missing archive files"),
                         ("permission", "missing executable permission"), ("changed", "content differs")):
        make(kind)
        with pytest.raises(SystemExit, match=reason):
            release.archive(path)
