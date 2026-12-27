"""Reproducible checks of the code, compact data and the two release archives."""

import argparse
import hashlib
from pathlib import Path
import re
import tarfile

ROOT = Path(__file__).resolve().parents[1]
VERSION = (ROOT / "VERSION").read_text().strip()
RECEIPT = ROOT / "results/SHA256SUMS"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def entries(files):
    return "".join(f"{sha(p)}  {p.relative_to(ROOT).as_posix()}\n" for p in sorted(files))


def fingerprint():
    names = [
        "VERSION",
        "Makefile",
        "requirements.txt",
        "requirements-dev.txt",
        "bem",
        "prism",
        "pyproject.toml",
    ]
    files = [ROOT / n for n in names]
    for folder in ("scripts", "surface", "vendor", "tests", "facets", "examples", "experiments/pfft"):
        files.extend(
            p
            for p in (ROOT / folder).rglob("*")
            if p.is_file()
            and p.suffix in (".cpp", ".hpp", ".py", ".f90", ".cu", ".cuh", ".sh", ".obj", ".txt")
        )
    return hashlib.sha256(entries(files).encode()).hexdigest()


def snapshot():
    files = [
        p
        for p in (ROOT / "results").rglob("*")
        if p.is_file()
        and p != RECEIPT
        and not p.name.startswith(".")
        and p.suffix not in (".log", ".tmp", ".pyc")
    ]
    if any(p.suffix == ".bin" or p.stat().st_size > 16 * 2**20 for p in files):
        raise SystemExit("unexpected large result or T data")
    return entries(files)


def verify_metadata():
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", VERSION):
        raise SystemExit("invalid VERSION")
    if f"\nversion: {VERSION}\n" not in (ROOT / "CITATION.cff").read_text():
        raise SystemExit("update CITATION.cff")
    if VERSION not in (ROOT / "CHANGELOG.md").read_text().split("## ", 2)[1]:
        raise SystemExit("update CHANGELOG.md")
    for filename in [
        "LICENSE",
        "NOTICE",
        "vendor/iitm/LICENSE",
        "vendor/iitm/mstm/LICENSE",
        "docs/manual/MANUAL.pdf",
        "doc/method.pdf",
        "examples/greek.obj",
        "results/audit/sphere.json",
    ]:
        if not (ROOT / filename).is_file():
            raise SystemExit(f"missing release file {filename}")
    if not RECEIPT.is_file() or snapshot() != RECEIPT.read_text():
        raise SystemExit(
            "reference data changed, check the regenerated results before refreshing SHA256SUMS"
        )
    print("Release metadata and data hashes OK")


def archive(path):
    names = set()
    with tarfile.open(path, "r:gz") as bundle:
        for record in bundle:
            p = Path(record.name)
            if p.is_absolute() or ".." in p.parts or p.parts[0] != f"BEM-CPP-{VERSION}":
                raise SystemExit(f"unexpected archive path {record.name}")
            if not (record.isfile() or record.isdir()):
                raise SystemExit(f"unexpected archive member {record.name}")
            name = "/".join(p.parts[1:])
            if (
                name in names
                or p.suffix in (".bin", ".pyc", ".tmp", ".o", ".mod")
                or "__pycache__" in p.parts
            ):
                raise SystemExit(f"unexpected archive file {record.name}")
            names.add(name)
    needed = {
        "bem",
        "VERSION",
        "prism",
        "README.md",
        "LICENSE",
        "NOTICE",
        "docs/manual/MANUAL.pdf",
        "results/SHA256SUMS",
        "examples/beams.txt",
        "vendor/iitm/LICENSE",
        "vendor/iitm/mstm/LICENSE",
        "examples/greek.obj",
    }
    if "linux-x86_64" in path.name:
        needed.update(
            "build/" + n
            for n in ("prism", "facets", "backscatter", "fixed", "post", "far", "compact_so3")
        )
        if "cuda" in path.name:
            needed.update(
                "build/" + n + "_cuda" for n in ("prism", "facets", "backscatter", "fixed", "post")
            )
    elif any(x.startswith("build/") for x in names):
        raise SystemExit("binary in source archive")
    if needed - names:
        raise SystemExit(f"missing archive files {sorted(needed - names)}")
    print(f"{path.name} verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group()
    task.add_argument("--fingerprint", action="store_true")
    task.add_argument("--write-checksums", action="store_true")
    task.add_argument("--archive", type=Path)
    task.add_argument("--verify-gpu", type=Path)
    a = parser.parse_args()
    if a.fingerprint:
        print("Source SHA256", fingerprint())
    elif a.write_checksums:
        RECEIPT.write_text(snapshot())
    elif a.archive:
        archive(a.archive)
    elif a.verify_gpu:
        report = a.verify_gpu.read_text()
        if (
            f"Source SHA256 {fingerprint()}" not in report
            or f"BEM-CPP {VERSION} --gpu passed" not in report
        ):
            raise SystemExit("GPU audit is missing or belongs to a different source tree")
        print("GPU audit and release sources match")
    else:
        verify_metadata()


if __name__ == "__main__":
    main()
