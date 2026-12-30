"""Reproducible checks of the code, compact data and release archives."""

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


def source_files():
    names = [
        "VERSION",
        "Makefile",
        "requirements.txt",
        "requirements-dev.txt",
        "bem",
        "prism",
        "pyproject.toml",
        "examples/hollow-orientation-ka200.json",
        ".github/workflows/ci.yml",
    ]
    files = [ROOT / n for n in names]
    for folder in ("scripts", "surface", "vendor", "tests", "facets", "examples",
                   "experiments/pfft", "experiments/mlfma"):
        files.extend(
            p
            for p in (ROOT / folder).rglob("*")
            if p.is_file()
            and p.suffix in (".cpp", ".hpp", ".py", ".f90", ".cu", ".cuh", ".sh", ".obj", ".txt")
        )
    return files


def fingerprint():
    return hashlib.sha256(entries(source_files()).encode()).hexdigest()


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


def verify_versions():
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", VERSION):
        raise SystemExit("invalid VERSION")
    if f"\nversion: {VERSION}\n" not in (ROOT / "CITATION.cff").read_text():
        raise SystemExit("update CITATION.cff")
    versions = re.findall(r"^## (.+)$", (ROOT / "CHANGELOG.md").read_text(), re.M)
    if not versions or versions[0] != VERSION:
        raise SystemExit("update CHANGELOG.md")
    tags = re.findall(r"^    tags: \['v([^']+)'\]$", (ROOT / ".github/workflows/ci.yml").read_text(), re.M)
    if tags != [VERSION]:
        raise SystemExit("update the release tag in .github/workflows/ci.yml")
    for file in ("docs/RELEASE.md", "docs/manual/MANUAL.md"):
        text = (ROOT / file).read_text()
        for kind in ("linux-x86_64-cpu", "linux-x86_64-cuda"):
            if f"BEM-CPP-{VERSION}-{kind}.tar.gz" not in text:
                raise SystemExit(f"update package names in {file}")
        if set(re.findall(r"/v(\d+\.\d+\.\d+)\b", text)) != {VERSION}:
            raise SystemExit(f"update release links in {file}")


def verify_metadata():
    verify_versions()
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
    seen = set()
    names = set()
    sources = {p.relative_to(ROOT).as_posix(): p for p in source_files()}
    sources["results/SHA256SUMS"] = RECEIPT
    sources.update({name: ROOT / name for name in (
        "CITATION.cff", "README.md", "CHANGELOG.md", "docs/RELEASE.md", "docs/manual/MANUAL.pdf",
    )})
    for line in RECEIPT.read_text().splitlines():
        digest, name = line.split("  ", 1)
        if not name.startswith("results/") or ".." in Path(name).parts or sha(ROOT / name) != digest:
            raise SystemExit(f"invalid reference data {name}")
        sources[name] = ROOT / name
    with tarfile.open(path, "r:gz") as bundle:
        for record in bundle:
            p = Path(record.name)
            if not p.parts or p.is_absolute() or ".." in p.parts or p.parts[0] != f"BEM-CPP-{VERSION}":
                raise SystemExit(f"unexpected archive path {record.name}")
            if not (record.isfile() or record.isdir()):
                raise SystemExit(f"unexpected archive member {record.name}")
            name = "/".join(p.parts[1:])
            if (
                name in seen
                or p.suffix in (".bin", ".pyc", ".tmp", ".o", ".mod")
                or "__pycache__" in p.parts
            ):
                raise SystemExit(f"unexpected archive file {record.name}")
            seen.add(name)
            if record.isfile():
                executable = name in ("bem", "prism") or name.startswith("build/") or name.endswith(".sh")
                if executable and not record.mode & 0o100:
                    raise SystemExit(f"missing executable permission {record.name}")
                if executable and not record.size:
                    raise SystemExit(f"empty executable {record.name}")
                if name in sources:
                    src = sources[name]
                    if record.size != src.stat().st_size or bundle.extractfile(record).read() != src.read_bytes():
                        raise SystemExit(f"archive content differs from audited source {record.name}")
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
    needed.update(sources)
    if "linux-x86_64" in path.name:
        needed.add("PREBUILT.txt")
        needed.update(
            "build/" + n
            for n in ("prism", "facets", "backscatter", "fixed", "post", "far", "compact_so3")
        )
        if "cuda" in path.name:
            needed.add("build/facets_mlfma")
            needed.update(
                "build/" + n + "_cuda" for n in ("prism", "facets", "backscatter", "fixed", "post")
            )
        if {n for n in names - needed if n.startswith("build/")}:
            raise SystemExit("unexpected binary in release archive")
    elif "PREBUILT.txt" in names or any(x.startswith("build/") for x in names):
        raise SystemExit("binary in source archive")
    if needed - names:
        raise SystemExit(f"missing archive files {sorted(needed - names)}")
    print(f"{path.name} verified")


def verify_gpu(path):
    lines = path.read_text().splitlines()
    hashes = [line for line in lines if line.startswith("Source SHA256 ")]
    if (hashes != [f"Source SHA256 {fingerprint()}"]
            or lines[-2:] != ["MLFMA direct comparison passed", f"BEM-CPP {VERSION} --gpu passed"]):
        raise SystemExit("GPU audit is missing or belongs to a different source tree")
    print("GPU audit and release sources match")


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
        verify_gpu(a.verify_gpu)
    else:
        verify_metadata()


if __name__ == "__main__":
    main()
