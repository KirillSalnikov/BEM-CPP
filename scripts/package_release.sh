#!/usr/bin/env bash
# Source and Linux binary packages are built from the same commit.
set -euo pipefail
# The installation smoke test imports modules in the staging tree. Keep
# the archive independent of the calling user's Python bytecode settings.
export PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")/.."
mode="${1:-source}"
case "$mode" in
    source|cpu|cuda) ;;
    *) echo "usage: scripts/package_release.sh [source|cpu|cuda]" >&2; exit 2 ;;
esac
git diff --quiet HEAD -- || { echo "Tracked files changed since HEAD" >&2; exit 1; }
python3 scripts/release_checks.py
version=$(cat VERSION)
folder="BEM-CPP-$version"
mkdir -p dist
stage=$(mktemp -d)
trap 'python3 -c "import shutil,sys;shutil.rmtree(sys.argv[1])" "$stage"' EXIT
git archive --prefix="$folder/" HEAD | tar -xf - -C "$stage"
label="$mode"
if [ "$mode" != source ]; then
    label="linux-x86_64-$mode"
    mkdir "$stage/$folder/build"
    bins=(prism facets fixed post backscatter compact_so3 far)
    if [ "$mode" = cuda ]; then
        bins+=(prism_cuda facets_cuda facets_mlfma fixed_cuda post_cuda backscatter_cuda)
    fi
    if ! make -q "${bins[@]/#/build/}"; then
        echo "Missing or stale programs. Rebuild with make $mode before packaging." >&2
        exit 1
    fi
    for exe in "${bins[@]}"; do
        install -m755 "build/$exe" "$stage/$folder/build/$exe"
    done
    {
        printf 'BEM-CPP %s, %s\n' "$version" "$label"
        git rev-parse HEAD
        grep PRETTY_NAME /etc/os-release
        uname -m
        "${CXX:-g++}" --version | sed -n 1p
        "${FC:-gfortran}" --version | sed -n 1p
        if [ "$mode" = cuda ]; then
            "${NVCC:-nvcc}" --version | tail -n 2
            printf '%s\n' "${NVCC_ARCH:-${ARCH:-native}}"
        fi
        printf 'CXXFLAGS=%s\nFFLAGS=%s\n' "${CXXFLAGS:-Makefile}" "${FFLAGS:-Makefile}"
    } > "$stage/$folder/PREBUILT.txt"
    (cd "$stage/$folder" && ./bem --version && examples/run_small_sphere_mie_check.sh > /dev/null)
fi
bundle="$folder-$label.tar.gz"
stamp=$(git show -s --format=%ct HEAD)
tar --sort=name --mtime="@$stamp" --owner=0 --group=0 --numeric-owner \
    -C "$stage" -cf - "$folder" | gzip -n -7 > "dist/$bundle.tmp"
mv "dist/$bundle.tmp" "dist/$bundle"
python3 scripts/release_checks.py --archive "dist/$bundle"
(cd dist && sha256sum "$bundle" > "$bundle.sha256" && sha256sum --check "$bundle.sha256")
