#!/usr/bin/env bash
# Read-only with respect to the checkout except ignored build files.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
    --host) export CUDA_VISIBLE_DEVICES="" ;;
    --gpu) ;;
    *) echo "usage: scripts/release_audit.sh --host | --gpu" >&2; exit 2 ;;
esac
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
# The independent numerical checks deliberately use Python assertions.
unset PYTHONOPTIMIZE
jobs="${JOBS:-2}"
printf 'BEM-CPP %s %s\n' "$(cat VERSION)" "$1"
date -u +%FT%TZ
if [ -d .git ] || [ -f .git ]; then
    git rev-parse --verify HEAD
    git status --short --untracked-files=no | head -n 10 || true
fi
printf 'CPU %s\n' "$(awk -F: '/model name/ {print $2; exit}' /proc/cpuinfo)"
uname -mrs
"${CXX:-g++}" --version | sed -n 1p
"${FC:-gfortran}" --version | sed -n 1p
python3 - <<'PY'
import platform,numpy,scipy,pytest
print("Python",platform.python_version(),"numpy",numpy.__version__,"scipy",scipy.__version__,"pytest",pytest.__version__)
PY
python3 scripts/release_checks.py --fingerprint
python3 scripts/build_formula_map.py --check
python3 scripts/build_manual.py --check
python3 scripts/release_checks.py
make -j"$jobs" cpu build/check_tiles build/check_exact build/attribution
make check-exact
make check
examples/run_small_sphere_mie_check.sh
if [ "$1" = --gpu ]; then
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
    "${NVCC:-nvcc}" --version | tail -n 2
    printf 'CUDA target %s\n' "${ARCH:-native}"
    make -j"$jobs" cuda build/check_product_cuda build/check_tensor_cuda
    test -x build/facets_mlfma
    make check-gpu
    python3 experiments/mlfma/check.py
    echo "MLFMA direct comparison passed"
fi
printf 'BEM-CPP %s %s passed\n' "$(cat VERSION)" "$1"
