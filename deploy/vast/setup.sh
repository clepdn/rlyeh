#!/usr/bin/env bash
# Build rlyeh for a fresh vast.ai CUDA container (4x RTX 2080 Ti 22 GB, SM75).
#
#   ./deploy/vast/setup.sh              # install deps, configure, build
#   ./deploy/vast/setup.sh --dry-run    # print the steps and exit
#
# The container image only needs to be an nvidia/cuda devel image; this script
# adds cmake, ninja, gcc and the rest with apt and then configures the SM75 build
# from scratch. It is idempotent: an existing build directory is reused.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

dry_run=0
[[ "${1:-}" == "--dry-run" ]] && dry_run=1

say() { printf '\n\033[1m== %s\033[0m\n' "$*"; }
run() {
    printf '+ %s\n' "$*"
    (( dry_run )) || "$@"
}

say "checking the GPU"
(( dry_run )) || command -v nvidia-smi >/dev/null || {
    echo "error: nvidia-smi not found; this must be an nvidia runtime container" >&2
    exit 1
}
if (( ! dry_run )); then
    nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv,noheader
    # 2080 Ti: 7.5. Anything below SM75 cannot run the Inkling 2 kernels.
    caps=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | sort -u)
    old=$(printf '%s\n' "${caps}" | awk '$1 < 7.5' | head -n 1)
    if [[ -n "${old}" ]]; then
        echo "error: compute capability ${old} is below SM75" >&2
        exit 1
    fi
fi

say "checking the CUDA toolkit"
if (( ! dry_run )); then
    [[ -x "${CUDA_HOME}/bin/nvcc" ]] || {
        echo "error: ${CUDA_HOME}/bin/nvcc not found; set CUDA_HOME" >&2
        exit 1
    }
    "${CUDA_HOME}/bin/nvcc" --version | tail -n 2
fi

say "installing build dependencies"
missing=()
for tool in cmake ninja gcc g++; do
    (( dry_run )) || command -v "$tool" >/dev/null || missing+=("$tool")
done
if (( ${#missing[@]} )); then
    run apt-get update
    run env DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        build-essential cmake ninja-build git curl ca-certificates python3
else
    echo "cmake, ninja, gcc and friends are already installed"
    (( dry_run )) || cmake --version | head -n 1
    (( dry_run )) || ninja --version
fi

say "configuring the SM75 build"
# -DSTRATA_ENABLE_CUDA=OFF: the generic CUDA backend targets SM52; the two model
# backends below are what this box runs, and they are built for SM75 only.
# Flint is built for a second model; drop it to halve the build time.
run cmake -S "${STRATA_ROOT}" -B "${BUILD}" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_COMPILER="${CUDA_HOME}/bin/nvcc" \
    -DSTRATA_ENABLE_CUDA=OFF \
    -DSTRATA_ENABLE_FLINT_CUDA=ON \
    -DSTRATA_ENABLE_INKLING2_CUDA=ON \
    -DSTRATA_ENABLE_QWEN4EXP_CUDA=OFF \
    -DSTRATA_ENABLE_NCCL=OFF \
    -DSTRATA_FLINT_CUDA_ARCHITECTURES=75 \
    -DSTRATA_INKLING2_CUDA_ARCHITECTURES=75

say "building"
run cmake --build "${BUILD}" --parallel "$(nproc)"

say "done"
if (( ! dry_run )); then
    ls -la "${BUILD}/strata-server" "${BUILD}/strata-tests"
    cat <<EOF

next:
  ./deploy/vast/download-model.sh
  ./deploy/vast/launch.sh
  ./deploy/vast/smoke.sh
EOF
fi
