#!/usr/bin/env bash
# Shared defaults for the vast.ai 4x RTX 2080 Ti kit. Source it; do not run it.
# Every value can be overridden by exporting it first.
set -euo pipefail

: "${STRATA_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
: "${WORK:=/workspace}"
: "${MODEL_DIR:=${WORK}/models}"
: "${GGUF:=${MODEL_DIR}/Inkling-2-Mini-UD-Q4_K_M.gguf}"
: "${MTP:=${MODEL_DIR}/mtp.safetensors}"
: "${BUILD:=${STRATA_ROOT}/build}"
: "${LOG_DIR:=${WORK}/logs}"
: "${CUDA_HOME:=/usr/local/cuda}"
: "${REPLICAS:=4}"
: "${BASE_PORT:=8080}"
: "${ROUTER_PORT:=8020}"
: "${CONTEXT:=32768}"
: "${BATCH_SLOTS:=4}"
# Every replica answers to the same model id: the router forwards request bodies
# verbatim, and the server rejects a request whose `model` is not its own id.
: "${MODEL_ID:=inkling2-mini}"
: "${REPLICA_ENV:=}"
: "${ROUTER_HOST:=0.0.0.0}"

# The SDK the build needs; the runtime libraries are only found here unless the
# image's /etc/ld.so.conf.d already lists them.
export CUDA_HOME
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${CUDA_HOME}/lib:${LD_LIBRARY_PATH:-}"
