#!/usr/bin/env bash
# usage: needle-one.sh <mode> <sparse 0|1>
set -u
export LD_LIBRARY_PATH=/run/opengl-driver/lib
export STRATA_INKLING2_GGUF=/home/callie/models/inkling2/Inkling-2-Mini-UD-Q4_K_M.gguf
export STRATA_INKLING2_HAYSTACK=/home/callie/code/rlyeh-ref/long/alice-32k/prompt.txt
export STRATA_INKLING2_KV4=1
STRATA_INKLING2_SPARSE=$2 ./build-sm75/strata-inkling2-sparse-bench "$1"
