#!/usr/bin/env bash
# The 256-page arm on the 10k gate, to compare its drift against the 125 default.
set -u
export LD_LIBRARY_PATH=/run/opengl-driver/lib
export STRATA_INKLING2_GGUF=/home/callie/models/inkling2/Inkling-2-Mini-UD-Q4_K_M.gguf
export STRATA_INKLING2_LONG_GOLDENS=/home/callie/code/rlyeh-ref/long
echo "=== gpu-10k sparse=1 topk=256"
STRATA_INKLING2_SPARSE=1 STRATA_INKLING2_SPARSE_TOPK=256 ./build-sm75/strata-inkling2-long-context gpu-10k > /tmp/gate10k-256.log 2>&1
echo "exit=$?"
tail -n 2 /tmp/gate10k-256.log
