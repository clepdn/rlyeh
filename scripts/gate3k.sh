#!/usr/bin/env bash
set -u
export LD_LIBRARY_PATH=/run/opengl-driver/lib
export STRATA_INKLING2_GGUF=/home/callie/models/inkling2/Inkling-2-Mini-UD-Q4_K_M.gguf
export STRATA_INKLING2_LONG_GOLDENS=/home/callie/code/rlyeh-ref/long
for arm in 0 1; do
  echo "=== gpu-3k sparse=$arm"
  STRATA_INKLING2_SPARSE=$arm ./build-sm75/strata-inkling2-long-context gpu-3k > /tmp/gate3k-$arm.log 2>&1
  echo "exit=$?"
  tail -n 2 /tmp/gate3k-$arm.log
done
