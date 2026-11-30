#!/usr/bin/env bash
# Batch 2: the long-context gates, flag off (identity) then on (drift).
set -u
export LD_LIBRARY_PATH=/run/opengl-driver/lib
export STRATA_INKLING2_GGUF=/home/callie/models/inkling2/Inkling-2-Mini-UD-Q4_K_M.gguf
export STRATA_INKLING2_LONG_GOLDENS=/home/callie/code/rlyeh-ref/long
B=./build-sm75
for arm in 0 1; do
  export STRATA_INKLING2_SPARSE=$arm
  for mode in gpu-10k gpu-32k; do
    echo "=== long-context $mode sparse=$arm"
    $B/strata-inkling2-long-context $mode 2>&1 | tail -n 6
    echo "exit=${PIPESTATUS[0]}"
  done
done
