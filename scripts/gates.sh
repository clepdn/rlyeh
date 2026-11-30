#!/usr/bin/env bash
# The long-context gates: flag off (identity) then on (drift), 10k then 32k.
set -u
export LD_LIBRARY_PATH=/run/opengl-driver/lib
export STRATA_INKLING2_GGUF=/home/callie/models/inkling2/Inkling-2-Mini-UD-Q4_K_M.gguf
export STRATA_INKLING2_LONG_GOLDENS=/home/callie/code/rlyeh-ref/long
for arm in 0 1; do
  for mode in gpu-10k gpu-32k; do
    echo "=== $mode sparse=$arm"
    STRATA_INKLING2_SPARSE=$arm ./build-sm75/strata-inkling2-long-context "$mode" > /tmp/gate-$mode-$arm.log 2>&1
    echo "exit=$?"
    tail -n 2 /tmp/gate-$mode-$arm.log
  done
done
