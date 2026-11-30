#!/usr/bin/env bash
# Batch 3: needle recall and decode throughput, four-bit cache on, flag off vs on.
set -u
export LD_LIBRARY_PATH=/run/opengl-driver/lib
export STRATA_INKLING2_GGUF=/home/callie/models/inkling2/Inkling-2-Mini-UD-Q4_K_M.gguf
export STRATA_INKLING2_HAYSTACK=/home/callie/code/rlyeh-ref/long/alice-32k/prompt.txt
export STRATA_INKLING2_KV4=1
B=./build-sm75/strata-inkling2-sparse-bench
for mode in needle-32k bench-32k; do
  for arm in 0 1; do
    echo "=== $mode sparse=$arm kv4=1"
    STRATA_INKLING2_SPARSE=$arm $B $mode 2>&1 | tail -n 12
    echo "exit=${PIPESTATUS[0]}"
  done
done
for mode in bench-64k needle-100k bench-128k; do
  for arm in 0 1; do
    echo "=== $mode sparse=$arm kv4=1"
    STRATA_INKLING2_SPARSE=$arm $B $mode 2>&1 | tail -n 12
    echo "exit=${PIPESTATUS[0]}"
  done
done
