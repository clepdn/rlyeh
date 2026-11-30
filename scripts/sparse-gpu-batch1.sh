#!/usr/bin/env bash
# Batch 1: sparse paging correctness on the GPU, model-free where possible.
set -u
export LD_LIBRARY_PATH=/run/opengl-driver/lib
B=./build-sm75
echo "=== device test (sparse paging kernels vs host oracle)"
$B/strata-inkling2-sparse-device; echo "exit=$?"
echo "=== synthetic CUDA attention suite (sparse off: flag-off identity)"
$B/strata-tests 'Inkling 2 CUDA attention'; echo "exit=$?"
