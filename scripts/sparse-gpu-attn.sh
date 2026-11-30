#!/usr/bin/env bash
set -u
export LD_LIBRARY_PATH=/run/opengl-driver/lib
./build-sm75/strata-tests 'CUDA attention: sparse' ; echo "exit=$?"
