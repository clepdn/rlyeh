#!/usr/bin/env bash
# Inkling 2 speculative decoding: the greedy identity gate and the rate numbers.
#
# usage: scripts/inkling2-mtp-gate.sh <build dir> [tokens] [prefill ...]
#   <build dir>   e.g. build-sm75 (the tree with strata-inkling2-spec-bench)
#   tokens        decode tokens per prompt (default 96)
#   prefill ...   prompt lengths to run (default 1024 10240)
#
# env:
#   STRATA_INKLING2_GGUF, STRATA_INKLING2_MTP   required
#   STRATA_INKLING2_LONG_GOLDENS                 long fixtures, default ~/code/rlyeh-ref/long
#   GATE_PROMPTS   comma-separated <label>=<prompt path>; a path ending in .txt is
#                  encoded with the checkpoint's own tokenizer, anything else is a
#                  whitespace-separated ids file.
#
# Each run decodes the same prompt twice inside one process -- plain greedy, then
# through the DSpark drafter -- compares the emitted token ids and prints both
# rates with the accepted tokens per block. A run whose ids differ fails the gate:
# speculation must not change what a greedy request says.
set -uo pipefail
build=${1:?usage: $0 <build dir> [tokens] [prefill ...]}
shift
tokens=${1:-96}
shift
if [ "$#" -gt 0 ]; then
  prefills=("$@")
else
  prefills=(1024 10240)
fi
: "${STRATA_INKLING2_GGUF:?set STRATA_INKLING2_GGUF}"
: "${STRATA_INKLING2_MTP:?set STRATA_INKLING2_MTP}"
bench="$build/strata-inkling2-spec-bench"
[ -x "$bench" ] || { echo "$bench is missing; build strata-inkling2-spec-bench" >&2; exit 2; }

fixtures=${STRATA_INKLING2_LONG_GOLDENS:-$HOME/code/rlyeh-ref/long}
prompts=${GATE_PROMPTS:-"prose=$fixtures/selfcheck-b1/prompt.ids,code=tests/prompts/inkling2-code.txt,tool=tests/prompts/inkling2-tool.txt"}

status=0
for entry in ${prompts//,/ }; do
  label=${entry%%=*}
  path=${entry#*=}
  if [ ! -f "$path" ]; then echo "skip $label: no $path"; continue; fi
  for prefill in "${prefills[@]}"; do
    echo "=== $label prefill=$prefill tokens=$tokens"
    output=$("$bench" spec "$path" "$prefill" "$tokens" 2>&1)
    code=$?
    printf '%s\n' "$output" | grep -E "^(context|plain|spec|identity)"
    if [ "$code" -ne 0 ]; then
      echo "!! $label prefill=$prefill: the speculative tokens differ from plain decode"
      status=1
    fi
  done
done
exit $status
