#!/usr/bin/env bash
# One request per replica and one through the router: proof that the four GPUs
# load, answer, and are reachable behind one endpoint.
#
#   ./deploy/vast/smoke.sh              # every replica plus the router
#   ./deploy/vast/smoke.sh --dry-run
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

dry_run=0
[[ "${1:-}" == "--dry-run" ]] && dry_run=1
MODEL_ID="${MODEL_ID:-inkling2-mini}"

body() {
    cat <<EOF
{"model":"${MODEL_ID}","messages":[{"role":"user","content":"In one sentence, what is a KV cache?"}],"max_tokens":24,"temperature":0}
EOF
}

ask() {
    local url="$1" label="$2"
    printf '+ POST %s/v1/chat/completions  (%s)\n' "${url}" "${label}"
    (( dry_run )) && return 0
    local started reply
    started=$(date +%s%N)
    reply=$(curl -fsS --max-time 600 -H 'Content-Type: application/json' -d "$(body)" \
                 "${url}/v1/chat/completions")
    printf '  %s ms  %s\n' "$(( ($(date +%s%N) - started) / 1000000 ))" \
        "$(printf '%s' "${reply}" | head -c 240)"
}

for ((i = 0; i < REPLICAS; i++)); do
    ask "http://127.0.0.1:$((BASE_PORT + i))" "replica ${i}"
done
ask "http://127.0.0.1:${ROUTER_PORT}" "router"
echo
echo "the same request twice through the router must land on the same replica:"
if (( ! dry_run )); then
    for _ in 1 2; do
        curl -fsS -H 'Content-Type: application/json' -H 'X-Strata-Conversation: smoke-affinity' \
             -d "$(body)" "http://127.0.0.1:${ROUTER_PORT}/v1/chat/completions" >/dev/null
    done
    curl -fsS "http://127.0.0.1:${ROUTER_PORT}/health" | head -c 400; echo
fi
