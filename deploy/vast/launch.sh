#!/usr/bin/env bash
# Serve the 4-GPU box: one strata-server per GPU plus the front router.
#
#   ./deploy/vast/launch.sh              # start replicas, wait for health, start router
#   ./deploy/vast/launch.sh --dry-run    # print the command lines only
#   ./deploy/vast/launch.sh stop         # stop the router and the replicas
#
# Each replica owns one GPU through CUDA_VISIBLE_DEVICES and its own context, so
# a replica that dies takes down a quarter of the capacity and nothing else.
# Conversation affinity in the router (apps/strata_router.py) keeps a
# conversation on one replica, which is what makes prompt reuse and the
# prompt-boundary snapshots pay off.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

action="${1:-start}"
dry_run=0
[[ "${action}" == "--dry-run" ]] && { dry_run=1; action=start; }

say() { printf '\n\033[1m== %s\033[0m\n' "$*"; }

replica_urls() {
    local urls=()
    for ((i = 0; i < REPLICAS; i++)); do urls+=("http://127.0.0.1:$((BASE_PORT + i))"); done
    (IFS=,; echo "${urls[*]}")
}

stop_all() {
    if [[ -f "${LOG_DIR}/router.pid" ]]; then
        kill "$(cat "${LOG_DIR}/router.pid")" 2>/dev/null || true
        rm -f "${LOG_DIR}/router.pid"
    fi
    for ((i = 0; i < REPLICAS; i++)); do
        local pid_file="${LOG_DIR}/replica-${i}.pid"
        [[ -f "${pid_file}" ]] || continue
        kill "$(cat "${pid_file}")" 2>/dev/null || true
        rm -f "${pid_file}"
    done
    echo "stopped"
}

if [[ "${action}" == "stop" ]]; then
    stop_all
    exit 0
fi
[[ "${action}" == "start" ]] || { echo "usage: $0 [start|stop|--dry-run]" >&2; exit 2; }

if (( ! dry_run )); then
    [[ -x "${BUILD}/strata-server" ]] || {
        echo "error: ${BUILD}/strata-server not built; run deploy/vast/setup.sh" >&2; exit 1; }
    [[ -f "${GGUF}" ]] || {
        echo "error: ${GGUF} not found; run deploy/vast/download-model.sh" >&2; exit 1; }
fi
(( dry_run )) || mkdir -p "${LOG_DIR}"

say "replicas"
for ((i = 0; i < REPLICAS; i++)); do
    port=$((BASE_PORT + i))
    log="${LOG_DIR}/replica-${i}.log"
    # STRATA_INKLING2_VRAM_EXPERTS=auto keeps the whole 13.8 GiB expert set in
    # the card's 22 GB when it fits (which pins nothing at all), and falls back
    # to the mapped pinned copy plus a VRAM arena when it does not.
    cmd=(env "CUDA_VISIBLE_DEVICES=${i}"
         "STRATA_INKLING2_VRAM_EXPERTS=${STRATA_INKLING2_VRAM_EXPERTS:-auto}"
         "STRATA_INKLING2_CPU_THREADS=${STRATA_INKLING2_CPU_THREADS:-0}"
         ${REPLICA_ENV}
         "${BUILD}/strata-server"
         --model "${GGUF}"
         --model-type inkling2
         --model-id "${MODEL_ID}"
         --host 127.0.0.1
         --port "${port}"
         --context-size "${CONTEXT}"
         --batch-slots "${BATCH_SLOTS}")
    printf '+ %s\n' "${cmd[*]}"
    if (( ! dry_run )); then
        "${cmd[@]}" >"${log}" 2>&1 &
        echo $! >"${LOG_DIR}/replica-${i}.pid"
    fi
done

if (( dry_run )); then
    cat <<EOF

+ python3 ${STRATA_ROOT}/apps/strata_router.py --host ${ROUTER_HOST} --port ${ROUTER_PORT} \\
      --replicas $(replica_urls)
EOF
    exit 0
fi

say "waiting for health"
deadline=$((SECONDS + 900))
for ((i = 0; i < REPLICAS; i++)); do
    port=$((BASE_PORT + i))
    until curl -fsS --max-time 2 "http://127.0.0.1:${port}/v1/health" >/dev/null 2>&1; do
        if (( SECONDS > deadline )); then
            echo "error: replica ${i} on port ${port} is not healthy; see ${LOG_DIR}/replica-${i}.log" >&2
            tail -n 20 "${LOG_DIR}/replica-${i}.log" >&2 || true
            exit 1
        fi
        if ! kill -0 "$(cat "${LOG_DIR}/replica-${i}.pid")" 2>/dev/null; then
            echo "error: replica ${i} exited during load" >&2
            tail -n 40 "${LOG_DIR}/replica-${i}.log" >&2 || true
            exit 1
        fi
        sleep 2
    done
    echo "replica ${i} ready on :${port}"
done

say "router"
python3 "${STRATA_ROOT}/apps/strata_router.py" \
    --host "${ROUTER_HOST}" --port "${ROUTER_PORT}" \
    --replicas "$(replica_urls)" \
    >"${LOG_DIR}/router.log" 2>&1 &
echo $! >"${LOG_DIR}/router.pid"
until curl -fsS --max-time 2 "http://127.0.0.1:${ROUTER_PORT}/health" >/dev/null 2>&1; do
    sleep 1
done
echo "router ready on :${ROUTER_PORT} -> $(replica_urls)"

cat <<EOF

OpenAI endpoint : http://$(hostname -I 2>/dev/null | awk '{print $1}'):${ROUTER_PORT}/v1
logs            : ${LOG_DIR}
stop            : ./deploy/vast/launch.sh stop
EOF
