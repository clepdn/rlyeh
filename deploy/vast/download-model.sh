#!/usr/bin/env bash
# Download the Inkling 2 Mini checkpoint the 4-GPU kit serves.
#
#   ./deploy/vast/download-model.sh              # download and verify
#   ./deploy/vast/download-model.sh --dry-run    # print URLs and hashes only
#   SKIP_SHA=1 ./deploy/vast/download-model.sh   # skip the pinned hash check
#
# The GGUF is 16.6 GB and its hash is pinned: a truncated or re-quantized file
# would load and then produce different tokens, which is the one failure mode
# that is expensive to notice on a rented box.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

GGUF_URL="${GGUF_URL:-https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/Old_Support/Inkling-2-Mini-UD-Q4_K_M.gguf_file}"
GGUF_SHA256="${GGUF_SHA256:-f90c5a4df44d335ac9f9eea2a15c31d6c5a377b1b3cd9ff7fc2cf123f3cdf7e1}"
MTP_URL="${MTP_URL:-https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/main/mtp.safetensors}"
# Optional: the speculative head is not part of the main branch's runtime yet.
MTP_SHA256="${MTP_SHA256:-}"

dry_run=0
[[ "${1:-}" == "--dry-run" ]] && dry_run=1

say() { printf '\n\033[1m== %s\033[0m\n' "$*"; }
run() {
    printf '+ %s\n' "$*"
    (( dry_run )) || "$@"
}

sha() { sha256sum "$1" | cut -d' ' -f1; }

say "paths"
cat <<EOF
model directory : ${MODEL_DIR}
gguf            : ${GGUF}
                 ${GGUF_URL}
                 sha256 ${GGUF_SHA256}
mtp head        : ${MTP}
                 ${MTP_URL}
                 sha256 ${MTP_SHA256:-<not pinned>}
EOF
(( dry_run )) && exit 0

mkdir -p "${MODEL_DIR}"

fetch() {  # fetch <url> <destination> <expected sha256 or empty>
    local url="$1" dest="$2" want="$3"
    if [[ -f "${dest}" ]]; then
        echo "${dest} exists ($(stat -c %s "${dest}") bytes); resuming if short"
    fi
    # --continue-at - resumes a partial download instead of starting over.
    curl --fail --location --continue-at - --retry 5 --retry-delay 5 \
         --output "${dest}" "${url}"
    local got
    got=$(sha "${dest}")
    if [[ -n "${want}" ]]; then
        if [[ "${got}" != "${want}" ]]; then
            echo "error: ${dest} sha256 is ${got}, expected ${want}" >&2
            echo "       delete the file and download it again" >&2
            exit 1
        fi
        echo "sha256 ok: ${got}"
    else
        echo "sha256 (not pinned): ${got}"
    fi
}

say "gguf"
if [[ -f "${GGUF}" && "$(sha "${GGUF}")" == "${GGUF_SHA256}" ]]; then
    echo "${GGUF} is already present and matches"
elif [[ "${SKIP_SHA:-0}" == "1" ]]; then
    fetch "${GGUF_URL}" "${GGUF}" ""
else
    fetch "${GGUF_URL}" "${GGUF}" "${GGUF_SHA256}"
fi

say "speculative head (optional)"
if [[ -f "${MTP}" ]]; then
    echo "${MTP} is already present"
else
    fetch "${MTP_URL}" "${MTP}" "${MTP_SHA256}"
fi

say "summary"
ls -la "${MODEL_DIR}"
