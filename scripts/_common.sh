#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd -- "$PROJECT_ROOT"

command -v uv >/dev/null || { echo "Installez uv et ajoutez-le au PATH." >&2; exit 1; }

ENV_ARGS=()
if [[ -f .env ]]; then
    ENV_ARGS=(--env-file .env)
fi

run_root() {
    uv run --no-sync "${ENV_ARGS[@]}" -- "$@"
}

run_vllm() {
    uv run --project configs/vllm --no-sync "${ENV_ARGS[@]}" -- "$@"
}

require_nvidia() {
    [[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || {
        echo "Le profil Vast.ai requiert Linux x86_64." >&2
        exit 1
    }
    command -v nvidia-smi >/dev/null || { echo "nvidia-smi est absent." >&2; exit 1; }
    nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.free --format=csv
}
