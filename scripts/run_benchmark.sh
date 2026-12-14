#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/_common.sh"

exec uv run --project configs/vllm --no-sync "${ENV_ARGS[@]}" -- python -m src.inference_benchmark \
    --profile full --plot-python "$PROJECT_ROOT/.venv/bin/python" "$@"
