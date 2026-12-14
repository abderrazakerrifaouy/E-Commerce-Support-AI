#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/_common.sh"

require_nvidia
python_version="$(tr -d '\r\n' < .python-version)"
uv sync --locked --extra gpu --python "$python_version"
uv sync --project configs/vllm --locked --python "$python_version"
run_vllm python -m ipykernel install --prefix "$PROJECT_ROOT/.venv" \
    --name e-commerce-vllm --display-name "Python (vLLM)"

if [[ "${VLLM_DOWNLOAD_KERNELS:-0}" == 1 ]]; then
    run_vllm vllm download-kernels
fi
