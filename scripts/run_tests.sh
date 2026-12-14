#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/_common.sh"

export VLLM_TEST_PYTHON="${VLLM_TEST_PYTHON:-$PROJECT_ROOT/configs/vllm/.venv/bin/python}"
run_root python -m pytest -ra "$@"
