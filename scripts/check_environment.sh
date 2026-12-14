#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/_common.sh"

require_nvidia
run_root python - <<'PY'
import sys
from importlib.metadata import version
from pathlib import Path

import bitsandbytes
import peft
import torch
import transformers
import trl

expected = Path(".python-version").read_text().strip()
if ".".join(map(str, sys.version_info[:3])) != expected:
    raise SystemExit(f"Python {expected} est requis dans l’environnement racine.")
print(sys.version)
for name in ("torch", "transformers", "peft", "trl", "bitsandbytes"):
    print(f"{name} {version(name)}")
if not torch.cuda.is_available():
    raise SystemExit("PyTorch ne voit aucun GPU CUDA dans l’environnement racine.")
print(f"CUDA {torch.version.cuda} · {torch.cuda.get_device_name(0)} · {torch.cuda.get_arch_list()}")
print((torch.ones((16, 16), device="cuda") @ torch.ones((16, 16), device="cuda"))[0, 0].item())
PY
run_vllm python -m src.inference environment
