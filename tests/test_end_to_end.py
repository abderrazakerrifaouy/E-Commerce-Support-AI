import json
import os
import secrets
import socket
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from src.inference import FINAL_MODEL_DIR, load_vllm_config


@pytest.mark.gpu
@pytest.mark.integration
def test_real_vllm_api_generates_and_releases_server(tmp_path):
    if sys.platform != "linux" or not torch.cuda.is_available():
        pytest.skip("requiert Linux CUDA")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        pytest.skip("requiert BF16 natif")
    python = os.environ.get("VLLM_TEST_PYTHON")
    if not python or not Path(python).is_file():
        pytest.skip("requiert le Python de configs/vllm, configuré par scripts/run_tests.sh")
    if not FINAL_MODEL_DIR.exists():
        pytest.skip("requiert l’export local models/final")

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    config = tmp_path / "serve.yaml"
    defaults = load_vllm_config()
    config.write_text(json.dumps({**defaults, "host": "127.0.0.1", "port": port}), encoding="utf-8")
    log = tmp_path / "server.log"
    environment = {**os.environ, "VLLM_API_KEY": secrets.token_urlsafe(32)}
    command = [python, "-m", "src.inference", "check-vllm", "--no-save-smoke-report",
               "--config", str(config), "--log-path", str(log)]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          encoding="utf-8", env=environment) as process:
        try:
            stdout, stderr = process.communicate(timeout=defaults["startup-timeout"] + 5 * defaults["request-timeout"])
        except subprocess.TimeoutExpired:
            process.terminate()
            process.communicate(timeout=30)
            pytest.fail(f"La validation vLLM a expiré. Journal {log}.")
    assert process.returncode == 0, f"{stderr}\nJournal {log}"
    report = json.loads(stdout)
    assert report["health"] == "ok" and defaults["served-model-name"] in report["models"]
    assert report["auth_required"] and report["server_stopped"]
    assert report["response"].strip() and report["streamed_followup"].strip()
    assert len(report["concurrent_responses"]) == 4 and all(report["concurrent_responses"])
    with pytest.raises(ConnectionRefusedError):
        socket.create_connection(("127.0.0.1", port), timeout=2)
