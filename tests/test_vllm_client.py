import atexit
import json
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from unittest.mock import Mock

import pytest
import requests

from src import inference


@pytest.fixture
def api(tmp_path):
    request = {
        "model": "e-commerce-support",
        "messages": [{"role": "system", "content": "Assist customers."}, {"role": "user", "content": "Example"}],
        "temperature": 0.0, "max_tokens": 96, "stop_token_ids": [151645, 151643],
    }
    (tmp_path / "request.json").write_text(json.dumps(request), encoding="utf-8")
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def write_json(self, status, payload):
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self.write_json(200, {})
            elif self.path == "/v1/models" and self.headers.get("Authorization") == "Bearer test-key":
                self.write_json(200, {"data": [{"id": request["model"]}]})
            else:
                self.write_json(401, {"error": {"message": "Unauthorized"}})

        def do_POST(self):
            if self.path != "/v1/chat/completions" or self.headers.get("Authorization") != "Bearer test-key":
                self.write_json(401, {"error": {"message": "Unauthorized"}})
                return
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            if seen[-1]["stream"]:
                body = b'data: {"choices":[{"delta":{"content":"Follow up"}}]}\n\ndata: [DONE]\n\n'
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.write_json(200, {
                "object": "chat.completion", "model": request["model"],
                "choices": [{"message": {"role": "assistant", "content": "Check your order history."},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17},
            })

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", tmp_path, seen
        finally:
            server.shutdown()
            worker.join()


def test_vllm_client_uses_openai_chat_contract(api, monkeypatch):
    url, model_dir, seen = api
    monkeypatch.setenv("VLLM_API_KEY", "test-key")
    client = inference.VLLMClient(url, model_dir=model_dir)
    assert client.models() == [client.model]
    history = [{"role": "user", "content": "I have an order."},
               {"role": "assistant", "content": "How can I help?"}]
    result = client.chat("Où trouver ma facture ?", history=history, max_tokens=24)
    assert result["choices"][0]["message"]["content"] == "Check your order history."
    assert result["usage"]["completion_tokens"] == 5
    assert seen == [{
        "model": client.model,
        "messages": [{"role": "system", "content": "Assist customers."}, *history,
                     {"role": "user", "content": "Où trouver ma facture ?"}],
        "temperature": 0.0, "max_tokens": 24, "stop_token_ids": [151645, 151643], "stream": False,
    }]


def test_vllm_client_streams_with_history_and_reports_timeouts(api, monkeypatch):
    url, model_dir, seen = api
    client = inference.VLLMClient(url, model_dir=model_dir, api_key="test-key", timeout=3)
    client.health()
    history = [{"role": "user", "content": "Track my order."}, {"role": "assistant", "content": "Check online."}]
    assert list(client.stream_chat("Where?", history=history, max_tokens=8)) == ["Follow up"]
    assert seen[-1]["messages"][1:-1] == history and seen[-1]["stream"] is True
    get = Mock(side_effect=requests.Timeout)
    monkeypatch.setattr(requests, "get", get)
    with pytest.raises(requests.Timeout):
        client.health(timeout=1)
    assert get.call_args.kwargs["timeout"] == 1


def test_vllm_client_surfaces_http_errors_and_checks_generation_budget(api):
    url, model_dir, seen = api
    client = inference.VLLMClient(f"{url}/v1/", model_dir=model_dir, api_key="incorrect")
    assert client.base_url == f"{url}/v1"
    with pytest.raises(requests.HTTPError) as error:
        client.chat("Track order EC-1.")
    assert error.value.response.status_code == 401
    with pytest.raises(ValueError, match="max_tokens"):
        client.chat("Track order EC-1.", max_tokens=97)
    assert not seen


@pytest.mark.parametrize("instruction, options, expected", [
    (None, {}, "doit contenir du texte"),
    (" \n", {}, "doit contenir du texte"),
    ("Track my order.", {"max_tokens": True}, "max_tokens"),
    ("Track my order.", {"max_tokens": 1.5}, "max_tokens"),
    ("Track my order.", {"history": [{"role": "system", "content": "extra prompt"}]}, "historique"),
    ("Track my order.", {"history": [{"role": "assistant", "content": None}]}, "historique"),
])
def test_vllm_client_validates_inputs_before_network_call(api, instruction, options, expected):
    url, model_dir, seen = api
    client = inference.VLLMClient(url, model_dir=model_dir, api_key="test-key")
    with pytest.raises(ValueError, match=expected):
        client.chat(instruction, **options)
    assert not seen


def test_vllm_start_refuses_to_reuse_an_occupied_port(api, monkeypatch):
    url, model_dir, _ = api
    config_path = model_dir / "serve.yaml"
    config_path.write_text(f"host: 127.0.0.1\nport: {url.rsplit(':', 1)[1]}\n", encoding="utf-8")
    _mock_vllm_artifacts(monkeypatch)
    with pytest.raises(RuntimeError, match="déjà utilisé"):
        inference.start_vllm_server(model_dir, config_path=config_path)


@pytest.mark.parametrize("loaded_models", [["e-commerce-support"], ["unexpected-model"]])
def test_vllm_start_waits_for_model_and_cleans_up_on_mismatch(api, monkeypatch, loaded_models):
    _, model_dir, _ = api
    config_path = model_dir / "serve.yaml"
    config_path.write_text("host: 127.0.0.1\nport: 8000\nserved-model-name: e-commerce-support\n", encoding="utf-8")
    log_path = model_dir / "logs" / "server.log"
    process = Mock()
    process.poll.return_value = None
    spawn = Mock(return_value=process)
    models = Mock(side_effect=[requests.ConnectionError(), loaded_models])
    stop = Mock()
    register = Mock()
    _mock_vllm_artifacts(monkeypatch)
    monkeypatch.setattr(socket, "create_connection", Mock(side_effect=ConnectionRefusedError))
    monkeypatch.setattr(inference.subprocess, "Popen", spawn)
    monkeypatch.setattr(inference.VLLMClient, "health", Mock())
    monkeypatch.setattr(inference.VLLMClient, "models", models)
    monkeypatch.setattr(inference, "sleep", lambda seconds: None)
    monkeypatch.setattr(inference, "stop_vllm_server", stop)
    monkeypatch.setattr(atexit, "register", register)

    if loaded_models == ["e-commerce-support"]:
        assert inference.start_vllm_server(model_dir, config_path=config_path, log_path=log_path) is process
        register.assert_called_once_with(process.shutdown_callback)
        stop.assert_not_called()
    else:
        with pytest.raises(RuntimeError, match="unexpected-model"):
            inference.start_vllm_server(model_dir, config_path=config_path, log_path=log_path)
        stop.assert_called_once_with(process)
        register.assert_not_called()

    assert models.call_count == 2
    command = spawn.call_args.args[0]
    assert command[1:5] == ["-m", "vllm.entrypoints.cli.main", "serve", str(model_dir.resolve())]
    assert command[command.index("--port") + 1] == "8000"
    assert "--enable-prefix-caching" in command and "--enable-chunked-prefill" in command
    assert spawn.call_args.kwargs["start_new_session"] is True
    assert log_path.is_file()


def _mock_vllm_artifacts(monkeypatch):
    monkeypatch.setattr(inference, "vllm_environment", lambda: {
        "can_serve": True, "gpu_total_bytes": 24 * 2**30, "gpu_free_bytes": 23 * 2**30,
    })
    monkeypatch.setattr(inference, "inspect_final_model", lambda directory: {
        "verification": {"prompt_token_ids": [1, 2]}, "files": {"model.safetensors": 3 * 2**30},
    })


def test_vllm_startup_timeout_stops_owned_process(api, monkeypatch):
    _, model_dir, _ = api
    _mock_vllm_artifacts(monkeypatch)
    process = Mock()
    process.poll.return_value = None
    monkeypatch.setattr(inference, "_assert_vllm_port_available", Mock())
    monkeypatch.setattr(inference.subprocess, "Popen", Mock(return_value=process))
    monkeypatch.setattr(inference.VLLMClient, "health", Mock(side_effect=requests.Timeout))
    stop = Mock()
    monkeypatch.setattr(inference, "stop_vllm_server", stop)
    monkeypatch.setattr(inference, "sleep", Mock())
    monkeypatch.setattr(inference, "monotonic", Mock(side_effect=[0.0, 0.0, 1.0, 1.0]))
    with pytest.raises(TimeoutError, match="délai"):
        inference.start_vllm_server(model_dir, startup_timeout=1, log_path=model_dir / "server.log")
    stop.assert_called_once_with(process)


@pytest.mark.parametrize("settings, error", [
    ("host: 0.0.0.0", "loopback"),
    ("gpu-memory-utilization: -0.5", "gpu-memory-utilization"),
    ("max-tokens: 2048", "max-tokens"),
    ("max-num-seqs: true", "max-num-seqs"),
    ("request-timeout: .inf", "request-timeout"),
    ("enable-chunked-prefill: false\nmax-num-batched-tokens: 1024", "max-num-batched-tokens"),
])
def test_invalid_server_config_is_rejected(tmp_path, settings, error):
    config = tmp_path / "serve.yaml"
    config.write_text(settings, encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        inference.load_vllm_config(config)
