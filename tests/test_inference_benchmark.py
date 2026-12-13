import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from src import inference, inference_benchmark


@pytest.mark.parametrize("include_usage", [True, False])
def test_vllm_ttft_uses_first_token_id_in_chunked_sse(tmp_path, monkeypatch, include_usage):
    model = {
        "model": "test-model", "messages": [{"role": "system", "content": "Assist customers."}],
        "temperature": 0, "max_tokens": 96, "stop_token_ids": [151645, 151643],
    }
    (tmp_path / "request.json").write_text(json.dumps(model), encoding="utf-8")
    received = []
    events = [
        {"prompt_token_ids": [1, 2, 3], "choices": [{"delta": {"role": "assistant"}, "token_ids": []}]},
        {"choices": [{"delta": {"content": ""}, "token_ids": [10]}]},
        {"choices": [{"delta": {"content": "Hello"}, "token_ids": [11]}]},
    ]
    if include_usage:
        events.append({"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2}})

    class StreamingHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            received.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for value in [*(json.dumps(event) for event in events), "[DONE]"]:
                chunk = f"data: {value}\n\n".encode()
                self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
            self.wfile.write(b"0\r\n\r\n")

    clock = iter([11, 12, 13, 14, 15])
    monkeypatch.setattr(inference, "perf_counter", lambda: next(clock))
    with ThreadingHTTPServer(("127.0.0.1", 0), StreamingHandler) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            client = inference.VLLMClient(f"http://127.0.0.1:{server.server_port}", model_dir=tmp_path)
            if include_usage:
                measured = client.measure_chat("Track my order.", max_tokens=8, started=10)
                assert measured == inference.TimedGeneration((1, 2, 3), 2, 2, 5)
            else:
                with pytest.raises(RuntimeError, match="Flux vLLM incomplet"):
                    client.measure_chat("Track my order.", max_tokens=8, started=10)
        finally:
            server.shutdown()
            worker.join()
    [(endpoint, payload)] = received
    assert endpoint == "/v1/chat/completions"
    assert payload["stream"] is True and payload["return_token_ids"] is True
    assert payload["stream_options"] == {"include_usage": True}


def test_scenario_uses_total_wave_time_and_excludes_warmup(monkeypatch):
    clock = iter([0, 1, 3, 4, 5])
    monkeypatch.setattr(inference_benchmark, "perf_counter", lambda: next(clock))
    limits = []

    def measure(prompts, max_tokens, started):
        limits.append(max_tokens)
        return [inference.TimedGeneration((i,), i + 2, 0.1 * (i + 1), 0.4 * (i + 1))
                for i in range(len(prompts))]

    summary, rows = inference_benchmark._scenario(
        "transformers", measure, ["a", "b", "c", "d"], 2, 16, None, None, 4,
    )
    assert limits == [4, 16, 16]
    assert len(rows) == summary["requests"] == 4
    assert summary["seconds"] == 3
    assert summary["tokens_per_second"] == pytest.approx(10 / 3)
    assert summary["requests_per_second"] == pytest.approx(4 / 3)
    assert summary["mean_latency_seconds"] == pytest.approx(0.6)
    assert summary["mean_ttft_seconds"] == pytest.approx(0.15)
    assert summary["gpu_peak_bytes"] is None


def test_comparison_checks_actual_prompt_ids():
    row = {"concurrency": 1, "index": 0, "prompt_sha256": "a"}
    baseline = {**row, "engine": "transformers"}
    target = {**row, "engine": "vllm"}
    inference_benchmark._compare_prompts([baseline, target])
    with pytest.raises(RuntimeError, match="mêmes tokens de prompt"):
        inference_benchmark._compare_prompts([baseline, {**target, "prompt_sha256": "b"}])
