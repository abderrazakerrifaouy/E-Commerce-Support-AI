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
                assert measured == inference.TimedGeneration((1, 2, 3), 2, 2, 5, 3)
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


def test_scenario_keeps_successes_and_excludes_failed_and_single_token_tpot():
    def measure(prompts, max_tokens, started):
        if max_tokens == 4:
            return [inference_benchmark.RequestFailure("CUDA out of memory")] * len(prompts)
        return [
            inference.TimedGeneration((1,), 3, 0.1, 1.2, 0.9),
            inference.TimedGeneration((2,), 1, 0.2, 0.6, 0.2),
            inference_benchmark.RequestFailure("CUDA out of memory"),
        ]

    summary, rows = inference_benchmark._scenario("transformers", measure, ["a", "b", "c"], 3, 16, None, None, 4)
    assert (summary["requests_succeeded"], summary["requests_failed"], summary["warmup_requests_failed"]) == (2, 1, 3)
    assert summary["p50_latency_seconds"] == pytest.approx(0.9)
    assert summary["p95_latency_seconds"] == pytest.approx(1.17)
    assert summary["p99_latency_seconds"] == pytest.approx(1.194)
    assert summary["mean_tpot_seconds"] == pytest.approx(0.4)
    assert rows[1]["tpot_seconds"] is None
    assert rows[2]["error"] == "CUDA out of memory"


def test_save_rerun_preserves_existing_metrics_and_builds_gpu_plots(tmp_path):
    sample = {
        "concurrency": 1, "mean_latency_seconds": 1.0, "mean_ttft_seconds": 0.2,
        "gpu_peak_bytes": 1024, "gpu_idle_bytes": 128,
    }
    report = {
        "profile": "smoke", "scope": "cuda_comparison", "environment": {"gpu": "test fixture"},
        "protocol": {"concurrencies": [1]}, "summary": [{**sample, "engine": "transformers"}],
        "speedup": [{"concurrency": 1, "latency_speedup": None}],
    }
    first = inference_benchmark.save_inference_benchmark(report, tmp_path)
    original = first.read_bytes()
    second = inference_benchmark.save_inference_benchmark({**report, "profile": "full"}, tmp_path)
    assert first == tmp_path / "metrics/inference_benchmark.json"
    assert second.parent.parent.parent == tmp_path / "runs"
    assert first.read_bytes() == original
    assert second.with_suffix(".csv").is_file()
    plots = inference_benchmark.plot_inference_benchmark(second)
    assert {path.name for path in plots} == {
        "inference_latency_comparison.png", "inference_throughput_comparison.png", "inference_ttft_comparison.png",
        "inference_memory_comparison.png", "inference_speedup.png",
    }
    assert all(path.read_bytes().startswith(b"\x89PNG") for path in plots)
