import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import torch
import pytest
from datasets import Dataset
from transformers import Qwen2Config, Qwen2ForCausalLM

from src import evaluation, inference, preprocessing, training


@pytest.mark.integration
def test_cpu_pipeline_prepares_trains_reloads_evaluates_and_serves(tmp_path, monkeypatch, chat_tokenizer, offline_bertscore):
    rows = []
    for index in range(40):
        if index % 2:
            rows.append({"instruction": f" Track  order {index} ", "response": f"Track your order {index} online",
                         "category": "order", "intent": "track_order"})
        else:
            rows.append({"instruction": f" Return  item {index} ", "response": f"Return your item {index} online",
                         "category": "return", "intent": "return_item"})
    raw = Dataset.from_list([*rows, rows[0], {**rows[0], "instruction": " "}])
    loads = []

    def read_fixture(dataset_id, **options):
        loads.append((dataset_id, options["split"]))
        return raw

    monkeypatch.setattr("datasets.load_dataset", read_fixture)
    partition_dir = tmp_path / "prepared"
    splits = training.load_training_splits(chat_tokenizer, dataset_id="local-fixture", seed=42, path=partition_dir)
    restored = training.load_training_splits(chat_tokenizer, dataset_id="local-fixture", seed=42, path=partition_dir)
    assert loads == [("local-fixture", "train")]
    assert sum(map(len, splits.values())) == 40
    assert restored["test"].to_dict() == splits["test"].to_dict()
    assert not preprocessing.split_overlaps(restored)[["instruction", "response"]].to_numpy().any()

    base_path = tmp_path / "tiny-qwen"
    config = Qwen2Config(
        vocab_size=len(chat_tokenizer), hidden_size=32, intermediate_size=48, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, bos_token_id=chat_tokenizer.bos_token_id,
        eos_token_id=chat_tokenizer.eos_token_id, pad_token_id=chat_tokenizer.pad_token_id, tie_word_embeddings=False,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(973)
        Qwen2ForCausalLM(config).save_pretrained(base_path)
    chat_tokenizer.save_pretrained(base_path)
    for module in (inference, evaluation):
        monkeypatch.setattr(module, "MODEL_ID", str(base_path))
        monkeypatch.setattr(module, "MODEL_REVISION", None)

    base, tokenizer = inference.load_base_model(device="cpu")
    model, modules = training.configure_lora(base, {
        "method": "lora", "r": 2, "lora_alpha": 4, "lora_dropout": 0, "target_modules": ["q_proj", "v_proj"],
    })
    assert modules.targets == {"q_proj": 1, "v_proj": 1}
    initial = training.snapshot_adapter(model)
    trainer = training.build_sft_trainer(model, tokenizer, restored["train"], restored["validation"], options={
        "output_dir": str(tmp_path / "trained"), "max_steps": 2, "max_length": 256,
        "per_device_train_batch_size": 2, "per_device_eval_batch_size": 2, "learning_rate": 0.01,
        "gradient_checkpointing": False, "optim": "adamw_torch", "eval_strategy": "steps", "eval_steps": 1,
        "save_strategy": "steps", "save_steps": 1, "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss", "greater_is_better": False, "disable_tqdm": True,
        "early_stopping": {"patience": 2}, "logging_steps": 1, "report_to": [],
    }, seed=42)
    progress = tmp_path / "results" / "progress.jsonl"
    outcome = training.run_sft(trainer, progress_path=progress)
    assert trainer.state.global_step == 2
    assert progress.is_file() and Path(outcome["best_checkpoint"]).is_dir()
    assert math.isfinite(outcome["train"]["train_loss"]) and math.isfinite(outcome["validation"]["eval_loss"])
    best = training.snapshot_adapter(trainer.model)
    assert any(not torch.equal(initial[key], best[key]) for key in best)

    adapter, adapter_tokenizer = inference.load_adapter_model(outcome["adapter_dir"], device="cpu")
    reloaded = training.snapshot_adapter(adapter)
    assert reloaded.keys() == best.keys() and all(torch.equal(value, best[key]) for key, value in reloaded.items())
    assert not adapter.training and not any(weight.requires_grad for weight in adapter.parameters())

    results = tmp_path / "results" / "predictions.json"
    settings = inference.GenerationSettings(max_new_tokens=4, batch_size=1)
    checkpoint = evaluation.collect_predictions(restored["test"], results, indices=[0, 1], settings=settings,
                                                model_loader=lambda: (adapter, adapter_tokenizer))
    scored, answers = evaluation.score_predictions(checkpoint)
    assert scored["evaluated_examples"] == 2 and scored["inference"]["generation_seconds"] > 0
    assert all(math.isfinite(scored["bertscore"][name]) for name in ("precision", "recall", "f1"))
    assert all(0 < row["generated_tokens"] <= 4 for row in answers)
    assert [row["test_index"] for row in json.loads(results.read_text(encoding="utf-8"))["rows"]] == [0, 1]
    timed = inference.measure_transformers_batch(
        [row["instruction"] for row in answers], adapter, adapter_tokenizer,
        system_message={"role": "system", "content": preprocessing.SYSTEM_PROMPT},
        stop_tokens=[adapter_tokenizer.eos_token_id], max_tokens=4,
    )
    assert len(timed) == 2 and all(0 < value.ttft_seconds <= value.latency_seconds for value in timed)

    request_profile = {
        "model": "tiny-qwen-support", "messages": [{"role": "system", "content": preprocessing.SYSTEM_PROMPT}],
        "temperature": 0.0, "max_tokens": 4, "stop_token_ids": [adapter_tokenizer.eos_token_id],
    }
    (tmp_path / "request.json").write_text(json.dumps(request_profile), encoding="utf-8")
    received = []

    class CompletionHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            received.append((self.path, request))
            generated = inference.generate_responses(
                request["messages"][-1]["content"], adapter, adapter_tokenizer,
                settings=inference.GenerationSettings(max_new_tokens=request["max_tokens"]),
            ).responses[0]
            body = json.dumps({
                "object": "chat.completion", "model": request["model"],
                "choices": [{"message": {"role": "assistant", "content": generated.text}}],
                "usage": {"completion_tokens": generated.tokens},
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", 0), CompletionHandler) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            client = inference.VLLMClient(f"http://127.0.0.1:{server.server_port}", model_dir=tmp_path, timeout=15)
            completion = client.chat(answers[0]["instruction"])
        finally:
            server.shutdown()
            worker.join()

    [(endpoint, request)] = received
    assert endpoint == "/v1/chat/completions" and request["messages"][0] == request_profile["messages"][0]
    assert completion["model"] == request_profile["model"]
    assert completion["choices"][0]["message"]["content"] == answers[0]["prediction"]
    assert completion["usage"]["completion_tokens"] == answers[0]["generated_tokens"]
