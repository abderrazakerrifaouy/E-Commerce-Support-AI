import json
from importlib.util import find_spec
from pathlib import Path
from sys import platform
from types import SimpleNamespace

import pytest
import torch
from datasets import Dataset, load_from_disk
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import AutoModelForCausalLM, EarlyStoppingCallback, PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
from yaml import safe_load

from src import training


def _dataset(lengths):
    return Dataset.from_dict({
        "input_ids": [[1] + [3] * (length - 2) + [2] for length in lengths],
        "labels": [[-100, -100] + [3] * (length - 3) + [2] for length in lengths],
    })


@pytest.fixture
def tiny_qlora_checkpoint(tmp_path):
    vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3}
    vocab.update({str(i): i for i in range(4, 128)})
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="<unk>")),
        pad_token="<pad>", bos_token="<bos>", eos_token="<eos>", unk_token="<unk>",
    )
    config = Qwen2Config(
        vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True,
        bos_token_id=1, eos_token_id=2, pad_token_id=0,
    )
    Qwen2ForCausalLM(config).save_pretrained(tmp_path / "base")
    return tmp_path / "base", tokenizer


def _model(checkpoint, device):
    settings = {
        "backend": "bitsandbytes", "load_in_4bit": True, "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_use_double_quant": True,
    }
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, dtype=torch.bfloat16, device_map={"": device},
        quantization_config=training.build_4bit_config(settings, compute_dtype=torch.bfloat16),
    )
    training.prepare_4bit_training(model)
    return training.configure_lora(model, {
        "method": "qlora", "r": 2, "lora_alpha": 4, "lora_dropout": 0,
        "target_modules": ["q_proj", "v_proj"],
    })[0]


def _options(output, backend="torch"):
    return {
        "output_dir": str(output), "per_device_train_batch_size": 2, "per_device_eval_batch_size": 2,
        "gradient_accumulation_steps": 2, "gradient_checkpointing": True,
        "optim": "adamw_torch", "early_stopping": {"patience": 2},
        "eval_strategy": "epoch", "save_strategy": "epoch", "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss", "greater_is_better": False,
        "report_to": [], "loss_backend": backend, "max_length": 32, "group_by_length": True,
        "disable_tqdm": True, "logging_steps": 1,
    }


def test_cpu_loss_and_benchmark_callbacks(tiny_qlora_checkpoint, tmp_path):
    checkpoint, tokenizer = tiny_qlora_checkpoint
    model = _model(checkpoint, "cpu")
    dataset = _dataset([5, 7, 4])
    options = _options(tmp_path)
    options.update(num_train_epochs=5, learning_rate=0.0)
    trainer = training.build_sft_trainer(model, tokenizer, dataset, dataset, options=options, seed=42)
    assert any(isinstance(callback, EarlyStoppingCallback) for callback in trainer.callback_handler.callbacks)
    assert trainer.args.report_to == []
    assert trainer.args.group_by_length and trainer.args.prediction_loss_only
    assert trainer.loss_backend == "torch"
    batch = trainer.data_collator([dataset[0], dataset[1]])
    assert batch["input_ids"].shape == (2, 8)
    assert torch.all(batch["labels"][batch["attention_mask"] == 0] == -100)
    with torch.no_grad():
        model.eval()
        reference = model(**batch).logits
        labels = batch["labels"][..., 1:]
        supervised = labels.ne(-100)
        denominator = supervised.sum() + 3
        expected = torch.nn.functional.cross_entropy(reference[..., :-1, :][supervised], labels[supervised],
                                                     reduction="sum") / denominator
        expected_accuracy = (reference.argmax(dim=-1)[..., :-1][supervised] == labels[supervised]).float().mean()
        loss, outputs = trainer.compute_loss(model, batch, return_outputs=True, num_items_in_batch=denominator)
    torch.testing.assert_close(loss, expected)
    assert list(outputs) == ["loss"]
    assert "entropy" not in trainer._metrics["eval"]
    assert trainer._metrics["eval"]["mean_token_accuracy"][-1] == pytest.approx(expected_accuracy.item())
    tested = trainer.evaluate()
    assert tested["eval_loss"] > 0
    with torch.no_grad():
        losses = []
        for row in dataset:
            single = trainer.data_collator([row])
            count = single["labels"].ne(-100).sum().item()
            losses.append((model(**single).loss.item(), count))
    expected_eval_loss = sum(value * count for value, count in losses) / sum(count for _, count in losses)
    assert tested["eval_loss"] == pytest.approx(expected_eval_loss, abs=1e-6)
    assert trainer.evaluate()["eval_loss"] == tested["eval_loss"]
    result = training.run_sft(trainer, progress_path=tmp_path / "training.jsonl")
    assert trainer.state.epoch == 3
    assert trainer.state.num_input_tokens_seen == 3 * (5 + 7 + 4)
    assert trainer.samples_seen == 3 * len(dataset)
    assert Path(result["best_checkpoint"]).name == "checkpoint-1"
    assert (result["adapter_dir"] / "adapter_model.safetensors").is_file()
    initial = training.snapshot_adapter(model)
    with torch.no_grad():
        next(parameter for parameter in model.parameters() if parameter.requires_grad).add_(1)
    training.restore_adapter(model, initial)
    for key, value in training.snapshot_adapter(model).items():
        torch.testing.assert_close(value, initial[key], rtol=0, atol=0)

    benchmark = training._benchmark_options(options, 8, 8, 1, str(tmp_path / "probe"))
    probe = training.build_sft_trainer(model, tokenizer, dataset, dataset, options=benchmark, seed=42,
                                       enable_early_stopping=False)
    assert probe.args.report_to == [] and probe.args.eval_strategy == "no"
    assert not any(isinstance(callback, EarlyStoppingCallback) for callback in probe.callback_handler.callbacks)
    with pytest.raises(ValueError, match="eval_strategy"):
        training.build_sft_trainer(model, tokenizer, dataset, dataset, options=benchmark, seed=42)


def test_benchmark_skips_oom_and_selects_actual_throughput(tmp_path, monkeypatch):
    lengths = [4 + i % 23 for i in range(128)]
    train = _dataset(lengths)
    validation = _dataset([11, 25, 13, 24, 8, 23, 5, 22])
    calls = []

    def launch(request, directory):
        options = request["options"]
        batch, accumulation = options["per_device_train_batch_size"], options["gradient_accumulation_steps"]
        phase = request["phase"]
        calls.append((batch, phase))
        assert batch * accumulation == 64 and options["gradient_checkpointing"]
        assert options["per_device_eval_batch_size"] == 4
        assert options["eval_strategy"] == "no" and options["report_to"] == "none"
        if phase == "measure":
            assert options["loss_backend"] == "torch"
        splits = load_from_disk(request["dataset_path"])
        assert len(splits["train"]) == 128
        assert list(map(len, splits["longest_train"]["input_ids"])) == sorted(lengths, reverse=True)[:64]
        assert list(map(len, splits["longest_validation"]["input_ids"])) == [25, 24, 23, 22]
        if (batch, phase) in {(32, "probe"), (16, "measure")}:
            return {"status": "oom", "error": "CUDA out of memory"}
        return {"status": "ok", "tokens_per_second": {8: 430, 4: 510}.get(batch, 100),
                "loss_backend": "torch", "attention_implementation": "sdpa"}

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "simulated")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (23 * 2**30, 24 * 2**30))
    monkeypatch.setattr(training, "_launch_benchmark_worker", launch)
    path = tmp_path / "qlora_benchmark.json"
    options = _options(tmp_path) | {"per_device_eval_batch_size": 4}
    report = training.benchmark_sft(
        train, validation, options=options, adapter_options={}, initial_weights={"a": torch.zeros(1)},
        output_path=path, seed=42, attention_implementation="sdpa", warmup_steps=1, benchmark_steps=1,
    )
    assert calls == [
        (8, "probe"), (8, "measure"), (32, "probe"), (16, "probe"), (16, "measure"),
        (4, "probe"), (4, "measure"), (2, "probe"), (2, "measure"), (1, "probe"), (1, "measure"),
    ]
    assert report == json.loads(path.read_text(encoding="utf-8"))
    assert report["selected"]["batch_size"] == 4
    assert all(result["probe"]["free_before_bytes"] == result["probe"]["free_after_bytes"]
               for result in report["results"])
    selected = training.selected_qlora_options(options, report)
    assert (selected["per_device_train_batch_size"], selected["gradient_accumulation_steps"]) == (4, 16)
    assert selected["eval_strategy"] == "epoch" and selected["early_stopping"]["patience"] == 2
    assert selected["per_device_eval_batch_size"] == 4 and not selected["auto_find_batch_size"]
    with pytest.raises(ValueError, match="profil"):
        training.selected_qlora_options(options, report | {"complete": False})


def test_worker_releases_only_cuda_oom(tmp_path, monkeypatch):
    request, response = tmp_path / "request.json", tmp_path / "response.json"
    request.write_text("{}", encoding="utf-8")
    cleared = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 1024)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: cleared.append(True))
    oom = torch.cuda.OutOfMemoryError("CUDA out of memory")

    def fail_oom(_):
        raise oom

    monkeypatch.setattr(training, "_measure_benchmark_trial", fail_oom)
    training._benchmark_worker(str(request), str(response))
    assert oom.__traceback__ is None
    assert json.loads(response.read_text(encoding="utf-8")) == {
        "status": "oom", "error": "CUDA out of memory", "peak_allocated_bytes": 1024,
    }
    assert cleared == [True]

    def fail_unrelated(_):
        raise RuntimeError("unexpected shape")

    monkeypatch.setattr(training, "_measure_benchmark_trial", fail_unrelated)
    with pytest.raises(RuntimeError, match="unexpected shape"):
        training._benchmark_worker(str(request), str(response))
    assert cleared == [True, True]


def test_released_vram_detects_unfreed_memory(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (10 * 2**30, 24 * 2**30))
    with pytest.raises(RuntimeError, match="VRAM"):
        training._released_vram(torch.device("cuda:0"), 11 * 2**30)


def test_monitor_uses_measured_counts(tmp_path, monkeypatch):
    ticks = iter([0.0, 10.0])
    monkeypatch.setattr(training, "perf_counter", lambda: next(ticks))
    path = tmp_path / "progress.jsonl"
    state = SimpleNamespace(global_step=0, num_input_tokens_seen=0, max_steps=5)
    args = SimpleNamespace(per_device_train_batch_size=8, gradient_accumulation_steps=8)
    trainer = SimpleNamespace(model=SimpleNamespace(device=torch.device("cpu")), samples_seen=0)
    callback = training._training_monitor(trainer, path)
    callback.on_train_begin(args, state, None)
    state.global_step, state.num_input_tokens_seen, trainer.samples_seen = 2, 500, 101
    callback.on_log(args, state, None, logs={"loss": 1.25})
    metrics = json.loads(path.read_text(encoding="utf-8"))
    assert metrics["batch_size"] == 8 and metrics["metrics"]["loss"] == 1.25
    assert metrics["performance"] == {
        "tokens_per_second": 50.0, "samples_per_second": 10.1,
        "seconds_per_step": 5.0, "estimated_remaining_seconds": 15.0,
    }


def test_qlora_defaults():
    cfg = safe_load((Path(__file__).resolve().parents[1] / "configs/qlora.yaml").read_text(encoding="utf-8"))
    args = cfg["training"]
    assert args["per_device_train_batch_size"] == args["gradient_accumulation_steps"] == 8
    assert args["per_device_eval_batch_size"] == 4
    assert args["max_length"] == 584 and args["num_train_epochs"] == 10
    assert args["gradient_checkpointing"] and args["tf32"] and args["group_by_length"]
    assert args["dataloader_num_workers"] == 4 and args["dataloader_prefetch_factor"] == 2
    assert args["dataloader_pin_memory"] and args["dataloader_persistent_workers"]
    assert args["optim"] == "adamw_torch_fused"
    assert args["early_stopping"]["patience"] == 2
    assert cfg["peft"]["quantization"]["bnb_4bit_compute_dtype"] == "bfloat16"
    assert cfg["peft"]["quantization"]["bnb_4bit_quant_type"] == "nf4"
    assert cfg["peft"]["quantization"]["bnb_4bit_use_double_quant"]


@pytest.mark.gpu
@pytest.mark.skipif(
    platform != "linux" or not torch.cuda.is_available() or find_spec("liger_kernel") is None
    or not torch.cuda.is_bf16_supported(including_emulation=False),
    reason="requiert le profil Linux CUDA BF16 avec Liger",
)
def test_cuda_liger_parity(tiny_qlora_checkpoint, tmp_path):
    checkpoint, tokenizer = tiny_qlora_checkpoint
    model = _model(checkpoint, "cuda:0")
    dataset = _dataset([5, 7, 4])
    torch_trainer = training.build_sft_trainer(model, tokenizer, dataset, dataset,
                                               options=_options(tmp_path / "torch"), seed=42)
    batch = {key: value.to("cuda:0") for key, value in torch_trainer.data_collator([dataset[0], dataset[1]]).items()}
    normalizer = batch["labels"].ne(-100).sum() + 3
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        baseline = torch_trainer.compute_loss(model, batch, num_items_in_batch=normalizer)
    fused = training.build_sft_trainer(model, tokenizer, dataset, dataset,
                                       options=_options(tmp_path / "fused", "liger"), seed=42)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        actual, outputs = fused.compute_loss(model, batch, return_outputs=True, num_items_in_batch=normalizer)
    torch.testing.assert_close(actual, baseline, rtol=0.01, atol=0.01)
    assert list(outputs) == ["loss"]
    assert "entropy" not in fused._metrics["eval"] and fused._metrics["eval"]["mean_token_accuracy"]
    model.train()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = fused.compute_loss(model, batch)
    loss.backward()
    assert any(parameter.grad is not None and parameter.grad.abs().sum() > 0
               for parameter in model.parameters() if parameter.requires_grad)
