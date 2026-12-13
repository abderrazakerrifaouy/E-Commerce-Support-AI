import json
from types import SimpleNamespace

import pytest
from datasets import Dataset

from src import evaluation
from src.inference import GeneratedBatch, GeneratedResponse, GenerationSettings


@pytest.fixture
def test_split():
    return Dataset.from_dict({
        "instruction": ["Where is my order?", "Can I cancel my order?", "How can I request a refund?"],
        "response": ["Track your order online.", "Cancel your order online.", "Request a refund online."],
        "category": ["ORDER", "ORDER", "REFUND"],
        "intent": ["track_order", "cancel_order", "get_refund"],
    })


def test_comparison_uses_same_rows_and_only_reuses_matching_adapters(tmp_path, monkeypatch, test_split):
    models = tmp_path / "models"
    for name in ("lora", "qlora"):
        adapter = models / name / "best_adapter"
        adapter.mkdir(parents=True)
        (adapter / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": evaluation.MODEL_ID}))
        (adapter / "adapter_model.safetensors").write_bytes(name.encode())

    loaded, timed_inputs = [], []

    def load(name):
        loaded.append(name)
        return SimpleNamespace(name=name, dtype="bf16", device=SimpleNamespace(type="cpu"),
                               config=SimpleNamespace(_attn_implementation="sdpa")), None

    def load_adapter(path, *, quantization):
        name = path.parent.name
        assert (quantization is not None) == (name == "qlora")
        return load(name)

    def generate(instructions, model, tokenizer, *, settings):
        if isinstance(instructions, str):
            assert settings.max_new_tokens == 2
            return GeneratedBatch([GeneratedResponse("Warm up", 2, False)], 9.0)
        timed_inputs.append((model.name, instructions, settings))
        return GeneratedBatch([GeneratedResponse("Contact customer service online.", 5, True) for _ in instructions], 1.0)

    def bertscore(predictions, references):
        scores = {"precision": 0.6, "recall": 0.7, "f1": 0.65}
        return {**scores, "per_example": [scores for _ in predictions]}

    monkeypatch.setattr(evaluation, "load_prepared_dataset", lambda: {"test": test_split})
    monkeypatch.setattr(evaluation, "load_base_model", lambda: load("baseline"))
    monkeypatch.setattr(evaluation, "load_adapter_model", load_adapter)
    monkeypatch.setattr(evaluation, "generate_responses", generate)
    monkeypatch.setattr(evaluation, "compute_bertscore", bertscore)
    results = tmp_path / "results"
    settings = GenerationSettings(batch_size=2)
    options = {"settings": settings, "results_dir": results, "models_dir": models}
    report = evaluation.run_model_comparison(**options)

    assert loaded == ["baseline", "lora", "qlora"]
    assert report["protocol"]["scope"] == "test_complet"
    for name in loaded:
        assert [line for variant, batch, _ in timed_inputs if variant == name for line in batch] == list(test_split["instruction"])
        assert all(generation == settings for variant, _, generation in timed_inputs if variant == name)
        assert report["models"][name]["inference"]["generation_seconds"] == 2.0
        assert report["models"][name]["inference"]["generated_tokens_per_second"] == 7.5
        assert report["models"][name]["inference"]["peak_allocated_bytes"] is None
        saved = json.loads((results / "predictions" / f"comparison_{name}.json").read_text(encoding="utf-8"))
        assert [row["test_index"] for row in saved["rows"]] == [0, 1, 2]
    assert (results / "metrics" / "models_comparison.csv").is_file()
    assert (results / "plots" / "models_comparison.png").is_file()

    loaded.clear()
    evaluation.run_model_comparison(**options)
    assert loaded == []
    (models / "lora/best_adapter/adapter_model.safetensors").write_bytes(b"updated")
    with pytest.raises(ValueError, match="autre protocole"):
        evaluation.run_model_comparison(**options)


def test_training_comparison_uses_logged_peak_without_filling_missing_vram(tmp_path):
    models = tmp_path / "models"
    metrics = tmp_path / "results/metrics"
    metrics.mkdir(parents=True)
    for name in ("lora", "qlora"):
        folder = models / name
        folder.mkdir(parents=True)
        (folder / "all_results.json").write_text(json.dumps({"train_runtime": 10, "train_loss": 0.5, "epoch": 2}))
        (folder / "trainer_state.json").write_text(json.dumps({"best_metric": 0.6, "log_history": [
            {"epoch": 1, "loss": 0.5}, {"epoch": 1, "eval_loss": 0.6}, {"epoch": 2, "eval_loss": 0.7},
        ]}))
    (metrics / "qlora_training.json").write_text(json.dumps({
        "training_seconds": 12, "resources": {"cuda": {"peak_allocated_bytes": 2**31}},
    }))
    lora, qlora = evaluation.export_training_comparison(results_dir=metrics.parent, models_dir=models)
    assert lora["training_seconds"] == 10 and qlora["training_seconds"] == 12
    assert lora["peak_training_vram_gib"] is None and qlora["peak_training_vram_gib"] == 2
    assert lora["best_validation_epoch"] == 1 and lora["last_validation_loss"] == 0.7
