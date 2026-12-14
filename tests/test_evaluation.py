import json
from types import SimpleNamespace

import numpy as np
import pytest
from datasets import Dataset

from src import evaluation
from src.inference import GeneratedBatch, GeneratedResponse, GenerationSettings


def test_bleu_and_rouge_match_known_values():
    reference = "track your order tomorrow"
    partial = "track your shipment today"
    identical = evaluation.compute_bleu([reference], [reference])
    assert identical["score"] == pytest.approx(100)
    assert "tok:13a" in identical["signature"]
    assert evaluation.compute_bleu([partial], [reference])["score"] == pytest.approx(
        100 * (0.5 * (1 / 3) * 0.25 * 0.25) ** 0.25,
    )
    rouge = evaluation.compute_rouge([reference, partial, ""], [reference] * 3)
    assert rouge["per_example"] == [
        {"rouge1": 1, "rouge2": 1, "rougeL": 1},
        {"rouge1": 0.5, "rouge2": pytest.approx(1 / 3), "rougeL": 0.5},
        {"rouge1": 0, "rouge2": 0, "rougeL": 0},
    ]
    assert rouge["rougeL"] == pytest.approx(0.5)


def test_evaluation_runs_real_bertscore_and_saves_aligned_results(tmp_path, offline_bertscore):
    reference = "track your order tomorrow"
    output = tmp_path / "metrics" / "report.json"
    report = evaluation.evaluate_predictions(
        [reference, "sunrise mountain", ""], [reference] * 3, output_path=output,
    )
    assert json.loads(output.read_text(encoding="utf-8")) == report
    assert report["evaluated_examples"] == 3
    assert [pair["index"] for pair in report["per_example"]] == [0, 1, 2]
    exact, unrelated, empty = [pair["bertscore"] for pair in report["per_example"]]
    for metric in ("precision", "recall", "f1"):
        assert exact[metric] == pytest.approx(1, abs=1e-5)
        assert empty[metric] == 0
        assert report["bertscore"][metric] == pytest.approx((exact[metric] + unrelated[metric]) / 3)
    assert unrelated["f1"] < exact["f1"]


@pytest.mark.parametrize("predictions, references, error", [
    ([], [], ValueError), (["one"], ["one", "two"], ValueError),
    ("direct text", ["one"], TypeError), ([None], ["one"], TypeError),
])
def test_evaluation_rejects_invalid_pairs_before_loading_an_encoder(predictions, references, error):
    with pytest.raises(error):
        evaluation.evaluate_predictions(predictions, references)


@pytest.fixture
def requests_dataset():
    return Dataset.from_dict({
        "instruction": ["Track my order", "Cancel my order", "What is your refund policy?"],
        "response": ["Look online", "Check your account", "Contact support"],
        "category": ["ORDER", "ORDER", "REFUND"],
        "intent": ["track_order", "cancel_order", "check_refund_policy"],
    })


@pytest.mark.parametrize("indices", [[], [1, 1], [-1], [3], [0.5], [True]])
def test_prediction_collection_rejects_invalid_indices(requests_dataset, tmp_path, indices):
    with pytest.raises(ValueError, match="indices distincts et valides"):
        evaluation.collect_predictions(requests_dataset, tmp_path / "predictions.json", indices=indices)


def test_preview_reports_missing_intents(requests_dataset):
    with pytest.raises(ValueError, match="Intentions manquantes"):
        evaluation.preview_indices(requests_dataset)


def test_predictions_resume_after_partial_failure_in_requested_order(requests_dataset, tmp_path, monkeypatch):
    path = tmp_path / "predictions.json"
    calls = []

    def generate(instructions, model, tokenizer, *, settings):
        [instruction] = instructions
        calls.append(instruction)
        if len(calls) == 2:
            raise RuntimeError("interrupted")
        return GeneratedBatch([GeneratedResponse("Use the official support channel.", 5, True)], 0.25)

    monkeypatch.setattr(evaluation, "generate_responses", generate)
    indices = [np.int64(2), np.int64(0)]

    def run():
        return evaluation.collect_predictions(
            requests_dataset, path, indices=indices, settings=GenerationSettings(batch_size=1),
            model_loader=lambda: (SimpleNamespace(device="cpu", dtype="bfloat16"), None),
        )

    with pytest.raises(RuntimeError, match="interrupted"):
        run()
    checkpoint = json.loads(path.read_text(encoding="utf-8"))
    assert [row["test_index"] for row in checkpoint["rows"]] == [2]
    with pytest.raises(ValueError, match="Terminez la collecte"):
        evaluation.score_predictions(checkpoint)
    restored = run()
    assert [row["test_index"] for row in restored["rows"]] == [2, 0]
    assert [batch["batch_id"] for batch in restored["batches"]] == [0, 1]
    assert calls == ["What is your refund policy?", "Track my order", "Track my order"]


def test_audit_detects_unverified_details_and_real_operation_claim():
    review = evaluation._audit_row({
        "instruction": "Could I get a $25 refund?", "reference": "Please use https://shop.example/refunds.",
        "prediction": "I refunded $25. The money arrives in 3 days. Visit https://shop.example/refunds.",
        "stopped_on_eos": False,
    })
    assert set(review["audit_flags"]) == {"limite_de_generation", "action_declaree", "detail_non_etaye"}
    assert review["details_to_check"] == {"duree": ["3 days"]}
