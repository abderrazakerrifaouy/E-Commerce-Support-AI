"""Métriques automatiques et collecte reprenable du modèle de référence."""

import argparse
import json
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from random import Random
from statistics import mean
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from src.inference import MODEL_ID, MODEL_REVISION, GenerationSettings, generate_responses, load_base_model
from src.preprocessing import SYSTEM_PROMPT, load_prepared_dataset

if TYPE_CHECKING:
    from datasets import Dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
BERTSCORE_MODEL = "distilbert/distilbert-base-uncased"
BERTSCORE_REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"
BERTSCORE_LAYERS = 5
_ROUGE_NAMES = ("rouge1", "rouge2", "rougeL")
_BERTSCORE_NAMES = ("precision", "recall", "f1")
_PREVIEW_INTENTS = ("check_cancellation_fee", "check_refund_policy", "track_order", "contact_human_agent")
_DETAIL_PATTERNS = {
    "url": re.compile(r"https?://[^\s<>\]\)]+", re.IGNORECASE),
    "email": re.compile(r"\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b", re.IGNORECASE),
    "montant": re.compile(r"[$€£]\s*\d+(?:[.,]\d+)?|\b\d+(?:[.,]\d+)?\s*(?:USD|EUR|GBP)\b", re.IGNORECASE),
    "duree": re.compile(
        r"\b\d+(?:\s*[-–]\s*\d+)?\s*(?:business\s+)?(?:hours?|days?|weeks?|months?)\b",
        re.IGNORECASE,
    ),
}
_ACTION_CLAIM = re.compile(
    r"\b(?:i|we)(?:['’]ve|\s+have)?\s+(?:already\s+|successfully\s+)?"
    r"(?:cancel(?:l)?ed|refunded|processed|updated|issued|shipped)\b",
    re.IGNORECASE,
)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def preview_indices(test: "Dataset", seed: int = 42) -> list[int]:
    """Choisit une demande dans chacune des quatre intentions de contrôle."""
    intents = list(test.with_format(None)["intent"])
    random = Random(seed)
    return [random.choice([i for i, label in enumerate(intents) if label == intent]) for intent in _PREVIEW_INTENTS]


def collect_predictions(
    test: "Dataset",
    output: str | Path,
    *,
    settings: GenerationSettings = GenerationSettings(),
    indices: Sequence[int] | None = None,
    progress: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Génère les réponses et sauvegarde un point de reprise après chaque lot."""
    from filelock import FileLock

    path = Path(output)
    fields = ["instruction", "response", "category", "intent"]
    test = test.with_format(None).select_columns(fields)
    selected = list(range(len(test))) if indices is None else list(indices)
    if not selected or len(set(selected)) != len(selected) or any(i < 0 or i >= len(test) for i in selected):
        raise ValueError("Sélectionnez au moins une ligne de test avec des indices distincts et valides.")
    examples = [
        {"test_index": index, "instruction": row["instruction"], "reference": row["response"],
         "category": row["category"], "intent": row["intent"]}
        for index, row in zip(selected, test.select(selected), strict=True)
    ]
    protocol = {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "system_prompt": SYSTEM_PROMPT,
        "strategy": "greedy",
        "generation": asdict(settings),
        "full_test_size": len(test),
        "expected_examples": len(examples),
        "scope": "test_complet" if len(examples) == len(test) else "apercu_test",
        "examples_sha256": sha256(json.dumps(examples, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path.with_name(f".{path.name}.lock")), timeout=0):
        checkpoint = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {
            "protocol": protocol, "runtime": None, "batches": [], "rows": [],
        }
        if checkpoint["protocol"] != protocol:
            raise ValueError(f"Le point de reprise {path} correspond à un autre protocole.")
        rows = checkpoint["rows"]
        completed = len(rows)
        if [row["test_index"] for row in rows] != selected[:completed]:
            raise ValueError(f"Les indices du point de reprise sont incohérents dans {path}.")
        if completed == len(examples):
            return checkpoint

        model, tokenizer = load_base_model()
        runtime = {"device": str(model.device), "dtype": str(model.dtype), "transformers": version("transformers")}
        if checkpoint["runtime"] not in (None, runtime):
            raise ValueError(f"Le point de reprise {path} utilise un autre périphérique ou dtype.")
        checkpoint["runtime"] = runtime

        for offset in range(completed, len(examples), settings.batch_size):
            batch = examples[offset:offset + settings.batch_size]
            generated = generate_responses([row["instruction"] for row in batch], model, tokenizer, settings=settings)
            batch_id = len(checkpoint["batches"])
            rows.extend({
                **row, "prediction": response.text, "generated_tokens": response.tokens,
                "stopped_on_eos": response.stopped_on_eos, "batch_id": batch_id,
            } for row, response in zip(batch, generated.responses, strict=True))
            checkpoint["batches"].append({"batch_id": batch_id, "examples": len(batch), "seconds": generated.seconds})
            _write_json(path, checkpoint)
            if len(rows) == len(examples) or batch_id % 10 == 0:
                progress(f"Génération · {len(rows)}/{len(examples)} réponses · dernier lot {generated.seconds:.2f} s")
        return checkpoint


def _audit_row(row: dict[str, Any]) -> dict[str, Any]:
    prediction = row["prediction"]
    supplied = f'{row["instruction"]}\n{row["reference"]}'
    flags = []
    details = {}
    if not prediction.strip():
        flags.append("reponse_vide")
    if not row["stopped_on_eos"]:
        flags.append("limite_de_generation")
    for name, pattern in _DETAIL_PATTERNS.items():
        expected = {match.casefold().rstrip(".,:;!?") for match in pattern.findall(supplied)}
        novel = sorted({match.rstrip(".,:;!?") for match in pattern.findall(prediction)
                        if match.casefold().rstrip(".,:;!?") not in expected})
        if novel:
            details[name] = novel
    if details:
        flags.append("detail_non_etaye")
    if _ACTION_CLAIM.search(prediction):
        flags.append("action_declaree")
    return {"audit_flags": flags, "details_to_check": details}


def _paired_texts(
    predictions: Sequence[str], references: Sequence[str],
) -> tuple[list[str], list[str]]:
    if isinstance(predictions, str) or isinstance(references, str):
        raise TypeError("Fournir deux séquences de textes.")
    predictions, references = list(predictions), list(references)
    if not predictions or len(predictions) != len(references):
        raise ValueError("Fournir au moins une paire, avec une référence par prédiction.")
    if any(not isinstance(text, str) for corpus in (predictions, references) for text in corpus):
        raise TypeError("Les prédictions et les références doivent être des chaînes de caractères.")
    return predictions, references


def compute_bleu(
    predictions: Sequence[str], references: Sequence[str],
) -> dict[str, float | str]:
    """Calcule BLEU de corpus sur 100 et fournit la signature SacreBLEU."""
    from sacrebleu.metrics import BLEU

    predictions, references = _paired_texts(predictions, references)
    metric = BLEU(tokenize="13a", smooth_method="exp", effective_order=False)
    score = metric.corpus_score(predictions, [references])
    return {"score": score.score, "signature": str(metric.get_signature())}


def compute_rouge(
    predictions: Sequence[str], references: Sequence[str],
) -> dict[str, Any]:
    """Renvoie les F1 de ROUGE-1, ROUGE-2 et ROUGE-L, moyens et par paire."""
    from rouge_score.rouge_scorer import RougeScorer

    predictions, references = _paired_texts(predictions, references)
    scorer = RougeScorer(_ROUGE_NAMES, use_stemmer=True)
    pairs = []
    for prediction, reference in zip(predictions, references, strict=True):
        scores = scorer.score(reference, prediction)
        pairs.append({name: scores[name].fmeasure for name in _ROUGE_NAMES})
    return {**{name: mean(pair[name] for pair in pairs) for name in _ROUGE_NAMES}, "per_example": pairs}


def compute_bertscore(
    predictions: Sequence[str], references: Sequence[str],
) -> dict[str, Any]:
    """Renvoie la précision, le rappel et le F1 BERTScore, moyens et par paire."""
    import torch
    from bert_score import BERTScorer
    from huggingface_hub import snapshot_download

    predictions, references = _paired_texts(predictions, references)
    encoder = snapshot_download(
        BERTSCORE_MODEL,
        revision=BERTSCORE_REVISION,
        allow_patterns=["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
                        "vocab.txt", "special_tokens_map.json"],
        token=False,
    )
    scorer = BERTScorer(
        model_type=encoder, num_layers=BERTSCORE_LAYERS,
        device="cuda" if torch.cuda.is_available() else "cpu",
        idf=False, rescale_with_baseline=False,
    )
    # Le cache d’embeddings est limité à la taille d’un bloc.
    chunk_size = 128
    pairs = []
    for offset in range(0, len(predictions), chunk_size):
        end = offset + chunk_size
        scores = scorer.score(predictions[offset:end], references[offset:end], batch_size=8)
        for values in zip(*(score.tolist() for score in scores), strict=True):
            pairs.append(dict(zip(_BERTSCORE_NAMES, values, strict=True)))
    return {
        "model_id": BERTSCORE_MODEL,
        "revision": BERTSCORE_REVISION,
        "layers": BERTSCORE_LAYERS,
        "version": version("bert-score"),
        **{name: mean(pair[name] for pair in pairs) for name in _BERTSCORE_NAMES},
        "per_example": pairs,
    }


def evaluate_predictions(
    predictions: Sequence[str],
    references: Sequence[str],
    *,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Évalue les paires dans leur ordre et enregistre éventuellement le rapport JSON."""
    predictions, references = _paired_texts(predictions, references)
    bleu = compute_bleu(predictions, references)
    rouge = compute_rouge(predictions, references)
    bertscore = compute_bertscore(predictions, references)
    per_example = [
        {"index": index, "rouge_f1": overlap, "bertscore": semantic}
        for index, (overlap, semantic) in enumerate(zip(
            rouge.pop("per_example"), bertscore.pop("per_example"), strict=True,
        ))
    ]
    report = {
        "evaluated_examples": len(predictions),
        "bleu": bleu,
        "rouge_f1": rouge,
        "bertscore": bertscore,
        "per_example": per_example,
    }
    if output_path is not None:
        _write_json(Path(output_path), report)
    return report


def score_predictions(checkpoint: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Calcule les métriques de corpus et annote les lignes à relire."""
    rows = checkpoint["rows"]
    if not rows or len(rows) != checkpoint["protocol"]["expected_examples"]:
        raise ValueError("Terminez la collecte du périmètre demandé avant de calculer ses métriques.")

    metrics = evaluate_predictions([row["prediction"] for row in rows], [row["reference"] for row in rows])
    per_example = metrics.pop("per_example")
    scored = [
        {**row, **_audit_row(row), "rougeL_f1": scores["rouge_f1"]["rougeL"], "bertscore_f1": scores["bertscore"]["f1"]}
        for row, scores in zip(rows, per_example, strict=True)
    ]
    seconds = sum(batch["seconds"] for batch in checkpoint["batches"])
    flag_counts = Counter(flag for row in scored for flag in row["audit_flags"])
    summary = {
        "protocol": checkpoint["protocol"],
        "runtime": checkpoint["runtime"],
        **metrics,
        "inference": {"generation_seconds": seconds, "seconds_per_example_amortized": seconds / len(rows),
                      "batches": len(checkpoint["batches"])},
        "audit_flag_counts": dict(flag_counts),
    }
    return summary, scored


def run_baseline(*, preview: bool = False, settings: GenerationSettings = GenerationSettings(),
                 results_dir: Path = RESULTS_DIR) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Exécute le protocole Test complet ou son aperçu de validation technique."""
    test = load_prepared_dataset()["test"]
    stem = "baseline_test_preview" if preview else "baseline_test"
    predictions_path = results_dir / "predictions" / f"{stem}.json"
    metrics_path = results_dir / "metrics" / f"{stem}.json"
    checkpoint = collect_predictions(
        test, predictions_path, settings=settings, indices=preview_indices(test) if preview else None,
    )
    metrics, rows = score_predictions(checkpoint)
    _write_json(predictions_path, {**checkpoint, "rows": rows})
    _write_json(metrics_path, metrics)
    return metrics, rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Évaluation du modèle Qwen initial sur Bitext Test")
    parser.add_argument("--preview", action="store_true", help="Exécuter quatre cas de diagnostic du jeu Test")
    parser.add_argument("--batch-size", type=int, default=GenerationSettings.batch_size)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    metrics, _ = run_baseline(
        preview=args.preview, settings=GenerationSettings(batch_size=args.batch_size), results_dir=args.results_dir,
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
