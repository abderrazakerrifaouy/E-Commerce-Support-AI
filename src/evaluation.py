"""Métriques automatiques et comparaison reprenable des modèles sur Bitext Test."""

import argparse
import csv
import gc
import json
import platform
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict
from hashlib import file_digest, sha256
from importlib.metadata import version
from numbers import Integral
from pathlib import Path
from random import Random
from statistics import mean
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from src.inference import (
    MODEL_ID, MODEL_REVISION, GenerationSettings, generate_responses, load_adapter_model, load_base_model,
)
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
_MODEL_LABELS = {"baseline": "Baseline", "lora": "LoRA", "qlora": "QLoRA"}
_COMPARISON_GENERATION = GenerationSettings(batch_size=8)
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
    missing = set(_PREVIEW_INTENTS) - set(intents)
    if missing:
        raise ValueError(f"Intentions manquantes pour l’aperçu ({', '.join(sorted(missing))}).")
    random = Random(seed)
    return [random.choice([i for i, label in enumerate(intents) if label == intent]) for intent in _PREVIEW_INTENTS]


def collect_predictions(
    test: "Dataset",
    output: str | Path,
    *,
    settings: GenerationSettings = GenerationSettings(),
    indices: Sequence[int] | None = None,
    progress: Callable[[str], None] = print,
    model_loader: Callable[[], tuple[Any, Any]] | None = None,
    comparison: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Génère les réponses et sauvegarde un point de reprise après chaque lot."""
    from filelock import FileLock

    path = Path(output)
    fields = ["instruction", "response", "category", "intent"]
    test = test.with_format(None).select_columns(fields)
    selected = list(range(len(test))) if indices is None else list(indices)
    if (not selected or any(isinstance(i, bool) or not isinstance(i, Integral) or not 0 <= i < len(test) for i in selected)
            or len(set(selected)) != len(selected)):
        raise ValueError("Sélectionnez au moins une ligne de test avec des indices distincts et valides.")
    selected = [int(index) for index in selected]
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
    if comparison is not None:
        protocol.update(comparison)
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

        model, tokenizer = (model_loader or load_base_model)()
        runtime = {"device": str(model.device), "dtype": str(model.dtype), "transformers": version("transformers")}
        if comparison is not None:
            runtime["attention_implementation"] = model.config._attn_implementation
        if checkpoint["runtime"] not in (None, runtime):
            raise ValueError(f"Le point de reprise {path} utilise un autre périphérique ou dtype.")
        checkpoint["runtime"] = runtime

        if comparison is not None:
            import torch

            generate_responses(examples[0]["instruction"], model, tokenizer,
                               settings=GenerationSettings(max_new_tokens=2))
        for offset in range(completed, len(examples), settings.batch_size):
            batch = examples[offset:offset + settings.batch_size]
            measure_vram = comparison is not None and model.device.type == "cuda"
            if measure_vram:
                torch.cuda.reset_peak_memory_stats(model.device)
            generated = generate_responses([row["instruction"] for row in batch], model, tokenizer, settings=settings)
            batch_id = len(checkpoint["batches"])
            rows.extend({
                **row, "prediction": response.text, "generated_tokens": response.tokens,
                "stopped_on_eos": response.stopped_on_eos, "batch_id": batch_id,
            } for row, response in zip(batch, generated.responses, strict=True))
            timing = {"batch_id": batch_id, "examples": len(batch), "seconds": generated.seconds}
            if measure_vram:
                timing["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(model.device)
            checkpoint["batches"].append(timing)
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


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _adapter_identity(directory: Path) -> dict[str, str]:
    config_path = directory / "adapter_config.json"
    weights = directory / "adapter_model.safetensors"
    if not config_path.is_file() or not weights.is_file():
        raise FileNotFoundError(
            f"Export PEFT incomplet dans {directory}. Copiez adapter_config.json et adapter_model.safetensors."
        )
    config = _read_json(config_path)
    if config.get("base_model_name_or_path") != MODEL_ID or config.get("revision") not in (None, MODEL_REVISION):
        raise ValueError(f"L’adaptateur dans {directory} n’est pas associé à la révision Qwen attendue.")
    with weights.open("rb") as stream:
        weights_digest = file_digest(stream, "sha256").hexdigest()
    return {"config_sha256": sha256(config_path.read_bytes()).hexdigest(), "weights_sha256": weights_digest}


def _inference_environment() -> dict[str, Any]:
    import torch

    has_cuda = torch.cuda.is_available()
    return {
        "device": "cuda:0" if has_cuda else "cpu",
        "hardware": torch.cuda.get_device_name(0) if has_cuda else platform.processor() or platform.machine(),
        "platform": platform.system(),
        "torch": torch.__version__,
        "transformers": version("transformers"),
        "peft": version("peft"),
        "bitsandbytes": version("bitsandbytes"),
        "cuda": torch.version.cuda if has_cuda else None,
        "cpu_threads": torch.get_num_threads(),
    }


def run_model_comparison(
    *,
    preview: bool = False,
    settings: GenerationSettings = _COMPARISON_GENERATION,
    results_dir: str | Path = RESULTS_DIR,
    models_dir: str | Path = PROJECT_ROOT / "models",
    progress: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Génère puis note Baseline, LoRA et QLoRA sur les mêmes lignes du split Test."""
    import torch
    import yaml

    root = Path(results_dir)
    directories = {name: Path(models_dir) / name / "best_adapter" for name in ("lora", "qlora")}
    adapters = {name: _adapter_identity(directory) for name, directory in directories.items()}
    config = yaml.safe_load((PROJECT_ROOT / "configs" / "qlora.yaml").read_text(encoding="utf-8"))
    quantization = config["peft"]["quantization"]
    environment = _inference_environment()
    test = load_prepared_dataset()["test"]
    indices = preview_indices(test) if preview else list(range(len(test)))
    suffix = "_preview" if preview else ""
    summaries = {}
    shared_protocol = None
    for name, label in _MODEL_LABELS.items():
        quantized = quantization if name == "qlora" else None
        variant = {"name": name, "adapter": adapters.get(name), "quantization": quantized}
        path = root / "predictions" / f"comparison_{name}{suffix}.json"
        progress(f"{label} · {len(indices)} demandes · lot {settings.batch_size} · {environment['device']}")

        def load_variant():
            if name in directories:
                return load_adapter_model(directories[name], quantization=quantized)
            return load_base_model()

        try:
            checkpoint = collect_predictions(
                test, path, settings=settings, indices=indices, model_loader=load_variant,
                comparison={"variant": variant, "environment": environment, "timing_warmup_new_tokens": 2},
                progress=lambda message: progress(f"{label} · {message}"),
            )
            protocol = {key: value for key, value in checkpoint["protocol"].items() if key != "variant"}
            if shared_protocol is not None and protocol != shared_protocol:
                raise ValueError(f"Le protocole de {label} diffère de celui du Baseline.")
            shared_protocol = protocol
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        metrics, rows = score_predictions(checkpoint)
        seconds = metrics["inference"]["generation_seconds"]
        tokens = sum(row["generated_tokens"] for row in rows)
        metrics["inference"].update({
            "generated_tokens": tokens,
            "generated_tokens_per_second": tokens / seconds if seconds else None,
            "peak_allocated_bytes": max((batch["peak_allocated_bytes"] for batch in checkpoint["batches"]
                                         if "peak_allocated_bytes" in batch), default=None),
        })
        _write_json(path, {**checkpoint, "rows": rows})
        summaries[name] = metrics

    report = {"protocol": shared_protocol, "models": summaries}
    stem = f"models_comparison{suffix}"
    _write_json(root / "metrics" / f"{stem}.json", report)
    table = [_comparison_row(name, summary) for name, summary in summaries.items()]
    _write_csv(root / "metrics" / f"{stem}.csv", table)
    _plot_model_comparison(table, root / "plots" / f"{stem}.png", scope=shared_protocol["scope"])
    export_training_comparison(results_dir=root, models_dir=models_dir)
    return report


def _gib(byte_count: int | None) -> float | None:
    return None if byte_count is None else byte_count / 2**30


def _comparison_row(name: str, summary: dict[str, Any]) -> dict[str, Any]:
    inference = summary["inference"]
    return {
        "model": _MODEL_LABELS[name], "samples": summary["evaluated_examples"], "bleu": summary["bleu"]["score"],
        **{f"{metric}_f1": summary["rouge_f1"][metric] for metric in _ROUGE_NAMES},
        **{f"bertscore_{metric}": summary["bertscore"][metric] for metric in _BERTSCORE_NAMES},
        "generation_seconds": inference["generation_seconds"],
        "seconds_per_example": inference["seconds_per_example_amortized"],
        "generated_tokens_per_second": inference["generated_tokens_per_second"],
        "peak_inference_vram_gib": _gib(inference["peak_allocated_bytes"]),
    }


def _plot_model_comparison(rows: list[dict[str, Any]], path: Path, *, scope: str) -> None:
    from matplotlib.figure import Figure

    figure = Figure(figsize=(12, 8), layout="constrained")
    axes = figure.subplots(2, 3).flat
    groups = [
        ("BLEU", [("BLEU", "bleu")], (0, 100)),
        ("ROUGE · F1", [("ROUGE-1", "rouge1_f1"), ("ROUGE-2", "rouge2_f1"), ("ROUGE-L", "rougeL_f1")], (0, 1)),
        ("BERTScore", [("Précision", "bertscore_precision"), ("Rappel", "bertscore_recall"), ("F1", "bertscore_f1")], (0, 1)),
        ("Temps de génération", [("s / réponse", "seconds_per_example")], None),
        ("Débit de génération", [("tokens / s", "generated_tokens_per_second")], None),
        ("Pic de VRAM allouée · inférence", [("Gio", "peak_inference_vram_gib")], None),
    ]
    colors = ("#315979", "#ba6942", "#32856e")
    for axis, (title, fields, limits) in zip(axes, groups, strict=True):
        axis.set_title(title)
        axis.set_xticks(range(len(fields)), [label for label, _ in fields])
        axis.set_xlim(-0.5, len(fields) - 0.5)
        if all(row[field] is None for row in rows for _, field in fields):
            axis.set_yticks([])
            axis.text(0.5, 0.5, "Mesure indisponible", ha="center", transform=axis.transAxes)
            continue
        for index, (row, color) in enumerate(zip(rows, colors, strict=True)):
            values = [row[field] for _, field in fields]
            axis.bar([i + (index - 1) * 0.25 for i in range(len(fields))],
                     [float("nan") if value is None else value for value in values],
                     width=0.23, label=row["model"], color=color)
        if limits:
            axis.set_ylim(*limits)
        axis.grid(axis="y", alpha=0.2)
    axes = figure.axes
    axes[0].legend(frameon=False)
    label = "Test complet" if scope == "test_complet" else "Aperçu Test"
    figure.suptitle(f"{label} · {rows[0]['samples']} demandes par modèle")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=140)


def _training_run(
    name: str, directory: Path, metrics_dir: Path,
) -> tuple[dict[str, Any], list[tuple[float, float]], list[tuple[float, float]]]:
    report_path = metrics_dir / f"{name}_training.json"
    state_path = directory / "trainer_state.json"
    summary_path = directory / "all_results.json"
    report, state, summary = (_read_json(path) for path in (report_path, state_path, summary_path))
    train = report.get("train", {})
    validation = report.get("validation", {})
    cuda = report.get("resources", {}).get("cuda") or {}
    history = state.get("log_history", [])
    train_points = [(entry["epoch"], entry["loss"]) for entry in history if "epoch" in entry and "loss" in entry]
    eval_points = [(entry["epoch"], entry["eval_loss"]) for entry in history if "epoch" in entry and "eval_loss" in entry]
    if not train_points:
        train_points = [(entry["epoch"], entry["train_loss"]) for entry in report.get("epoch_losses", [])
                        if entry["train_loss"] is not None]
    if not eval_points:
        eval_points = [(entry["epoch"], entry["eval_loss"]) for entry in report.get("epoch_losses", [])]
    best_epoch, best_loss = min(eval_points, key=lambda pair: pair[1]) if eval_points else (None, None)
    training_seconds = report.get("training_seconds", summary.get("train_runtime"))
    return ({
        "model": _MODEL_LABELS[name],
        "epochs_completed": report.get("epochs_completed", state.get("epoch", summary.get("epoch"))),
        "training_seconds": training_seconds,
        "mean_train_loss": train.get("train_loss", summary.get("train_loss")),
        "best_validation_loss": validation.get("eval_loss", state.get("best_metric", best_loss)),
        "best_validation_epoch": best_epoch,
        "last_validation_loss": eval_points[-1][1] if eval_points else None,
        "peak_training_vram_gib": _gib(cuda.get("peak_allocated_bytes")),
        "peak_reserved_vram_gib": _gib(cuda.get("peak_reserved_bytes")),
        "training_gpu": cuda.get("name"),
        "sources": [f"{path.parent.name}/{path.name}" for path in (report_path, state_path, summary_path) if path.is_file()],
    }, train_points, eval_points)


def export_training_comparison(
    *, results_dir: str | Path = RESULTS_DIR, models_dir: str | Path = PROJECT_ROOT / "models",
) -> list[dict[str, Any]]:
    """Compare les runs terminés à partir de leurs métriques SFT et journaux d’origine."""
    from matplotlib.figure import Figure

    root = Path(results_dir)
    runs = [_training_run(name, Path(models_dir) / name, root / "metrics") for name in ("lora", "qlora")]
    rows = [row for row, _, _ in runs]
    _write_json(root / "metrics" / "training_comparison.json", {"runs": rows})
    _write_csv(root / "metrics" / "training_comparison.csv",
               [{**row, "sources": ", ".join(row["sources"])} for row in rows])

    figure = Figure(figsize=(11, 7.5), layout="constrained")
    (train_axis, eval_axis), (time_axis, vram_axis) = figure.subplots(2, 2)
    colors = ("#ba6942", "#32856e")
    for (row, train, validation), color in zip(runs, colors, strict=True):
        for axis, points, style in ((train_axis, train, "-"), (eval_axis, validation, "o-")):
            if points:
                epochs, losses = zip(*points, strict=True)
                axis.plot(epochs, losses, style, label=row["model"], color=color, linewidth=1.3, markersize=4)
    for axis, title in ((train_axis, "Loss d’entraînement journalisée"), (eval_axis, "Loss de validation")):
        axis.set(xlabel="Époque", ylabel="Loss", title=title)
        if axis.lines:
            axis.legend(frameon=False)
        else:
            axis.text(0.5, 0.5, "Historique indisponible", ha="center", transform=axis.transAxes)
    for axis, title, key, divisor in (
        (time_axis, "Durée totale du run (heures)", "training_seconds", 3600),
        (vram_axis, "Pic de VRAM allouée · entraînement (Gio)", "peak_training_vram_gib", 1),
    ):
        axis.set(title=title, xticks=range(len(rows)), xticklabels=[row["model"] for row in rows])
        axis.set_xlim(-0.5, len(rows) - 0.5)
        if all(row[key] is None for row in rows):
            axis.set_yticks([])
        for index, (row, color) in enumerate(zip(rows, colors, strict=True)):
            value = row[key]
            if value is None:
                axis.text(index, 0.5, "Indisponible", ha="center", transform=axis.get_xaxis_transform())
            else:
                axis.bar(index, value / divisor, width=0.55, color=color)
    for axis in figure.axes:
        axis.grid(axis="y", alpha=0.2)
    path = root / "plots" / "training_comparison.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=140)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Évaluation du modèle Qwen initial sur Bitext Test")
    parser.add_argument("--preview", action="store_true", help="Exécuter quatre cas de diagnostic du jeu Test")
    parser.add_argument("--compare", action="store_true", help="Comparer Baseline, LoRA et QLoRA")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    default_batch = _COMPARISON_GENERATION.batch_size if args.compare else GenerationSettings.batch_size
    settings = GenerationSettings(batch_size=default_batch if args.batch_size is None else args.batch_size)
    if args.compare:
        metrics = run_model_comparison(preview=args.preview, settings=settings, results_dir=args.results_dir)
    else:
        metrics, _ = run_baseline(preview=args.preview, settings=settings, results_dir=args.results_dir)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
