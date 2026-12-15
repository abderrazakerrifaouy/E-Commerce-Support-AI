"""Tableau et graphiques Matplotlib des mesures effectivement enregistrées."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from src.agent.generation import METHOD_LABELS
from src.agent.models import HYBRID_LABELS, MODEL_LABELS


SCORE_PLOTS = {
    "tool_selection_accuracy": "Sélection de l’outil",
    "argument_extraction_accuracy": "Extraction des arguments",
    "valid_json_rate": "JSON valide",
    "hallucinated_arguments_rate": "Arguments non ancrés",
    "end_to_end_success_rate": "Succès de bout en bout",
    "clarification_accuracy": "Clarification",
}
_COLORS = {"zero_shot": "#446B9E", "few_shot": "#C27532", "constrained": "#247C72", "two_stage": "#894786"}
_MODELS = MODEL_LABELS | HYBRID_LABELS


def summary_table(summaries: list[dict]) -> pd.DataFrame:
    table = []
    for row in summaries:
        measured = row["measured"]
        if not row["enabled"]:
            status = "Non sélectionnée"
        elif not measured:
            status = "Non exécutée"
        elif measured < row["planned"]:
            status = "Partielle"
        else:
            status = "Terminée avec erreurs" if row["generation_failures"] else "Terminée"
        current = {
            "Modèle": _MODELS[row["model"]],
            "Méthode": METHOD_LABELS[row["method"]],
            "État": status,
            "Demandes": f"{measured}/{row['planned']}",
            "Échecs de génération": row["generation_failures"] if measured else None,
        }
        for name, result in row["rates"].items():
            value = result["value"]
            current[name] = (
                f"{100 * value:.1f} % ({result['numerator']}/{result['denominator']})"
                if value is not None else "—"
            )
        for key in ("latency_mean_ms", "latency_p50_ms", "latency_p95_ms", "tokens_per_second"):
            current[key] = round(row[key], 2) if row[key] is not None else None
        for kind in ("ram", "vram"):
            value = row[f"peak_{kind}_bytes"]
            current[f"peak_{kind}_gib"] = round(value / 2**30, 2) if value is not None else None
        current["unauthorized_execution_count"] = row["unauthorized_execution_count"] if measured else None
        current["hallucinated_execution_count"] = row.get("hallucinated_execution_count") if measured else None
        table.append(current)
    return pd.DataFrame(table)


def _grouped(ax, lookup, series, *, percent=False):
    models = [key for key in _MODELS if any(pair[0] == key for pair in lookup)]
    methods = [key for key in METHOD_LABELS if any(pair[1] == key for pair in lookup)]
    offsets = np.arange(len(models))
    width = 0.8 / len(methods)
    has_values = False
    for index, method in enumerate(methods):
        values = [series(lookup[model, method]) if (model, method) in lookup else None for model in models]
        heights = [np.nan if value is None else value for value in values]
        has_values |= any(value is not None for value in values)
        bars = ax.bar(offsets + (index - (len(methods) - 1) / 2) * width, heights,
                      width=width * 0.9, color=_COLORS[method], label=METHOD_LABELS[method])
        for bar, value in zip(bars, values, strict=True):
            if value is not None:
                label_value = f"{value:.0%}" if percent else f"{value:.1f}"
                ax.annotate(label_value, (bar.get_x() + bar.get_width() / 2, value),
                            xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7)
    ax.set_xticks(offsets, [_MODELS[model] for model in models])
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    if percent:
        ax.set_ylim(0, 1.16)
        ax.set_yticks(np.arange(0, 1.01, 0.25))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    elif has_values:
        ax.margins(y=0.18)
    if not has_values:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        ax.text(0.5, 0.5, "Aucune mesure applicable", transform=ax.transAxes, ha="center", color="#555555")


def _save_figure(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _confusions(rows, pairs, axes, *, field, labels):
    positions = {key: index for index, key in enumerate(labels)}
    for ax in axes.flat[len(pairs):]:
        ax.set_axis_off()
    for pair, ax in zip(pairs, axes.flat):
        matrix = np.zeros((len(labels), len(labels)), dtype=int)
        relevant = [row for row in rows if (row["model"], row["method"]) == pair]
        for row in relevant:
            reference = row["expected"][0]
            if field == "tool" and reference["action"] != "call_tool":
                continue
            raw = row["steps"][0]["parsed"]
            actual = raw.get(field) if isinstance(raw, dict) and (field == "action" or raw.get("action") == "call_tool") else None
            predicted = positions.get(actual, len(labels) - 1) if isinstance(actual, str) else len(labels) - 1
            matrix[positions[reference[field]], predicted] += 1
        ax.set_title(f"{_MODELS[pair[0]]} · {METHOD_LABELS[pair[1]]} · n={matrix.sum()}", fontsize=10)
        if not matrix.sum():
            ax.text(0.5, 0.5, "Aucune mesure applicable", ha="center", va="center")
            ax.set_axis_off()
            continue
        max_count = matrix.max()
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max_count)
        ax.set_xticks(range(len(labels)), tuple(labels.values()), rotation=48, ha="right", fontsize=8)
        ax.set_yticks(range(len(labels)), tuple(labels.values()), fontsize=8)
        for i, j in zip(*np.nonzero(matrix), strict=True):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                    color="white" if matrix[i, j] > 0.55 * max_count else "#122741", fontsize=8)


def save_plots(summaries: list[dict], predictions_path: Path, directory: Path) -> list[Path]:
    rows = json.loads(predictions_path.read_text(encoding="utf-8"))["rows"]
    directory.mkdir(parents=True, exist_ok=True)
    lookup = {(row["model"], row["method"]): row for row in summaries if row["enabled"]}
    if not lookup:
        return []
    paths = [directory / f"{name}.png" for name in ("scores", "latence_memoire", "confusion_actions", "confusion_outils")]
    counts = ", ".join(
        f"{_MODELS[model]} {sum(row['model'] == model for row in rows)}"
        for model in _MODELS if any(pair[0] == model for pair in lookup)
    )

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    fig.suptitle(f"Routage et exécution · {counts} demandes mesurées", fontsize=15)
    for ax, (metric, label) in zip(axes.flat, SCORE_PLOTS.items(), strict=True):
        _grouped(ax, lookup, lambda row: row["rates"][metric]["value"], percent=True)
        ax.set_title(label)
    axes[0, 0].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=8)
    _save_figure(fig, paths[0])

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    fig.suptitle("Coût d’inférence mesuré", fontsize=15)
    for ax, key, divisor, title in zip(axes, ("latency_p95_ms", "peak_ram_bytes", "peak_vram_bytes"),
                                      (1000, 2**30, 2**30), ("Latence P95 (s)", "Pic de RAM (Gio)", "Pic de VRAM (Gio)"),
                                      strict=True):
        _grouped(ax, lookup, lambda row: row[key] / divisor if row[key] is not None else None)
        ax.set_title(title)
    axes[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=8)
    _save_figure(fig, paths[1])

    actions = {"call_tool": "Outil", "ask_clarification": "Clarification", "direct_response": "Réponse",
               "other": "Invalide"}
    tools = {
        "track_order": "Suivi", "get_order_details": "Détails", "cancel_order": "Annulation",
        "check_refund": "État rembours.", "request_refund": "Demande rembours.",
        "get_product_info": "Produit", "check_product_availability": "Stock",
        "get_shipping_information": "Expédition", "create_support_ticket": "Ticket",
        "other": "Autre / aucun",
    }
    columns = min(4, len(lookup))
    lines = (len(lookup) + columns - 1) // columns
    for labels, field, cell_size, path in ((actions, "action", 3.6, paths[2]), (tools, "tool", 4.8, paths[3])):
        fig, axes = plt.subplots(lines, columns, figsize=(columns * cell_size, lines * cell_size),
                                 layout="constrained", squeeze=False)
        fig.suptitle("Actions" if field == "action" else "Outils sur les demandes qui en attendent un", fontsize=16)
        fig.supxlabel("Prédiction")
        fig.supylabel("Référence")
        _confusions(rows, list(lookup), axes, field=field, labels=labels)
        _save_figure(fig, path)
    return paths
