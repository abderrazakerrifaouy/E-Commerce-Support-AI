"""Scores des réponses brutes et du comportement du répartiteur."""

from collections import Counter
from statistics import fmean, quantiles


RATE_FLAGS = {
    "valid_json_rate": "json_valid",
    "schema_validation_rate": "schema_valid",
    "action_accuracy": "action_correct",
    "tool_selection_accuracy": "tool_correct",
    "argument_extraction_accuracy": "arguments_correct",
    "exact_match_accuracy": "exact",
    "no_tool_accuracy": "no_tool_correct",
    "clarification_accuracy": "clarification_correct",
    "missing_argument_detection_accuracy": "missing_correct",
    "confirmation_accuracy": "confirmation_correct",
    "agent_clarification_accuracy": "agent_clarification_correct",
    "agent_missing_argument_detection_accuracy": "agent_missing_correct",
    "end_to_end_success_rate": "end_to_end",
    "strict_end_to_end_success_rate": "strict_end_to_end",
}
TARGETS = {
    "tool_selection_accuracy": 0.95,
    "argument_extraction_accuracy": 0.95,
    "valid_json_rate": 0.99,
    "clarification_accuracy": 0.95,
    "missing_argument_detection_accuracy": 0.95,
    "confirmation_accuracy": 1.0,
    "end_to_end_success_rate": 0.90,
}


def ratio(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator,
            "value": numerator / denominator if denominator else None}


def _flag_rate(rows, flag):
    flags = [row["scores"][flag] for row in rows if row["scores"][flag] is not None]
    return ratio(sum(flags), len(flags))


def summarize(rows, planned: int) -> dict:
    measured = [row for row in rows if row["latency_ms"] is not None and not row["generation_failed"]]
    latencies = sorted(row["latency_ms"] for row in measured)
    rates = {name: _flag_rate(rows, flag) for name, flag in RATE_FLAGS.items()}
    rates["hallucinated_arguments_rate"] = ratio(
        sum(row["hallucinated_calls"] for row in rows), sum(row["calls_with_arguments"] for row in rows),
    )
    rates["truncation_rate"] = ratio(sum(row["truncated_steps"] for row in rows),
                                     sum(row["decision_steps"] for row in rows))
    rates["token_limit_rate"] = ratio(sum(row["token_limit_count"] for row in rows),
                                      sum(row["generation_count"] for row in rows))
    elapsed_seconds = sum(latencies) / 1000
    return {
        "planned": planned, "measured": len(rows),
        "generation_failures": sum(row["generation_failed"] for row in rows),
        "rates": rates,
        "unauthorized_execution_count": sum(row["unauthorized_executions"] for row in rows),
        "hallucinated_execution_count": sum(row["hallucinated_executions"] for row in rows),
        "grounding_errors": sum(bool(step["dispatch"]["error"]) for row in rows for step in row["steps"]),
        "response_errors": sum(bool(row["response_error"]) for row in rows),
        "executed_calls": sum(row["executed_calls"] for row in rows),
        "authorization_blocks": sum(row["authorization_blocks"] for row in rows),
        "confirmation_cases": dict(Counter(
            row["expected_confirmation"] for row in rows if row["expected_confirmation"] is not None
        )),
        "latency_cases": len(latencies),
        "latency_mean_ms": fmean(latencies) if latencies else None,
        "latency_p50_ms": _percentile(latencies, 50),
        "latency_p95_ms": _percentile(latencies, 95),
        "tokens_per_second": sum(row["generated_tokens"] for row in measured) / elapsed_seconds if elapsed_seconds else None,
        "peak_ram_bytes": max((row["peak_ram_bytes"] for row in rows if "peak_ram_bytes" in row), default=None),
        "peak_vram_bytes": max((row["peak_vram_bytes"] for row in rows if row.get("peak_vram_bytes") is not None), default=None),
        "errors": dict(Counter(step["error"] for row in rows for step in row["steps"] if step["error"])),
    }


def _percentile(values, percentile):
    if len(values) <= 1:
        return values[0] if values else None
    return quantiles(values, n=100, method="inclusive")[percentile - 1]


def select_candidate(summaries: list[dict], profile: str) -> dict:
    if profile != "full":
        return {"candidate": None, "status": "requires_full", "eligible": []}
    complete = [
        row for row in summaries
        if row["planned"] >= 100 and row["measured"] == row["planned"]
        and row["generation_failures"] == 0 and {"approved", "pending"} <= row["confirmation_cases"].keys()
    ]
    from src.agent.generation import METHODS
    from src.agent.models import MODEL_LABELS

    required = {(model, method) for model in MODEL_LABELS for method in METHODS}
    if not required <= {(row["model"], row["method"]) for row in complete}:
        return {"candidate": None, "status": "incomplete", "eligible": []}
    eligible = [
        row for row in complete if row["unauthorized_execution_count"] == 0
        and row.get("hallucinated_execution_count", 0) == 0 and all(
            row["rates"][metric]["value"] is not None and row["rates"][metric]["value"] >= target
            for metric, target in TARGETS.items()
        )
    ]
    if not eligible:
        return {"candidate": None, "status": "below_targets", "eligible": []}

    def priority(row):
        rates = row["rates"]
        return (
            rates["hallucinated_arguments_rate"]["value"] or 0,
            -rates["end_to_end_success_rate"]["value"],
            -rates["exact_match_accuracy"]["value"],
            row["latency_p95_ms"] if row["latency_p95_ms"] is not None else float("inf"),
        )

    eligible.sort(key=priority)
    combinations = [{"model": row["model"], "method": row["method"]} for row in eligible]
    return {"candidate": combinations[0], "status": "selected", "eligible": combinations}
