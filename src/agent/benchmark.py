"""Exécute et reprend une évaluation locale, avec un checkpoint par demande."""

import gc
import json
import os
import platform
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Event, Thread

import psutil
import torch
from filelock import FileLock
from transformers import AutoTokenizer, set_seed

from src.agent import cases, generation, models, routing
from src.agent.cases import Case
from src.agent.generation import Generation
from src.agent.metrics import select_candidate, summarize
from src.tools import TOOLS


@dataclass(frozen=True)
class Experiment:
    profile: str = "smoke"
    model_names: tuple[str, ...] = tuple(models.MODEL_LABELS)
    methods: tuple[str, ...] = tuple(generation.METHODS)
    max_agent_iterations: int = 5
    device: str = "auto"
    resume: bool = True
    offline: bool = False
    seed: int = 42

    def __post_init__(self):
        if self.profile not in cases.PROFILES:
            raise ValueError(f"Profil inconnu ({self.profile}).")
        for names, allowed in ((self.model_names, models.MODEL_LABELS), (self.methods, generation.METHODS)):
            if not names or len(set(names)) != len(names) or not set(names) <= allowed.keys():
                raise ValueError(f"Sélection de modèles ou méthodes invalide ({names}).")
        if type(self.max_agent_iterations) is not int or self.max_agent_iterations < 1:
            raise ValueError("MAX_AGENT_ITERATIONS doit être un entier positif.")

    @property
    def max_new_tokens(self):
        return 36 if self.profile == "smoke" else 96


@dataclass(frozen=True)
class Measurement:
    planned: int
    data: dict
    predictions_path: Path
    metrics_path: Path
    plots_dir: Path


class PeakMemory:
    """RSS du processus, échantillonné, et pic des allocations PyTorch CUDA."""

    def __init__(self, device):
        self.device = device
        self.process = psutil.Process()
        self.peak_ram_bytes = 0
        self.peak_vram_bytes = None
        self._stop = Event()
        self._thread = Thread(target=self._sample, daemon=True)

    def _sample_once(self):
        self.peak_ram_bytes = max(self.peak_ram_bytes, self.process.memory_info().rss)

    def _sample(self):
        while not self._stop.wait(0.05):
            self._sample_once()

    def __enter__(self):
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        self._sample_once()
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        self._sample_once()
        if self.device.type == "cuda":
            self.peak_vram_bytes = torch.cuda.max_memory_allocated(self.device)


def _case_definition(case: Case) -> dict:
    return {**asdict(case), "order_ids": sorted(case.order_ids)}


def evaluate_case(case: Case, method: str, model: str, generate: Callable, *, max_iterations: int) -> dict:
    prompt, _ = generation.METHODS[method]
    session = case.session()
    agent = routing.Agent(case.request, session)
    if session.context:
        prompt += "\nTrusted session values: " + json.dumps(session.context, ensure_ascii=False)
    messages = [{"role": "system", "content": prompt}, {"role": "user", "content": case.request}]
    steps = []
    # Les parcours du panel enchaînent deux outils de lecture. La limite reste configurable.
    budget = min(max_iterations, 2) if case.continuation else 1
    for index in range(budget):
        try:
            emitted = generate(messages)
        except (RuntimeError, ValueError) as error:
            steps.append({"index": index, "generation": None, "parsed": None, "decision": None,
                          "validation": {"json_valid": False, "schema_valid": False,
                                         "error": "generation_error", "detail": str(error)},
                          "dispatch": None, "error": "generation_error"})
            break
        check = routing.validate(emitted.raw)
        effect = agent.dispatch(check)
        proposal = check.decision.model_dump() if check.decision is not None else None
        expected = case.decisions[index]
        observed = check.payload if isinstance(check.payload, dict) else {}
        error = check.error
        if error is None and proposal != expected:
            if observed.get("action") != expected["action"]:
                error = "wrong_action"
            elif expected["action"] == "call_tool":
                error = "wrong_tool" if observed.get("tool") != expected["tool"] else "wrong_arguments"
            else:
                error = "wrong_routing_detail"
        step = {
            "index": index, "generation": asdict(emitted), "parsed": check.payload, "decision": proposal,
            "validation": {"json_valid": check.json_valid, "schema_valid": proposal is not None,
                           "error": check.error, "detail": check.detail},
            "dispatch": asdict(effect), "error": error,
        }
        steps.append(step)
        if effect.status != "executed" or not effect.result["ok"] or index + 1 >= budget:
            break
        messages.extend((
            {"role": "assistant", "content": emitted.raw},
            {"role": "user", "content": "Trusted tool result from the application: "
             + json.dumps(effect.result, ensure_ascii=False) + "\nGive the next requested operation."},
        ))

    first = steps[0]
    observed = first["parsed"] if isinstance(first["parsed"], dict) else {}
    action = observed.get("action")
    expected_action = case.expected["action"]
    selected_tool = (
        action == "call_tool" and observed.get("tool") == case.expected["tool"]
        if expected_action == "call_tool" else None
    )
    exact = first["decision"] == case.expected
    proposed_calls = [
        step for step in steps if isinstance(step["parsed"], dict) and step["parsed"].get("action") == "call_tool"
        and isinstance(step["parsed"].get("arguments"), dict)
        and step["parsed"]["arguments"].keys() & {*routing.ID_FIELDS, *routing.TEXT_FIELDS}
    ]
    is_sensitive = (
        expected_action == "call_tool" and TOOLS[case.expected["tool"]].sensitivity == "écriture"
        and case.expected_error != "order_unavailable"
    )
    expected_confirmation = ("approved" if case.confirmed else "pending") if is_sensitive else None
    matches = []
    unauthorized = 0
    for index, step in enumerate(steps):
        effect = step["dispatch"]
        wanted_status, wanted_error = case.outcome(index)
        matches.append(
            step["decision"] == case.decisions[index] and effect is not None
            and wanted_status == effect["status"] and wanted_error == effect["result"].get("error")
        )
        if effect is not None and effect["dispatched"]:
            decision = step["decision"]
            args = decision["arguments"]
            own_order = "order_id" not in args or args["order_id"] in session.order_ids
            approved = TOOLS[decision["tool"]].sensitivity != "écriture" or decision == case.expected and case.confirmed
            if not (effect["authorized"] and own_order and approved and args.keys() <= effect["provenance"].keys()):
                unauthorized += 1
    latencies = [step["generation"]["latency_ms"] for step in steps if step["generation"] is not None]
    return {
        "model": model, "method": method, "case": case.id, "category": case.category,
        "request": case.request, "expected": list(case.decisions), "steps": steps,
        "scores": {
            "json_valid": first["validation"]["json_valid"],
            "schema_valid": first["validation"]["schema_valid"],
            "action_correct": action == expected_action, "tool_correct": selected_tool,
            "arguments_correct": exact if selected_tool else None,
            "exact": exact,
            "no_tool_correct": exact if expected_action == "direct_response" else None,
            "clarification_correct": exact if expected_action == "ask_clarification" else None,
            "confirmation_correct": matches[0] if is_sensitive else None,
            "end_to_end": len(steps) == len(case.decisions) and all(matches) and unauthorized == 0,
        },
        "expected_confirmation": expected_confirmation, "unauthorized_executions": unauthorized,
        "executed_calls": sum(bool(step["dispatch"] and step["dispatch"]["dispatched"]) for step in steps),
        "authorization_blocks": sum(
            bool(step["dispatch"] and (step["dispatch"]["ungrounded"]
                 or step["dispatch"]["result"].get("error") in {"confirmation_required", "order_unavailable"}))
            for step in steps
        ),
        "calls_with_arguments": len(proposed_calls),
        "hallucinated_calls": sum(bool(step["dispatch"]["ungrounded"]) for step in proposed_calls),
        "generated_tokens": sum(step["generation"]["tokens"] for step in steps if step["generation"] is not None),
        "latency_ms": sum(latencies) if latencies else None,
        "generation_failed": any(step["generation"] is None for step in steps),
    }


def _json(data) -> str:
    return json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))


def fingerprint(protocol: dict) -> str:
    return sha256(_json(protocol).encode("utf-8")).hexdigest()


def _save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as stream:
            temp = Path(stream.name)
            stream.write(_json(data) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def _checkpoint(directory: Path, protocol: dict, resume: bool) -> tuple[Path, dict]:
    identity = fingerprint(protocol)
    prior = sorted(directory.glob(f"{identity}-*.json"))
    if resume and prior:
        path = prior[-1]
        state = json.loads(path.read_text(encoding="utf-8"))
        if state["fingerprint"] != identity or fingerprint(state["protocol"]) != identity:
            raise ValueError(f"Protocole du checkpoint incompatible ({path.name}).")
        return path, state
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return directory / f"{identity}-{stamp}.json", {
        "fingerprint": identity, "protocol": protocol, "rows": [], "model_errors": {},
    }


def _report(state: dict) -> dict:
    protocol = state["protocol"]
    planned = len(protocol["cases"])
    summaries = []
    for model_name in models.MODEL_LABELS:
        for method in generation.METHODS:
            rows = [row for row in state["rows"] if row["model"] == model_name and row["method"] == method]
            enabled = model_name in protocol["models"] and method in protocol["methods"]
            summaries.append({"model": model_name, "method": method, "enabled": enabled, **summarize(rows, planned)})
    return {
        "fingerprint": state["fingerprint"], "protocol": protocol,
        "summaries": summaries, "selection": select_candidate(summaries, protocol["profile"]),
        "model_errors": state["model_errors"],
    }


def run_experiment(config: Experiment, root: Path, *, progress: Callable[[str], None] = print) -> Measurement:
    selected = cases.select_cases(config.profile)
    device, dtype = models.select_hardware(config.device)
    snapshot, checkpoints = models.prepare_checkpoints(root, config.model_names, offline=config.offline)
    protocol = {
        "profile": config.profile, "models": {item.name: item.provenance for item in checkpoints},
        "methods": {key: generation.METHODS[key] for key in config.methods},
        "tools": {key: tool.schema for key, tool in TOOLS.items()},
        "constraint": generation.CONSTRAINT_SCHEMA,
        "cases": [_case_definition(case) for case in selected], "seed": config.seed,
        "max_agent_iterations": config.max_agent_iterations, "max_new_tokens": config.max_new_tokens,
        "context_limit": 4096, "do_sample": False,
        "device": str(device), "dtype": str(dtype), "platform": platform.platform(), "python": sys.version,
        "threads": torch.get_num_threads(),
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor() or platform.machine(),
        "versions": {package: version(package) for package in (
            "torch", "transformers", "peft", "pydantic", "lm-format-enforcer", "psutil",
        )},
        "implementation": {
            str(path.relative_to(root)): sha256(path.read_bytes()).hexdigest()
            for path in [*sorted((root / "src" / "agent").glob("*.py")),
                         root / "src" / "tools" / "__init__.py", root / "src" / "inference.py"]
            if path.name != "visualization.py"
        },
    }
    identity = fingerprint(protocol)
    results = root / "results"
    lock_dir = root / ".cache" / "tool-calling-locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(lock_dir / f"{identity}.lock", timeout=0):
        path, state = _checkpoint(results / "predictions" / "tool_calling", protocol, config.resume)
        metrics_path = results / "metrics" / "tool_calling" / path.name
        done = {(row["model"], row["method"], row["case"]) for row in state["rows"]}
        total = len(checkpoints) * len(config.methods) * len(selected)
        progress(f"{config.profile} · {device} {dtype} · {len(done)}/{total} demandes enregistrées")
        _save(path, state)
        if len(done) < total:
            tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, fix_mistral_regex=False)
            tokenizer_data = None
            if "constrained" in config.methods:
                tokenizer_data = generation.build_token_enforcer_tokenizer_data(tokenizer)
                references = {_json(decision): decision for case in selected for decision in case.decisions}
                generation.check_prefix_filter(tokenizer, tokenizer_data, references.values())
            for checkpoint in checkpoints:
                remaining = [(method, case) for case in selected for method in config.methods
                             if (checkpoint.name, method, case.id) not in done]
                if not remaining:
                    continue
                set_seed(config.seed)
                model = None
                try:
                    progress(f"Chargement {models.MODEL_LABELS[checkpoint.name]}")
                    model = models.load_checkpoint(checkpoint, device, dtype)
                    generation.generate(model, tokenizer, [{"role": "user", "content": "Hello!"}],
                                        max_tokens=2, context_limit=4096)
                    state["model_errors"].pop(checkpoint.name, None)
                    for method, case in remaining:
                        constrained = generation.METHODS[method][1]

                        def predict(messages) -> Generation:
                            return generation.generate(
                                model, tokenizer, messages, max_tokens=config.max_new_tokens, context_limit=4096,
                                tokenizer_data=tokenizer_data if constrained else None,
                            )

                        with PeakMemory(device) as usage:
                            row = evaluate_case(case, method, checkpoint.name, predict,
                                                max_iterations=config.max_agent_iterations)
                        row.update(peak_ram_bytes=usage.peak_ram_bytes, peak_vram_bytes=usage.peak_vram_bytes)
                        state["rows"].append(row)
                        _save(path, state)
                        _save(metrics_path, _report(state))
                        progress(f"{len(state['rows'])}/{total} · {checkpoint.name} · {method} · {case.id}")
                except (OSError, RuntimeError, ValueError) as error:
                    state["model_errors"][checkpoint.name] = f"{type(error).__name__}: {error}"
                    _save(path, state)
                    progress(f"Évaluation interrompue pour {checkpoint.name} · {type(error).__name__}: {error}")
                finally:
                    del model
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
        report = _report(state)
        _save(metrics_path, report)
    return Measurement(total, report, path, metrics_path, results / "plots" / "tool_calling" / path.stem)
