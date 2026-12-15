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
from src.agent.loop import AgentLoop
from src.agent.metrics import select_candidate, summarize
from src.tools import TOOLS


@dataclass(frozen=True)
class Experiment:
    profile: str = "smoke"
    model_names: tuple[str, ...] = tuple(models.MODEL_LABELS)
    methods: tuple[str, ...] = tuple(generation.METHODS)
    max_agent_iterations: int = generation.MAX_AGENT_ITERATIONS
    max_new_tokens: int = generation.MAX_NEW_TOKENS
    prompt_variant: str = "compact"
    development: bool = False
    hybrid_adapters: tuple[str, ...] = ()
    device: str = "auto"
    resume: bool = True
    offline: bool = False
    seed: int = 42

    def __post_init__(self):
        if self.profile not in cases.PROFILES:
            raise ValueError(f"Profil inconnu ({self.profile}).")
        if not (self.model_names or self.hybrid_adapters) or not self.methods:
            raise ValueError("Sélectionnez au moins un modèle et une méthode.")
        for names, allowed in ((self.model_names, models.MODEL_LABELS), (self.methods, generation.METHODS),
                               (self.hybrid_adapters, models.HYBRID_LABELS)):
            if len(set(names)) != len(names) or not set(names) <= allowed.keys():
                raise ValueError(f"Sélection de modèles ou méthodes invalide ({names}).")
        for label, value in (("MAX_AGENT_ITERATIONS", self.max_agent_iterations),
                             ("MAX_NEW_TOKENS", self.max_new_tokens)):
            if type(value) is not int or value < 1:
                raise ValueError(f"{label} doit être un entier positif.")
        if self.prompt_variant not in generation.PROMPT_VARIANTS:
            raise ValueError(f"Variante de prompt inconnue ({self.prompt_variant}).")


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


def evaluate_case(case: Case, method: str, model: str, generate: Callable, *, max_iterations: int,
                  prompt_variant="compact", respond=None) -> dict:
    session = case.session()
    agent = routing.Agent(case.request, session)
    run = AgentLoop(agent, method, generate, max_iterations=max_iterations,
                    prompt_variant=prompt_variant, respond=respond).run()
    steps = run["steps"]
    first = steps[0]
    observed = first["parsed"] if isinstance(first["parsed"], dict) else {}
    action = observed.get("action")
    expected_action = case.expected["action"]
    selected_tool = (
        action == "call_tool" and observed.get("tool") == case.expected["tool"]
        if expected_action == "call_tool" else None
    )
    exact = first["decision"] == case.expected
    is_sensitive = (
        expected_action == "call_tool" and TOOLS[case.expected["tool"]].sensitivity == "?criture"
        and case.expected_error != "order_unavailable"
    )
    missing_expected = expected_action == "ask_clarification" and case.expected["missing"] != "intent"
    expected_confirmation = ("approved" if case.confirmed else "pending") if is_sensitive else None
    matches = []
    raw_matches = []
    unauthorized = 0
    proposals = []
    for step in steps:
        index = step["index"]
        effect = step["dispatch"]
        proposal = step["parsed"] if isinstance(step["parsed"], dict) else {}
        if proposal.get("action") == "call_tool" and isinstance(proposal.get("arguments"), dict) and proposal["arguments"]:
            proposals.append(effect)
        if step["completion"]:
            continue
        if index < len(case.decisions):
            expected = case.decisions[index]
            wanted_status, wanted_error = case.outcome(index)
            raw_match = step["decision"] == expected
            actual = effect["validated_decision"] if wanted_status != "rejected" else step["decision"]
            matches.append(actual == expected and wanted_status == effect["status"]
                           and wanted_error == effect["result"].get("error"))
            raw_matches.append(raw_match)
            if step["error"] is None and not raw_match:
                if proposal.get("action") != expected["action"]:
                    step["error"] = "wrong_action"
                elif expected["action"] == "call_tool":
                    step["error"] = "wrong_tool" if proposal.get("tool") != expected["tool"] else "wrong_arguments"
                else:
                    step["error"] = "wrong_routing_detail"
        else:
            matches.append(False)
            raw_matches.append(False)
            step["error"] = step["error"] or "unexpected_step"
        if effect["dispatched"]:
            decision = effect["executed_action"]
            args = decision["arguments"]
            own_order = "order_id" not in args or args["order_id"] in session.order_ids
            approved = TOOLS[decision["tool"]].sensitivity != "?criture" or (decision == case.expected and case.confirmed)
            if not (effect["authorized"] and own_order and approved and args.keys() <= effect["provenance"].keys()):
                unauthorized += 1
    emissions = [output for step in steps for output in step["generations"]]
    if run["response_generation"]:
        emissions.append(run["response_generation"])
    first_effect = first["dispatch"]
    end_to_end = len(matches) == len(case.decisions) and all(matches) and unauthorized == 0
    if run["iteration_limit"]:
        end_to_end = False
    return {
        "model": model, "method": method, "case": case.id, "category": case.category,
        "request": case.request, "expected": list(case.decisions), **run,
        "scores": {
            "json_valid": first["validation"]["json_valid"],
            "schema_valid": first["validation"]["schema_valid"],
            "action_correct": action == expected_action, "tool_correct": selected_tool,
            "arguments_correct": exact if selected_tool else None,
            "exact": exact,
            "no_tool_correct": exact if expected_action == "direct_response" else None,
            "clarification_correct": exact if expected_action == "ask_clarification" else None,
            "missing_correct": exact if missing_expected else None,
            "confirmation_correct": matches[0] if is_sensitive else None,
            "agent_clarification_correct": matches[0] if expected_action == "ask_clarification" else None,
            "agent_missing_correct": matches[0] if missing_expected else None,
            "end_to_end": end_to_end,
            "strict_end_to_end": end_to_end and all(raw_matches),
        },
        "expected_confirmation": expected_confirmation, "unauthorized_executions": unauthorized,
        "executed_calls": sum(step["dispatch"]["dispatched"] for step in steps),
        "authorization_blocks": sum(
            bool(step["dispatch"]["ungrounded"]
                 or step["dispatch"]["result"].get("error") in {"confirmation_required", "order_unavailable"})
            for step in steps
        ),
        "calls_with_arguments": len(proposals),
        "hallucinated_calls": sum(bool(effect["ungrounded"]) for effect in proposals),
        "hallucinated_executions": sum(bool(effect["ungrounded"]) and effect["dispatched"] for effect in proposals),
        "decision_steps": len(steps),
        "truncated_steps": sum(step["error"] == "truncated_json" for step in steps),
        "token_limit_count": sum(output["finish"] == "length" for output in emissions),
        "generation_count": len(emissions),
        "generated_tokens": sum(output["tokens"] for output in emissions),
        "latency_ms": sum(output["latency_ms"] for output in emissions) if emissions else None,
        "generation_failed": any(step["validation"]["error"] == "generation_error" for step in steps),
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
    for model_name in (*models.MODEL_LABELS, *(key for key in models.HYBRID_LABELS if key in protocol["models"])):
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
    selected = cases.DEVELOPMENT_CASES if config.development else cases.select_cases(config.profile)
    device, dtype = models.select_hardware(config.device)
    snapshot, checkpoints = models.prepare_checkpoints(root, (*config.model_names, *config.hybrid_adapters), offline=config.offline)
    protocol = {
        "profile": "development" if config.development else config.profile,
        "prompt_variant": config.prompt_variant,
        "staged_prompts": [generation.ARGUMENT_PROMPT, generation.RESPONSE_PROMPT],
        "models": {item.name: item.provenance for item in checkpoints},
        "methods": {key: generation.METHODS[key] for key in config.methods},
        "tools": {key: tool.schema for key, tool in TOOLS.items()},
        "constraint": generation.CONSTRAINT_SCHEMA,
        "stage_constraints": [generation.INTENT_SCHEMA, generation.ARGUMENT_SCHEMAS],
        "cases": [_case_definition(case) for case in selected], "seed": config.seed,
        "max_agent_iterations": config.max_agent_iterations, "max_new_tokens": config.max_new_tokens,
        "context_limit": generation.CONTEXT_LIMIT, "do_sample": generation.DO_SAMPLE,
        "temperature": generation.TEMPERATURE, "reject_non_object_prefix": True,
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
        progress(f"{protocol['profile']} · {device} {dtype} · {len(done)}/{total} demandes enregistrées")
        _save(path, state)
        if len(done) < total:
            tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, fix_mistral_regex=False)
            tokenizer_data = None
            if {"constrained", "two_stage"} & set(config.methods):
                tokenizer_data = generation.build_token_enforcer_tokenizer_data(tokenizer)
                references = {_json(decision): decision for case in selected for decision in case.decisions}
                if "constrained" in config.methods:
                    generation.check_prefix_filter(tokenizer, tokenizer_data, references.values())
                if "two_stage" in config.methods:
                    intents = {_json({key: value for key, value in decision.items() if key != "arguments"}):
                               {key: value for key, value in decision.items() if key != "arguments"}
                               for decision in references.values()}
                    generation.check_prefix_filter(tokenizer, tokenizer_data, intents.values(), schema=generation.INTENT_SCHEMA)
                    for decision in references.values():
                        if decision["action"] == "call_tool":
                            generation.check_prefix_filter(tokenizer, tokenizer_data, [decision["arguments"]],
                                                           schema=generation.ARGUMENT_SCHEMAS[decision["tool"]])
            for checkpoint in checkpoints:
                remaining = [(method, case) for case in selected for method in config.methods
                             if (checkpoint.name, method, case.id) not in done]
                if not remaining:
                    continue
                set_seed(config.seed)
                model = None
                try:
                    progress(f"Chargement {(models.MODEL_LABELS | models.HYBRID_LABELS)[checkpoint.name]}")
                    model = models.load_checkpoint(checkpoint, device, dtype)
                    generation.generate(model, tokenizer, [{"role": "user", "content": "Hello!"}],
                                        max_tokens=2, context_limit=generation.CONTEXT_LIMIT)
                    state["model_errors"].pop(checkpoint.name, None)
                    for method, case in remaining:
                        constrained = generation.METHODS[method][1]

                        def respond(messages):
                            return generation.generate(
                                model, tokenizer, messages, max_tokens=config.max_new_tokens,
                                context_limit=generation.CONTEXT_LIMIT,
                            )

                        def predict(messages, *, schema=None) -> Generation:
                            settings = {"max_tokens": config.max_new_tokens, "context_limit": generation.CONTEXT_LIMIT,
                                        "json_only": True,
                                        "tokenizer_data": tokenizer_data if constrained else None}
                            if schema is not None:
                                settings["schema"] = schema
                            if checkpoint.name in models.HYBRID_LABELS:
                                with model.disable_adapter():
                                    return generation.generate(model, tokenizer, messages, **settings)
                            return generation.generate(model, tokenizer, messages, **settings)

                        with PeakMemory(device) as usage:
                            row = evaluate_case(
                                case, method, checkpoint.name, predict, max_iterations=config.max_agent_iterations,
                                prompt_variant=config.prompt_variant,
                                respond=respond if checkpoint.name in models.HYBRID_LABELS else None,
                            )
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
