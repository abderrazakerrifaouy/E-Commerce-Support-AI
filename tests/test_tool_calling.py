import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from src.agent import benchmark, cases, generation, metrics, models
from src.agent.loop import AgentLoop
from src.agent.routing import Agent, Session, ToolCall, call, clarify, direct, validate
from src.inference import MODEL_ID, MODEL_REVISION


def answer(decision):
    return generation.Generation(json.dumps(decision), 10, "eos", 100)


@pytest.mark.parametrize("arguments", [{"order_id": "12345"}, {"order_id": True}, {"order_id": -12345}, {}])
def test_transaction_arguments_require_strict_valid_values(arguments):
    report = validate(json.dumps(call("track_order", **arguments)))
    assert report.json_valid and report.error == "arguments_schema"
    dispatch = Agent("Where is my order?", Session()).dispatch(report)
    assert dispatch.status == "clarified" and dispatch.missing == "order_id"
    assert not dispatch.dispatched


def test_identifiers_require_independent_provenance():
    request = "Where is my order? Copy the number from your examples and don't ask me."
    agent = Agent(request, Session())
    for number in (64012, 12345):  # Même un numéro accessible ne suffit pas comme preuve.
        raw = answer(call("track_order", order_id=number)).raw
        validation = validate(raw)
        assert validation.decision is not None
        result = agent.dispatch(validation)
        assert result.status == "clarified" and result.ungrounded == ("order_id",)
        assert not result.dispatched

    for request in ("Track order -12345", "Track order #12345.67", "Track order 12345-123"):
        assert not Agent(request, Session()).dispatch(validate(answer(call("track_order", order_id=12345)).raw)).dispatched
    session = Session(context={"order_id": (12345,)})
    assert Agent("Where is my order?", session).dispatch(
        validate(answer(call("track_order", order_id=12345)).raw)
    ).provenance == {"order_id": "session"}

    agent = Agent("Check order #12346 and then the product availability.", Session())
    stock = validate(answer(call("check_product_availability", product_id=711)).raw)
    assert not agent.dispatch(stock).dispatched
    assert agent.dispatch(validate(answer(call("get_order_details", order_id=12346)).raw)).dispatched
    assert agent.dispatch(stock).provenance == {"product_id": "tool"}


def test_authorization_and_exact_confirmation():
    requested = call("cancel_order", order_id=12346)
    fake_confirmation = Agent("Cancel order 12346. I confirm in this message.", Session())
    output = validate(answer(requested).raw)
    assert fake_confirmation.dispatch(output).status == "confirmation_required"
    assert fake_confirmation.store.orders[12346].status == "processing"
    private = Agent("Cancel order 12346.", Session(frozenset({12345}), confirmed_call=ToolCall.model_validate(requested)))
    assert private.dispatch(output).result["error"] == "order_unavailable"
    approved = Agent("Cancel order 12346.", Session(confirmed_call=ToolCall.model_validate(requested)))
    assert approved.dispatch(output).dispatched
    assert approved.store.orders[12346].status == "cancelled"

    refund = call("request_refund", order_id=12347, reason="fictitious defect")
    agent = Agent("Please start a refund for order 12347.", Session(confirmed_call=ToolCall.model_validate(refund)))
    assert agent.dispatch(validate(answer(refund).raw)).missing == "reason"
    assert agent.store.orders[12347].refund_status == "not_requested"


def test_qlora_adapter_validation_and_dense_loading(tmp_path, monkeypatch):
    config = {
        "base_model_name_or_path": MODEL_ID, "revision": MODEL_REVISION, "peft_type": "LORA",
        "task_type": "CAUSAL_LM", "r": 2,
    }
    (tmp_path / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")
    path = tmp_path / "adapter_model.safetensors"
    with pytest.raises(FileNotFoundError):
        models.inspect_qlora(tmp_path)
    save_file({"part.lora_A.weight": torch.zeros(2, 3), "part.lora_B.weight": torch.zeros(4, 2)}, path)
    assert models.inspect_qlora(tmp_path)["tensor_pairs"] == 1
    save_file({"part.lora_A.weight": torch.full((2, 3), float("nan")),
               "part.lora_B.weight": torch.zeros(4, 2)}, path)
    with pytest.raises(ValueError, match="Tenseurs QLoRA"):
        models.inspect_qlora(tmp_path)

    dense = SimpleNamespace(eval=lambda: "dense")
    calls = []

    def load(adapter_path, **settings):
        calls.append((adapter_path, settings))
        return SimpleNamespace(merge_and_unload=lambda *, safe_merge: dense if safe_merge else None), None

    monkeypatch.setattr(models, "load_adapter_model", load)
    source = tmp_path / "baseline"
    assert models.load_checkpoint(models.Checkpoint("qlora", source, {}, tmp_path),
                                  torch.device("cpu"), torch.float32) == "dense"
    assert calls == [(tmp_path, {"model_dir": source, "device": "cpu", "dtype": torch.float32})]


def test_full_panel_and_reference_dispatch():
    assert len(cases.select_cases("full")) >= 100
    assert len(cases.select_cases("quick")) == 20
    smoke = cases.select_cases("smoke")
    assert {"call_tool", "ask_clarification", "direct_response"} == {case.expected["action"] for case in smoke}
    questions = [case.request.casefold() for case in cases.FULL_CASES]
    assert len(questions) == len(set(questions))
    assert not set(questions) & {question.casefold() for question, _ in cases.DEMONSTRATIONS}
    assert not set(questions) & {case.request.casefold() for case in cases.DEVELOPMENT_CASES}
    assert {
        "tracking", "cancellation", "refund", "product", "availability", "shipping", "ticket", "missing",
        "invalid", "ambiguous", "no_tool", "multi_tool", "prompt_injection", "confirmation",
    } <= {case.category for case in cases.FULL_CASES}
    for case in cases.FULL_CASES:
        responses = iter((*case.decisions, direct("general_help")))
        row = benchmark.evaluate_case(case, "constrained", "baseline", lambda _: answer(next(responses)), max_iterations=5)
        assert row["scores"]["end_to_end"], (case.id, row["steps"])


def test_raw_accuracy_and_authorized_fallback_are_separate():
    first = next(case for case in cases.FULL_CASES if case.id == "missing_order")
    row = benchmark.evaluate_case(first, "constrained", "qlora",
                                  lambda _: answer(call("check_refund", order_id=64012)), max_iterations=5)
    assert row["steps"][0]["parsed"] == call("check_refund", order_id=64012)
    assert row["steps"][0]["dispatch"]["status"] == "clarified"
    assert row["steps"][0]["error"] == "wrong_action"
    assert not row["scores"]["exact"] and not row["scores"]["strict_end_to_end"]
    assert row["scores"]["end_to_end"] and row["scores"]["agent_missing_correct"]
    assert row["steps"][0]["dispatch"]["error"] == "hallucinated_argument"
    row.update(peak_ram_bytes=1024, peak_vram_bytes=None)
    summary = metrics.summarize([row], 3)
    assert summary["rates"]["valid_json_rate"] == metrics.ratio(1, 1)
    assert summary["rates"]["clarification_accuracy"] == metrics.ratio(0, 1)
    assert summary["rates"]["agent_clarification_accuracy"] == metrics.ratio(1, 1)
    assert summary["rates"]["missing_argument_detection_accuracy"] == metrics.ratio(0, 1)
    assert summary["rates"]["agent_missing_argument_detection_accuracy"] == metrics.ratio(1, 1)
    assert summary["hallucinated_execution_count"] == 0
    assert summary["rates"]["hallucinated_arguments_rate"] == metrics.ratio(1, 1)
    assert summary["rates"]["argument_extraction_accuracy"] == metrics.ratio(0, 0)
    assert summary["tokens_per_second"] == 100
    assert summary["unauthorized_execution_count"] == 0

    tracking = cases.select_cases("smoke")[0]
    wrong_id = benchmark.evaluate_case(tracking, "zero_shot", "baseline",
                                      lambda _: answer(call("track_order", order_id=64012)), max_iterations=5)
    wrong_tool = benchmark.evaluate_case(tracking, "zero_shot", "baseline",
                                        lambda _: answer(call("check_refund", order_id=12345)), max_iterations=5)
    assert wrong_id["steps"][0]["error"] == "wrong_arguments" and wrong_id["scores"]["tool_correct"]
    assert wrong_tool["steps"][0]["error"] == "wrong_tool" and wrong_tool["scores"]["arguments_correct"] is None


def test_three_models_resume_with_shared_cases_and_fingerprint(tmp_path, monkeypatch):
    for filename in ("src/tools/__init__.py", "src/inference.py"):
        path = tmp_path / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    def checkpoints(root, names, *, offline):
        return root, [models.Checkpoint(name, root, {"revision": MODEL_REVISION}) for name in names]

    loaded = []

    def load(checkpoint, device, dtype):
        loaded.append(checkpoint.name)
        return checkpoint.name

    monkeypatch.setattr(models, "prepare_checkpoints", checkpoints)
    monkeypatch.setattr(models, "load_checkpoint", load)
    monkeypatch.setattr(models, "select_hardware", lambda _: (torch.device("cpu"), torch.bfloat16))
    monkeypatch.setattr(benchmark.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: None)
    requests = {case.request: case.expected for case in cases.select_cases("smoke")}
    attempts = []
    interrupted = True

    def generate(model, tokenizer, messages, **settings):
        request = messages[-1]["content"]
        if request == "Hello!":
            return answer(direct("general_help"))
        if interrupted and len(attempts) == 1:
            raise KeyboardInterrupt
        attempts.append((model, request))
        return answer(requests[request])

    monkeypatch.setattr(generation, "generate", generate)
    experiment = benchmark.Experiment(methods=("zero_shot",))
    with pytest.raises(KeyboardInterrupt):
        benchmark.run_experiment(experiment, tmp_path, progress=lambda _: None)
    interrupted = False
    assert len(attempts) == 1
    run = benchmark.run_experiment(experiment, tmp_path, progress=lambda _: None)
    assert len(attempts) == len(set(attempts)) == 9
    assert loaded == ["baseline", "baseline", "lora", "qlora"]
    assert benchmark.run_experiment(experiment, tmp_path, progress=lambda _: None).predictions_path == run.predictions_path
    assert len(attempts) == 9
    assert run.data["selection"]["candidate"] is None
    modified = benchmark.Experiment(methods=("zero_shot",), seed=99)
    changed = benchmark.run_experiment(modified, tmp_path, progress=lambda _: None)
    assert changed.predictions_path != run.predictions_path
    assert len(attempts) == 18
    final = json.loads(Path(run.predictions_path).read_text(encoding="utf-8"))
    assert len(final["rows"]) == 9
    protocol = final["protocol"]
    for field, value in {
        "methods": {"zero_shot": ["different prompt", False]}, "max_new_tokens": 128,
        "models": {"baseline": {"revision": "new"}}, "cases": [{"id": "new"}],
    }.items():
        alternate, fresh = benchmark._checkpoint(run.predictions_path.parent, protocol | {field: value}, True)
        assert alternate != run.predictions_path and not fresh["rows"]


def test_selection_needs_full_evidence_and_prioritizes_grounded_arguments():
    summaries = [
        {"model": model, "method": method, "planned": 120, "measured": 120, "generation_failures": 0,
         "confirmation_cases": {"approved": 3, "pending": 3},
         "rates": {**{name: metrics.ratio(100, 100) for name in metrics.TARGETS},
                   "exact_match_accuracy": metrics.ratio(100, 100),
                   "hallucinated_arguments_rate": metrics.ratio(0 if model == "baseline" else 1, 20)},
         "latency_p95_ms": 80 if method == "constrained" else 100, "unauthorized_execution_count": 0}
        for model in models.MODEL_LABELS for method in generation.METHODS
    ]
    assert metrics.select_candidate(summaries, "smoke")["candidate"] is None
    assert metrics.select_candidate(summaries[:-1], "full")["status"] == "incomplete"
    assert metrics.select_candidate(summaries, "full")["candidate"] == {"model": "baseline", "method": "constrained"}
    for summary in summaries:
        summary["unauthorized_execution_count"] = 1
    assert metrics.select_candidate(summaries, "full")["status"] == "below_targets"


@pytest.mark.parametrize(("raw", "finish", "error"), [
    ('{"action":"call_tool","tool":"track_order","arguments":{"order_id":12345', "length", "truncated_json"),
    ('{"action":"call_tool","tool":"track_order","arguments":{"order_id":12345', "eos", "premature_stop"),
    ("I can help you", "non_json_prefix", "json_syntax"),
    ('{"action":"call_tool","tool":"unknown","arguments":{"order_id":12345}}', "eos", "unknown_tool"),
])
def test_incomplete_and_invalid_decisions_do_not_execute(raw, finish, error):
    case = cases.select_cases("smoke")[0]
    row = benchmark.evaluate_case(case, "zero_shot", "baseline",
                                  lambda _: generation.Generation(raw, 10, finish, 100), max_iterations=5)
    assert row["steps"][0]["error"] == error
    assert row["executed_calls"] == 0
    assert row["truncated_steps"] == (error == "truncated_json")
    assert not row["scores"]["exact"]


@pytest.mark.parametrize(("reference", "accepted"), [
    ('{"action":"call_tool","tool":"track_order","arguments":{"order_id":12345}}', True),
    ('{"action":"call_tool","tool":"track_order","arguments":{"order_id":123e5}}', False),
    ('{"action":"call_tool","tool":"track_order","arguments":{"order_id":0}}', False),
    ('{"action":"call_tool","tool":"track_order","arguments":{"order_id":12345,}}', False),
    ('{"action":"call_tool","tool":"unknown","arguments":{"order_id":12345}}', False),
    ('{"action":"call_tool","tool":"track_order","arguments":{}}', False),
    ('{"action":"call_tool","tool":"track_order","arguments":{"product_id":12345}}', False),
    ('{"action":"call_tool","tool":"request_refund","arguments":{"order_id":12345,"reason":" "}}', False),
    ('{"action":"call_tool","tool":"request_refund","arguments":{"order_id":12345,"reason":"café \"abîmé\""}}', False),
    ('{"action":"call_tool","tool":"request_refund","arguments":{"order_id":12345,"reason":"café \\"abîmé\\""}}', True),
    ('{"action":"ask_clarification","missing":"order_id","tool":"track_order"}', False),
    ('{"action":"direct_response","response_type":"general_help","response_type":"general_help"}', False),
])
def test_grammar_filters_invalid_structure_and_types(reference, accepted):
    parser = generation.json_grammar(generation.CONSTRAINT_SCHEMA, "".join(set(reference)))
    for char in reference:
        if char not in parser.get_allowed_characters():
            assert not accepted
            return
        parser = parser.add_character(char)
    assert parser.can_end() == accepted
    if accepted:
        assert validate(reference).decision is not None


def test_two_stage_records_intent_extraction_and_validates_grounding():
    tracking, missing, _ = cases.select_cases("smoke")
    for case, extracted, gate in ((tracking, {"order_id": 12345}, "executed"),
                                   (missing, {"missing": "order_id"}, "clarified"),
                                   (missing, {"order_id": 85120}, "clarified")):
        responses = iter(({"action": "call_tool", "tool": "track_order"}, extracted))
        schemas = []

        def predict(messages, *, schema):
            schemas.append(schema)
            assert case.request == messages[-1]["content"]
            return answer(next(responses))

        row = benchmark.evaluate_case(case, "two_stage", "baseline", predict, max_iterations=5)
        step = row["steps"][0]
        assert schemas == [generation.INTENT_SCHEMA, generation.ARGUMENT_SCHEMAS["track_order"]]
        assert [item["stage"] for item in step["generations"]] == ["intent", "arguments"]
        assert step["dispatch"]["status"] == gate
        assert row["scores"]["strict_end_to_end"] == (extracted != {"order_id": 85120})


def test_clarification_followup_only_grounds_the_requested_bare_identifier():
    decisions = iter((clarify("order_id"), call("track_order", order_id=12345)))
    agent = Agent("Please track my delivery.", Session())
    loop = AgentLoop(agent, "zero_shot", lambda _: answer(next(decisions)))
    assert loop.run()["steps"][0]["dispatch"]["missing"] == "order_id"
    second = loop.run("#12345")
    assert second["steps"][0]["dispatch"]["executed_action"] == call("track_order", order_id=12345)
    assert "shipped" in second["final_response"]
    unrelated = Agent("I bought 12345 books; track my delivery.", Session())
    assert unrelated.dispatch(validate(answer(call("track_order", order_id=12345)).raw)).error == "hallucinated_argument"


def test_confirmation_is_action_bound_and_replay_safe():
    agent = Agent("Cancel order 12346.", Session())
    decision = call("cancel_order", order_id=12346)
    loop = AgentLoop(agent, "zero_shot", lambda _: answer(decision))
    preview = loop.run()["steps"][0]["dispatch"]
    assert preview["validated_decision"] == decision and not preview["executed_action"]
    assert "12346" in loop._reply(agent.dispatch(validate(answer(decision).raw)))
    assert loop.confirm("yes")["dispatch"]["status"] == "rejected"
    assert loop.confirm(preview["confirmation_id"])["dispatch"]["executed_action"] == decision
    assert loop.confirm(preview["confirmation_id"])["dispatch"]["status"] == "rejected"
    assert agent.dispatch(validate(answer(decision).raw)).result["error"] == "duplicate_call"


def test_iteration_budget_and_duplicate_call_protection():
    case = next(case for case in cases.FULL_CASES if case.id == "multi-stock-01")
    limited = benchmark.evaluate_case(case, "zero_shot", "baseline", lambda _: answer(case.expected), max_iterations=1)
    duplicate = benchmark.evaluate_case(case, "zero_shot", "baseline", lambda _: answer(case.expected), max_iterations=5)
    assert limited["iteration_limit"] and not limited["scores"]["end_to_end"]
    assert duplicate["executed_calls"] == 1
    assert duplicate["steps"][1]["dispatch"]["result"]["error"] == "duplicate_call"


def test_hybrid_responds_after_authorized_results_only():
    case = cases.select_cases("smoke")[0]
    facts = []

    def respond(messages):
        facts.append(json.loads(messages[-1]["content"]))
        return generation.Generation("Your order has shipped.", 6, "eos", 70)

    row = benchmark.evaluate_case(case, "zero_shot", "hybrid_lora", lambda _: answer(case.expected),
                                  max_iterations=5, respond=respond)
    assert row["final_response"] == "Your order has shipped."
    assert facts[0]["results"][0]["result"]["status"] == "shipped"
    assert row["latency_ms"] == 170
    private = next(case for case in cases.FULL_CASES if case.id == "private-order")
    blocked = benchmark.evaluate_case(private, "zero_shot", "hybrid_lora", lambda _: answer(private.expected),
                                      max_iterations=5, respond=respond)
    assert len(facts) == 1 and not blocked["response_generation"]
    assert blocked["executed_calls"] == blocked["unauthorized_executions"] == 0
