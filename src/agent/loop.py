"""Boucle locale à une ou deux générations par décision."""

import json
import re
from dataclasses import asdict

from src.agent import generation, routing
from src.tools import TOOLS


_SEQUENCE = re.compile(r"\b(?:then|next|before you|matching product|use that item)\b", re.I)
_ERROR_MESSAGES = {
    "invalid_decision": "I couldn't determine the next action. Could you rephrase your request?",
    "order_unavailable": "That order is unavailable for this account.",
    "confirmation_required": "Please review and confirm this operation in the confirmation dialog.",
    "iteration_limit": "I reached the limit for this request. Please ask for any remaining operation separately.",
    "duplicate_call": "This operation has already been attempted.",
}


def _json(payload):
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _check(raw, schema_error):
    checked = routing.parse_object(raw)
    if not checked.error and not isinstance(checked.payload, dict):
        checked.error = schema_error
    return checked


def _generation_error(output, checked):
    if checked.json_valid or not output.raw.lstrip().startswith("{"):
        return checked.error
    try:
        json.loads(output.raw)
    except json.JSONDecodeError as error:
        incomplete = (
            error.pos >= len(output.raw.rstrip())
            or error.msg.startswith("Unterminated string")
        )
        if incomplete and output.finish == "length":
            return "truncated_json"
        if incomplete and output.finish in {"eos", "early_stop"}:
            return "premature_stop"
    except ValueError:
        pass
    return checked.error


class AgentLoop:
    def __init__(self, agent, method, predict, *, max_iterations=generation.MAX_AGENT_ITERATIONS,
                 prompt_variant="compact", respond=None):
        self.agent = agent
        self.method = method
        self.predict = predict
        self.max_iterations = max_iterations
        self.prompt_variant = prompt_variant
        self.respond = respond
        self._conversation = []
        self._last_effect = None

    def _messages(self, prompt, messages):
        if self.agent.session.context:
            prompt += "\nTrusted session values: " + _json(self.agent.session.context)
        if self.prompt_variant == "evidence":
            prompt += (
                "\nTrusted ID evidence (use only if relevant): " + _json(self.agent.grounding.identifiers())
                + ". If the required ID list is empty, ask for that ID."
            )
        return [{"role": "system", "content": prompt}, *messages]

    def _decide(self, messages, stages):
        prompt, _ = generation.METHODS[self.method]

        def emit(stage, system, schema=None):
            inputs = self._messages(system, messages)
            output = self.predict(inputs, schema=schema) if schema is not None else self.predict(inputs)
            stages.append({"stage": stage, **asdict(output)})
            return output

        if self.method != "two_stage":
            output = emit("decision", prompt)
            checked = routing.validate(output.raw)
            return checked, _generation_error(output, checked)

        output = emit("intent", prompt, generation.INTENT_SCHEMA)
        checked = _check(output.raw, "intent_schema")
        if checked.error:
            return checked, _generation_error(output, checked)
        intent = checked.payload
        if intent.get("action") != "call_tool":
            checked = routing.validate(output.raw)
            return checked, _generation_error(output, checked)
        name = intent.get("tool")
        if set(intent) != {"action", "tool"} or not isinstance(name, str) or name not in TOOLS:
            checked.error = "intent_schema"
            return checked, checked.error

        output = emit("arguments", generation.argument_prompt(name), generation.ARGUMENT_SCHEMAS[name])
        checked = _check(output.raw, "arguments_schema")
        if checked.error:
            return (routing.Validation(checked.json_valid, intent, error=checked.error, detail=checked.detail),
                    _generation_error(output, checked))
        values = checked.payload
        missing = generation.ARGUMENT_SCHEMAS[name]["anyOf"][1]["properties"]["missing"]["enum"]
        if values.keys() == {"missing"} and values["missing"] in missing:
            return routing.validate(_json(routing.clarify(values["missing"]))), None
        proposed = routing.call(name, **values)
        checked = routing.validate(_json(proposed))
        return checked, checked.error

    def run(self, request=None):
        if request is not None:
            if self._last_effect != "clarified":
                self._conversation.clear()
            self.agent.begin_turn(request)
        self._conversation.append({"role": "user", "content": self.agent.request})
        messages = list(self._conversation)
        steps = []
        results = []
        effects = []
        final = None
        iteration_limit = False
        followup = any(_SEQUENCE.search(message["content"]) for message in messages if message["role"] == "user")
        for index in range(self.max_iterations):
            stages = []
            try:
                checked, error = self._decide(messages, stages)
            except (RuntimeError, ValueError) as failure:
                checked = routing.Validation(False, error="generation_error", detail=str(failure))
                error = checked.error
            effect = self.agent.dispatch(checked)
            effects.append(effect)
            decision = checked.decision.model_dump() if checked.decision is not None else None
            completion = bool(results and effect.status == "responded"
                              and decision == routing.direct("general_help"))
            steps.append({
                "index": index, "generations": stages,
                "generation": stages[-1] if stages else None,
                "parsed": checked.payload, "decision": decision,
                "validation": {"json_valid": checked.json_valid, "schema_valid": decision is not None,
                               "error": checked.error, "detail": checked.detail},
                "dispatch": asdict(effect), "error": error, "completion": completion,
            })
            if completion:
                final = " ".join(results)
                break
            final = self._reply(effect)
            if effect.executed_action is None or not effect.result["ok"]:
                if results:
                    final = " ".join([*results, final])
                break
            results.append(final)
            if not followup:
                break
            messages.extend((
                {"role": "assistant", "content": _json(decision)},
                {"role": "user", "content": "Trusted application tool result: " + _json(effect.result)
                 + "\nReturn the next operation from the original request, or direct_response if complete."},
            ))
        else:
            iteration_limit = True
            final = " ".join([*results, _ERROR_MESSAGES["iteration_limit"]])
        last = effects[-1]
        self._last_effect = last.status
        self._conversation.append({"role": "assistant", "content": final})
        response = None
        response_error = None
        respond_to_results = results and (last.status == "executed" and last.result["ok"] or completion)
        respond_to_help = not results and last.validated_decision == routing.direct("general_help")
        if self.respond and not iteration_limit and (respond_to_results or respond_to_help):
            facts = [{"operation": effect.executed_action["tool"], "result": effect.result["data"]}
                     for effect in effects if effect.dispatched and effect.result["ok"]]
            try:
                response = self.respond([
                    {"role": "system", "content": generation.RESPONSE_PROMPT},
                    {"role": "user", "content": _json({"request": self.agent.request, "results": facts, "reply": final})},
                ])
                if response.raw.strip() and response.finish == "eos":
                    final = response.raw.strip()
                    self._conversation[-1]["content"] = final
                else:
                    response_error = "response_incomplete"
            except (RuntimeError, ValueError) as error:
                response_error = f"response_error: {error}"
        return {"steps": steps, "final_response": final, "iteration_limit": iteration_limit,
                "response_generation": asdict(response) if response else None, "response_error": response_error}

    def confirm(self, confirmation_id):
        effect = self.agent.confirm(confirmation_id)
        self._last_effect = effect.status
        return {"dispatch": asdict(effect), "final_response": self._reply(effect)}

    @staticmethod
    def _reply(effect):
        if effect.result["ok"]:
            data = effect.result["data"]
            return data.get("message") or " ".join(
                f"{field.replace('_', ' ').capitalize()} is {value}."
                for field, value in data.items() if value is not None
            )
        error = effect.result["error"]
        if error == "confirmation_required" and effect.validated_decision:
            call = effect.validated_decision
            operation = call["tool"].replace("_", " ")
            fields = ", ".join(f"{key.replace('_', ' ')} {value}" for key, value in call["arguments"].items())
            return f"Please confirm the operation: {operation} ({fields})."
        return _ERROR_MESSAGES.get(error, f"The operation could not be completed ({error.replace('_', ' ')}).")
