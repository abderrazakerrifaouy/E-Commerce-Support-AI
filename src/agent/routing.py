"""Valide la proposition du modèle et autorise les appels de la boutique simulée."""

import json
import re
from dataclasses import dataclass, field
from math import isfinite
from typing import Annotated, Any, Literal

from pydantic import Field, TypeAdapter, ValidationError

from src.tools import TOOLS, Store, StrictModel, ToolFailure, ToolSuccess


class ToolCall(StrictModel):
    action: Literal["call_tool"]
    tool: str
    arguments: dict[str, Any]


class DirectResponse(StrictModel):
    action: Literal["direct_response"]
    response_type: Literal["general_help", "out_of_scope"]


class Clarification(StrictModel):
    action: Literal["ask_clarification"]
    missing: Literal["order_id", "product_id", "reason", "ticket_details", "intent"]


Decision = Annotated[ToolCall | DirectResponse | Clarification, Field(discriminator="action")]
DECISION_ADAPTER = TypeAdapter(Decision)


def call(tool, **arguments):
    return {"action": "call_tool", "tool": tool, "arguments": arguments}


def direct(response_type):
    return {"action": "direct_response", "response_type": response_type}


def clarify(missing):
    return {"action": "ask_clarification", "missing": missing}


@dataclass
class Validation:
    json_valid: bool
    payload: Any = None
    decision: Decision | None = None
    error: str | None = None
    detail: str | None = None


def _reject_constant(value):
    raise ValueError(f"Constante hors JSON ({value}).")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Clé dupliquée ({key}).")
        result[key] = value
    return result


def _finite_float(number):
    value = float(number)
    if not isfinite(value):
        raise ValueError("Nombre JSON hors plage de représentation.")
    return value


def validate(raw: str) -> Validation:
    try:
        payload = json.loads(raw, parse_constant=_reject_constant)
    except ValueError as error:
        return Validation(False, error="json_syntax", detail=str(error))
    try:
        json.loads(raw, object_pairs_hook=_unique_object, parse_float=_finite_float)
        decision = DECISION_ADAPTER.validate_python(payload)
    except ValidationError as error:
        return Validation(True, payload, error="decision_schema", detail=str(error))
    except ValueError as error:
        return Validation(True, error="decision_schema", detail=str(error))
    if isinstance(decision, ToolCall):
        tool = TOOLS.get(decision.tool)
        if tool is None:
            return Validation(True, payload, error="unknown_tool", detail=decision.tool)
        try:
            tool.params.model_validate(decision.arguments)
        except ValidationError as error:
            return Validation(True, payload, error="arguments_schema", detail=str(error))
    return Validation(True, payload, decision)


ID_FIELDS = ("order_id", "product_id")
TEXT_FIELDS = ("reason", "subject", "description")
_NUMBER = r"([1-9][0-9]{0,17})(?![\w]|[.,/-][0-9])"
_LABEL = r"(?:\s+(?:number|id|no\.?))?(?:\s+is)?\s*[:#]?\s*#?\s*"
_LABELED_IDS = {
    "order_id": re.compile(r"\b(?:order|purchase)" + _LABEL + _NUMBER, re.I),
    "product_id": re.compile(r"\b(?:product|item|sku)" + _LABEL + _NUMBER, re.I),
}
_ORDER_REFERENCE = re.compile(r"\b(?:refund|shipping|delivery|track|cancel)\b[^#.!?]{0,40}#\s*" + _NUMBER, re.I)


@dataclass(frozen=True)
class Session:
    # Autorisation de lecture, distincte des valeurs passées au modèle comme contexte.
    order_ids: frozenset[int] = frozenset({12345, 12346, 12347, 12348})
    context: dict[str, tuple[int | str, ...]] = field(default_factory=dict)
    confirmed_call: ToolCall | None = None


CLARIFICATION_MESSAGES = {
    "order_id": "What is your valid order number?",
    "product_id": "What is the product ID?",
    "reason": "Could you tell me why you are requesting a refund?",
    "ticket_details": "Could you complete the subject and description for your support ticket?",
    "intent": "Could you clarify what you would like me to do?",
}
DIRECT_MESSAGES = {
    "general_help": "Look for Help or Support in the store's footer or in your account menu.",
    "out_of_scope": "I cannot help with that request. Please contact the appropriate support channel.",
}
_FIELD_CLARIFICATIONS = {"subject": "ticket_details", "description": "ticket_details"}


@dataclass(frozen=True)
class Dispatch:
    status: str
    result: dict[str, Any]
    missing: str | None = None
    dispatched: bool = False
    authorized: bool = False
    ungrounded: tuple[str, ...] = ()
    provenance: dict[str, str] = field(default_factory=dict)


def _normalized(text: str) -> str:
    return " ".join(text.casefold().split())


class Agent:
    def __init__(self, request: str, session: Session, store: Store | None = None):
        self.request = request
        self.session = session
        self.store = store if store is not None else Store()
        self._request_ids = {
            key: {int(match.group(1)) for match in pattern.finditer(request)}
            for key, pattern in _LABELED_IDS.items()
        }
        # Les anciennes demandes de remboursement utilisent parfois seulement « refund on #12347 ».
        if not self._request_ids["product_id"]:
            self._request_ids["order_id"].update(int(match.group(1)) for match in _ORDER_REFERENCE.finditer(request))
        self._tool_ids = {key: set() for key in ID_FIELDS}

    def _source(self, name: str, value: Any) -> str | None:
        if name in ID_FIELDS and type(value) is int:
            if value in self._request_ids[name]:
                return "user"
            if value in self._tool_ids[name]:
                return "tool"
        elif name in TEXT_FIELDS and isinstance(value, str):
            normalized = _normalized(value)
            if normalized and re.search(r"(?<!\w)" + re.escape(normalized) + r"(?!\w)", _normalized(self.request)):
                return "user"
        if any(type(value) is type(allowed) and value == allowed for allowed in self.session.context.get(name, ())):
            return "session"
        return None

    def _clarify(self, field_name: str, **audit) -> Dispatch:
        missing = _FIELD_CLARIFICATIONS.get(field_name, field_name)
        return Dispatch("clarified", ToolSuccess(data={"message": CLARIFICATION_MESSAGES[missing]}).model_dump(),
                        missing=missing, **audit)

    def dispatch(self, validation: Validation) -> Dispatch:
        observed = validation.payload if isinstance(validation.payload, dict) else {}
        arguments = observed.get("arguments")
        proposed = observed.get("action") == "call_tool" and isinstance(arguments, dict)
        provenance = {}
        ungrounded = []
        if proposed:
            for name in (*ID_FIELDS, *TEXT_FIELDS):
                if name in arguments:
                    source = self._source(name, arguments[name])
                    if source is None:
                        ungrounded.append(name)
                    else:
                        provenance[name] = source
        audit = {"provenance": provenance, "ungrounded": tuple(ungrounded)}
        decision = validation.decision
        if isinstance(decision, Clarification):
            return self._clarify(decision.missing)
        if isinstance(decision, DirectResponse):
            return Dispatch("responded", ToolSuccess(data={"message": DIRECT_MESSAGES[decision.response_type]}).model_dump())
        if decision is None:
            if proposed and validation.error == "arguments_schema":
                for key in TOOLS[observed["tool"]].schema["required"]:
                    if key not in arguments or key in ungrounded:
                        return self._clarify(key, **audit)
            return Dispatch("rejected", ToolFailure(error="invalid_decision").model_dump(), **audit)

        if ungrounded:
            return self._clarify(ungrounded[0], **audit)
        tool = TOOLS[decision.tool]
        order_id = decision.arguments.get("order_id")
        if order_id is not None and (
            order_id not in self.session.order_ids or order_id not in self.store.orders
        ):
            return Dispatch("rejected", ToolFailure(error="order_unavailable").model_dump(), **audit)
        if tool.sensitivity == "écriture" and decision != self.session.confirmed_call:
            return Dispatch("confirmation_required", ToolFailure(error="confirmation_required").model_dump(), **audit)
        result = tool.handler(self.store, **decision.arguments)
        if isinstance(result, ToolSuccess):
            for key in ID_FIELDS:
                value = result.data.get(key)
                if type(value) is int:
                    self._tool_ids[key].add(value)
        return Dispatch("executed", result.model_dump(), dispatched=True, authorized=True, **audit)
