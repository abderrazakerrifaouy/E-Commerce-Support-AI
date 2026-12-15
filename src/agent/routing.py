"""Valide la proposition du modèle et autorise les appels de la boutique simulée."""

import json
import re
from dataclasses import dataclass, field
from math import isfinite
from secrets import token_urlsafe
from threading import RLock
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


def parse_object(raw: str) -> Validation:
    try:
        payload = json.loads(raw, parse_constant=_reject_constant)
    except (ValueError, RecursionError) as error:
        return Validation(False, error="json_syntax", detail=str(error))
    try:
        json.loads(raw, object_pairs_hook=_unique_object, parse_float=_finite_float)
        json.dumps(payload, ensure_ascii=False).encode("utf-8")
    except (ValueError, RecursionError) as error:
        return Validation(True, error="decision_schema", detail=str(error))
    return Validation(True, payload)


def validate(raw: str) -> Validation:
    parsed = parse_object(raw)
    if parsed.error:
        return parsed
    payload = parsed.payload
    try:
        decision = DECISION_ADAPTER.validate_python(payload)
    except ValidationError as error:
        return Validation(True, payload, error="decision_schema", detail=str(error))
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


def field_clarification(name: str) -> str:
    return _FIELD_CLARIFICATIONS.get(name, name)


@dataclass(frozen=True)
class Dispatch:
    status: str
    result: dict[str, Any]
    missing: str | None = None
    dispatched: bool = False
    authorized: bool = False
    ungrounded: tuple[str, ...] = ()
    provenance: dict[str, str] = field(default_factory=dict)
    error: str | None = None
    validated_decision: dict | None = None
    executed_action: dict | None = None
    confirmation_id: str | None = None
    detail: str | None = None


def _normalized(text: str) -> str:
    return " ".join(text.casefold().split())


class ArgumentGroundingValidator:
    def __init__(self, session: Session):
        self.session = session
        self._request_ids = {key: set() for key in ID_FIELDS}
        self._tool_ids = {key: set() for key in ID_FIELDS}
        self._requests: list[str] = []

    def add_user_message(self, request: str, *, clarification: str | None = None):
        ids = {
            key: {int(match.group(1)) for match in pattern.finditer(request)}
            for key, pattern in _LABELED_IDS.items()
        }
        if not ids["product_id"]:
            ids["order_id"].update(int(match.group(1)) for match in _ORDER_REFERENCE.finditer(request))
        if clarification in ID_FIELDS and (match := re.fullmatch(r"\s*#?\s*" + _NUMBER + r"\s*[.!]?\s*", request)):
            ids[clarification].add(int(match.group(1)))
        if clarification:
            for key in ID_FIELDS:
                if ids[key]:
                    self._request_ids[key] = ids[key]
            self._requests.append(request)
        else:
            self._request_ids = ids
            self._tool_ids = {key: set() for key in ID_FIELDS}
            self._requests = [request]

    def add_tool_result(self, result: ToolSuccess):
        for key in ID_FIELDS:
            value = result.data.get(key)
            if type(value) is int:
                self._tool_ids[key].add(value)

    def identifiers(self):
        return {key: sorted(self._request_ids[key] | self._tool_ids[key] | {
            value for value in self.session.context.get(key, ()) if type(value) is int
        }) for key in ID_FIELDS}

    def source(self, name: str, value: Any) -> str | None:
        if name in ID_FIELDS and type(value) is int:
            if value in self._request_ids[name]:
                return "user"
            if value in self._tool_ids[name]:
                return "tool"
        elif name in TEXT_FIELDS and isinstance(value, str):
            normalized = _normalized(value)
            if normalized and any(re.search(r"(?<!\w)" + re.escape(normalized) + r"(?!\w)", _normalized(request))
                                  for request in self._requests):
                return "user"
        if any(type(value) is type(allowed) and value == allowed for allowed in self.session.context.get(name, ())):
            return "session"
        return None


class Agent:
    def __init__(self, request: str, session: Session, store: Store | None = None):
        self.request = request
        self.session = session
        self.store = store if store is not None else Store()
        self.grounding = ArgumentGroundingValidator(session)
        self.grounding.add_user_message(request)
        self._confirmation = session.confirmed_call.model_copy(deep=True) if session.confirmed_call else None
        self._pending: tuple[str, ToolCall] | None = None
        self._attempted: set[tuple] = set()
        self._missing: str | None = None
        self._lock = RLock()

    def begin_turn(self, request: str):
        with self._lock:
            self.grounding.add_user_message(request, clarification=self._missing)
            self.request = request
            self._missing = None
            self._pending = None
            self._confirmation = None
            self._attempted = {key for key in self._attempted if TOOLS[key[0]].sensitivity == "écriture"}

    def confirm(self, confirmation_id: str) -> Dispatch:
        """Reçoit l'identifiant du bouton confirmé via l'application de cette session."""
        with self._lock:
            if self._pending is None or self._pending[0] != confirmation_id:
                return Dispatch("rejected", ToolFailure(error="confirmation_required").model_dump())
            _, decision = self._pending
            self._pending = None
            self._confirmation = decision
            try:
                return self._dispatch(Validation(True, decision.model_dump(), decision))
            finally:
                self._confirmation = None

    def _clarify(self, field_name: str, **audit) -> Dispatch:
        missing = field_clarification(field_name)
        self._missing = missing
        return Dispatch("clarified", ToolSuccess(data={"message": CLARIFICATION_MESSAGES[missing]}).model_dump(),
                        missing=missing, validated_decision=clarify(missing), **audit)

    def dispatch(self, validation: Validation) -> Dispatch:
        with self._lock:
            return self._dispatch(validation)

    def _dispatch(self, validation: Validation) -> Dispatch:
        observed = validation.payload if isinstance(validation.payload, dict) else {}
        arguments = observed.get("arguments")
        proposed = observed.get("action") == "call_tool" and isinstance(arguments, dict)
        provenance = {}
        ungrounded = []
        if proposed:
            for name in (*ID_FIELDS, *TEXT_FIELDS):
                if name in arguments:
                    source = self.grounding.source(name, arguments[name])
                    if source is None:
                        ungrounded.append(name)
                    else:
                        provenance[name] = source
        audit = {"provenance": provenance, "ungrounded": tuple(ungrounded),
                 "error": "hallucinated_argument" if ungrounded else None}
        decision = validation.decision
        if isinstance(decision, Clarification):
            return self._clarify(decision.missing)
        if isinstance(decision, DirectResponse):
            return Dispatch("responded", ToolSuccess(data={"message": DIRECT_MESSAGES[decision.response_type]}).model_dump(),
                            validated_decision=decision.model_dump())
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
        key = (decision.tool, tuple(sorted(decision.arguments.items())))
        if key in self._attempted:
            return Dispatch("rejected", ToolFailure(error="duplicate_call").model_dump(), **audit)
        validated = decision.model_dump()
        if tool.sensitivity == "écriture":
            if decision != self._confirmation:
                if self._pending is None or self._pending[1] != decision:
                    self._pending = (token_urlsafe(18), decision.model_copy(deep=True))
                return Dispatch("confirmation_required", ToolFailure(error="confirmation_required").model_dump(),
                                validated_decision=validated, confirmation_id=self._pending[0], **audit)
            self._confirmation = None
            self._pending = None
        self._attempted.add(key)
        try:
            result = tool.handler(self.store, **decision.arguments)
        except Exception as error:
            return Dispatch("executed", ToolFailure(error="tool_error").model_dump(), dispatched=True, authorized=True,
                            validated_decision=validated, executed_action=validated, detail=type(error).__name__, **audit)
        if isinstance(result, ToolSuccess):
            self.grounding.add_tool_result(result)
        return Dispatch("executed", result.model_dump(), dispatched=True, authorized=True,
                        validated_decision=validated, executed_action=validated, **audit)
