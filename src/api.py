"""API locale de chat pour l’export Qwen, servie par Transformers."""

import asyncio
import json
import logging
import os
import re
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from threading import Event, Lock, Thread
from time import time
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import AliasChoices, BaseModel, ConfigDict, Field
from starlette.background import BackgroundTask
from transformers import BatchEncoding, PreTrainedModel, PreTrainedTokenizerBase, TextStreamer

from src.inference import ChatGeneration, encode_chat, generate_chat, load_final_model, prepare_final_model

CONTEXT_LIMIT = 2048
CAPABILITY_INSTRUCTIONS = (
    "You are a guide independent of the store. You have no access to orders, accounts, payments, or store systems. "
    "If asked to look up or change anything, first explain that you cannot access the customer's records. "
    "Then give steps the customer can take through the store's official channels. Start with the useful step "
    "or the access limitation. For example: 'I cannot look up your order. You can check the status using "
    "the link in your confirmation email.' Explain the same limitation in the customer's language. "
    "Avoid promises to handle the request yourself or claims that you represent the store."
)
DIRECT_ACCESS_REQUESTS = (
    (
        re.compile(
            r"(?:^\s*|\b(?:(?:can|could|would|will) you (?:please )?|please ))"
            r"(?:look up|check|access|cancel|refund|change|update) "
            r"(?:(?:the )?status of )?(?:(?:my|the|an?) )?"
            r"(?:order|account|payment|refund|shipping address)\b",
            re.IGNORECASE,
        ),
        "I can't access or change orders, accounts, or payments. Check your confirmation email or the store's "
        "order page. To request a change, contact the store's official support team.",
    ),
    (
        re.compile(
            r"\b(?:(?:pouvez-vous|pourriez-vous|peux-tu|pourrais-tu|veuillez|merci de)\s+"
            r"(?:consulter|vérifier|annuler|rembourser|modifier|accéder à)|"
            r"consultez|vérifiez|annulez|remboursez|modifiez)\s+"
            r"(?:le statut de )?(?:ma|mon|mes|la|le|les)\s+"
            r"(?:commande|compte|paiement|remboursement|adresse)\b",
            re.IGNORECASE,
        ),
        "Je ne peux pas consulter ni modifier vos commandes, votre compte ou vos paiements. Consultez le courriel "
        "de confirmation ou la page de suivi de la boutique. Pour une modification, contactez son support officiel.",
    ),
)
logger = logging.getLogger(__name__)


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class StreamOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    include_usage: bool = False


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    model: str = Field(min_length=1)
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float | None = Field(default=None, ge=0, le=2)
    max_tokens: int | None = Field(
        default=None, ge=1, validation_alias=AliasChoices("max_tokens", "max_completion_tokens"),
    )
    n: Literal[1] = 1
    stop_token_ids: list[Annotated[int, Field(ge=0)]] | None = None
    stream: bool = False
    stream_options: StreamOptions | None = None
    return_token_ids: bool = False


@dataclass
class LoadedModel:
    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    defaults: dict
    system_prompt: str
    loaded_at: int
    generation_lock: Lock = field(default_factory=Lock)


@asynccontextmanager
async def lifespan(app: FastAPI):
    manifest = await run_in_threadpool(prepare_final_model)
    defaults = manifest["request"]
    system_prompt = next(message["content"] for message in defaults["messages"] if message["role"] == "system")
    model, tokenizer = await run_in_threadpool(
        load_final_model, device=os.environ.get("ECOMMERCE_API_DEVICE", "cpu"),
    )
    app.state.loaded_model = LoadedModel(model, tokenizer, defaults, system_prompt, int(time()))
    try:
        yield
    finally:
        del app.state.loaded_model


app = FastAPI(title="E-Commerce Support AI", lifespan=lifespan)


def _error(message: str, code: str, *, param: str | None = None, kind: str = "invalid_request_error") -> dict:
    return {"error": {"message": message, "type": kind, "param": param, "code": code}}


@app.exception_handler(RequestValidationError)
async def invalid_body(request: Request, error: RequestValidationError) -> JSONResponse:
    issue = error.errors()[0]
    param = ".".join(str(part) for part in issue["loc"] if part != "body") or None
    return JSONResponse(_error(issue["msg"], "invalid_request", param=param), status_code=400)


@app.exception_handler(HTTPException)
async def http_error(request: Request, error: HTTPException) -> JSONResponse:
    return JSONResponse(error.detail, status_code=error.status_code, headers=error.headers)


@app.get("/health")
def health(request: Request) -> dict:
    loaded = request.app.state.loaded_model
    return {"status": "ok", "model": loaded.defaults["model"], "device": str(loaded.model.device)}


@app.get("/v1/models")
def models(request: Request) -> dict:
    loaded = request.app.state.loaded_model
    return {"object": "list", "data": [{
        "id": loaded.defaults["model"], "object": "model", "created": loaded.loaded_at, "owned_by": "local",
    }]}


def _chat_messages(body: ChatRequest, system_prompt: str) -> list[dict[str, str]]:
    messages = body.messages
    if messages[0].role == "system" and messages[0].content == system_prompt:
        messages = messages[1:]
    if not messages or messages[-1].role != "user" or any(
        message.role == "system" or not message.content.strip() for message in messages
    ):
        raise HTTPException(400, _error(
            "Envoyez des messages texte user/assistant, avec une demande user en dernier. "
            "Le seul message system accepté est celui de l’export, en première position.",
            "invalid_messages", param="messages",
        ))
    return [
        {"role": "system", "content": f"{system_prompt}\n\n{CAPABILITY_INSTRUCTIONS}"},
        *(message.model_dump() for message in messages),
    ]


def _usage(prompt_tokens: int, completion_tokens: int) -> dict:
    return {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens}


def _sse(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


def _direct_access_reply(
    instruction: str, tokenizer: PreTrainedTokenizerBase, max_tokens: int, stop_ids: list[int],
) -> ChatGeneration | None:
    reply = next((text for pattern, text in DIRECT_ACCESS_REQUESTS if pattern.search(instruction)), None)
    if reply is None:
        return None
    full = tokenizer.encode(reply, add_special_tokens=False)
    ids = full[:max_tokens]
    for index, token in enumerate(ids):
        if token in stop_ids:
            text = tokenizer.decode(ids[:index], skip_special_tokens=True, clean_up_tokenization_spaces=False)
            return ChatGeneration(text, ids[:index + 1], "stop")
    if len(ids) < len(full):
        text = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return ChatGeneration(text, ids, "length")
    return ChatGeneration(reply, ids, "stop")


def _stream_completion(
    loaded: LoadedModel, body: ChatRequest, inputs: BatchEncoding, metadata: dict,
    prompt_ids: list[int], generation: dict, direct_reply: ChatGeneration | None,
) -> StreamingResponse:
    # La file contient au plus un fragment par token généré et le résultat final.
    loop = asyncio.get_running_loop()
    events: asyncio.Queue[tuple[str, list[int]] | ChatGeneration | None] = asyncio.Queue()
    cancelled = Event()
    stop_ids = generation["stop_token_ids"]

    def emit(event: tuple[str, list[int]] | ChatGeneration | None) -> None:
        if not cancelled.is_set():
            loop.call_soon_threadsafe(events.put_nowait, event)

    class ChatStreamer(TextStreamer):
        token_ids: list[int]

        def put(self, value):
            self.token_ids = [] if self.next_tokens_are_prompt else value.flatten().tolist()
            if self.token_ids and self.token_ids[-1] in stop_ids:
                self.on_finalized_text("")
            else:
                super().put(value)

        def on_finalized_text(self, text: str, stream_end: bool = False) -> None:
            token_ids = self.token_ids if body.return_token_ids and not stream_end else []
            if text or token_ids:
                emit((text, token_ids))

    def run_generation() -> None:
        try:
            streamer = ChatStreamer(
                loaded.tokenizer, skip_prompt=True, skip_special_tokens=True, clean_up_tokenization_spaces=False,
            )
            result = generate_chat(
                loaded.model, loaded.tokenizer, inputs, **generation, streamer=streamer, cancelled=cancelled,
            )
            emit(result)
        except Exception:
            logger.exception("Échec de la génération Transformers en streaming.")
            emit(None)
        finally:
            loaded.generation_lock.release()

    async def frames():
        chunk = {**metadata, "object": "chat.completion.chunk"}
        usage_requested = body.stream_options is not None and body.stream_options.include_usage
        if usage_requested:
            chunk["usage"] = None
        try:
            first = {"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}
            prompt = {"prompt_token_ids": prompt_ids} if body.return_token_ids else {}
            yield _sse({**chunk, **prompt, "choices": [first]})
            while True:
                event = await events.get()
                if event is None:
                    yield _sse(_error("La génération a échoué.", "generation_error", kind="server_error"))
                    return
                if isinstance(event, ChatGeneration):
                    break
                text, token_ids = event
                choice = {"index": 0, "delta": {"content": text} if text else {}, "finish_reason": None}
                if body.return_token_ids:
                    choice["token_ids"] = token_ids
                yield _sse({**chunk, "choices": [choice]})
            yield _sse({**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": event.finish_reason}]})
            if usage_requested:
                yield _sse({**chunk, "choices": [], "usage": _usage(len(prompt_ids), len(event.token_ids))})
            yield "data: [DONE]\n\n"
        finally:
            cancelled.set()

    response = StreamingResponse(
        frames(), media_type="text/event-stream", background=BackgroundTask(cancelled.set),
        headers={"Cache-Control": "no-cache"},
    )
    if direct_reply is None:
        Thread(target=run_generation, name="transformers-chat").start()
    else:
        events.put_nowait((direct_reply.text, direct_reply.token_ids if body.return_token_ids else []))
        events.put_nowait(direct_reply)
    return response


@app.post("/v1/chat/completions", response_model=None)
async def chat_completions(body: ChatRequest, request: Request) -> dict | StreamingResponse:
    loaded = request.app.state.loaded_model
    defaults = loaded.defaults
    if body.model != defaults["model"]:
        raise HTTPException(404, _error("Le modèle demandé n’est pas servi.", "model_not_found", param="model"))
    if body.stream_options is not None and not body.stream:
        raise HTTPException(400, _error("stream_options requiert stream=true.", "invalid_request",
                                        param="stream_options"))
    messages = _chat_messages(body, loaded.system_prompt)
    max_tokens = defaults["max_tokens"] if body.max_tokens is None else body.max_tokens
    if max_tokens > defaults["max_tokens"]:
        raise HTTPException(400, _error(
            f"max_tokens dépasse le maximum configuré de {defaults['max_tokens']}.", "invalid_request",
            param="max_tokens",
        ))
    stop_ids = list(dict.fromkeys([*defaults["stop_token_ids"], *(body.stop_token_ids or [])]))
    if any(token_id >= len(loaded.tokenizer) for token_id in stop_ids):
        raise HTTPException(400, _error("Un identifiant de token est hors vocabulaire.", "invalid_request",
                                        param="stop_token_ids"))

    generation = {"max_tokens": max_tokens, "stop_token_ids": stop_ids,
                  "temperature": defaults["temperature"] if body.temperature is None else body.temperature}
    if not loaded.generation_lock.acquire(blocking=False):
        raise HTTPException(429, _error("Une génération est déjà en cours.", "model_busy", kind="rate_limit_error"),
                            headers={"Retry-After": "1"})
    streaming = False
    try:
        try:
            inputs = await run_in_threadpool(encode_chat, loaded.tokenizer, messages, context_limit=CONTEXT_LIMIT)
        except ValueError as error:
            raise HTTPException(400, _error(str(error), "invalid_messages", param="messages")) from error
        prompt_ids = inputs["input_ids"][0].tolist()
        if len(prompt_ids) + max_tokens > CONTEXT_LIMIT:
            raise HTTPException(400, _error(
                f"Le dialogue et la réponse demandée doivent tenir dans {CONTEXT_LIMIT} tokens.",
                "context_length_exceeded", param="messages",
            ))

        metadata = {"id": f"chatcmpl-{uuid4().hex}", "created": int(time()), "model": defaults["model"]}
        direct_reply = _direct_access_reply(messages[-1]["content"], loaded.tokenizer, max_tokens, stop_ids)
        if body.stream:
            response = _stream_completion(loaded, body, inputs, metadata, prompt_ids, generation, direct_reply)
            streaming = direct_reply is None
            return response
        result = direct_reply
        if result is None:
            result = await run_in_threadpool(generate_chat, loaded.model, loaded.tokenizer, inputs, **generation)
        choice = {"index": 0, "message": {"role": "assistant", "content": result.text},
                  "finish_reason": result.finish_reason}
        response = {**metadata, "object": "chat.completion", "choices": [choice],
                    "usage": _usage(len(prompt_ids), len(result.token_ids))}
        if body.return_token_ids:
            response["prompt_token_ids"] = prompt_ids
            choice["token_ids"] = result.token_ids
        return response
    except HTTPException:
        raise
    except Exception as error:
        logger.exception("Échec de la génération Transformers.")
        raise HTTPException(500, _error("La génération a échoué.", "generation_error",
                                        kind="server_error")) from error
    finally:
        if not streaming:
            loaded.generation_lock.release()
