"""Chargement de Qwen et génération reproductible des réponses de support."""

import json
import os
import subprocess
import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import file_digest
from ipaddress import ip_address
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter, sleep
from typing import TYPE_CHECKING, Literal
from urllib.parse import urlsplit

if TYPE_CHECKING:
    from threading import Event

    import torch
    from peft import PeftModel
    from transformers import BatchEncoding, BitsAndBytesConfig, PreTrainedModel, PreTrainedTokenizerBase
    from transformers.generation.streamers import BaseStreamer


MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
FINAL_MODEL_DIR = MODELS_DIR / "final"
FINAL_MODEL_NAME = "e-commerce-support"
VLLM_CONFIG_PATH = MODELS_DIR.parent / "configs" / "vllm" / "serve.yaml"
VLLM_LOG_PATH = MODELS_DIR.parent / ".cache" / "vllm" / "server.log"
VLLM_MAX_MODEL_LEN = 2048
_SMOKE_PROMPT = "How can I check the delivery status of my order?"


@dataclass(frozen=True)
class GenerationSettings:
    max_new_tokens: int = 96
    batch_size: int = 1

    def __post_init__(self) -> None:
        if any(type(value) is not int or value < 1 for value in (self.max_new_tokens, self.batch_size)):
            raise ValueError("max_new_tokens et batch_size doivent être des entiers strictement positifs.")


@dataclass(frozen=True)
class GeneratedResponse:
    text: str
    tokens: int
    stopped_on_eos: bool


@dataclass(frozen=True)
class GeneratedBatch:
    responses: list[GeneratedResponse]
    seconds: float


@dataclass(frozen=True)
class TimedGeneration:
    prompt_token_ids: tuple[int, ...]
    generated_tokens: int
    ttft_seconds: float
    latency_seconds: float
    last_token_seconds: float | None = None


@dataclass(frozen=True)
class ChatGeneration:
    text: str
    token_ids: list[int]
    finish_reason: Literal["stop", "length"]


def load_final_model(
    model_dir: str | Path = FINAL_MODEL_DIR, *, device: str = "cpu",
) -> tuple["PreTrainedModel", "PreTrainedTokenizerBase"]:
    """Charge le modèle fusionné et son tokenizer depuis le disque local."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    try:
        target = torch.device(device)
    except RuntimeError as error:
        raise ValueError("Le périphérique doit être cpu, cuda ou cuda:<index>.") from error
    if target.type not in {"cpu", "cuda"} or target.type == "cpu" and target.index is not None:
        raise ValueError("Le périphérique doit être cpu, cuda ou cuda:<index>.")

    dtype = torch.bfloat16
    if target.type == "cuda":
        index = target.index if target.index is not None else 0
        if not torch.cuda.is_available() or index >= torch.cuda.device_count():
            raise RuntimeError(f"CUDA demandé ({target}) mais indisponible dans cet environnement PyTorch.")
        target = torch.device("cuda", index)
        with torch.cuda.device(target):
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                dtype = torch.float16

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, fix_mistral_regex=False)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, local_files_only=True, dtype=dtype, device_map={"": str(target)}, use_safetensors=True,
    ).eval()
    return model, tokenizer


def encode_chat(
    tokenizer: "PreTrainedTokenizerBase", messages: Sequence[Mapping[str, str]], *, context_limit: int,
) -> "BatchEncoding":
    """Encode le dialogue Qwen, avec un token sentinelle pour détecter un contexte trop long."""
    if any(token in message["content"] for message in messages for token in tokenizer.all_special_tokens):
        raise ValueError("Un message contient un token de contrôle du gabarit Qwen.")
    return tokenizer.apply_chat_template(
        list(messages), add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
        truncation=True, max_length=context_limit + 1,
    )


def generate_chat(
    model: "PreTrainedModel", tokenizer: "PreTrainedTokenizerBase", inputs: "BatchEncoding", *,
    max_tokens: int, temperature: float, stop_token_ids: Sequence[int],
    streamer: "BaseStreamer | None" = None, cancelled: "Event | None" = None,
) -> ChatGeneration:
    """Génère la suite d’une conversation déjà tokenisée."""
    import torch
    from transformers import GenerationConfig, StoppingCriteria

    class CancelOnDisconnect(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            return cancelled.is_set()

    prompt_length = inputs["input_ids"].shape[-1]
    options = GenerationConfig(
        max_new_tokens=max_tokens, do_sample=temperature > 0, use_cache=True,
        eos_token_id=list(stop_token_ids), pad_token_id=tokenizer.pad_token_id,
        bos_token_id=model.generation_config.bos_token_id,
        **({"temperature": temperature, "top_k": 0} if temperature > 0 else {}),
    )
    with torch.inference_mode():
        sequences = model.generate(
            **inputs.to(model.device), generation_config=options, streamer=streamer,
            stopping_criteria=[CancelOnDisconnect()] if cancelled is not None else None,
        )
    completion_ids = sequences[0, prompt_length:].tolist()
    stopped = bool(completion_ids) and completion_ids[-1] in stop_token_ids
    visible_ids = completion_ids[:-1] if stopped else completion_ids
    text = tokenizer.decode(visible_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return ChatGeneration(text, completion_ids, "stop" if stopped else "length")


def load_base_model(
    *, quantization_config: "BitsAndBytesConfig | None" = None, device: str | None = None,
    model_dir: str | Path | None = None, dtype: "torch.dtype | None" = None,
) -> tuple["PreTrainedModel", "PreTrainedTokenizerBase"]:
    """Charge le checkpoint de référence ou un instantané local explicite."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    if dtype is None:
        dtype = torch.bfloat16
        if device.startswith("cuda") and not torch.cuda.is_bf16_supported(including_emulation=False):
            dtype = torch.float16

    options = {} if quantization_config is None else {"quantization_config": quantization_config}
    source = MODEL_ID if model_dir is None else model_dir
    source_options = ({"revision": MODEL_REVISION, "token": False} if model_dir is None
                      else {"local_files_only": True})
    tokenizer_options = source_options if model_dir is None else {**source_options, "fix_mistral_regex": False}
    tokenizer = AutoTokenizer.from_pretrained(source, **tokenizer_options)
    model = AutoModelForCausalLM.from_pretrained(
        source,
        dtype=dtype,
        device_map={"": device},
        low_cpu_mem_usage=True,
        use_safetensors=True,
        **source_options,
        **options,
    ).eval()
    return model, tokenizer


def load_adapter_model(
    adapter_dir: str | Path,
    *,
    quantization: Mapping[str, str | bool] | None = None,
    device: str | None = None,
    model_dir: str | Path | None = None,
    dtype: "torch.dtype | None" = None,
) -> tuple["PeftModel", "PreTrainedTokenizerBase"]:
    """Recharge un adaptateur LoRA sur Qwen, éventuellement quantifié en 4 bits."""
    import torch
    from peft import PeftModel

    directory = Path(adapter_dir)
    if not (directory / "adapter_config.json").is_file() or not (directory / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(f"Export PEFT incomplet dans {directory} (configuration et poids requis).")
    metadata = _read_json(directory / "adapter_config.json")
    if (not isinstance(metadata, dict) or metadata.get("peft_type") != "LORA"
            or metadata.get("base_model_name_or_path") not in (None, MODEL_ID)
            or metadata.get("revision") not in (None, MODEL_REVISION)):
        raise ValueError(f"L’adaptateur dans {directory} doit correspondre au LoRA de la révision Qwen attendue.")

    config = None
    if quantization is not None:
        from src.training import build_4bit_config

        requested = quantization["bnb_4bit_compute_dtype"]
        if requested not in {"auto", "bfloat16", "float16"}:
            raise ValueError("bnb_4bit_compute_dtype doit valoir auto, bfloat16 ou float16.")
        on_cuda = torch.cuda.is_available() if device is None else device.startswith("cuda")
        bf16_available = not on_cuda or torch.cuda.is_bf16_supported(including_emulation=False)
        if requested == "bfloat16" and not bf16_available:
            raise ValueError("Ce GPU ne prend pas en charge BF16. Choisissez float16 ou auto pour le calcul 4 bits.")
        compute_dtype = torch.bfloat16 if bf16_available and requested != "float16" else torch.float16
        config = build_4bit_config(quantization, compute_dtype=compute_dtype)

    base, tokenizer = load_base_model(
        quantization_config=config, device=device, model_dir=model_dir, dtype=dtype,
    )
    model = PeftModel.from_pretrained(base, str(directory), is_trainable=False, device_map={"": str(base.device)})
    return model.eval(), tokenizer


def generate_responses(
    instructions: str | Sequence[str],
    model: "PreTrainedModel",
    tokenizer: "PreTrainedTokenizerBase",
    *,
    settings: GenerationSettings = GenerationSettings(),
) -> GeneratedBatch:
    """Génère un lot à partir des demandes seules et mesure le temps de model.generate."""
    import torch
    from transformers import GenerationConfig

    from src.preprocessing import SYSTEM_PROMPT

    batch = [instructions] if isinstance(instructions, str) else list(instructions)
    if not batch:
        return GeneratedBatch([], 0.0)

    conversations = [
        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": instruction}]
        for instruction in batch
    ]
    inputs = tokenizer.apply_chat_template(
        conversations,
        add_generation_prompt=True,
        tokenize=True,
        padding=True,
        return_dict=True,
        return_tensors="pt",
        tokenizer_kwargs={"padding_side": "left", "return_token_type_ids": False},
    ).to(model.device)
    prompt_width = inputs["input_ids"].shape[1]
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
    options = GenerationConfig(
        max_new_tokens=settings.max_new_tokens,
        do_sample=False,
        use_cache=True,
        eos_token_id=eos,
        pad_token_id=tokenizer.pad_token_id,
    )

    if model.device.type == "cuda":
        torch.cuda.synchronize(model.device)
    start = perf_counter()
    with torch.inference_mode():
        generated = model.generate(**inputs, generation_config=options)
    if model.device.type == "cuda":
        torch.cuda.synchronize(model.device)
    elapsed = perf_counter() - start

    responses = []
    for token_ids in generated[:, prompt_width:].tolist():
        end = next((position for position, token_id in enumerate(token_ids) if token_id in eos_ids), None)
        completion = token_ids if end is None else token_ids[:end + 1]
        response = tokenizer.decode(completion, skip_special_tokens=True).strip()
        responses.append(GeneratedResponse(response, len(completion), end is not None))
    return GeneratedBatch(responses, elapsed)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def inspect_final_model(model_dir: str | Path = FINAL_MODEL_DIR) -> dict:
    """Vérifie les fichiers de déploiement et le format des poids sans charger le modèle."""
    from safetensors import safe_open

    directory = Path(model_dir)
    manifest = _read_json(directory / "deployment.json")
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), dict):
        raise ValueError(f"Manifeste de déploiement invalide dans {directory}.")
    required = {"model.safetensors", "config.json", "generation_config.json", "request.json",
                "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"}
    if not required <= manifest["files"].keys():
        raise ValueError(f"Le manifeste de {directory} ne liste pas tous les fichiers requis.")
    source = manifest.get("source")
    if not isinstance(source, dict) or (
        manifest.get("precision"), manifest.get("format"), source.get("base_model"),
        source.get("base_revision"), source.get("variant"),
    ) != ("bfloat16", "safetensors", MODEL_ID, MODEL_REVISION, "lora"):
        raise ValueError("La provenance de l’export ne correspond pas au LoRA Qwen BF16 du projet.")
    for filename, size in manifest["files"].items():
        if "/" in filename or "\\" in filename or filename in {".", ".."} or type(size) is not int or size <= 0:
            raise ValueError(f"Entrée invalide dans le manifeste ({filename}).")
        path = directory / filename
        try:
            actual_size = path.stat().st_size
        except FileNotFoundError:
            raise ValueError(f"Artefact manquant dans {directory} ({filename}).") from None
        if actual_size != size or not path.is_file():
            raise ValueError(f"Artefact manquant ou incomplet dans {directory} ({filename}).")

    config = _read_json(directory / "config.json")
    if config.get("architectures") != ["Qwen2ForCausalLM"] or config.get("quantization_config") is not None:
        raise ValueError("Le déploiement attend une architecture Qwen2ForCausalLM fusionnée et dense.")
    if _read_json(directory / "request.json") != manifest["request"]:
        raise ValueError("La requête de test diffère de celle enregistrée dans le manifeste.")
    with safe_open(directory / "model.safetensors", framework="pt", device="cpu") as weights:
        names = weights.keys()
        if ("model.embed_tokens.weight" not in names or any("lora_" in name for name in names)
                or {weights.get_slice(name).get_dtype() for name in names} != {"BF16"}):
            raise ValueError("Les tenseurs doivent être des poids Qwen fusionnés en BF16.")
    return manifest


def prepare_final_model(model_dir: str | Path = FINAL_MODEL_DIR, *, build_if_missing: bool = False) -> dict:
    """Réutilise un export valide, ou le construit si le répertoire final est absent."""
    directory = Path(model_dir)
    try:
        try:
            directory.stat()
        except FileNotFoundError:
            if build_if_missing:
                return export_final_model(directory)
            raise FileNotFoundError(
                f"Export absent dans {directory}. Transférez-le ou lancez scripts/prepare_final_model.sh."
            ) from None
        return inspect_final_model(directory)
    except PermissionError as error:
        raise PermissionError(
            f"Accès refusé à {error.filename or directory}. Vérifiez les droits de lecture de l’export "
            "et les droits d’écriture de son dossier parent si une fusion est nécessaire."
        ) from error


def export_final_model(
    model_dir: str | Path = FINAL_MODEL_DIR, *, lora_dir: str | Path = MODELS_DIR / "lora",
) -> dict:
    """Fusionne le meilleur LoRA en BF16 et vérifie son rechargement avant publication."""
    import gc
    from importlib.metadata import version

    import torch
    from filelock import FileLock
    from transformers import GenerationConfig

    from src.preprocessing import SYSTEM_PROMPT

    output = Path(model_dir).resolve()
    source = Path(lora_dir)
    state = _read_json(source / "trainer_state.json")
    checkpoint = f"checkpoint-{state['best_global_step']}"
    adapter = source / "best_adapter"
    config = _read_json(adapter / "adapter_config.json")
    if (config.get("base_model_name_or_path"), config.get("revision"), config.get("peft_type")) != (
        MODEL_ID, MODEL_REVISION, "LORA",
    ):
        raise ValueError("Le meilleur adaptateur doit correspondre au LoRA de la révision Qwen évaluée.")
    weights_hash = _sha256(adapter / "adapter_model.safetensors")
    checkpoint_weights = source / checkpoint / "adapter_model.safetensors"
    if checkpoint_weights.is_file() and _sha256(checkpoint_weights) != weights_hash:
        raise ValueError(f"best_adapter diffère du meilleur checkpoint enregistré ({checkpoint}).")
    provenance = {
        "base_model": MODEL_ID, "base_revision": MODEL_REVISION, "variant": "lora",
        "checkpoint": checkpoint, "validation_loss": state["best_metric"],
        "adapter_weights_sha256": weights_hash, "adapter_config_sha256": _sha256(adapter / "adapter_config.json"),
    }
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": _SMOKE_PROMPT}]

    output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output.with_name(f".{output.name}.lock")), timeout=0):
        if output.exists():
            existing = inspect_final_model(output)
            if existing["source"] != provenance or existing["request"]["messages"] != messages:
                raise FileExistsError(f"Un autre export est déjà présent dans {output}.")
            return existing

        with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
            stage = Path(temporary) / "export"
            model, tokenizer = load_adapter_model(adapter, device="cpu")
            inputs = tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
            )
            with torch.inference_mode():
                before = model(**inputs, logits_to_keep=1).logits.float()
            merged = model.merge_and_unload(safe_merge=True).eval()
            with torch.inference_mode():
                after = merged(**inputs, logits_to_keep=1).logits.float()
            if not torch.isfinite(after).all():
                raise RuntimeError("La fusion a produit des logits non finis.")

            eos = merged.generation_config.eos_token_id
            eos_ids = [eos] if isinstance(eos, int) else list(eos)
            merged.generation_config = GenerationConfig(
                bos_token_id=merged.generation_config.bos_token_id, eos_token_id=eos_ids,
                pad_token_id=tokenizer.pad_token_id, max_new_tokens=GenerationSettings.max_new_tokens,
            )
            merged.save_pretrained(stage, safe_serialization=True, max_shard_size="5GB")
            tokenizer.save_pretrained(stage)
            del model, merged
            gc.collect()

            reloaded, saved_tokenizer = load_final_model(stage)
            saved_inputs = saved_tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
            )
            torch.testing.assert_close(saved_inputs["input_ids"], inputs["input_ids"], rtol=0, atol=0)
            if (saved_tokenizer.chat_template != tokenizer.chat_template or
                    saved_tokenizer.backend_tokenizer.to_str() != tokenizer.backend_tokenizer.to_str()):
                raise RuntimeError("Le gabarit ou la tokenisation Qwen a changé pendant l’export.")
            with torch.inference_mode():
                restored = reloaded(**saved_inputs, logits_to_keep=1).logits.float()
            torch.testing.assert_close(restored, after, rtol=0, atol=0)
            response = generate_responses(
                _SMOKE_PROMPT, reloaded, saved_tokenizer, settings=GenerationSettings(max_new_tokens=16),
            ).responses[0].text
            if not response:
                raise RuntimeError("Le modèle fusionné n’a produit aucun texte au test de chargement.")
            request = {
                "model": FINAL_MODEL_NAME, "messages": messages, "temperature": 0.0,
                "max_tokens": GenerationSettings.max_new_tokens, "stop_token_ids": eos_ids,
            }
            _write_json(stage / "request.json", request)
            manifest = {
                "source": provenance, "precision": "bfloat16", "format": "safetensors",
                "request": request, "vllm": {"max_model_len": VLLM_MAX_MODEL_LEN, "runtime_test_required": True},
                "verification": {
                    "backend": "transformers", "version": version("transformers"), "device": "cpu",
                    "max_logit_difference_after_merge": float((before - after).abs().max()),
                    "same_first_token_after_merge": bool(before.argmax() == after.argmax()),
                    "same_logits_after_reload": True, "prompt_token_ids": inputs["input_ids"][0].tolist(),
                    "smoke_response": response,
                },
                "files": {file.name: file.stat().st_size for file in sorted(stage.iterdir()) if file.is_file()},
            }
            _write_json(stage / "deployment.json", manifest)
            inspect_final_model(stage)
            stage.rename(output)
    return manifest


class VLLMClient:
    """Client texte de l’API OpenAI-compatible avec les réglages du modèle final."""

    def __init__(
        self, base_url: str, *, model_dir: str | Path = FINAL_MODEL_DIR,
        model_name: str | None = None, api_key: str | None = None, timeout: float = 120,
        max_tokens: int | None = None, temperature: float | None = None,
    ) -> None:
        url = urlsplit(base_url.rstrip("/"))
        if url.scheme not in {"http", "https"} or not url.hostname or url.query or url.fragment:
            raise ValueError("Indiquez l’URL HTTP du serveur, éventuellement terminée par /v1.")
        if not isfinite(timeout) or timeout <= 0:
            raise ValueError("Le délai des requêtes doit être positif.")
        self.base_url = url.geturl() if url.path.endswith("/v1") else f"{url.geturl()}/v1"
        self.timeout = timeout
        request = _read_json(Path(model_dir) / "request.json")
        self.model = model_name or request["model"]
        self.system_message = next(message for message in request["messages"] if message["role"] == "system")
        self.max_tokens = request["max_tokens"] if max_tokens is None else max_tokens
        self.temperature = request["temperature"] if temperature is None else temperature
        if type(self.max_tokens) is not int or self.max_tokens < 1:
            raise ValueError("max_tokens doit être un entier strictement positif.")
        if type(self.temperature) not in (int, float) or not 0 <= self.temperature <= 2:
            raise ValueError("temperature doit être comprise entre 0 et 2.")
        self.stop_token_ids = request["stop_token_ids"]
        key = os.environ.get("VLLM_API_KEY") if api_key is None else api_key
        self._headers = {"Authorization": f"Bearer {key}"} if key else {}

    @classmethod
    def from_config(cls, config: Mapping, *, model_dir: str | Path = FINAL_MODEL_DIR) -> "VLLMClient":
        return cls(vllm_base_url(config), model_dir=model_dir, model_name=config["served-model-name"],
                   timeout=config["request-timeout"], max_tokens=config["max-tokens"],
                   temperature=config["temperature"])

    def health(self, *, timeout: float | None = None) -> None:
        import requests

        response = requests.get(self.base_url.removesuffix("/v1") + "/health", headers=self._headers,
                                timeout=self.timeout if timeout is None else timeout)
        response.raise_for_status()

    def models(self, *, timeout: float | None = None) -> list[str]:
        import requests

        response = requests.get(f"{self.base_url}/models", headers=self._headers,
                                timeout=self.timeout if timeout is None else timeout)
        response.raise_for_status()
        return [model["id"] for model in response.json()["data"]]

    def chat(
        self, instruction: str, *, history: Sequence[Mapping[str, str]] = (), max_tokens: int | None = None,
    ) -> dict:
        """Envoie un tour de chat et renvoie la réponse JSON, y compris son usage."""
        import requests

        payload = self._chat_payload(instruction, history=history, max_tokens=max_tokens)
        response = requests.post(f"{self.base_url}/chat/completions", json=payload,
                                 headers=self._headers, timeout=self.timeout)
        response.raise_for_status()
        return response.json()

    def stream_chat(self, instruction: str, *, history: Sequence[Mapping[str, str]] = (),
                    max_tokens: int | None = None) -> Iterator[str]:
        """Itère sur les fragments de texte et referme la réponse à la fin du flux."""
        payload = self._chat_payload(instruction, history=history, max_tokens=max_tokens)
        for event in self._stream_events(payload):
            for choice in event.get("choices", []):
                if content := (choice.get("delta") or {}).get("content"):
                    yield content

    def _chat_payload(
        self, instruction: str, *, history: Sequence[Mapping[str, str]] = (), max_tokens: int | None = None,
    ) -> dict:
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("La demande doit contenir du texte.")
        limit = self.max_tokens if max_tokens is None else max_tokens
        if type(limit) is not int or not 1 <= limit <= self.max_tokens:
            raise ValueError(f"max_tokens doit être un entier compris entre 1 et {self.max_tokens}.")
        messages = list(history)
        if any(not isinstance(message, Mapping) or message.get("role") not in ("user", "assistant")
               or not isinstance(message.get("content"), str) for message in messages):
            raise ValueError("L’historique doit contenir des messages texte user ou assistant.")
        return {
            "model": self.model,
            "messages": [self.system_message, *messages, {"role": "user", "content": instruction}],
            "temperature": self.temperature,
            "max_tokens": limit,
            "stop_token_ids": self.stop_token_ids,
            "stream": False,
        }

    def _stream_events(self, payload: dict) -> Iterator[dict]:
        import requests

        with requests.post(f"{self.base_url}/chat/completions", json={**payload, "stream": True}, headers=self._headers,
                           timeout=self.timeout, stream=True) as response:
            response.raise_for_status()
            # urllib3 preserves the server's chunk boundaries with amt=None.
            chunk_size = None if response.raw.chunked else 1
            for line in response.iter_lines(chunk_size=chunk_size):
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    return
                event = json.loads(data)
                if "error" in event:
                    raise RuntimeError(f"Le flux vLLM a signalé une erreur ({event['error']}).")
                yield event
        raise RuntimeError("Flux vLLM incomplet. Le marqueur de fin est absent.")

    def measure_chat(self, instruction: str, *, max_tokens: int, started: float | None = None) -> TimedGeneration:
        """Mesure les événements de tokens SSE et lit le total déclaré par vLLM."""
        started = perf_counter() if started is None else started
        payload = self._chat_payload(instruction, max_tokens=max_tokens)
        payload.update(stream_options={"include_usage": True}, return_token_ids=True)
        first = last = usage = prompt_ids = None
        streamed_tokens = 0
        for event in self._stream_events(payload):
            timestamp = perf_counter()
            if event.get("prompt_token_ids") is not None:
                prompt_ids = tuple(event["prompt_token_ids"])
            count = sum(len(choice.get("token_ids") or []) for choice in event.get("choices", []))
            if count:
                streamed_tokens += count
                first = timestamp if first is None else first
                last = timestamp
            if event.get("usage") is not None:
                usage = event["usage"]
        finished = perf_counter()
        if first is None or usage is None or not prompt_ids:
            raise RuntimeError("Flux vLLM incomplet. Le TTFT exige les IDs de tokens et le décompte final.")
        generated = usage["completion_tokens"]
        if not 1 <= generated <= max_tokens or generated != streamed_tokens or usage["prompt_tokens"] != len(prompt_ids):
            raise RuntimeError("Le décompte de tokens renvoyé par vLLM est incohérent.")
        return TimedGeneration(prompt_ids, generated, first - started, finished - started, last - started)


def measure_transformers_batch(
    instructions: Sequence[str], model: "PreTrainedModel", tokenizer: "PreTrainedTokenizerBase",
    *, system_message: Mapping[str, str], stop_tokens: Sequence[int], max_tokens: int,
    started: float | None = None, temperature: float = 0.0,
) -> list[TimedGeneration]:
    """Mesure un lot fixe via les callbacks de tokens, sans attendre le décodage de mots."""
    import torch
    from transformers import GenerationConfig

    if not instructions:
        return []
    started = perf_counter() if started is None else started
    conversations = [[system_message, {"role": "user", "content": text}] for text in instructions]
    inputs = tokenizer.apply_chat_template(
        conversations, add_generation_prompt=True, tokenize=True, padding=True, return_dict=True,
        return_tensors="pt", tokenizer_kwargs={"padding_side": "left", "return_token_type_ids": False},
    )
    prompt_ids = [tuple(row[mask.bool()].tolist()) for row, mask in zip(
        inputs["input_ids"], inputs["attention_mask"], strict=True,
    )]
    width = inputs["input_ids"].shape[1]
    times = []

    class Clock:
        def put(self, tokens):
            # generate envoie d’abord tout le prompt, puis un vecteur par pas.
            if tokens.ndim == 1:
                times.append(perf_counter())

        def end(self):
            pass

    sampling = {"do_sample": True, "temperature": temperature, "top_k": 0, "top_p": 1.0} if temperature else {}
    options = GenerationConfig(
        max_new_tokens=max_tokens, use_cache=True, bos_token_id=model.generation_config.bos_token_id,
        eos_token_id=list(stop_tokens), pad_token_id=tokenizer.pad_token_id,
        **sampling,
    )
    with torch.inference_mode():
        sequences = model.generate(**inputs.to(model.device), generation_config=options, streamer=Clock())
    if not times:
        raise RuntimeError("Transformers n’a transmis aucun token au chronomètre.")

    results = []
    for prompt, generated in zip(prompt_ids, sequences[:, width:].tolist(), strict=True):
        length = next((i for i, token in enumerate(generated, start=1) if token in stop_tokens), len(generated))
        if not 1 <= length <= min(max_tokens, len(times)):
            raise RuntimeError("Le nombre de tokens Transformers ne correspond pas aux événements du flux.")
        last = times[length - 1] - started
        results.append(TimedGeneration(prompt, length, times[0] - started, last, last))
    return results


def vllm_environment(*, probe: bool = False) -> dict:
    """Décrit le noyau et la disponibilité du profil CUDA BF16 du projet."""
    from importlib import import_module
    from importlib.metadata import PackageNotFoundError, version
    from platform import machine

    import torch

    try:
        vllm_version = version("vllm")
    except PackageNotFoundError:
        vllm_version = None
    cuda = torch.cuda.is_available()
    props = torch.cuda.get_device_properties(0) if cuda else None
    bf16 = cuda and torch.cuda.is_bf16_supported(including_emulation=False)
    platform_supported = sys.platform == "linux" and machine().lower() in {"x86_64", "amd64"}
    free, total = torch.cuda.mem_get_info(0) if cuda else (None, None)
    uuid = getattr(props, "uuid", None)
    if probe and platform_supported and vllm_version and bf16:
        import_module("vllm._C_stable_libtorch")
        tensor = torch.ones((16, 16), dtype=torch.bfloat16, device="cuda:0")
        if (tensor @ tensor)[0, 0].item() != 16:
            raise RuntimeError("Le calcul de contrôle CUDA BF16 a produit un résultat inattendu.")
    return {
        "python": sys.executable, "plateforme": sys.platform, "vllm": vllm_version, "torch": torch.__version__,
        "cuda": torch.version.cuda, "gpu": props.name if props else None,
        "gpu_uuid": str(uuid) if uuid else None,
        "compute_capability": [props.major, props.minor] if props else None,
        "gpu_memory_gib": round(total / 2**30, 2) if total else None,
        "gpu_free_bytes": free, "gpu_total_bytes": total, "visible_devices": torch.cuda.device_count(),
        "bf16_natif": bf16, "can_serve": platform_supported and vllm_version is not None and bf16,
    }


def load_vllm_config(config_path: str | Path = VLLM_CONFIG_PATH) -> dict:
    """Charge les paramètres du moteur et les délais du client du projet."""
    from yaml import safe_load

    defaults = {
        "host": "127.0.0.1", "port": 8000, "served-model-name": FINAL_MODEL_NAME,
        "dtype": "bfloat16", "load-format": "safetensors", "max-model-len": VLLM_MAX_MODEL_LEN,
        "gpu-memory-utilization": 0.80, "max-num-seqs": 8, "max-num-batched-tokens": 4096,
        "enable-prefix-caching": True, "enable-chunked-prefill": True,
        "temperature": 0.0, "max-tokens": 96, "startup-timeout": 300.0, "request-timeout": 120.0,
    }
    values = safe_load(Path(config_path).read_text(encoding="utf-8"))
    if not isinstance(values, dict) or values.keys() - defaults.keys():
        raise ValueError("Configuration vLLM invalide. Utilisez les paramètres de configs/vllm/serve.yaml.")
    config = {**defaults, **values}
    host = config["host"]
    try:
        loopback = isinstance(host, str) and (host == "localhost" or ip_address(host).is_loopback)
    except ValueError:
        loopback = False
    if not loopback:
        raise ValueError("Le serveur vLLM du projet doit écouter sur une adresse loopback.")
    for key in ("port", "max-model-len", "max-num-seqs", "max-num-batched-tokens", "max-tokens"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} doit être un entier strictement positif.")
    if config["port"] > 65535 or config["max-tokens"] >= config["max-model-len"]:
        raise ValueError("Le port doit être valide et max-tokens inférieur à max-model-len.")
    for key, minimum, maximum in (
        ("gpu-memory-utilization", 0, 1), ("temperature", 0, 2),
        ("startup-timeout", 0, float("inf")), ("request-timeout", 0, float("inf")),
    ):
        value = config[key]
        if (type(value) not in (int, float) or not isfinite(value) or not minimum <= value <= maximum
                or value == 0 and key != "temperature"):
            raise ValueError(f"Valeur invalide pour {key}.")
    for key in ("enable-prefix-caching", "enable-chunked-prefill"):
        if type(config[key]) is not bool:
            raise ValueError(f"{key} doit être un booléen.")
    minimum_budget = config["max-num-seqs"] if config["enable-chunked-prefill"] else max(
        config["max-num-seqs"], config["max-model-len"],
    )
    if config["max-num-batched-tokens"] < minimum_budget:
        raise ValueError(f"max-num-batched-tokens doit être au moins égal à {minimum_budget}.")
    if config["dtype"] != "bfloat16" or config["load-format"] != "safetensors":
        raise ValueError("Cet export requiert dtype=bfloat16 et load-format=safetensors.")
    if not isinstance(config["served-model-name"], str) or not config["served-model-name"].strip():
        raise ValueError("served-model-name doit contenir le nom du modèle servi.")
    return config


def vllm_base_url(config: Mapping) -> str:
    host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(config["host"], config["host"])
    hostname = f"[{host}]" if ":" in host else host
    return f"http://{hostname}:{config['port']}/v1"


def _assert_vllm_port_available(base_url: str) -> None:
    import socket

    endpoint = urlsplit(base_url)
    try:
        with socket.create_connection((endpoint.hostname, endpoint.port), timeout=1):
            raise RuntimeError(f"Le port {endpoint.port} est déjà utilisé sur {endpoint.hostname}.")
    except ConnectionRefusedError:
        pass


def stop_vllm_server(process: subprocess.Popen) -> None:
    """Arrête le serveur lancé par ce module et ses processus GPU."""
    import atexit
    from signal import SIGKILL, SIGTERM

    try:
        if process.poll() is not None:
            return
        try:
            os.killpg(process.pid, SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=10)
    finally:
        if callback := getattr(process, "shutdown_callback", None):
            atexit.unregister(callback)


def start_vllm_server(
    model_dir: str | Path = FINAL_MODEL_DIR, *, config_path: str | Path = VLLM_CONFIG_PATH,
    log_path: str | Path = VLLM_LOG_PATH, startup_timeout: float | None = None,
) -> subprocess.Popen:
    """Démarre vLLM et attend que le modèle soit annoncé par /v1/models."""
    import atexit

    import requests
    environment = vllm_environment()
    if not environment["can_serve"]:
        raise RuntimeError("Installez le profil vLLM verrouillé sur Linux avec un GPU CUDA compatible BF16.")
    config = load_vllm_config(config_path)
    startup_timeout = config["startup-timeout"] if startup_timeout is None else startup_timeout
    if not isfinite(startup_timeout) or startup_timeout <= 0:
        raise ValueError("Le délai de démarrage doit être positif.")
    directory = Path(model_dir).resolve()
    manifest = prepare_final_model(directory)
    prompt_width = len(manifest["verification"]["prompt_token_ids"])
    if prompt_width + config["max-tokens"] > config["max-model-len"]:
        raise ValueError("max-model-len ne permet pas de traiter le prompt de vérification avec ce max-tokens.")
    budget = int(environment["gpu_total_bytes"] * config["gpu-memory-utilization"])
    if not manifest["files"]["model.safetensors"] < budget <= environment["gpu_free_bytes"]:
        raise RuntimeError(
            f"Budget vLLM {budget / 2**30:.2f} Gio, VRAM libre {environment['gpu_free_bytes'] / 2**30:.2f} Gio. "
            "Libérez le GPU ou adaptez gpu-memory-utilization, en gardant de la place pour le modèle et le cache KV."
        )
    base_url = vllm_base_url(config)
    _assert_vllm_port_available(base_url)

    client = VLLMClient.from_config(config, model_dir=directory)
    log = Path(log_path).resolve()
    log.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", str(directory),
               "--tokenizer-mode", "hf", "--generation-config", "vllm", "--override-generation-config",
               json.dumps({"temperature": config["temperature"], "max_new_tokens": config["max-tokens"]})]
    for key in ("host", "port", "served-model-name", "dtype", "load-format", "max-model-len",
                "gpu-memory-utilization", "max-num-seqs", "max-num-batched-tokens"):
        command.extend([f"--{key}", str(config[key])])
    for feature in ("prefix-caching", "chunked-prefill"):
        state = "enable" if config[f"enable-{feature}"] else "disable"
        command.append(f"--{state}-{feature}")
    with log.open("ab") as stream:
        process = subprocess.Popen(
            command, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
            env={**os.environ, "VLLM_USE_RUST_FRONTEND": "0"},
        )

    deadline = monotonic() + startup_timeout

    def shutdown() -> None:
        stop_vllm_server(process)

    process.shutdown_callback = shutdown
    try:
        while (remaining := deadline - monotonic()) > 0:
            if process.poll() is not None:
                raise RuntimeError(f"vLLM s’est arrêté avec le code {process.returncode}. Journal disponible dans {log}.")
            try:
                client.health(timeout=min(remaining, 2))
                remaining = deadline - monotonic()
                if remaining <= 0:
                    break
                loaded = client.models(timeout=min(remaining, 2))
            except (requests.ConnectionError, requests.Timeout):
                pass
            except requests.HTTPError as error:
                if error.response.status_code != 503:
                    raise
            else:
                if client.model not in loaded:
                    raise RuntimeError(f"L’API vLLM annonce {loaded} au lieu du modèle attendu {client.model}.")
                atexit.register(shutdown)
                return process
            sleep(min(1, max(0, deadline - monotonic())))
        raise TimeoutError(f"Le modèle n’est pas prêt dans le délai imparti. Journal disponible dans {log}.")
    except BaseException:
        stop_vllm_server(process)
        raise


def answer_text(response: Mapping) -> str:
    text = response["choices"][0]["message"]["content"]
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError("L’API n’a renvoyé aucun texte.")
    return text


def verify_final_vllm(model_dir: str | Path = FINAL_MODEL_DIR, *,
                      config_path: str | Path = VLLM_CONFIG_PATH, log_path: str | Path = VLLM_LOG_PATH,
                      save_report: bool = True) -> dict:
    """Valide un serveur réel, la génération, le streaming et les requêtes concurrentes."""
    from concurrent.futures import ThreadPoolExecutor

    import requests

    config = load_vllm_config(config_path)
    manifest = prepare_final_model(model_dir)
    client = VLLMClient.from_config(config, model_dir=model_dir)
    limit = min(32, client.max_tokens)
    process = start_vllm_server(model_dir, config_path=config_path, log_path=log_path)
    auth_required = bool(os.environ.get("VLLM_API_KEY"))
    try:
        client.health()
        models = client.models()
        if auth_required:
            anonymous = VLLMClient(client.base_url, model_dir=model_dir, api_key="", timeout=client.timeout)
            try:
                anonymous.models()
            except requests.HTTPError as error:
                if error.response.status_code != 401:
                    raise
            else:
                raise RuntimeError("Le serveur a accepté une requête sans clé sur /v1/models.")
        first = answer_text(client.chat(_SMOKE_PROMPT, max_tokens=limit))
        history = [{"role": "user", "content": _SMOKE_PROMPT}, {"role": "assistant", "content": first}]
        followup = "".join(client.stream_chat("Can I check without signing in?", history=history, max_tokens=limit))
        if not followup.strip():
            raise RuntimeError("Le deuxième tour n’a produit aucun texte en streaming.")
        prompt_ids = client.measure_chat(_SMOKE_PROMPT, max_tokens=limit).prompt_token_ids
        if list(prompt_ids) != manifest["verification"]["prompt_token_ids"]:
            raise RuntimeError("Le serveur vLLM ne reproduit pas les tokens du prompt de l’export.")
        prompts = ["Where can I find my invoice?", "How can I return a damaged item?",
                   "Where can I check the status of my refund?", "How do I reset my password?"]
        with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
            answers = list(pool.map(lambda prompt: answer_text(client.chat(prompt, max_tokens=limit)), prompts))
    finally:
        stop_vllm_server(process)
    _assert_vllm_port_available(client.base_url)
    environment = vllm_environment()
    now = datetime.now(timezone.utc)
    report = {
        "backend": "vllm", "version": environment["vllm"], "gpu": environment["gpu"], "models": models,
        "health": "ok", "response": first, "streamed_followup": followup,
        "concurrent_responses": answers, "auth_required": auth_required, "server_stopped": process.poll() is not None,
        "checked_at_utc": now.isoformat(),
    }
    if save_report:
        path = Path(model_dir) / "vllm_smoke.json"
        try:
            output = path.open("x", encoding="utf-8")
        except FileExistsError:
            path = path.with_name(f"vllm_smoke-{now.strftime('%Y%m%dT%H%M%S%fZ')}.json")
            output = path.open("x", encoding="utf-8")
        with output:
            report["report_path"] = str(path)
            json.dump(report, output, ensure_ascii=False, indent=2)
            output.write("\n")
    return report


def main() -> None:
    import argparse
    import signal

    parser = argparse.ArgumentParser(description="Préparer et interroger le modèle LoRA final")
    parser.add_argument("action", choices=("export-final", "inspect-final", "prepare-final", "check-vllm",
                                           "environment", "serve", "chat"))
    parser.add_argument("--model-dir", type=Path, default=FINAL_MODEL_DIR)
    parser.add_argument("--config", type=Path, default=VLLM_CONFIG_PATH)
    parser.add_argument("--log-path", type=Path, default=VLLM_LOG_PATH)
    parser.add_argument("--base-url")
    parser.add_argument("--prompt", default=_SMOKE_PROMPT)
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--save-smoke-report", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    def interrupt(*_) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    try:
        if args.action == "serve":
            config = load_vllm_config(args.config)
            process = start_vllm_server(args.model_dir, config_path=args.config, log_path=args.log_path)
            try:
                print(f"API disponible sur {vllm_base_url(config)}. Journal {args.log_path}", flush=True)
                if exit_code := process.wait():
                    raise RuntimeError(f"vLLM a quitté avec le code {exit_code}. Consultez {args.log_path}.")
            finally:
                stop_vllm_server(process)
            return
        actions = {
            "export-final": lambda: export_final_model(args.model_dir),
            "inspect-final": lambda: prepare_final_model(args.model_dir),
            "prepare-final": lambda: prepare_final_model(args.model_dir, build_if_missing=True),
            "check-vllm": lambda: verify_final_vllm(args.model_dir, config_path=args.config, log_path=args.log_path,
                                                   save_report=args.save_smoke_report),
            "environment": lambda: vllm_environment(probe=True),
        }
        if args.action == "chat":
            client = (VLLMClient(args.base_url, model_dir=args.model_dir) if args.base_url
                      else VLLMClient.from_config(load_vllm_config(args.config), model_dir=args.model_dir))
            if args.stream:
                for fragment in client.stream_chat(args.prompt):
                    print(fragment, end="", flush=True)
                print()
                return
            result = client.chat(args.prompt)
        else:
            result = actions[args.action]()
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if args.action == "environment" and not result["can_serve"]:
            parser.exit(1, "L’environnement ne peut pas servir le profil vLLM BF16.\n")
    except KeyboardInterrupt:
        return
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
