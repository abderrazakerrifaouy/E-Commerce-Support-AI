"""Chargement de Qwen et génération reproductible des réponses de support."""

import json
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter, sleep
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

if TYPE_CHECKING:
    from peft import PeftModel
    from transformers import BitsAndBytesConfig, PreTrainedModel, PreTrainedTokenizerBase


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


def load_base_model(
    *, quantization_config: "BitsAndBytesConfig | None" = None, device: str | None = None,
) -> tuple["PreTrainedModel", "PreTrainedTokenizerBase"]:
    """Charge le checkpoint et le tokenizer de référence du projet."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16
    if device.startswith("cuda") and not torch.cuda.is_bf16_supported(including_emulation=False):
        dtype = torch.float16

    options = {} if quantization_config is None else {"quantization_config": quantization_config}
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION, token=False)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        dtype=dtype,
        device_map={"": device},
        low_cpu_mem_usage=True,
        use_safetensors=True,
        token=False,
        **options,
    ).eval()
    return model, tokenizer


def load_adapter_model(
    adapter_dir: str | Path,
    *,
    quantization: Mapping[str, str | bool] | None = None,
    device: str | None = None,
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

    base, tokenizer = load_base_model(quantization_config=config, device=device)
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
    for filename, size in manifest["files"].items():
        path = directory / filename
        if not path.is_file() or path.stat().st_size != size:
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


def export_final_model(
    model_dir: str | Path = FINAL_MODEL_DIR, *, lora_dir: str | Path = MODELS_DIR / "lora",
) -> dict:
    """Fusionne le meilleur LoRA en BF16 et vérifie son rechargement avant publication."""
    import gc
    from importlib.metadata import version

    import torch
    from filelock import FileLock
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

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

            reloaded = AutoModelForCausalLM.from_pretrained(
                stage, local_files_only=True, dtype=torch.bfloat16, device_map={"": "cpu"}, use_safetensors=True,
            ).eval()
            saved_tokenizer = AutoTokenizer.from_pretrained(stage, local_files_only=True, fix_mistral_regex=False)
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


def verify_final_vllm(model_dir: str | Path = FINAL_MODEL_DIR) -> dict:
    """Teste le chargement natif vLLM et le chat sur le GPU du serveur cible."""
    import torch

    if sys.platform != "linux" or not torch.cuda.is_available():
        raise RuntimeError("Le test vLLM du projet nécessite Linux et un GPU CUDA.")

    from vllm import LLM, SamplingParams, __version__

    directory = Path(model_dir).resolve()
    manifest = inspect_final_model(directory)
    request = manifest["request"]
    engine = LLM(
        model=str(directory), dtype=manifest["precision"], load_format=manifest["format"],
        max_model_len=manifest["vllm"]["max_model_len"],
    )
    params = SamplingParams(
        temperature=request["temperature"], stop_token_ids=request["stop_token_ids"], max_tokens=16,
    )
    result = engine.chat(request["messages"], sampling_params=params, use_tqdm=False)[0]
    response = result.outputs[0].text.strip()
    if not response or result.prompt_token_ids != manifest["verification"]["prompt_token_ids"]:
        raise RuntimeError("Le test vLLM n’a pas reproduit le prompt ou n’a produit aucun texte.")
    report = {"backend": "vllm", "version": __version__, "gpu": torch.cuda.get_device_name(0), "response": response}
    _write_json(directory / "vllm_smoke.json", report)
    return report


class VLLMClient:
    """Client texte de l’API OpenAI-compatible avec les réglages du modèle final."""

    def __init__(
        self, base_url: str, *, model_dir: str | Path = FINAL_MODEL_DIR,
        model_name: str | None = None, api_key: str | None = None, timeout: float = 120,
    ) -> None:
        url = urlsplit(base_url.rstrip("/"))
        if url.scheme not in {"http", "https"} or not url.hostname or url.query or url.fragment:
            raise ValueError("Indiquez l’URL HTTP du serveur, éventuellement terminée par /v1.")
        if timeout <= 0:
            raise ValueError("Le délai des requêtes doit être positif.")
        self.base_url = url.geturl() if url.path.endswith("/v1") else f"{url.geturl()}/v1"
        self.timeout = timeout
        request = _read_json(Path(model_dir) / "request.json")
        self.model = model_name or request["model"]
        self.system_message = next(message for message in request["messages"] if message["role"] == "system")
        self.max_tokens = request["max_tokens"]
        self.temperature = request["temperature"]
        self.stop_token_ids = request["stop_token_ids"]
        key = os.environ.get("VLLM_API_KEY") if api_key is None else api_key
        self._headers = {"Authorization": f"Bearer {key}"} if key else {}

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

    def measure_chat(self, instruction: str, *, max_tokens: int, started: float | None = None) -> TimedGeneration:
        """Mesure le premier token SSE et lit le total généré dans l’usage de vLLM."""
        import requests

        started = perf_counter() if started is None else started
        payload = self._chat_payload(instruction, max_tokens=max_tokens)
        payload.update(stream=True, stream_options={"include_usage": True}, return_token_ids=True)
        first = usage = prompt_ids = finished = None
        with requests.post(f"{self.base_url}/chat/completions", json=payload, headers=self._headers,
                           timeout=self.timeout, stream=True) as response:
            response.raise_for_status()
            for line in response.iter_lines(chunk_size=None):
                if not line.startswith(b"data:"):
                    continue
                timestamp = perf_counter()
                data = line[5:].strip()
                if data == b"[DONE]":
                    finished = timestamp
                    break
                event = json.loads(data)
                if "error" in event:
                    raise RuntimeError(f"Le flux vLLM a signalé une erreur ({event['error']}).")
                if event.get("prompt_token_ids") is not None:
                    prompt_ids = tuple(event["prompt_token_ids"])
                if first is None and any(choice.get("token_ids") for choice in event.get("choices", [])):
                    first = timestamp
                if event.get("usage") is not None:
                    usage = event["usage"]
        if first is None or usage is None or not prompt_ids or finished is None:
            raise RuntimeError("Flux vLLM incomplet. Le TTFT exige les IDs de tokens et le décompte final.")
        generated = usage["completion_tokens"]
        if not 1 <= generated <= max_tokens or usage["prompt_tokens"] != len(prompt_ids):
            raise RuntimeError("Le décompte de tokens renvoyé par vLLM est incohérent.")
        return TimedGeneration(prompt_ids, generated, first - started, finished - started)


def measure_transformers_batch(
    instructions: Sequence[str], model: "PreTrainedModel", tokenizer: "PreTrainedTokenizerBase",
    *, system_message: Mapping[str, str], stop_tokens: Sequence[int], max_tokens: int,
    started: float | None = None,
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

    options = GenerationConfig(
        max_new_tokens=max_tokens, do_sample=False, use_cache=True, bos_token_id=model.generation_config.bos_token_id,
        eos_token_id=list(stop_tokens), pad_token_id=tokenizer.pad_token_id,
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
        results.append(TimedGeneration(prompt, length, times[0] - started, times[length - 1] - started))
    return results


def vllm_environment() -> dict:
    """Décrit le noyau et la disponibilité du profil CUDA BF16 du projet."""
    from importlib.metadata import PackageNotFoundError, version

    import torch

    try:
        vllm_version = version("vllm")
    except PackageNotFoundError:
        vllm_version = None
    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.is_bf16_supported(including_emulation=False)
    return {
        "python": sys.executable, "plateforme": sys.platform, "vllm": vllm_version, "torch": torch.__version__,
        "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "gpu_memory_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2) if cuda else None,
        "bf16_natif": bf16, "can_serve": sys.platform == "linux" and vllm_version is not None and bf16,
    }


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
    from signal import SIGKILL, SIGTERM

    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, SIGTERM)
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
    except ProcessLookupError:
        process.wait()


def start_vllm_server(
    model_dir: str | Path = FINAL_MODEL_DIR, *, config_path: str | Path = VLLM_CONFIG_PATH,
    log_path: str | Path = VLLM_LOG_PATH, startup_timeout: float = 300,
) -> subprocess.Popen:
    """Démarre vLLM et attend que le modèle soit annoncé par /v1/models."""
    import atexit

    import requests
    from yaml import safe_load

    if not vllm_environment()["can_serve"]:
        raise RuntimeError("Installez le profil vLLM verrouillé sur Linux avec un GPU CUDA compatible BF16.")
    if startup_timeout <= 0:
        raise ValueError("Le délai de démarrage doit être positif.")
    directory = Path(model_dir).resolve()
    inspect_final_model(directory)
    config_path = Path(config_path).resolve()
    config = safe_load(config_path.read_text(encoding="utf-8"))
    base_url = vllm_base_url(config)
    _assert_vllm_port_available(base_url)

    client = VLLMClient(base_url, model_dir=directory, model_name=config["served-model-name"])
    log = Path(log_path).resolve()
    log.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", str(directory), "--config", str(config_path)]
    with log.open("wb") as stream:
        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)

    deadline = monotonic() + startup_timeout
    try:
        while (remaining := deadline - monotonic()) > 0:
            if process.poll() is not None:
                raise RuntimeError(f"vLLM s’est arrêté avec le code {process.returncode}. Journal disponible dans {log}.")
            try:
                loaded = client.models(timeout=min(remaining, 2))
            except (requests.ConnectionError, requests.Timeout):
                pass
            except requests.HTTPError as error:
                if error.response.status_code != 503:
                    raise
            else:
                if client.model not in loaded:
                    raise RuntimeError(f"L’API vLLM annonce {loaded} au lieu du modèle attendu {client.model}.")
                atexit.register(stop_vllm_server, process)
                return process
            sleep(min(1, max(0, deadline - monotonic())))
        raise TimeoutError(f"Le modèle n’est pas prêt dans le délai imparti. Journal disponible dans {log}.")
    except BaseException:
        stop_vllm_server(process)
        raise


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Préparer et interroger le modèle LoRA final")
    parser.add_argument("action", choices=("export-final", "inspect-final", "check-vllm", "chat"))
    parser.add_argument("--model-dir", type=Path, default=FINAL_MODEL_DIR)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--prompt", default=_SMOKE_PROMPT)
    args = parser.parse_args()
    actions = {"export-final": export_final_model, "inspect-final": inspect_final_model, "check-vllm": verify_final_vllm}
    if args.action == "chat":
        result = VLLMClient(args.base_url, model_dir=args.model_dir).chat(args.prompt)
    else:
        result = actions[args.action](args.model_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
