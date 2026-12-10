"""Chargement de Qwen et génération reproductible des réponses de support."""

from collections.abc import Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING

from src.preprocessing import SYSTEM_PROMPT

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerBase


MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"


@dataclass(frozen=True)
class GenerationSettings:
    max_new_tokens: int = 96
    batch_size: int = 1

    def __post_init__(self) -> None:
        if self.max_new_tokens < 1 or self.batch_size < 1:
            raise ValueError("max_new_tokens et batch_size doivent être strictement positifs.")


@dataclass(frozen=True)
class GeneratedResponse:
    text: str
    tokens: int
    stopped_on_eos: bool


@dataclass(frozen=True)
class GeneratedBatch:
    responses: list[GeneratedResponse]
    seconds: float


def load_base_model() -> tuple["PreTrainedModel", "PreTrainedTokenizerBase"]:
    """Charge le checkpoint et le tokenizer de référence du projet."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16
    if device.startswith("cuda") and not torch.cuda.is_bf16_supported(including_emulation=False):
        dtype = torch.float16

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION, token=False)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        dtype=dtype,
        device_map={"": device},
        low_cpu_mem_usage=True,
        use_safetensors=True,
        token=False,
    ).eval()
    return model, tokenizer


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
        tokenizer_kwargs={"padding_side": "left"},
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
