"""Instantanés locaux, provenance et précision commune du benchmark."""

import json
import os
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path

import torch
from huggingface_hub import snapshot_download, try_to_load_from_cache
from safetensors import safe_open

from src.inference import MODEL_ID, MODEL_REVISION, load_adapter_model, load_base_model, prepare_final_model


MODEL_LABELS = {"baseline": "Baseline", "lora": "LoRA", "qlora": "QLoRA"}
HYBRID_LABELS = {"hybrid_lora": "Baseline → LoRA", "hybrid_qlora": "Baseline → QLoRA"}
_BASE_FILES = ("model.safetensors", "config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json")
_OPTIONAL_TOKENIZER_FILES = ("chat_template.jinja", "merges.txt", "vocab.json", "special_tokens_map.json", "added_tokens.json")


@dataclass(frozen=True)
class Checkpoint:
    name: str
    source: Path
    provenance: dict
    adapter: Path | None = None


def select_hardware(preference: str) -> tuple[torch.device, torch.dtype]:
    if preference == "auto":
        preference = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(preference)
    if device.type not in {"cpu", "cuda"} or (device.type == "cpu" and device.index is not None):
        raise ValueError("DEVICE doit valoir auto, cpu, cuda ou cuda:<index>.")
    if device.type == "cuda":
        index = device.index if device.index is not None else 0
        if not torch.cuda.is_available() or index >= torch.cuda.device_count():
            raise RuntimeError(f"CUDA indisponible pour {device}.")
        device = torch.device("cuda", index)
        with torch.cuda.device(device):
            torch.ones(1, device=device).add_(1).item()
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
        return device, dtype

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    try:
        probe = torch.ones((1, 2, 4, 8), dtype=torch.bfloat16)
        torch.nn.functional.scaled_dot_product_attention(probe, probe, probe)
        return device, torch.bfloat16
    except RuntimeError:
        return device, torch.float32


def base_snapshot(root: Path, *, offline: bool) -> Path:
    project_cache = root / ".cache" / "hub"
    snapshot = project_cache / f"models--{MODEL_ID.replace('/', '--')}" / "snapshots" / MODEL_REVISION
    if not (os.getenv("HF_HOME") or os.getenv("HF_HUB_CACHE")) and all(
        (snapshot / name).is_file() for name in _BASE_FILES
    ):
        return snapshot
    cached = [try_to_load_from_cache(MODEL_ID, name, revision=MODEL_REVISION) for name in _BASE_FILES]
    if all(isinstance(path, str) for path in cached):
        return Path(cached[0]).parent
    return Path(snapshot_download(
        MODEL_ID, revision=MODEL_REVISION, local_files_only=offline, token=False,
        allow_patterns=[*_BASE_FILES, *_OPTIONAL_TOKENIZER_FILES],
    ))


def _hash_files(directory: Path, names) -> dict[str, str]:
    digests = {}
    for name in names:
        with (directory / name).open("rb") as stream:
            digests[name] = file_digest(stream, "sha256").hexdigest()
    return digests


def inspect_qlora(directory: Path) -> dict:
    names = ("adapter_config.json", "adapter_model.safetensors")
    for name in names:
        if not (directory / name).is_file():
            raise FileNotFoundError(f"Adaptateur QLoRA incomplet ({directory / name}).")
    settings = json.loads((directory / names[0]).read_text(encoding="utf-8"))
    if not isinstance(settings, dict) or (
        settings.get("base_model_name_or_path"), settings.get("revision"), settings.get("peft_type"),
        settings.get("task_type"),
    ) != (MODEL_ID, MODEL_REVISION, "LORA", "CAUSAL_LM"):
        raise ValueError("L’adaptateur QLoRA doit cibler exactement la révision Qwen attendue.")
    rank = settings.get("r")
    if type(rank) is not int or rank < 1:
        raise ValueError("Rang QLoRA invalide.")
    with safe_open(directory / names[1], framework="pt", device="cpu") as weights:
        keys = set(weights.keys())
        left = {key for key in keys if key.endswith(".lora_A.weight")}
        expected = left | {key.replace(".lora_A.", ".lora_B.") for key in left}
        if not left or keys != expected:
            raise ValueError("Paires de tenseurs LoRA incomplètes dans les poids QLoRA.")
        for key in sorted(left):
            a = weights.get_tensor(key)
            b = weights.get_tensor(key.replace(".lora_A.", ".lora_B."))
            if (
                a.ndim != 2 or b.ndim != 2 or a.shape[0] != rank or b.shape[1] != rank
                or not a.is_floating_point() or not b.is_floating_point()
                or not bool(torch.isfinite(a).all() & torch.isfinite(b).all())
            ):
                raise ValueError(f"Tenseurs QLoRA invalides ({key}).")
    return {"training": "QLoRA", "rank": rank, "tensor_pairs": len(left), "sha256": _hash_files(directory, names)}


def prepare_checkpoints(root: Path, names: tuple[str, ...], *, offline: bool) -> tuple[Path, list[Checkpoint]]:
    adapter = root / "models" / "qlora" / "best_adapter"
    adapter_provenance = inspect_qlora(adapter) if "qlora" in names else None
    final = root / "models" / "final"
    manifest = prepare_final_model(final) if "lora" in names else None
    snapshot = base_snapshot(root, offline=offline)
    digests = _hash_files(snapshot, [
        name for name in (*_BASE_FILES, *_OPTIONAL_TOKENIZER_FILES)
        if (snapshot / name).is_file()
    ])
    base = {"repository": MODEL_ID, "revision": MODEL_REVISION, "sha256": digests}
    variants = {
        "baseline": Checkpoint("baseline", snapshot, {**base, "training": "base", "inference": "dense"}),
    }
    if adapter_provenance is not None:
        variants["qlora"] = Checkpoint(
            "qlora", snapshot, {**base, "adapter": adapter_provenance, "inference": "dense, fusion PEFT en mémoire"},
            adapter,
        )
    if manifest is not None:
        variants["lora"] = Checkpoint("lora", final, {
            "repository": MODEL_ID, "revision": MODEL_REVISION, "inference": "dense, export final",
            "export": manifest["source"], "tokenizer_sha256": {
                key: value for key, value in digests.items() if key != "model.safetensors"
            },
            "sha256": _hash_files(final, ("model.safetensors", "config.json", "generation_config.json")),
        })
    for name, directory in (("hybrid_lora", root / "models" / "lora" / "best_adapter"), ("hybrid_qlora", adapter)):
        if name in names:
            variants[name] = Checkpoint(name, snapshot, {
                **base, "inference": "base et adaptateur PEFT activé pour la réponse",
                "adapter_sha256": _hash_files(directory, ("adapter_config.json", "adapter_model.safetensors")),
            }, directory)
    return snapshot, [variants[name] for name in names]


def load_checkpoint(checkpoint: Checkpoint, device: torch.device, dtype: torch.dtype):
    settings = {"model_dir": checkpoint.source, "device": str(device), "dtype": dtype}
    if checkpoint.adapter is None:
        return load_base_model(**settings)[0]
    model, _ = load_adapter_model(checkpoint.adapter, **settings)
    if checkpoint.name in HYBRID_LABELS:
        return model.eval()
    return model.merge_and_unload(safe_merge=True).eval()
