"""Configuration et sauvegarde des adaptateurs LoRA du modèle de support."""

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from filecmp import cmp
from pathlib import Path
from shutil import rmtree
from typing import TYPE_CHECKING, Any
from uuid import uuid4

if TYPE_CHECKING:
    from peft import PeftModel
    from transformers import PreTrainedModel


@dataclass(frozen=True)
class LoRAReport:
    base_parameters: int
    trainable_parameters: int
    total_parameters: int
    targets: dict[str, int]

    @property
    def trainable_percent(self) -> float:
        return 100 * self.trainable_parameters / self.total_parameters


def configure_lora(
    base_model: "PreTrainedModel",
    options: Mapping[str, Any],
    *,
    revision: str | None = None,
) -> tuple["PeftModel", LoRAReport]:
    """Applique LoRA et vérifie le gel du modèle avant tout entraînement."""
    from peft import LoraConfig, TaskType, get_peft_model
    from torch import nn

    if options.get("method", "lora") != "lora":
        raise ValueError("Cette configuration attend la méthode LoRA.")
    targets = options["target_modules"]
    if not isinstance(targets, list) or not targets or any(not isinstance(name, str) or not name for name in targets):
        raise ValueError("target_modules doit contenir les noms des projections linéaires à adapter.")

    config = LoraConfig(
        r=options["r"],
        lora_alpha=options["lora_alpha"],
        lora_dropout=options["lora_dropout"],
        target_modules=targets,
        task_type=TaskType.CAUSAL_LM,
        bias="none",
        init_lora_weights=True,
    )
    matched = {
        name: module for name, module in base_model.named_modules()
        if name.rsplit(".", 1)[-1] in config.target_modules
    }
    counts = Counter(name.rsplit(".", 1)[-1] for name in matched)
    missing = sorted(set(targets) - counts.keys())
    if missing:
        raise ValueError(f"Projections introuvables dans le modèle ({', '.join(missing)}).")
    if any(not isinstance(layer, nn.Linear) for layer in matched.values()):
        raise ValueError("Les projections ciblées doivent être des couches linéaires.")

    base_parameters = tuple(base_model.parameters())
    base_count = sum(parameter.numel() for parameter in base_parameters)
    expected_trainable = config.r * sum(layer.in_features + layer.out_features for layer in matched.values())
    model = get_peft_model(base_model, config, revision=revision)
    trainable_names = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    trainable, total = model.get_nb_trainable_parameters()

    if set(model.base_model.targeted_module_names) != set(matched):
        raise RuntimeError("Les modules adaptés par PEFT diffèrent des projections attendues.")
    if any(parameter.requires_grad for parameter in base_parameters) or any(
        ".lora_A." not in name and ".lora_B." not in name for name in trainable_names
    ):
        raise RuntimeError("Des paramètres hors des adaptateurs LoRA sont entraînables.")
    if trainable != expected_trainable or total != base_count + expected_trainable:
        raise RuntimeError("Le comptage réel des paramètres diffère du calcul par projection.")

    return model, LoRAReport(base_count, trainable, total, dict(counts))


def save_initial_adapter(model: "PeftModel", path: str | Path) -> Path:
    """Publie l’adaptateur PEFT initial et réutilise un export identique."""
    from filelock import FileLock
    from peft import PeftConfig

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    parent = output.parent.resolve()
    with FileLock(str(parent / f".{output.name}.lock"), timeout=0):
        staged = parent / f".lora-initial-{uuid4().hex}"
        staged.mkdir()
        try:
            model.save_pretrained(str(staged), safe_serialization=True, save_embedding_layers=False)
            if output.exists():
                weights = "adapter_model.safetensors"
                if not (output / "adapter_config.json").is_file() or not (output / weights).is_file():
                    raise FileExistsError(f"Le dossier {output} contient déjà un export incomplet.")
                saved = PeftConfig.from_pretrained(str(output))
                expected = PeftConfig.from_pretrained(str(staged))
                if saved.to_dict() != expected.to_dict() or not cmp(staged / weights, output / weights, shallow=False):
                    raise FileExistsError(f"Le dossier {output} contient déjà un autre export.")
            else:
                staged.rename(parent / output.name)
        finally:
            if staged.exists() and staged.resolve().parent == parent:
                rmtree(staged)
    return output
