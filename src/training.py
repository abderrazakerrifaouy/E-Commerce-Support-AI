"""Quantification, adaptation LoRA et entraînement du modèle de support."""

import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from filecmp import cmp
from math import prod
from pathlib import Path
from shutil import rmtree
from time import perf_counter
from typing import TYPE_CHECKING, Any
from uuid import uuid4

if TYPE_CHECKING:
    import torch
    from datasets import Dataset, DatasetDict
    from peft import PeftModel
    from transformers import BitsAndBytesConfig, PreTrainedModel, PreTrainedTokenizerBase
    from trl import SFTTrainer

    from src.inference import GenerationSettings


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
    """Applique les adaptateurs LoRA à une base dense ou quantifiée."""
    from peft import LoraConfig, TaskType, get_peft_model
    from torch import nn

    method = options.get("method", "lora")
    quantized = getattr(base_model, "is_loaded_in_4bit", False)
    if method not in {"lora", "qlora"}:
        raise ValueError("La méthode PEFT doit valoir lora ou qlora.")
    if method == "qlora" and not quantized:
        raise ValueError("La méthode QLoRA attend une base chargée en 4 bits.")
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
    if quantized:
        from bitsandbytes.nn import Params4bit

        # Les formes de quantification donnent le nombre de poids avant leur empaquetage.
        base_count = sum(
            prod(parameter.quant_state.shape) if isinstance(parameter, Params4bit) else parameter.numel()
            for parameter in base_parameters
        )
    else:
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
    if trainable != expected_trainable or (not quantized and total != base_count + expected_trainable):
        raise RuntimeError("Le comptage réel des paramètres diffère du calcul par projection.")

    return model, LoRAReport(base_count, trainable, base_count + trainable, dict(counts))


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


def build_4bit_config(options: Mapping[str, Any], *, compute_dtype: "torch.dtype") -> "BitsAndBytesConfig":
    """Configure le stockage 4 bits et la précision de calcul de BitsAndBytes."""
    from transformers import BitsAndBytesConfig

    if options["backend"] != "bitsandbytes" or options["load_in_4bit"] is not True:
        raise ValueError("La configuration QLoRA doit sélectionner BitsAndBytes en 4 bits.")
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=options["bnb_4bit_quant_type"],
        bnb_4bit_use_double_quant=options["bnb_4bit_use_double_quant"],
        bnb_4bit_compute_dtype=compute_dtype,
    )


def prepare_4bit_training(
    model: "PreTrainedModel",
    *,
    gradient_checkpointing: bool = True,
) -> "PreTrainedModel":
    """Gèle le modèle quantifié et prépare ses couches pour les adaptateurs PEFT."""
    from peft import prepare_model_for_kbit_training

    if not getattr(model, "is_loaded_in_4bit", False):
        raise ValueError("Charger le modèle avec la quantification BitsAndBytes 4 bits avant de le préparer.")
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=gradient_checkpointing,
        activation_checkpointing_kwargs={"use_reentrant": False},
    )
    model.config.use_cache = False
    return model


def _select_attention_implementation(torch: Any, device: "torch.device") -> str:
    """Active Flash Attention seulement après vérification d’un kernel sur ce GPU."""
    if torch.cuda.get_device_capability(device) < (8, 0):
        return "sdpa"
    from transformers.utils import is_flash_attn_2_available

    if not is_flash_attn_2_available():
        return "sdpa"
    try:
        from flash_attn import flash_attn_func, flash_attn_varlen_func
    except (ImportError, OSError) as error:
        print(f"Flash Attention 2 indisponible · SDPA · {error}", flush=True)
        return "sdpa"

    probe = torch.zeros((1, 128, 1, 128), device=device, dtype=torch.bfloat16, requires_grad=True)
    flattened = probe.squeeze(0).contiguous()
    cumulative_lengths = torch.tensor([0, 128], device=device, dtype=torch.int32)
    try:
        with torch.enable_grad():
            dense = flash_attn_func(probe, probe, probe, causal=True)
            packed = flash_attn_varlen_func(
                flattened, flattened, flattened,
                cumulative_lengths, cumulative_lengths, 128, 128, causal=True,
            )
            (dense.sum() + packed.sum()).backward()
        torch.cuda.synchronize(device)
    except torch.cuda.OutOfMemoryError:
        raise
    except RuntimeError as error:
        message = str(error).lower()
        if any(term in message for term in (
            "no kernel image", "invalid device function", "unsupported", "not supported",
            "not implemented for", "no available kernel",
        )):
            print(f"Flash Attention 2 incompatible · SDPA · {error}", flush=True)
            return "sdpa"
        raise
    return "flash_attention_2"


def load_qlora_base(
    options: Mapping[str, Any],
    *,
    gradient_checkpointing: bool = True,
    measure_memory: bool = True,
    attention_implementation: str | None = None,
) -> tuple["PreTrainedModel", "PreTrainedTokenizerBase", list[dict[str, Any]]]:
    """Mesure les chargements CUDA successifs et renvoie la base quantifiée préparée."""
    from gc import collect

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from src.inference import MODEL_ID, MODEL_REVISION

    if not torch.cuda.is_available():
        raise RuntimeError("Sélectionner le noyau du profil GPU avec CUDA pour la mesure QLoRA.")
    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device) < (6, 0):
        raise RuntimeError("La quantification 4 bits BitsAndBytes requiert une capacité CUDA d’au moins 6.0.")

    requested_dtype = options["bnb_4bit_compute_dtype"]
    if requested_dtype not in {"auto", "bfloat16", "float16"}:
        raise ValueError("bnb_4bit_compute_dtype doit valoir auto, bfloat16 ou float16.")
    bf16_available = torch.cuda.is_bf16_supported(including_emulation=False)
    if requested_dtype == "bfloat16" and not bf16_available:
        raise RuntimeError("Ce GPU requiert float16 ou auto pour le calcul QLoRA.")
    compute_dtype = torch.bfloat16 if bf16_available and requested_dtype != "float16" else torch.float16
    quantization = build_4bit_config(options, compute_dtype=compute_dtype)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION, token=False)
    attention_implementation = attention_implementation or _select_attention_implementation(torch, device)

    load_options = {
        "revision": MODEL_REVISION,
        "dtype": compute_dtype,
        "attn_implementation": attention_implementation,
        "device_map": {"": str(device)},
        "low_cpu_mem_usage": True,
        "use_safetensors": True,
        "token": False,
    }

    def start_measurement() -> int:
        collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        return torch.cuda.memory_allocated(device)

    def measure(stage: str, model: "PreTrainedModel", initial: int) -> dict[str, Any]:
        torch.cuda.synchronize(device)
        return {
            "stage": stage,
            "parameters_and_buffers_bytes": model.get_memory_footprint(),
            "allocated_bytes": torch.cuda.memory_allocated(device) - initial,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) - initial,
        }

    measurements = []
    initial = None
    if measure_memory:
        initial = start_measurement()
        reference = AutoModelForCausalLM.from_pretrained(MODEL_ID, **load_options)
        reference_name = "BF16" if compute_dtype == torch.bfloat16 else "FP16"
        measurements.append(measure(reference_name, reference, initial))
        del reference
        initial = start_measurement()
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=quantization, **load_options)
    quantization_name = quantization.bnb_4bit_quant_type.upper()
    if initial is not None:
        measurements.append(measure(quantization_name, model, initial))
    model = prepare_4bit_training(model, gradient_checkpointing=gradient_checkpointing)
    if initial is not None:
        measurements.append(measure(f"{quantization_name} préparé pour PEFT", model, initial))
    return model, tokenizer, measurements


def load_training_splits(
    tokenizer: "PreTrainedTokenizerBase",
    *,
    dataset_id: str,
    seed: int,
    path: str | Path | None = None,
) -> "DatasetDict":
    """Recharge le corpus local ou reconstruit les mêmes partitions après un clone."""
    from src import preprocessing

    output = path if path is not None else preprocessing.PREPARED_DATASET_DIR
    try:
        return preprocessing.load_prepared_dataset(output)
    except FileNotFoundError:
        print("Préparation des partitions Bitext pour ce clone.", flush=True)

    from datasets import Dataset, load_dataset

    raw = load_dataset(dataset_id, revision="430d1a89bd93bd1fa23c16f29dd53e73f0087443", split="train", token=False)
    cleaned, _ = preprocessing.clean_dataset(raw.to_pandas())
    conversations = [
        preprocessing.build_conversation(instruction, response)
        for instruction, response in cleaned[["instruction", "response"]].itertuples(index=False, name=None)
    ]
    formatted = cleaned.assign(
        messages=conversations,
        text=preprocessing.render_conversations(conversations, tokenizer),
    )

    def tokenize_batch(batch):
        return preprocessing.tokenize_conversations(batch["text"], tokenizer)

    tokenized = Dataset.from_pandas(formatted, preserve_index=False).map(
        tokenize_batch, batched=True, batch_size=256, desc="Tokenization des conversations Bitext",
    )
    splits = preprocessing.split_dataset(tokenized, seed=seed)
    saved = preprocessing.save_prepared_dataset(splits, output)
    return preprocessing.load_prepared_dataset(saved)


def prepare_sft_dataset(
    dataset: "Dataset",
    tokenizer: "PreTrainedTokenizerBase",
    *,
    max_length: int,
) -> "Dataset":
    """Prépare des labels supervisant la réponse Qwen et son token de fin."""
    from datasets import Features, Sequence, Value

    if len(dataset) == 0 or max_length < 1:
        raise ValueError("Le split doit être non vide et max_length doit être positif.")
    if "labels" in dataset.column_names:
        if "input_ids" not in dataset.column_names:
            raise ValueError("Un split SFT déjà préparé doit contenir input_ids et labels.")
        prepared = dataset.with_format(None).select_columns(["input_ids", "labels"])
        for index, (ids, labels) in enumerate(zip(prepared["input_ids"], prepared["labels"], strict=True)):
            if not isinstance(ids, list) or not isinstance(labels, list):
                raise ValueError(f"Séquences input_ids ou labels invalides à la ligne {index} du split SFT.")
            if len(ids) > max_length:
                raise ValueError(f"Ligne {index} du split SFT au-delà de max_length={max_length}.")
            if len(ids) != len(labels) or not any(label != -100 for label in labels[1:]):
                raise ValueError(f"Labels SFT invalides à la ligne {index} (longueur ou supervision causale).")
        return prepared
    if tokenizer.eos_token_id is None:
        raise ValueError("Le tokenizer doit définir le token de fin de réponse.")

    columns = ["messages", "input_ids", "attention_mask"]
    missing = set(columns) - set(dataset.column_names)
    if missing:
        raise ValueError(f"Colonnes SFT manquantes ({', '.join(sorted(missing))}).")
    dataset = dataset.with_format(None).select_columns(columns)
    # Le template Qwen ferme la réponse avec <|im_end|> suivi d'un saut de ligne.
    newline_ids = tokenizer("\n", add_special_tokens=False)["input_ids"]
    footer = [tokenizer.eos_token_id, *newline_ids]

    def add_labels(batch, indices):
        for messages, row in zip(batch["messages"], indices, strict=True):
            if [message["role"] for message in messages] != ["system", "user", "assistant"]:
                raise ValueError(f"Conversation Qwen invalide à la ligne {row}.")
        prompts = tokenizer.apply_chat_template(
            [messages[:-1] for messages in batch["messages"]],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=False,
        )
        labels = []
        for ids, attention, prompt, row in zip(
            batch["input_ids"], batch["attention_mask"], prompts, indices, strict=True
        ):
            if len(ids) > max_length:
                raise ValueError(f"Ligne {row} de {len(ids)} tokens au-delà de max_length={max_length}.")
            if len(attention) != len(ids) or any(value != 1 for value in attention):
                raise ValueError(f"La conversation à la ligne {row} doit être sans padding.")
            start = len(prompt)
            end = len(ids) - len(newline_ids)
            if ids[:start] != prompt or ids[end - 1:] != footer or end <= start + 1:
                raise ValueError(f"La réponse Qwen à la ligne {row} ne correspond pas aux tokens préparés.")
            labels.append([-100] * start + ids[start:end] + [-100] * (len(ids) - end))
        return {"labels": labels}

    return dataset.map(
        add_labels,
        batched=True,
        batch_size=512,
        with_indices=True,
        remove_columns=["messages", "attention_mask"],
        features=Features({"input_ids": dataset.features["input_ids"], "labels": Sequence(Value("int32"))}),
        keep_in_memory=True,
        desc="Préparation des labels SFT",
    )


def _resolve_qlora_loss(model: "PreTrainedModel", requested: str) -> str:
    """Vérifie que l’intégration Qwen2 expose les options de loss fusionnée."""
    from inspect import signature
    from sys import platform

    if requested not in {"auto", "liger", "torch"}:
        raise ValueError("loss_backend doit valoir auto, liger ou torch.")
    if requested == "torch":
        return "torch"

    if platform == "linux" and model.device.type == "cuda" and model.config.model_type == "qwen2":
        import torch

        if torch.cuda.get_device_capability(model.device) >= (8, 0):
            try:
                from liger_kernel.transformers.model.qwen2 import lce_forward
                from liger_kernel.transformers.model.loss_utils import LigerForCausalLMLoss
            except (ImportError, OSError) as error:
                print(f"Liger indisponible · {error}", flush=True)
            else:
                if ("skip_logits" in signature(lce_forward).parameters
                        and "return_token_accuracy" in signature(LigerForCausalLMLoss).parameters):
                    return "liger"
    if requested == "liger":
        raise RuntimeError("La loss fusionnée de Liger n’est pas disponible pour ce modèle et ce noyau.")
    return "torch"


def _prediction_loss(trainer, model, inputs, return_outputs=False, num_items_in_batch=None):
    """Calcule la NLL Hugging Face sans l’entropie ni la copie des logits de TRL."""
    import torch
    from transformers import Trainer

    model_inputs = inputs | {"use_cache": False}
    if trainer.args.use_liger_kernel:
        model_inputs.update(skip_logits=True, return_token_accuracy=True)
    loss, outputs = Trainer.compute_loss(
        trainer, model, model_inputs, return_outputs=True, num_items_in_batch=num_items_in_batch,
    )
    with torch.no_grad():
        labels = inputs["labels"][..., 1:]
        supervised = labels.ne(-100)
        token_count = supervised.sum()
        if trainer.args.use_liger_kernel:
            if outputs.logits is not None or outputs.token_accuracy is None:
                raise RuntimeError("Liger doit fournir la loss et la précision sans logits.")
            accuracy = outputs.token_accuracy
        else:
            # Réduire le vocabulaire avant de décaler la séquence.
            predictions = outputs.logits.argmax(dim=-1)[..., :-1]
            accuracy = ((predictions == labels) & supervised).sum() / token_count.clamp_min(1)
        mode = "train" if model.training else "eval"
        totals = getattr(trainer, "_validation_totals", None)
        if totals is not None and mode == "eval":
            totals.add_(torch.stack((loss.detach() * token_count, accuracy * token_count, token_count)))
        elif hasattr(trainer, "_metrics"):
            trainer._metrics[mode]["mean_token_accuracy"].append(accuracy.item())
    # En validation, Trainer ne reçoit que la loss scalaire.
    return (loss, {"loss": loss}) if return_outputs else loss


def build_sft_trainer(
    model: "PeftModel",
    tokenizer: "PreTrainedTokenizerBase",
    train_dataset: "Dataset",
    validation_dataset: "Dataset",
    *,
    options: Mapping[str, Any],
    seed: int,
    enable_early_stopping: bool = True,
) -> "SFTTrainer":
    """Configure TRL pour entraîner l’adaptateur sur les réponses Bitext."""
    from inspect import signature

    import torch
    from transformers import DataCollatorForSeq2Seq, EarlyStoppingCallback
    from trl import SFTConfig, SFTTrainer

    settings = {"report_to": "none", **options}
    early_stopping = settings.pop("early_stopping", None)
    if enable_early_stopping and early_stopping and settings.get("eval_strategy") not in {"steps", "epoch"}:
        raise ValueError("L’arrêt anticipé requiert eval_strategy: steps ou epoch.")
    # Les séquences pré-tokenisées sont contrôlées avant leur passage à TRL.
    max_length = settings.pop("max_length", 1024)
    optim = settings.pop("optim", "adamw_torch_fused")
    pad_to_multiple_of = settings.pop("pad_to_multiple_of", 8)
    accelerator_config = settings.pop("accelerator_config", {"non_blocking": True})
    device = model.device.type
    base_model = model.get_base_model()
    quantized = getattr(base_model, "is_loaded_in_4bit", False)
    requested_loss = settings.pop("loss_backend", "auto")
    optimize_loss = quantized and getattr(base_model.config, "model_type", None) == "qwen2"
    loss_backend = _resolve_qlora_loss(base_model, requested_loss) if optimize_loss else "torch"
    if optimize_loss:
        settings.update(prediction_loss_only=True, use_liger_kernel=loss_backend == "liger")
        if loss_backend == "liger":
            # Seule la tête de loss est patchée. Le corps Qwen2 et les projections PEFT sont conservés.
            settings["liger_kernel_config"] = {
                "rope": False, "rms_norm": False, "swiglu": False,
                "cross_entropy": False, "fused_linear_cross_entropy": True,
            }
    quantization = getattr(base_model.config, "quantization_config", None)
    compute_dtype = getattr(quantization, "bnb_4bit_compute_dtype", model.dtype)
    if getattr(base_model, "hf_device_map", None) == {"": "cpu"} and not hasattr(base_model, "_hf_hook"):
        # Une carte CPU simple est redondante et déclenche une redistribution PEFT à la restauration.
        del base_model.hf_device_map
    if not settings.get("gradient_checkpointing", False) and getattr(base_model, "is_gradient_checkpointing", False):
        base_model.gradient_checkpointing_disable()

    args = SFTConfig(**(settings | {
        "seed": seed,
        "data_seed": seed,
        "use_cpu": device == "cpu",
        "bf16": device == "cuda" and compute_dtype == torch.bfloat16,
        "fp16": device == "cuda" and compute_dtype == torch.float16,
        "accelerator_config": accelerator_config,
        "optim": optim,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "label_names": ["labels"],
        "dataset_kwargs": {"skip_prepare_dataset": True},
        "restore_callback_states_from_checkpoint": True,
        "include_num_input_tokens_seen": "non_padding",
    }))
    tokenizer_arg = "processing_class" if "processing_class" in signature(SFTTrainer).parameters else "tokenizer"

    class MeteredSFTTrainer(SFTTrainer):
        samples_seen = 0
        _validation_totals = None

        def get_batch_samples(self, epoch_iterator, num_batches, device):
            batches, items = super().get_batch_samples(epoch_iterator, num_batches, device)
            self.samples_seen += sum(batch["input_ids"].shape[0] for batch in batches)
            return batches, items

        def _get_eval_sampler(self, eval_dataset):
            if not optimize_loss or not self.args.group_by_length:
                return super()._get_eval_sampler(eval_dataset)
            lengths = list(map(len, eval_dataset["input_ids"]))
            return sorted(range(len(lengths)), key=lengths.__getitem__)

        def evaluation_loop(self, *args, metric_key_prefix="eval", **kwargs):
            if not optimize_loss or self.args.world_size != 1 or self.args.n_gpu > 1:
                return super().evaluation_loop(*args, metric_key_prefix=metric_key_prefix, **kwargs)
            # Les lots de validation n’ont pas tous le même nombre de labels supervisés.
            self._validation_totals = torch.zeros(3, dtype=torch.float64, device=self.args.device)
            try:
                output = super().evaluation_loop(*args, metric_key_prefix=metric_key_prefix, **kwargs)
                loss_sum, correct, count = self._validation_totals.tolist()
                if count:
                    output.metrics[f"{metric_key_prefix}_loss"] = loss_sum / count
                    output.metrics[f"{metric_key_prefix}_mean_token_accuracy"] = correct / count
                    if hasattr(self, "_metrics"):
                        self._metrics["eval"].pop("mean_token_accuracy", None)
                return output
            finally:
                self._validation_totals = None

    if optimize_loss:
        MeteredSFTTrainer.compute_loss = _prediction_loss

    # TRL peut convertir les adaptateurs quantifiés en BF16 dès la construction du trainer.
    # Rétablir leur stockage PEFT avant la création de l’optimiseur.
    adapter_weights = [(param, param.detach()) for param in model.parameters() if param.requires_grad] if quantized else []
    trainer = MeteredSFTTrainer(
        model=model,
        args=args,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer, label_pad_token_id=-100, pad_to_multiple_of=pad_to_multiple_of,
        ),
        train_dataset=prepare_sft_dataset(train_dataset, tokenizer, max_length=max_length),
        eval_dataset=prepare_sft_dataset(validation_dataset, tokenizer, max_length=max_length),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=early_stopping["patience"])]
        if enable_early_stopping and early_stopping else [],
        **{tokenizer_arg: tokenizer},
    )
    for parameter, weights in adapter_weights:
        parameter.data = weights
    trainer.loss_backend = loss_backend
    return trainer


def _gpu_telemetry(device: "torch.device") -> dict[str, float | None]:
    import csv
    import os
    import subprocess

    import torch

    index = device.index or 0
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    identifier = getattr(torch.cuda.get_device_properties(device), "uuid", None)
    if identifier is None:
        identifier = visible[index] if index < len(visible) and visible[index] else index
    command = [
        "nvidia-smi",
        f"--id={identifier}",
        "--query-gpu=utilization.gpu,memory.used,memory.free,temperature.gpu,power.draw",
        "--format=csv,noheader,nounits",
    ]
    try:
        output = subprocess.run(command, check=True, capture_output=True, text=True, timeout=3).stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return {}
    values = next(csv.reader([output]))
    fields = ("utilization_percent", "memory_used_mib", "memory_free_mib", "temperature_c", "power_w")
    return {
        field: None if value.strip(" []").casefold() in {"n/a", "not supported"} else float(value.strip())
        for field, value in zip(fields, values, strict=True)
    }


def _resource_snapshot(model: "PeftModel") -> dict[str, Any]:
    import psutil
    import torch

    device = model.device
    snapshot = {
        "device": str(device),
        "process_ram_bytes": psutil.Process().memory_info().rss,
        "available_ram_bytes": psutil.virtual_memory().available,
        "cuda": None,
    }
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        snapshot["cuda"] = {
            "name": torch.cuda.get_device_name(device),
            "free_bytes": free,
            "total_bytes": total,
            "allocated_bytes": torch.cuda.memory_allocated(device),
            "reserved_bytes": torch.cuda.memory_reserved(device),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        }
    return snapshot


def _epoch_losses(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    last_eval_step = last_train_step = 0
    loss_sum = 0.0
    for log in history:
        step = log["step"]
        if "loss" in log and step > last_train_step:
            loss_sum += log["loss"] * (step - max(last_train_step, last_eval_step))
            last_train_step = step
        if "eval_loss" in log and step > last_eval_step:
            train_loss = loss_sum / (step - last_eval_step) if last_train_step == step else None
            rows.append({"epoch": log["epoch"], "step": step, "train_loss": train_loss, "eval_loss": log["eval_loss"]})
            last_eval_step, loss_sum = step, 0.0
    return rows


def _training_monitor(trainer: "SFTTrainer", progress: Path | None = None):
    import torch
    from transformers import TrainerCallback

    device = trainer.model.device

    class Monitor(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            self.start_step = state.global_step
            self.started = perf_counter()
            self.previous = (state.global_step, state.num_input_tokens_seen, trainer.samples_seen, self.started)
            self.rates: dict[str, float] = {}

        def on_epoch_end(self, args, state, control, **kwargs):
            control.should_log = True

        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs:
                return
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            now = perf_counter()
            step, tokens, samples, last_time = self.previous
            if state.global_step > step:
                seconds = now - last_time
                seconds_per_step = seconds / (state.global_step - step)
                self.rates = {
                    "tokens_per_second": (state.num_input_tokens_seen - tokens) / seconds,
                    "samples_per_second": (trainer.samples_seen - samples) / seconds,
                    "seconds_per_step": seconds_per_step,
                    "estimated_remaining_seconds": (state.max_steps - state.global_step) * seconds_per_step,
                }
                self.previous = (state.global_step, state.num_input_tokens_seen, trainer.samples_seen, now)

            resources = _resource_snapshot(trainer.model)
            gpu = _gpu_telemetry(device) if device.type == "cuda" else {}
            batch = args.per_device_train_batch_size
            if progress is not None:
                record = {
                    "step": state.global_step, "resume_step": self.start_step,
                    "elapsed_seconds": now - self.started, "metrics": logs,
                    "batch_size": batch, "gradient_accumulation_steps": args.gradient_accumulation_steps,
                    "resources": resources, "gpu": gpu, "performance": self.rates,
                }
                with progress.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            status = [f"[{state.global_step}/{state.max_steps}] batch {batch}×{args.gradient_accumulation_steps}"]
            if (cuda := resources["cuda"]) is not None:
                used = (cuda["total_bytes"] - cuda["free_bytes"]) / 2**20
                status.extend([
                    f"VRAM {used:.0f} MiB utilisées / {cuda['free_bytes'] / 2**20:.0f} MiB libres",
                    f"pic PyTorch {cuda['peak_allocated_bytes'] / 2**20:.0f} MiB",
                ])
                for key, unit in (("utilization_percent", "% GPU"), ("temperature_c", "°C"), ("power_w", "W")):
                    if gpu.get(key) is not None:
                        status.append(f"{gpu[key]:.1f} {unit}")
                if not gpu:
                    status.append("télémétrie nvidia-smi indisponible")
            if self.rates:
                status.append(
                    "{tokens_per_second:.1f} tokens/s · {samples_per_second:.2f} samples/s · "
                    "{seconds_per_step:.2f} s/step · reste {estimated_remaining_seconds:.0f} s".format(**self.rates)
                )
            for key, label in (("loss", "train_loss"), ("eval_loss", "val_loss")):
                if key in logs:
                    status.append(f"{label}={logs[key]:.4f}")
            print(" · ".join(status), flush=True)

    return Monitor()


def run_sft(
    trainer: "SFTTrainer",
    *,
    resume_from_checkpoint: str | bool | None = None,
    progress_path: str | Path | None = None,
) -> dict[str, Any]:
    """Lance ou reprend le SFT, puis exporte le meilleur adaptateur et les métriques."""
    import torch
    from transformers import TrainerState
    from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR, get_last_checkpoint

    checkpoint = resume_from_checkpoint
    if checkpoint is True:
        checkpoint = get_last_checkpoint(trainer.args.output_dir)
        if checkpoint is None:
            raise FileNotFoundError(f"Aucun checkpoint dans {trainer.args.output_dir}.")
    start_step = 0
    if checkpoint:
        state_file = Path(checkpoint) / "trainer_state.json"
        start_step = TrainerState.load_from_json(str(state_file)).global_step

    progress = Path(progress_path) if progress_path is not None else None
    if progress is not None:
        progress.parent.mkdir(parents=True, exist_ok=True)
    device = trainer.model.device
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    monitor = _training_monitor(trainer, progress)
    trainer.add_callback(monitor)
    try:
        train_metrics = trainer.train(resume_from_checkpoint=checkpoint).metrics
    finally:
        trainer.remove_callback(monitor)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    training_seconds = perf_counter() - started
    resources = _resource_snapshot(trainer.model)
    if start_step:
        # Transformers 4.57 divise la loss cumulée de la reprise par le nombre global de pas.
        steps = trainer.state.global_step - start_step
        summary = trainer.state.log_history[-1]
        if steps > 0:
            train_metrics["train_loss"] *= trainer.state.global_step / steps
            summary["train_loss"] = train_metrics["train_loss"]
        else:
            train_metrics.pop("train_loss", None)
            summary.pop("train_loss", None)

    best_checkpoint = trainer.state.best_model_checkpoint
    if best_checkpoint is None:
        raise RuntimeError("Aucun checkpoint sélectionné à partir de la loss de validation.")
    best_checkpoint_dir = Path(best_checkpoint)
    if not best_checkpoint_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint sélectionné introuvable ({best_checkpoint}).")
    best_step = int(best_checkpoint_dir.name.removeprefix(f"{PREFIX_CHECKPOINT_DIR}-"))
    best_log = next(
        entry for entry in reversed(trainer.state.log_history)
        if entry.get("step") == best_step and "eval_loss" in entry
    )
    validation_metrics = {key: value for key, value in best_log.items() if key.startswith("eval_")}

    adapter_dir = Path(trainer.args.output_dir) / "best_adapter"
    trainer.save_model(str(adapter_dir))
    trainer.save_metrics("train", train_metrics)
    trainer.save_metrics("eval", validation_metrics)
    trainer.save_state()
    return {
        "train": train_metrics,
        "validation": validation_metrics,
        "best_checkpoint": best_checkpoint,
        "adapter_dir": adapter_dir,
        "training_seconds": training_seconds,
        "resources": resources,
    }


_QLORA_PROFILES = ((8, 8), (32, 2), (16, 4), (4, 16), (2, 32), (1, 64))


def snapshot_adapter(model: "PeftModel") -> dict[str, "torch.Tensor"]:
    from peft import get_peft_model_state_dict

    return {key: value.detach().cpu().contiguous().clone() for key, value in get_peft_model_state_dict(model).items()}


def restore_adapter(model: "PeftModel", weights: Mapping[str, "torch.Tensor"]) -> None:
    import torch
    from peft import set_peft_model_state_dict

    set_peft_model_state_dict(model, dict(weights))
    restored = snapshot_adapter(model)
    if restored.keys() != weights.keys() or any(not torch.equal(restored[key], weights[key]) for key in weights):
        raise RuntimeError("Les poids initiaux LoRA n’ont pas été restaurés à l’identique.")


def _benchmark_options(options: Mapping[str, Any], batch: int, accumulation: int, steps: int, output: str):
    return dict(options) | {
        "per_device_train_batch_size": batch,
        "gradient_accumulation_steps": accumulation,
        "gradient_checkpointing": True,
        "auto_find_batch_size": False,
        "output_dir": output,
        "max_steps": steps,
        "eval_strategy": "no",
        "save_strategy": "no",
        "load_best_model_at_end": False,
        "logging_strategy": "steps",
        "logging_steps": max(1, min(int(options.get("logging_steps", 10)), steps)),
        "report_to": "none",
        "disable_tqdm": False,
    }


def _measure_benchmark_trial(request: dict[str, Any]) -> dict[str, Any]:
    from math import isfinite

    import torch
    from datasets import load_from_disk
    from safetensors.torch import load_file
    from transformers import TrainerCallback, set_seed

    from src.inference import MODEL_REVISION

    splits = load_from_disk(request["dataset_path"])
    options = request["options"]
    adapter_options = request["adapter_options"]
    trainer = model = None
    try:
        base, tokenizer, _ = load_qlora_base(
            adapter_options["quantization"], measure_memory=False,
            attention_implementation=request["attention_implementation"],
        )
        set_seed(request["seed"])
        model, _ = configure_lora(base, adapter_options, revision=MODEL_REVISION)
        restore_adapter(model, load_file(request["adapter_path"]))
        phase = request["phase"]
        trainer = build_sft_trainer(
            model, tokenizer, splits["longest_train" if phase == "probe" else "train"],
            splits["longest_validation"], options=options, seed=request["seed"],
            enable_early_stopping=False,
        )
        device = model.device
        warmup = request["warmup_steps"]
        steps = options["max_steps"]

        class Timer(TrainerCallback):
            start = finish = None

            def stamp(self, state):
                torch.cuda.synchronize(device)
                return perf_counter(), state.num_input_tokens_seen, trainer.samples_seen

            def on_train_begin(self, args, state, control, **kwargs):
                if warmup == 0:
                    self.start = self.stamp(state)

            def on_step_end(self, args, state, control, **kwargs):
                if state.global_step == warmup:
                    self.start = self.stamp(state)
                if state.global_step == steps:
                    self.finish = self.stamp(state)

        timer = Timer()
        trainer.add_callback(timer)
        trainer.add_callback(_training_monitor(trainer))
        torch.cuda.reset_peak_memory_stats(device)
        train = trainer.train()
        validation = trainer.evaluate()
        if timer.start is None or timer.finish is None:
            raise RuntimeError("Le benchmark n’a pas terminé ses steps mesurés.")
        if not all(isfinite(value) for value in (train.training_loss, validation["eval_loss"])):
            raise RuntimeError("Le benchmark a produit une loss non finie.")
        elapsed, tokens, samples = (end - start for start, end in zip(timer.start, timer.finish, strict=True))
        if elapsed <= 0 or samples != (steps - warmup) * 64 or tokens <= 0:
            raise RuntimeError("Les compteurs du benchmark sont incohérents avec le lot effectif de 64.")
        return {
            "status": "ok", "warmup_steps": warmup, "measured_steps": steps - warmup,
            "elapsed_seconds": elapsed, "tokens": tokens, "samples": samples,
            "tokens_per_second": tokens / elapsed, "samples_per_second": samples / elapsed,
            "seconds_per_step": elapsed / (steps - warmup),
            "train_loss": train.training_loss, "eval_loss": validation["eval_loss"],
            "loss_backend": trainer.loss_backend,
            "attention_implementation": model.config._attn_implementation,
            "resources": _resource_snapshot(model), "gpu": _gpu_telemetry(device),
        }
    finally:
        if model is not None:
            model.zero_grad(set_to_none=True)
        if trainer is not None:
            trainer.callback_handler.callbacks.clear()
            trainer.accelerator.free_memory()
            trainer.optimizer = trainer.lr_scheduler = None


def _benchmark_worker(request_path: str, response_path: str) -> None:
    from gc import collect
    from traceback import clear_frames

    import torch

    from src.evaluation import _write_json

    request = json.loads(Path(request_path).read_text(encoding="utf-8"))
    try:
        response = _measure_benchmark_trial(request)
    except torch.cuda.OutOfMemoryError as error:
        response = {"status": "oom", "error": str(error)}
        if torch.cuda.is_available():
            response["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        clear_frames(error.__traceback__)
        error.__traceback__ = None
    finally:
        collect()
        torch.cuda.empty_cache()
    _write_json(Path(response_path), response)


def _launch_benchmark_worker(request: dict[str, Any], directory: Path) -> dict[str, Any]:
    import os
    import subprocess
    import sys

    from src.evaluation import _write_json

    request_path = directory / "request.json"
    response_path = directory / "response.json"
    response_path.unlink(missing_ok=True)
    _write_json(request_path, request)
    command = [sys.executable, "-u", "-m", "src.training", "--benchmark-worker", str(request_path), str(response_path)]
    with subprocess.Popen(
        command, cwd=Path(__file__).resolve().parents[1], env=os.environ | {"PYTHONUTF8": "1"},
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
    ) as process:
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, command)
        except KeyboardInterrupt:
            if process.poll() is None:
                process.terminate()
            raise
    return json.loads(response_path.read_text(encoding="utf-8"))


def _released_vram(device: "torch.device", free_before: int) -> int:
    from time import sleep

    import torch

    # Le pilote peut mettre un court instant à comptabiliser la fermeture du contexte CUDA.
    for _ in range(12):
        free_after, _ = torch.cuda.mem_get_info(device)
        if free_after + 128 * 2**20 >= free_before:
            return free_after
        sleep(0.25)
    raise RuntimeError(f"La VRAM libre après l’essai a baissé de {(free_before - free_after) / 2**20:.0f} MiB.")


def benchmark_sft(
    train_dataset: "Dataset",
    validation_dataset: "Dataset",
    *,
    options: Mapping[str, Any],
    adapter_options: Mapping[str, Any],
    initial_weights: Mapping[str, "torch.Tensor"],
    output_path: str | Path,
    seed: int,
    attention_implementation: str,
    warmup_steps: int = 5,
    benchmark_steps: int = 50,
) -> dict[str, Any]:
    """Teste la mémoire et mesure le débit des profils QLoRA dans des processus isolés."""
    from gc import collect
    from tempfile import TemporaryDirectory

    import torch
    from datasets import DatasetDict
    from safetensors.torch import save_file
    from tqdm.auto import tqdm

    from src.evaluation import _write_json

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Ce benchmark de lot effectif 64 attend un seul GPU CUDA visible.")
    if warmup_steps < 0 or benchmark_steps < 1:
        raise ValueError("Le nombre de steps mesurés doit être positif et le warm-up non négatif.")
    if not initial_weights or any(weight.device.type != "cpu" for weight in initial_weights.values()):
        raise ValueError("Le benchmark attend un instantané CPU des adaptateurs initiaux.")

    steps = warmup_steps + benchmark_steps
    if len(train_dataset) < steps * 64:
        raise ValueError(f"Le benchmark requiert au moins {steps * 64} lignes Train pour comparer les mêmes exemples.")
    train_lengths = list(map(len, train_dataset["input_ids"]))
    validation_lengths = list(map(len, validation_dataset["input_ids"]))
    longest_train = sorted(range(len(train_dataset)), key=train_lengths.__getitem__, reverse=True)[:64]
    eval_batch = int(options["per_device_eval_batch_size"])
    longest_validation = sorted(
        range(len(validation_dataset)), key=validation_lengths.__getitem__, reverse=True,
    )[:eval_batch]
    if not longest_validation:
        raise ValueError("Le benchmark requiert un split Validation non vide.")
    splits = DatasetDict({
        "train": train_dataset.shuffle(seed=seed).select(range(steps * 64)),
        "longest_train": train_dataset.select(longest_train),
        "longest_validation": validation_dataset.select(longest_validation),
    })

    output = Path(output_path)
    device = torch.device("cuda", torch.cuda.current_device())
    collect()
    torch.cuda.empty_cache()
    report: dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(device), "cuda_version": torch.version.cuda,
        "warmup_steps": warmup_steps, "benchmark_steps": benchmark_steps, "seed": seed,
        "effective_batch_size": 64, "eval_batch_size": eval_batch, "results": [], "selected": None,
        "complete": False,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".qlora-benchmark-") as temporary:
        directory = Path(temporary).resolve()
        splits.save_to_disk(str(directory / "splits"))
        save_file(dict(initial_weights), str(directory / "initial.safetensors"))
        request = {
            "dataset_path": str(directory / "splits"), "adapter_path": str(directory / "initial.safetensors"),
            "adapter_options": dict(adapter_options), "seed": seed, "attention_implementation": attention_implementation,
        }
        for batch, accumulation in tqdm(_QLORA_PROFILES, desc="Profils QLoRA", unit="profil"):
            entry: dict[str, Any] = {"batch_size": batch, "gradient_accumulation_steps": accumulation}
            for phase, count, warmup in (("probe", 1, 0), ("measure", steps, warmup_steps)):
                print(f"QLoRA {batch}×{accumulation} · {'test mémoire' if phase == 'probe' else 'mesure du débit'}", flush=True)
                free_before, _ = torch.cuda.mem_get_info(device)
                stage_options = _benchmark_options(options, batch, accumulation, count, str(directory / "trainer"))
                if phase == "measure":
                    stage_options["loss_backend"] = entry["probe"]["loss_backend"]
                stage = _launch_benchmark_worker(request | {
                    "phase": phase, "warmup_steps": warmup,
                    "options": stage_options,
                }, directory)
                stage.update(free_before_bytes=free_before, free_after_bytes=_released_vram(device, free_before))
                entry[phase] = stage
                if stage["status"] == "oom":
                    print(f"QLoRA {batch}×{accumulation} écarté après CUDA OOM.", flush=True)
                    break
            report["results"].append(entry)
            eligible = [row for row in report["results"] if row.get("measure", {}).get("status") == "ok"]
            report["selected"] = max(eligible, key=lambda row: row["measure"]["tokens_per_second"], default=None)
            _write_json(output, report)
    report["complete"] = True
    _write_json(output, report)
    if report["selected"] is None:
        raise RuntimeError(f"Aucun profil n’a terminé le benchmark. Détails dans {output}.")
    return report


def selected_qlora_options(options: Mapping[str, Any], report: Mapping[str, Any]) -> dict[str, Any]:
    """Réutilise directement un profil mesuré sans activer de recherche de batch."""
    selected = report.get("selected")
    if (not report.get("complete") or not selected
            or any(selected.get(phase, {}).get("status") != "ok" for phase in ("probe", "measure"))):
        raise ValueError("Le rapport doit contenir un profil QLoRA mesuré avec succès.")
    batch = selected["batch_size"]
    accumulation = selected["gradient_accumulation_steps"]
    if (batch, accumulation) not in _QLORA_PROFILES or report["eval_batch_size"] != options["per_device_eval_batch_size"]:
        raise ValueError("Le profil sélectionné diffère du protocole QLoRA demandé.")
    return dict(options) | {
        "per_device_train_batch_size": batch,
        "gradient_accumulation_steps": accumulation,
        "gradient_checkpointing": True,
        "auto_find_batch_size": False,
        "disable_tqdm": False,
        "loss_backend": selected["measure"]["loss_backend"],
    }


def run_lora_experiment(
    trainer: "SFTTrainer",
    tokenizer: "PreTrainedTokenizerBase",
    test_examples: "Dataset",
    *,
    results_dir: str | Path,
    run_name: str,
    resume_from_checkpoint: str | bool | None = None,
    generation_settings: "GenerationSettings | None" = None,
) -> dict[str, Any]:
    """Exporte le suivi SFT et vérifie la génération après rechargement de l’adaptateur."""
    import torch
    from matplotlib.figure import Figure
    from peft import get_peft_model_state_dict

    from src.evaluation import _write_json
    from src.inference import GenerationSettings, generate_responses

    root = Path(results_dir)
    progress = root / "metrics" / f"{run_name}_progress.jsonl"
    metrics = root / "metrics" / f"{run_name}_training.json"
    plot = root / "plots" / f"{run_name}_losses.png"
    predictions = root / "predictions" / f"{run_name}_reloaded.json"
    settings = generation_settings or GenerationSettings()
    outcome = run_sft(trainer, resume_from_checkpoint=resume_from_checkpoint, progress_path=progress)
    rows = _epoch_losses(trainer.state.log_history)
    overfitting_epochs = [
        current["epoch"]
        for previous, current in zip(rows, rows[1:])
        if previous["train_loss"] is not None
        and current["train_loss"] is not None
        and current["train_loss"] < previous["train_loss"]
        and current["eval_loss"] > previous["eval_loss"]
    ]
    result = outcome | {
        "adapter_dir": str(outcome["adapter_dir"]),
        "train_examples": len(trainer.train_dataset),
        "validation_examples": len(trainer.eval_dataset),
        "epochs_completed": trainer.state.epoch,
        "epochs_limit": trainer.args.num_train_epochs,
        "training_profile": {
            "batch_size": trainer.args.per_device_train_batch_size,
            "eval_batch_size": trainer.args.per_device_eval_batch_size,
            "gradient_accumulation_steps": trainer.args.gradient_accumulation_steps,
            "loss_backend": trainer.loss_backend,
            "attention_implementation": getattr(trainer.model.config, "_attn_implementation", None),
        },
        "epoch_losses": rows,
        "overfitting_signal_epochs": overfitting_epochs,
    }
    if getattr(trainer.model, "is_loaded_in_4bit", False):
        result["quantization"] = trainer.model.config.quantization_config.to_dict()
    _write_json(metrics, result)

    plot.parent.mkdir(parents=True, exist_ok=True)
    figure = Figure(figsize=(7, 4))
    axes = figure.subplots()
    epochs = [row["epoch"] for row in rows]
    axes.plot(epochs, [row["train_loss"] for row in rows], "o-", label="Train")
    axes.plot(epochs, [row["eval_loss"] for row in rows], "s-", label="Validation")
    axes.set(xlabel="Époque", ylabel="Loss", title="Loss par époque")
    axes.grid(alpha=0.25)
    axes.legend()
    figure.savefig(plot, dpi=150, bbox_inches="tight")

    model = trainer.model
    active_adapter = model.active_adapter
    reloaded_adapter = f"verification_{uuid4().hex}"
    was_training = model.training
    try:
        model.load_adapter(result["adapter_dir"], reloaded_adapter, is_trainable=False)
        saved = get_peft_model_state_dict(model, adapter_name=active_adapter)
        reloaded = get_peft_model_state_dict(model, adapter_name=reloaded_adapter)
        if saved.keys() != reloaded.keys() or any(not torch.equal(saved[key], reloaded[key]) for key in saved):
            raise RuntimeError("Les poids rechargés diffèrent du meilleur adaptateur en mémoire.")
        model.set_adapter(reloaded_adapter)
        model.eval()
        generated = generate_responses(list(test_examples["instruction"]), model, tokenizer, settings=settings)
    finally:
        model.set_adapter(active_adapter)
        if reloaded_adapter in model.peft_config:
            model.delete_adapter(reloaded_adapter)
        model.train(was_training)

    responses = [
        {
            "instruction": row["instruction"],
            "intent": row["intent"],
            "reference": row["response"],
            **asdict(reply),
        }
        for row, reply in zip(test_examples, generated.responses, strict=True)
    ]
    if not responses or any(not response["text"] for response in responses):
        raise RuntimeError("La vérification de génération attend des réponses non vides.")
    _write_json(predictions, {
        "adapter_dir": result["adapter_dir"],
        "adapter_weights_verified": True,
        "generation_seconds": generated.seconds,
        "generation": asdict(settings),
        "responses": responses,
    })
    return result | {
        "metrics_path": metrics,
        "progress_path": progress,
        "plot_path": plot,
        "predictions_path": predictions,
        "responses": responses,
    }


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("--benchmark-worker", nargs=2, required=True, metavar=("REQUÊTE", "RÉPONSE"))
    _benchmark_worker(*parser.parse_args().benchmark_worker)
