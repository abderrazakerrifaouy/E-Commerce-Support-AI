"""Quantification, adaptation LoRA et entraînement du modèle de support."""

import json
from collections import Counter
from collections.abc import Callable, Mapping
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
    except (ImportError, OSError):
        return "sdpa"

    probe = torch.zeros((1, 128, 1, 128), device=device, dtype=torch.bfloat16)
    flattened = probe.squeeze(0).contiguous()
    cumulative_lengths = torch.tensor([0, 128], device=device, dtype=torch.int32)
    try:
        with torch.inference_mode():
            flash_attn_func(probe, probe, probe, causal=True)
            flash_attn_varlen_func(
                flattened, flattened, flattened,
                cumulative_lengths, cumulative_lengths, 128, 128, causal=True,
            )
        torch.cuda.synchronize(device)
    except torch.cuda.OutOfMemoryError:
        raise
    except RuntimeError as error:
        message = str(error).lower()
        if any(term in message for term in (
            "no kernel image", "invalid device function", "unsupported", "not supported",
            "not implemented for", "no available kernel",
        )):
            return "sdpa"
        raise
    return "flash_attention_2"


def load_qlora_base(
    options: Mapping[str, Any],
    *,
    gradient_checkpointing: bool = True,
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
    attention_implementation = _select_attention_implementation(torch, device)

    load_options = {
        "revision": MODEL_REVISION,
        "torch_dtype": compute_dtype,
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

    initial = start_measurement()
    reference = AutoModelForCausalLM.from_pretrained(MODEL_ID, **load_options)
    reference_name = "BF16" if compute_dtype == torch.bfloat16 else "FP16"
    measurements = [measure(reference_name, reference, initial)]
    del reference

    initial = start_measurement()
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=quantization, **load_options)
    quantization_name = quantization.bnb_4bit_quant_type.upper()
    measurements.append(measure(quantization_name, model, initial))
    model = prepare_4bit_training(model, gradient_checkpointing=gradient_checkpointing)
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
        if not {"input_ids", "labels"}.issubset(dataset.column_names):
            raise ValueError("Un split SFT déjà préparé doit contenir input_ids et labels.")
        return dataset.with_format(None).select_columns(["input_ids", "labels"])
    if tokenizer.eos_token_id is None:
        raise ValueError("Le tokenizer doit définir le token de fin de réponse.")

    dataset = dataset.with_format(None).select_columns(["messages", "input_ids", "attention_mask"])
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


def build_sft_trainer(
    model: "PeftModel",
    tokenizer: "PreTrainedTokenizerBase",
    train_dataset: "Dataset",
    validation_dataset: "Dataset",
    *,
    options: Mapping[str, Any],
    seed: int,
) -> "SFTTrainer":
    """Configure TRL pour entraîner l’adaptateur sur les réponses Bitext."""
    from inspect import signature

    import torch
    from transformers import DataCollatorForSeq2Seq, EarlyStoppingCallback
    from trl import SFTConfig, SFTTrainer

    settings = dict(options)
    early_stopping = settings.pop("early_stopping")
    # Les séquences pré-tokenisées sont contrôlées avant leur passage à TRL.
    max_length = settings.pop("max_length", 1024)
    optim = settings.pop("optim", "adamw_torch_fused")
    pad_to_multiple_of = settings.pop("pad_to_multiple_of", 8)
    accelerator_config = settings.pop("accelerator_config", {"non_blocking": True})
    device = model.device.type
    base_model = model.get_base_model()
    quantized = getattr(base_model, "is_loaded_in_4bit", False)
    quantization = getattr(base_model.config, "quantization_config", None)
    compute_dtype = getattr(quantization, "bnb_4bit_compute_dtype", model.dtype)
    if getattr(base_model, "hf_device_map", None) == {"": "cpu"} and not hasattr(base_model, "_hf_hook"):
        # Une carte CPU simple est redondante et déclenche une redistribution PEFT à la restauration.
        del base_model.hf_device_map
    if not settings.get("gradient_checkpointing", False) and getattr(base_model, "is_gradient_checkpointing", False):
        base_model.gradient_checkpointing_disable()

    args = SFTConfig(
        **settings,
        seed=seed,
        data_seed=seed,
        use_cpu=device == "cpu",
        bf16=device == "cuda" and compute_dtype == torch.bfloat16,
        fp16=device == "cuda" and compute_dtype == torch.float16,
        accelerator_config=accelerator_config,
        optim=optim,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        label_names=["labels"],
        dataset_kwargs={"skip_prepare_dataset": True},
        report_to="none",
        restore_callback_states_from_checkpoint=True,
    )
    tokenizer_arg = "processing_class" if "processing_class" in signature(SFTTrainer).parameters else "tokenizer"
    # TRL peut convertir les adaptateurs quantifiés en BF16 dès la construction du trainer.
    # Rétablir leur stockage PEFT avant la création de l’optimiseur.
    adapter_weights = [(param, param.detach()) for param in model.parameters() if param.requires_grad] if quantized else []
    trainer = SFTTrainer(
        model=model,
        args=args,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer, label_pad_token_id=-100, pad_to_multiple_of=pad_to_multiple_of,
        ),
        train_dataset=prepare_sft_dataset(train_dataset, tokenizer, max_length=max_length),
        eval_dataset=prepare_sft_dataset(validation_dataset, tokenizer, max_length=max_length),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=early_stopping["patience"])],
        **{tokenizer_arg: tokenizer},
    )
    for parameter, weights in adapter_weights:
        parameter.data = weights
    return trainer


def _gpu_telemetry(device_index: int) -> dict[str, float | None]:
    import csv
    import subprocess

    command = [
        "nvidia-smi",
        f"--id={device_index}",
        "--query-gpu=utilization.gpu,memory.used,memory.free,temperature.gpu,power.draw",
        "--format=csv,noheader,nounits",
    ]
    output = subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()
    values = next(csv.reader([output]))
    fields = ("utilization_percent", "memory_used_mib", "memory_free_mib", "temperature_c", "power_w")
    return {
        field: None if value.strip() in {"N/A", "[N/A]"} else float(value.strip())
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


def run_sft(
    trainer: "SFTTrainer",
    *,
    resume_from_checkpoint: str | bool | None = None,
    progress_path: str | Path | None = None,
) -> dict[str, Any]:
    """Lance ou reprend le SFT, puis exporte le meilleur adaptateur et les métriques."""
    import torch
    from transformers import TrainerCallback, TrainerState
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
    train_dataset = trainer.train_dataset
    average_tokens_per_sample = (
        sum(map(len, train_dataset["input_ids"])) / len(train_dataset)
        if "input_ids" in train_dataset.column_names and len(train_dataset)
        else 0.0
    )
    effective_batch_size = (
        trainer.args.per_device_train_batch_size
        * trainer.args.gradient_accumulation_steps
        * trainer.args.world_size
    )
    last_log_step = start_step
    last_log_time = started
    seconds_per_step: float | None = None

    class ProgressCallback(TrainerCallback):
        def on_epoch_end(self, args, state, control, **kwargs):
            control.should_log = True

        def on_log(self, args, state, control, logs=None, **kwargs):
            nonlocal last_log_step, last_log_time, seconds_per_step
            now = perf_counter()
            step_delta = state.global_step - last_log_step
            elapsed_delta = now - last_log_time
            if step_delta > 0:
                seconds_per_step = elapsed_delta / step_delta
                last_log_step = state.global_step
                last_log_time = now
            samples_per_second = (
                effective_batch_size / seconds_per_step if seconds_per_step is not None else None
            )
            tokens_per_second = (
                average_tokens_per_sample * samples_per_second if samples_per_second is not None else None
            )
            projected_seconds = (
                state.max_steps * seconds_per_step if seconds_per_step is not None else None
            )
            gpu = _gpu_telemetry(device.index or 0) if device.type == "cuda" else {}
            if progress is not None and logs:
                record = {
                    "step": state.global_step,
                    "resume_step": start_step,
                    "elapsed_seconds": now - started,
                    "metrics": logs,
                    "resources": _resource_snapshot(trainer.model),
                    "performance": {
                        "tokens_per_second": tokens_per_second,
                        "samples_per_second": samples_per_second,
                        "seconds_per_step": seconds_per_step,
                        "estimated_total_seconds": projected_seconds,
                    },
                }
                if device.type == "cuda":
                    record["gpu"] = gpu
                with progress.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            gpu_status = (
                "GPU {utilization_percent:.0f}% · VRAM {memory_used_mib:.0f} MiB utilisées · "
                "{memory_free_mib:.0f} MiB libres · "
                "{temperature_c:.0f}°C · {power_w:.0f} W".format(**gpu)
                if gpu and all(value is not None for value in gpu.values())
                else f"GPU {gpu.get('utilization_percent', 'n/a')}% · télémétrie indisponible"
                if device.type == "cuda"
                else "CPU"
            )
            loss_status = (
                f"train_loss={logs['loss']:.4f} " if logs and "loss" in logs else ""
            ) + (
                f"validation_loss={logs['eval_loss']:.4f}" if logs and "eval_loss" in logs else ""
            )
            speed_status = (
                f"{tokens_per_second:.1f} tokens/s · {samples_per_second:.2f} samples/s · "
                f"{seconds_per_step:.2f} s/step · ETA totale {projected_seconds / 60:.1f} min"
                if tokens_per_second is not None and samples_per_second is not None
                else "débit en cours de mesure"
            )
            print(
                f"[QLoRA {state.global_step}/{state.max_steps}] {gpu_status} · {speed_status} · {loss_status}",
                flush=True,
            )

    monitor = ProgressCallback()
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


def benchmark_sft(
    model: "PeftModel",
    tokenizer: "PreTrainedTokenizerBase",
    train_dataset: "Dataset",
    validation_dataset: "Dataset",
    *,
    profiles: Mapping[str, Mapping[str, Any]],
    seed: int,
    warmup_steps: int = 5,
    benchmark_steps: int = 50,
) -> list[dict[str, Any]]:
    """Compare des profils SFT sans conserver les mises à jour temporaires des adaptateurs."""
    import gc
    from tempfile import TemporaryDirectory

    import torch
    from transformers import TrainerCallback

    if model.device.type != "cuda":
        raise RuntimeError("Le benchmark QLoRA doit être exécuté sur un GPU CUDA.")
    if warmup_steps < 1 or benchmark_steps < 50 or benchmark_steps > 100:
        raise ValueError("Le benchmark exige au moins un warm-up et entre 50 et 100 steps mesurés.")
    trainable = [(parameter, parameter.detach().cpu().clone()) for parameter in model.parameters()
                 if parameter.requires_grad]
    if not trainable:
        raise ValueError("Le benchmark requiert des paramètres LoRA entraînables.")
    average_tokens = sum(map(len, train_dataset["input_ids"])) / len(train_dataset)

    def restore_adapter() -> None:
        with torch.no_grad():
            for parameter, weights in trainable:
                parameter.copy_(weights.to(device=parameter.device, dtype=parameter.dtype))

    reports = []
    with TemporaryDirectory(prefix="qlora-benchmark-") as temporary:
        for profile_name, profile in profiles.items():
            initial_batch = int(profile["per_device_train_batch_size"])
            initial_accumulation = int(profile["gradient_accumulation_steps"])
            attempts = (
                [(64, 1), (32, 2), (16, 4), (8, 8)]
                if (initial_batch, initial_accumulation) == (64, 1)
                else [(initial_batch, initial_accumulation)]
            )
            for attempt_index, (batch_size, accumulation) in enumerate(attempts):
                restore_adapter()
                options = dict(profile)
                options.update({
                    "per_device_train_batch_size": batch_size,
                    "per_device_eval_batch_size": batch_size,
                    "gradient_accumulation_steps": accumulation,
                    "output_dir": str(Path(temporary) / profile_name),
                    "max_steps": warmup_steps + benchmark_steps,
                    "eval_strategy": "no",
                    "save_strategy": "no",
                    "load_best_model_at_end": False,
                    "logging_strategy": "no",
                    "report_to": "none",
                    "disable_tqdm": True,
                })
                trainer = None

                class BenchmarkTimer(TrainerCallback):
                    started: float | None = None
                    elapsed: float | None = None

                    def on_step_end(self, args, state, control, **kwargs):
                        if state.global_step == warmup_steps:
                            torch.cuda.synchronize(model.device)
                            self.started = perf_counter()
                        elif state.global_step == warmup_steps + benchmark_steps:
                            torch.cuda.synchronize(model.device)
                            if self.started is not None:
                                self.elapsed = perf_counter() - self.started

                timer = BenchmarkTimer()
                try:
                    trainer = build_sft_trainer(
                        model, tokenizer, train_dataset, validation_dataset, options=options, seed=seed,
                    )
                    trainer.add_callback(timer)
                    trainer.train()
                    if timer.elapsed is None:
                        raise RuntimeError(f"Le benchmark {profile_name} n’a pas terminé ses steps mesurés.")
                    world_size = trainer.args.world_size
                    effective_samples = batch_size * accumulation * world_size
                    samples_per_second = effective_samples * benchmark_steps / timer.elapsed
                    reports.append({
                        "profile": profile_name,
                        "batch_size": batch_size,
                        "gradient_accumulation_steps": accumulation,
                        "effective_batch_size": effective_samples,
                        "warmup_steps": warmup_steps,
                        "measured_steps": benchmark_steps,
                        "elapsed_seconds": timer.elapsed,
                        "seconds_per_step": timer.elapsed / benchmark_steps,
                        "samples_per_second": samples_per_second,
                        "tokens_per_second": average_tokens * samples_per_second,
                        "attention_implementation": getattr(model.config, "_attn_implementation", "unknown"),
                        "gpu": _gpu_telemetry(model.device.index or 0) if model.device.type == "cuda" else None,
                    })
                    break
                except torch.cuda.OutOfMemoryError:
                    if attempt_index == len(attempts) - 1:
                        raise
                    print(
                        f"OOM benchmark {profile_name} à batch {batch_size}; "
                        f"essai suivant avec batch {attempts[attempt_index + 1][0]}.",
                        flush=True,
                    )
                finally:
                    if trainer is not None:
                        trainer.optimizer = None
                        trainer.lr_scheduler = None
                        del trainer
                    restore_adapter()
                    gc.collect()
                    if model.device.type == "cuda":
                        torch.cuda.empty_cache()
    return reports


def run_lora_experiment(
    trainer: "SFTTrainer",
    tokenizer: "PreTrainedTokenizerBase",
    test_examples: "Dataset",
    *,
    results_dir: str | Path,
    run_name: str,
    resume_from_checkpoint: str | bool | None = None,
    generation_settings: "GenerationSettings | None" = None,
    trainer_factory: Callable[[int, int], "SFTTrainer"] | None = None,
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
    if trainer_factory is not None and (
        trainer.args.per_device_train_batch_size != 64
        or trainer.args.gradient_accumulation_steps != 1
    ):
        raise ValueError("Les reprises OOM doivent commencer à batch 64 et accumulation 1.")

    outcome = None
    if trainer_factory is None:
        outcome = run_sft(trainer, resume_from_checkpoint=resume_from_checkpoint, progress_path=progress)
    else:
        import gc
        from time import time
        from transformers.trainer_utils import get_last_checkpoint

        model = trainer.model
        initial_weights = [
            (parameter, parameter.detach().cpu().clone())
            for parameter in model.parameters() if parameter.requires_grad
        ]
        output_dir = Path(trainer.args.output_dir)
        retry_profiles = ((64, 1), (32, 2), (16, 4), (8, 8))
        checkpoint = resume_from_checkpoint
        for attempt_index, (batch_size, accumulation) in enumerate(retry_profiles):
            attempt_started = time()
            try:
                if attempt_index:
                    trainer = trainer_factory(batch_size, accumulation)
                outcome = run_sft(
                    trainer, resume_from_checkpoint=checkpoint, progress_path=progress,
                )
                break
            except torch.cuda.OutOfMemoryError:
                model.zero_grad(set_to_none=True)
                if trainer is not None:
                    trainer.optimizer = None
                    trainer.lr_scheduler = None
                    del trainer
                    trainer = None
                gc.collect()
                torch.cuda.empty_cache()
                if attempt_index == len(retry_profiles) - 1:
                    raise
                checkpoint = None
                # Resume only from a checkpoint written by this run; otherwise restart from
                # the original adapter weights before rebuilding the Trainer.
                recent_checkpoint = get_last_checkpoint(str(output_dir))
                if recent_checkpoint and Path(recent_checkpoint).stat().st_mtime >= attempt_started:
                    checkpoint = recent_checkpoint
                else:
                    with torch.no_grad():
                        for parameter, weights in initial_weights:
                            parameter.copy_(weights.to(device=parameter.device, dtype=parameter.dtype))
                    if resume_from_checkpoint:
                        checkpoint = resume_from_checkpoint
                torch.cuda.empty_cache()
                print(
                    f"CUDA OOM à batch {batch_size}; reprise au batch "
                    f"{retry_profiles[attempt_index + 1][0]} / accumulation "
                    f"{retry_profiles[attempt_index + 1][1]}.",
                    flush=True,
                )
        if outcome is None:
            raise RuntimeError("L’entraînement QLoRA s’est terminé sans métriques.")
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
