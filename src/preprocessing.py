"""Préparation et partitionnement des conversations Bitext pour Qwen."""

import re
import unicodedata
from collections.abc import Sequence
from itertools import combinations
from json import JSONDecodeError
from pathlib import Path
from shutil import rmtree
from typing import TYPE_CHECKING, Literal, TypedDict
from uuid import uuid4

import pandas as pd

if TYPE_CHECKING:
    from datasets import Dataset, DatasetDict
    from transformers import PreTrainedTokenizerBase


SYSTEM_PROMPT = (
    "You are an e-commerce customer support assistant. Reply in the customer's language "
    "with courteous, practical steps for orders, delivery, returns, refunds, payments, "
    "or account access. Use verified order details and store policies. Ask only for the "
    "information needed to help, keep sensitive information private, and direct the "
    "customer to human support when a request needs verification or escalation."
)

PREPARED_DATASET_DIR = Path(__file__).resolve().parents[1] / "data" / "processed" / "bitext_qwen_stratified"

_TEXT_COLUMNS = ["instruction", "response"]
_LABEL_COLUMNS = ["category", "intent"]
_REQUIRED_COLUMNS = _TEXT_COLUMNS + _LABEL_COLUMNS
_CHAT_ROLES = ("system", "user", "assistant")
_SPLIT_NAMES = ("train", "validation", "test")
_UNREADABLE_EXPORT = (FileNotFoundError, PermissionError, JSONDecodeError)

_UNWANTED_CHARACTERS = re.compile(r"[\x00-\x08\x0e-\x1b\x7f-\x84\x86-\x9f\u00ad\u200b\ufeff]")
_EXTRA_LINE_BREAKS = re.compile(r"\n{3,}")
_LEAKAGE_WORDS = re.compile(r"\w+")


class TokenizedConversations(TypedDict):
    input_ids: list[list[int]]
    attention_mask: list[list[int]]
    num_tokens: list[int]


class _InvalidDatasetExport(ValueError):
    pass


def clean_text(value: object) -> str | None:
    """Normalise le texte en NFC en préservant les lignes et les signes utiles.

    Les valeurs non textuelles, vides ou composées uniquement d’espaces et de
    caractères filtrés renvoient None. Les blocs de lignes vides deviennent
    une seule ligne vide. La casse, la ponctuation et les emoji sont préservés.
    """
    if not isinstance(value, str):
        return None

    text = unicodedata.normalize("NFC", _UNWANTED_CHARACTERS.sub("", value))
    lines = [" ".join(line.split()) for line in text.splitlines()]
    result = _EXTRA_LINE_BREAKS.sub("\n\n", "\n".join(lines).strip())
    return result or None


def clean_dataset(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Renvoie le corpus nettoyé et le motif de retrait de chaque ligne source.

    Les champs `instruction`, `response`, `category` et `intent` sont requis.
    Un motif nul signale une ligne conservée. Les champs vides et les conflits
    d’étiquettes sont traités avant de garder la première occurrence des paires
    répétées. Les réponses distinctes à une même demande de même étiquette
    sont conservées. L’ordre et les index d’origine sont préservés.
    """
    missing_columns = set(_REQUIRED_COLUMNS) - set(frame.columns)
    if missing_columns:
        raise ValueError(f"Colonnes obligatoires absentes ({', '.join(sorted(missing_columns))})")

    # Les positions distinguent les lignes même lorsque leurs index se répètent.
    cleaned = frame.reset_index(drop=True).copy()
    text_columns = [*_REQUIRED_COLUMNS, "flags"] if "flags" in frame else _REQUIRED_COLUMNS
    for column in text_columns:
        cleaned[column] = cleaned[column].map(clean_text).astype("string")
    cleaned["category"] = cleaned["category"].str.upper()
    cleaned["intent"] = cleaned["intent"].str.lower()

    reasons = pd.Series(pd.NA, index=cleaned.index, dtype="string", name="cleaning_reason")
    missing_text = cleaned[_TEXT_COLUMNS].isna().any(axis=1)
    missing_label = cleaned[_LABEL_COLUMNS].isna().any(axis=1)
    reasons.loc[missing_text] = "missing_text"
    reasons.loc[~missing_text & missing_label] = "missing_label"

    eligible = cleaned.loc[reasons.isna()]
    intent_conflict = eligible.groupby("intent")["category"].transform("nunique").gt(1)
    label_counts = eligible.groupby("instruction")[_LABEL_COLUMNS].transform("nunique")
    instruction_conflict = label_counts.gt(1).any(axis=1)
    reasons.loc[eligible.index[intent_conflict]] = "intent_category_conflict"
    reasons.loc[eligible.index[instruction_conflict & ~intent_conflict]] = "instruction_label_conflict"

    remaining = cleaned.loc[reasons.isna()]
    duplicate_pairs = remaining.duplicated(subset=_TEXT_COLUMNS)
    reasons.loc[remaining.index[duplicate_pairs]] = "duplicate_pair"

    cleaned.index = frame.index
    reasons.index = frame.index
    return cleaned.loc[reasons.isna()].copy(), reasons


def _require_text(role: str, content: object) -> str:
    if not isinstance(content, str) or not content.strip():
        raise ValueError(f"Le message {role} doit contenir un texte non vide.")
    return content


def build_conversation(
    instruction: str,
    response: str,
    *,
    system_prompt: str = SYSTEM_PROMPT,
) -> list[dict[str, str]]:
    """Associe une paire Bitext aux trois messages attendus pour l’entraînement."""
    return [
        {"role": role, "content": _require_text(role, content)}
        for role, content in zip(_CHAT_ROLES, (system_prompt, instruction, response), strict=True)
    ]


def render_conversations(
    conversations: list[list[dict[str, str]]],
    tokenizer: "PreTrainedTokenizerBase",
) -> list[str]:
    """Valide les conversations et applique le gabarit natif du tokenizer.

    Chaque texte contient la réponse complète servant de référence pour
    l’entraînement et peut être tokenisé avec add_special_tokens=False.
    """
    if not conversations:
        return []
    if not tokenizer.chat_template:
        raise ValueError("Le tokenizer doit fournir un gabarit de conversation.")

    special_tokens = tokenizer.all_special_tokens
    for index, messages in enumerate(conversations):
        if not isinstance(messages, (list, tuple)) or len(messages) != len(_CHAT_ROLES) or any(
            not isinstance(message, dict) or message.keys() != {"role", "content"}
            or message["role"] != role
            for message, role in zip(messages, _CHAT_ROLES)
        ):
            raise ValueError(f"La conversation {index} doit suivre le format system, user, assistant.")
        for message in messages:
            content = _require_text(message["role"], message["content"])
            if any(token in content for token in special_tokens):
                raise ValueError(f"La conversation {index} contient un token spécial dans un message.")

    return tokenizer.apply_chat_template(
        conversations,
        tokenize=False,
        add_generation_prompt=False,
    )


def tokenize_conversations(
    texts: str | Sequence[str],
    tokenizer: "PreTrainedTokenizerBase",
    *,
    padding: bool | Literal["longest", "max_length"] = False,
    truncation: bool = False,
    max_length: int | None = None,
) -> TokenizedConversations:
    """Tokenise un ou plusieurs textes issus du gabarit de conversation.

    Le gabarit fournit les tokens de contrôle. Par défaut les séquences sont
    conservées intégralement. Le décompte correspond aux tokens actifs du
    masque d’attention, après la troncature éventuelle et hors remplissage.
    """
    if max_length is not None and max_length <= 0:
        raise ValueError("max_length doit être strictement positif.")

    batch = [texts] if isinstance(texts, str) else list(texts)
    if not batch:
        return {"input_ids": [], "attention_mask": [], "num_tokens": []}
    if any(not isinstance(text, str) for text in batch):
        raise TypeError("Les conversations à tokeniser doivent être des chaînes de caractères.")

    encoded = tokenizer(
        batch,
        add_special_tokens=False,
        padding=padding,
        truncation=truncation,
        max_length=max_length,
        return_attention_mask=True,
    )
    masks = encoded["attention_mask"]
    return {
        "input_ids": encoded["input_ids"],
        "attention_mask": masks,
        "num_tokens": [sum(mask) for mask in masks],
    }


def _leakage_key(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    words = _LEAKAGE_WORDS.findall(normalized)
    return " ".join(words or normalized.split())


def _leakage_keys(dataset: "Dataset") -> dict[str, list[str]]:
    dataset = dataset.with_format(None)
    return {column: [_leakage_key(text) for text in dataset[column]] for column in _TEXT_COLUMNS}


def _shared_text_groups(keys: dict[str, list[str]], size: int) -> list[int]:
    parents = list(range(size))

    def root(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    # Les groupes sont transitifs quand deux liens passent par une même ligne.
    for values in keys.values():
        first_seen: dict[str, int] = {}
        for index, key in enumerate(values):
            first = first_seen.setdefault(key, index)
            parents[root(index)] = root(first)

    return [root(index) for index in range(size)]


def split_dataset(dataset: "Dataset", *, seed: int = 42) -> "DatasetDict":
    """Répartit les lignes en train/validation/test autour de 80/10/10.

    Les dix plis sont stratifiés par intention. Les deux plis les plus proches
    de 10 % servent à la validation et au test. Les groupes d’instructions ou
    de réponses équivalentes après normalisation restent entiers.
    """
    from datasets import DatasetDict
    from sklearn.model_selection import StratifiedGroupKFold

    missing = set([*_TEXT_COLUMNS, "intent"]) - set(dataset.column_names)
    if missing:
        raise ValueError(f"Colonnes requises pour le découpage ({', '.join(sorted(missing))})")

    fold_count = 10
    groups = _shared_text_groups(_leakage_keys(dataset), len(dataset))
    if len(set(groups)) < fold_count:
        raise ValueError("Le découpage en dix plis nécessite au moins dix groupes distincts.")

    intents = list(dataset.with_format(None)["intent"])
    splitter = StratifiedGroupKFold(n_splits=fold_count, shuffle=True, random_state=seed)
    folds = [indices for _, indices in splitter.split(groups, intents, groups)]
    target = len(dataset) / fold_count
    validation, test, *train_folds = sorted(folds, key=lambda indices: abs(len(indices) - target))
    training = sorted(int(index) for fold in train_folds for index in fold)
    return DatasetDict({
        "train": dataset.select(training),
        "validation": dataset.select(validation),
        "test": dataset.select(test),
    })


def split_overlaps(splits: "DatasetDict") -> pd.DataFrame:
    """Compte les instructions et réponses normalisées communes à chaque paire de jeux."""
    keys = {
        name: {column: set(values) for column, values in _leakage_keys(partition).items()}
        for name, partition in splits.items()
    }
    return pd.DataFrame.from_records([
        {
            "split_a": left,
            "split_b": right,
            **{column: len(keys[left][column] & keys[right][column]) for column in _TEXT_COLUMNS},
        }
        for left, right in combinations(keys, 2)
    ], columns=["split_a", "split_b", *_TEXT_COLUMNS])


def _load_dataset_export(location: str) -> "DatasetDict":
    from datasets import DatasetDict

    saved = DatasetDict.load_from_disk(location)
    if set(saved) != set(_SPLIT_NAMES):
        raise _InvalidDatasetExport("Le dossier doit contenir les partitions train, validation et test.")
    return saved


def _recovery_export(path: Path) -> Path:
    return path.with_name(f"{path.name}.recovered")


def load_prepared_dataset(path: str | Path = PREPARED_DATASET_DIR) -> "DatasetDict":
    """Recharge l’export Hugging Face ou sa copie de récupération."""
    from pyarrow import ArrowInvalid

    if "://" in str(path):
        return _load_dataset_export(str(path))

    output = Path(path).absolute()
    recovered = _recovery_export(output)
    if recovered.is_dir():
        try:
            return _load_dataset_export(recovered.as_posix())
        except (*_UNREADABLE_EXPORT, _InvalidDatasetExport, ArrowInvalid):
            pass
    return _load_dataset_export(output.as_posix())


def save_prepared_dataset(splits: "DatasetDict", path: str | Path = PREPARED_DATASET_DIR) -> Path:
    """Enregistre les partitions ensemble et réutilise une sauvegarde identique.

    Une sauvegarde illisible déclenche la publication d’une nouvelle copie
    dans un dossier voisin. Le chemin renvoyé désigne la copie utilisable.
    """
    from filelock import FileLock

    if set(splits) != set(_SPLIT_NAMES):
        raise ValueError("La sauvegarde attend les partitions train, validation et test.")

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output.with_name(f".{output.name}.lock"))):
        recovered = _recovery_export(output)
        destination = recovered if recovered.exists() else output
        if destination.exists():
            try:
                saved = _load_dataset_export(destination.absolute().as_posix())
            except _UNREADABLE_EXPORT:
                if destination == recovered or not output.is_dir() or (output / "dataset_info.json").is_file():
                    raise
                destination = recovered
            else:
                for name in _SPLIT_NAMES:
                    existing = saved[name].with_format(None)
                    expected = splits[name].with_format(None)
                    if len(existing) != len(expected) or existing.features != expected.features or any(
                        old != new
                        for old, new in zip(existing.iter(batch_size=512), expected.iter(batch_size=512), strict=True)
                    ):
                        raise FileExistsError(
                            f"Le dossier {destination} contient un autre découpage. Choisissez une autre destination."
                        )
                return destination

        parent = destination.parent.resolve()
        staged = parent / f".bitext-export-{uuid4().hex}"
        # Un dossier ordinaire hérite des droits du parent sur Windows.
        staged.mkdir()
        try:
            splits.save_to_disk(staged.as_posix())
            staged.rename(parent / destination.name)
        finally:
            if staged.exists() and staged.resolve().parent == parent:
                rmtree(staged)
    return destination
