"""Nettoyage, formatage et tokenisation des conversations Bitext pour Qwen."""

import re
import unicodedata
from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal, TypedDict

import pandas as pd

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


SYSTEM_PROMPT = (
    "You are an e-commerce customer support assistant. Reply in the customer's language "
    "with courteous, practical steps for orders, delivery, returns, refunds, payments, "
    "or account access. Use verified order details and store policies. Ask only for the "
    "information needed to help, keep sensitive information private, and direct the "
    "customer to human support when a request needs verification or escalation."
)

_TEXT_COLUMNS = ["instruction", "response"]
_LABEL_COLUMNS = ["category", "intent"]
_REQUIRED_COLUMNS = _TEXT_COLUMNS + _LABEL_COLUMNS
_CHAT_ROLES = ("system", "user", "assistant")

# Contrôles hors des séparateurs d’espacement, césure, espace invisible et BOM.
_UNWANTED_CHARACTERS = re.compile(r"[\x00-\x08\x0e-\x1b\x7f-\x84\x86-\x9f\u00ad\u200b\ufeff]")
_EXTRA_LINE_BREAKS = re.compile(r"\n{3,}")


class TokenizedConversations(TypedDict):
    input_ids: list[list[int]]
    attention_mask: list[list[int]]
    num_tokens: list[int]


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
        if len(messages) != len(_CHAT_ROLES) or any(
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
