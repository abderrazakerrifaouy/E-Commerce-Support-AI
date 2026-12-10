"""Nettoyage des textes et contrôle des paires étiquetées de Bitext."""

import re
import unicodedata

import pandas as pd


_TEXT_COLUMNS = ["instruction", "response"]
_LABEL_COLUMNS = ["category", "intent"]
_REQUIRED_COLUMNS = _TEXT_COLUMNS + _LABEL_COLUMNS

# Contrôles hors des séparateurs d’espacement, césure, espace invisible et BOM.
_UNWANTED_CHARACTERS = re.compile(r"[\x00-\x08\x0e-\x1b\x7f-\x84\x86-\x9f\u00ad\u200b\ufeff]")
_EXTRA_LINE_BREAKS = re.compile(r"\n{3,}")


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
