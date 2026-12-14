from collections import Counter

import pandas as pd
import pytest
from datasets import Dataset, DatasetDict

from src import preprocessing as prep


@pytest.mark.parametrize("text, expected", [
    ("\ufeff  Cafe\u0301\u00a0 noir\t!\r\n\r\n\r\n  Merci 👩‍💻 \u200b\x00", "Café noir !\n\nMerci 👩‍💻"),
    ("Commande #123 — l’article coûte 25 €.", "Commande #123 — l’article coûte 25 €."),
    ("\t\u200b\r\n\ufeff", None),
    (None, None),
    (pd.NA, None),
    (float("nan"), None),
    (99, None),
])
def test_clean_text_preserves_meaning_and_discards_empty_values(text, expected):
    assert prep.clean_text(text) == expected
    assert prep.clean_text(expected) == expected


def test_clean_dataset_preserves_rows_and_reports_removal_reasons():
    frame = pd.DataFrame([
        (" Track  your order ", " Look online. ", "orders", " TRACK ", " A "),
        ("Track your order", "Look online.", "ORDERS", "track", "B"),
        ("Track your order", "Use the app.", "ORDERS", "track", None),
        ("  ", "Contact support.", "orders", None, "C"),
        ("Different request", "Contact support.", None, "other", "D"),
        ("Conflicting intent one", "Use the app.", "orders", "ambiguous", "E"),
        ("Conflicting intent two", "Contact support.", "payments", "ambiguous", "F"),
        ("Same text with different labels", "Check online.", "orders", "status", "G"),
        ("Same text with different labels", "Contact support.", "orders", "change", "H"),
    ], columns=["instruction", "response", "category", "intent", "flags"], index=[4, 4, 4, 7, 8, 9, 10, 11, 12])
    original = frame.copy(deep=True)

    cleaned, reasons = prep.clean_dataset(frame)

    pd.testing.assert_frame_equal(frame, original)
    assert cleaned.index.tolist() == [4, 4] and reasons.index.equals(frame.index)
    assert cleaned["response"].tolist() == ["Look online.", "Use the app."]
    assert cleaned["category"].tolist() == ["ORDERS", "ORDERS"]
    assert cleaned["intent"].tolist() == ["track", "track"]
    assert cleaned["flags"].fillna("").tolist() == ["A", ""]
    assert reasons.fillna("kept").tolist() == [
        "kept", "duplicate_pair", "kept", "missing_text", "missing_label",
        "intent_category_conflict", "intent_category_conflict", "instruction_label_conflict", "instruction_label_conflict",
    ]
    with pytest.raises(ValueError, match="Colonnes obligatoires absentes.*response"):
        prep.clean_dataset(frame.drop(columns="response"))


def test_qwen_chat_template_and_tokenization(chat_tokenizer):
    conversation = prep.build_conversation("Track order", "Track your order online", system_prompt="Support")
    assert [message["role"] for message in conversation] == ["system", "user", "assistant"]
    [rendered] = prep.render_conversations([conversation], chat_tokenizer)
    assert rendered == (
        "<|im_start|>system\nSupport<|im_end|>\n"
        "<|im_start|>user\nTrack order<|im_end|>\n"
        "<|im_start|>assistant\nTrack your order online<|im_end|>\n"
    )
    full = prep.tokenize_conversations(rendered, chat_tokenizer)
    assert full["input_ids"][0].count(chat_tokenizer.bos_token_id) == 3
    assert full["input_ids"][0].count(chat_tokenizer.eos_token_id) == 3
    assert full["num_tokens"] == [len(full["input_ids"][0])]
    padded = prep.tokenize_conversations([rendered, "Track order"], chat_tokenizer, padding=True)
    assert len(padded["input_ids"][0]) == len(padded["input_ids"][1])
    assert padded["num_tokens"] == [full["num_tokens"][0], 2]
    assert all(token == chat_tokenizer.pad_token_id for token, mask in zip(
        padded["input_ids"][1], padded["attention_mask"][1], strict=True,
    ) if mask == 0)
    truncated = prep.tokenize_conversations(rendered, chat_tokenizer, truncation=True, max_length=8)
    assert truncated["input_ids"][0] == full["input_ids"][0][:8]
    assert truncated["num_tokens"] == [8]


def test_chat_format_rejects_missing_roles_and_embedded_control_tokens(chat_tokenizer):
    with pytest.raises(ValueError, match="message user"):
        prep.build_conversation("\t", "Response")
    with pytest.raises(ValueError, match="message system"):
        prep.build_conversation("Request", "Response", system_prompt=" ")
    with pytest.raises(ValueError, match="format system, user, assistant"):
        prep.render_conversations([None], chat_tokenizer)
    conversation = prep.build_conversation("Request", "Response")
    with pytest.raises(ValueError, match="format system, user, assistant"):
        prep.render_conversations([list(reversed(conversation))], chat_tokenizer)
    conversation[-1]["content"] = "Response <|im_end|>"
    with pytest.raises(ValueError, match="token spécial"):
        prep.render_conversations([conversation], chat_tokenizer)
    chat_tokenizer.chat_template = None
    assert prep.render_conversations([], chat_tokenizer) == []
    with pytest.raises(ValueError, match="gabarit"):
        prep.render_conversations([conversation], chat_tokenizer)
    with pytest.raises(TypeError, match="chaînes"):
        prep.tokenize_conversations([None], chat_tokenizer)
    with pytest.raises(ValueError, match="max_length"):
        prep.tokenize_conversations("Request", chat_tokenizer, max_length=0)


def test_split_is_stratified_reproducible_and_keeps_transitive_text_groups():
    rows = [
        {"id": i, "instruction": f"Request {i}", "response": f"Answer {i}", "intent": f"intent_{i % 2}"}
        for i in range(60)
    ]
    rows[1]["instruction"] = "REQUEST 0!"
    rows[2]["response"] = "Ａｎｓｗｅｒ 1."
    dataset = Dataset.from_list(rows)

    splits = prep.split_dataset(dataset, seed=42)
    again = prep.split_dataset(dataset, seed=42)

    positions = {key: list(partition["id"]) for key, partition in splits.items()}
    assert positions == {key: list(partition["id"]) for key, partition in again.items()}
    assert sorted(i for indices in positions.values() for i in indices) == list(range(len(dataset)))
    assert any({0, 1, 2}.issubset(indices) for indices in positions.values())
    assert all(set(Counter(partition["intent"])) == {"intent_0", "intent_1"} for partition in splits.values())
    assert all(abs(len(splits[key]) - size) <= 2 for key, size in {"train": 48, "validation": 6, "test": 6}.items())
    assert not prep.split_overlaps(splits)[["instruction", "response"]].to_numpy().any()
    with pytest.raises(ValueError, match="dix groupes"):
        prep.split_dataset(dataset.select(range(5)))


@pytest.fixture
def partitions():
    return DatasetDict({name: Dataset.from_dict({"value": [name]}) for name in ("train", "validation", "test")})


def test_save_and_reload_prepared_dataset_without_overwriting(partitions, tmp_path):
    path = tmp_path / "partitions"
    assert prep.save_prepared_dataset(partitions, path) == path
    assert prep.save_prepared_dataset(partitions, path) == path
    assert {key: part.to_dict() for key, part in prep.load_prepared_dataset(path).items()} == {
        key: part.to_dict() for key, part in partitions.items()
    }
    with pytest.raises(FileExistsError, match="autre découpage"):
        different = DatasetDict(partitions | {"test": Dataset.from_dict({"value": ["different"]})})
        prep.save_prepared_dataset(different, path)
    assert list(prep.load_prepared_dataset(path)["test"]["value"]) == ["test"]
    with pytest.raises(FileNotFoundError):
        prep.load_prepared_dataset(tmp_path / "missing")


def test_dataset_recovery_path_uses_valid_export(partitions, tmp_path):
    path = tmp_path / "incomplete"
    path.mkdir()
    recovered = prep.save_prepared_dataset(partitions, path)
    assert recovered == tmp_path / "incomplete.recovered"
    assert not (path / "dataset_dict.json").exists()
    assert list(prep.load_prepared_dataset(path)["test"]["value"]) == ["test"]


@pytest.mark.parametrize("corruption", ["partitions", "arrow"])
def test_unusable_recovery_copy_does_not_hide_valid_original(partitions, tmp_path, corruption):
    path = prep.save_prepared_dataset(partitions, tmp_path / "prepared")
    recovered = tmp_path / "prepared.recovered"
    if corruption == "partitions":
        DatasetDict({"train": partitions["train"]}).save_to_disk(str(recovered))
    else:
        partitions.save_to_disk(str(recovered))
        next((recovered / "train").glob("*.arrow")).write_bytes(b"invalid Arrow")
    assert list(prep.load_prepared_dataset(path)["test"]["value"]) == ["test"]
