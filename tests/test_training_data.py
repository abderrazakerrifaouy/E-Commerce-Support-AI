import pytest
from datasets import Dataset

from src import preprocessing as prep
from src import training


@pytest.fixture
def conversation_dataset(chat_tokenizer):
    messages = prep.build_conversation("Track order", "Track your order online", system_prompt="Support")
    texts = prep.render_conversations([messages], chat_tokenizer)
    encoded = prep.tokenize_conversations(texts, chat_tokenizer)
    return Dataset.from_dict({"messages": [messages], **encoded})


def test_sft_labels_supervise_response_and_eos_and_mask_prompt_and_footer(chat_tokenizer, conversation_dataset):
    prepared = training.prepare_sft_dataset(conversation_dataset, chat_tokenizer, max_length=256)
    assert prepared.column_names == ["input_ids", "labels"]
    original = conversation_dataset[0]
    prompt = chat_tokenizer.apply_chat_template(original["messages"][:-1], tokenize=True,
                                                add_generation_prompt=True, return_dict=False)
    newline = chat_tokenizer("\n", add_special_tokens=False)["input_ids"]
    assert len(newline) == 1
    expected = chat_tokenizer("Track your order online", add_special_tokens=False)["input_ids"] + [chat_tokenizer.eos_token_id]
    assert prepared[0]["labels"] == [-100] * len(prompt) + expected + [-100]
    assert prepared[0]["input_ids"] == prompt + expected + newline
    assert training.prepare_sft_dataset(prepared.with_format("torch"), chat_tokenizer, max_length=256).to_dict() == prepared.to_dict()


@pytest.mark.parametrize("invalid, expected", [
    ({"input_ids": [[1, 2, 3]], "labels": [[-100, 3]]}, "longueur ou supervision"),
    ({"input_ids": [[1, 2, 3]], "labels": [[1, -100, -100]]}, "longueur ou supervision"),
    ({"input_ids": [[1, 2, 3]], "labels": [None]}, "Séquences input_ids ou labels invalides"),
    ({"labels": [[-100, 2]]}, "input_ids et labels"),
    ({"input_ids": [[1, 2, 3]]}, "Colonnes SFT manquantes"),
])
def test_sft_rejects_invalid_pretokenized_inputs(chat_tokenizer, invalid, expected):
    with pytest.raises(ValueError, match=expected):
        training.prepare_sft_dataset(Dataset.from_dict(invalid), chat_tokenizer, max_length=16)


def test_sft_rejects_content_truncation_and_prepadding(chat_tokenizer, conversation_dataset):
    length = len(conversation_dataset[0]["input_ids"])
    with pytest.raises(ValueError, match="au-delà de max_length"):
        training.prepare_sft_dataset(conversation_dataset, chat_tokenizer, max_length=length - 1)
    padded = conversation_dataset.map(lambda row: {"attention_mask": [1] * (length - 1) + [0]})
    with pytest.raises(ValueError, match="sans padding"):
        training.prepare_sft_dataset(padded, chat_tokenizer, max_length=256)
