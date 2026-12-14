import pytest


@pytest.fixture
def chat_tokenizer():
    """Petit tokenizer ChatML avec un token distinct pour le saut de ligne."""
    from tokenizers import Regex, Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Sequence, Split
    from transformers import PreTrainedTokenizerFast

    words = [
        "<pad>", "<unk>", "<|im_start|>", "<|im_end|>", "\n", "system", "user", "assistant",
        "Support", "Track", "your", "order", "online", "Return", "item", "please", "help", "delivery",
        *map(str, range(40)),
    ]
    backend = Tokenizer(WordLevel({word: i for i, word in enumerate(words)}, unk_token="<unk>"))
    backend.pre_tokenizer = Sequence([Split(Regex(r"\n|[^\s]+"), "isolated"), Split(Regex(r"[ \t]+"), "removed")])
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="<pad>", unk_token="<unk>",
        bos_token="<|im_start|>", eos_token="<|im_end|>",
        chat_template=(
            "{% for message in messages %}{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + "
            "'<|im_end|>\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
        ),
    )


@pytest.fixture(scope="session")
def local_bertscore_encoder(tmp_path_factory):
    """Encodeur local minimal pour exécuter le vrai BERTScore sans réseau."""
    import torch
    from transformers import BertConfig, BertModel, BertTokenizer

    folder = tmp_path_factory.mktemp("bertscore-encoder")
    vocab = folder / "vocab.txt"
    vocab.write_text("\n".join([
        "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "track", "your", "order", "tomorrow", "online", "return",
        "item", "sunrise", "mountain", "delivery", "help", "please", ".", *map(str, range(40)),
    ]) + "\n", encoding="utf-8")
    tokenizer = BertTokenizer(str(vocab))
    tokenizer.save_pretrained(folder)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = BertModel(BertConfig(
            vocab_size=len(tokenizer), hidden_size=16, num_hidden_layers=5,
            num_attention_heads=2, intermediate_size=24,
        ))
    model.save_pretrained(folder)
    return folder


@pytest.fixture
def offline_bertscore(monkeypatch, local_bertscore_encoder):
    from src import evaluation

    def snapshot(repo_id, *, revision, **options):
        assert repo_id == evaluation.BERTSCORE_MODEL and revision == evaluation.BERTSCORE_REVISION
        return str(local_bertscore_encoder)

    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot)
