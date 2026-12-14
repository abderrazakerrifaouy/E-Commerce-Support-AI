import json

import pytest
import torch
from safetensors.torch import save_file

from src import inference


@pytest.fixture
def export_dir(tmp_path):
    request = {"model": inference.FINAL_MODEL_NAME}
    files = {
        "config.json": json.dumps({"architectures": ["Qwen2ForCausalLM"]}),
        "generation_config.json": "{}",
        "tokenizer.json": "{}",
        "tokenizer_config.json": "{}",
        "chat_template.jinja": "{{ messages }}",
        "request.json": json.dumps(request),
    }
    for name, content in files.items():
        (tmp_path / name).write_text(content, encoding="utf-8")
    save_file({"model.embed_tokens.weight": torch.ones(1, dtype=torch.bfloat16)}, tmp_path / "model.safetensors")
    manifest = {
        "format": "safetensors", "precision": "bfloat16", "request": request,
        "source": {"base_model": inference.MODEL_ID, "base_revision": inference.MODEL_REVISION, "variant": "lora"},
        "files": {path.name: path.stat().st_size for path in tmp_path.iterdir()},
    }
    inference._write_json(tmp_path / "deployment.json", manifest)
    return tmp_path


def test_prepare_reuses_valid_export_without_loading_base(export_dir, monkeypatch):
    def unexpected(*_):
        pytest.fail("La préparation doit réutiliser l’export.")

    monkeypatch.setattr(inference, "export_final_model", unexpected)
    assert inference.prepare_final_model(export_dir, build_if_missing=True)["precision"] == "bfloat16"


def test_inspect_rejects_export_with_truncated_artifact(export_dir):
    (export_dir / "chat_template.jinja").write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="chat_template.jinja"):
        inference.inspect_final_model(export_dir)


def test_inspect_rejects_same_size_fp16_weights(export_dir):
    save_file({"model.embed_tokens.weight": torch.ones(1, dtype=torch.float16)}, export_dir / "model.safetensors")
    with pytest.raises(ValueError, match="poids Qwen fusionnés en BF16"):
        inference.inspect_final_model(export_dir)


def test_prepare_reports_permission_error_without_attempting_replacement(export_dir, monkeypatch):
    def denied(_):
        raise PermissionError(13, "denied", str(export_dir / "deployment.json"))

    monkeypatch.setattr(inference, "inspect_final_model", denied)
    with pytest.raises(PermissionError, match="droits de lecture") as error:
        inference.prepare_final_model(export_dir, build_if_missing=True)
    assert isinstance(error.value.__cause__, PermissionError)


@pytest.mark.integration
def test_real_final_export_reloads_on_cpu():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    directory = inference.FINAL_MODEL_DIR
    if not directory.exists():
        pytest.skip("requiert l’export local models/final")
    manifest = inference.prepare_final_model(directory)
    threads = torch.get_num_threads()
    torch.set_num_threads(min(4, threads))
    try:
        model = AutoModelForCausalLM.from_pretrained(
            directory, local_files_only=True, dtype=torch.bfloat16, device_map={"": "cpu"}, use_safetensors=True,
        ).eval()
        tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, fix_mistral_regex=False)
        ids = tokenizer.apply_chat_template(manifest["request"]["messages"], tokenize=True, add_generation_prompt=True)
        assert ids == manifest["verification"]["prompt_token_ids"]
        response = inference.generate_responses(
            manifest["request"]["messages"][-1]["content"], model, tokenizer,
            settings=inference.GenerationSettings(max_new_tokens=8),
        )
        assert response.responses[0].text.strip()
    finally:
        torch.set_num_threads(threads)
