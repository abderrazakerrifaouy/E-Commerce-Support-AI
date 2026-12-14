import json

import pytest

from src import inference


@pytest.mark.parametrize("options", [{"max_new_tokens": 0}, {"max_new_tokens": 2.5}, {"batch_size": True}])
def test_generation_settings_require_positive_integer_counts(options):
    with pytest.raises(ValueError, match="entiers strictement positifs"):
        inference.GenerationSettings(**options)


def test_missing_adapter_export_raises_file_not_found(tmp_path):
    (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="Export PEFT incomplet"):
        inference.load_adapter_model(tmp_path)


def test_invalid_adapter_config_is_rejected(tmp_path):
    (tmp_path / "adapter_config.json").write_text("[]", encoding="utf-8")
    (tmp_path / "adapter_model.safetensors").touch()
    with pytest.raises(ValueError, match="révision Qwen attendue"):
        inference.load_adapter_model(tmp_path)


@pytest.mark.parametrize("override", [
    {"base_model_name_or_path": "other-base"}, {"revision": "other-revision"}, {"peft_type": "PREFIX_TUNING"},
])
def test_adapter_for_other_base_or_peft_method_is_rejected_before_loading(tmp_path, monkeypatch, override):
    metadata = {"base_model_name_or_path": inference.MODEL_ID, "revision": inference.MODEL_REVISION, "peft_type": "LORA"}
    (tmp_path / "adapter_config.json").write_text(json.dumps(metadata | override), encoding="utf-8")
    (tmp_path / "adapter_model.safetensors").touch()
    monkeypatch.setattr(inference, "load_base_model", lambda **kwargs: pytest.fail("Chargement inattendu du modèle de base"))
    with pytest.raises(ValueError, match="révision Qwen attendue"):
        inference.load_adapter_model(tmp_path)
