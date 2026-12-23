"""Loader checks on a tiny checkpoint written to a temporary folder."""
import json

import pytest
import torch
from safetensors.torch import save_file

from secondwind.shared_weights import shared_weights_dir
from secondwind.weights import DEFAULT_MODEL_DIR, load_model, model_dir
from tiny import TINY_CONFIG, make_tiny_model


def write_checkpoint(path, state):
    (path / "config.json").write_text(json.dumps(TINY_CONFIG), encoding="utf-8")
    save_file(state, str(path / "model.safetensors"))


def bf16_state():
    return {name: value.to(torch.bfloat16) for name, value in make_tiny_model().state_dict().items()}


def test_bf16_checkpoint_loads_exactly_as_float32(tmp_path):
    saved = bf16_state()
    write_checkpoint(tmp_path, saved)
    loaded = load_model(tmp_path).state_dict()
    assert loaded.keys() == saved.keys()
    for name, value in loaded.items():
        assert value.dtype == torch.float32
        assert torch.equal(value, saved[name].float())


@pytest.mark.parametrize("change", ["missing", "extra"])
def test_wrong_tensor_names_are_rejected(tmp_path, change):
    state = bf16_state()
    if change == "missing":
        del state["model.norm.weight"]
    else:
        state["model.unknown.weight"] = torch.zeros(1)
    write_checkpoint(tmp_path, state)
    with pytest.raises(RuntimeError, match="model.norm.weight|model.unknown.weight"):
        load_model(tmp_path)


def test_environment_variable_overrides_default_folder(tmp_path, monkeypatch):
    monkeypatch.delenv("SECONDWIND_MODEL_DIR", raising=False)
    assert model_dir() == DEFAULT_MODEL_DIR
    monkeypatch.setenv("SECONDWIND_MODEL_DIR", str(tmp_path))
    assert model_dir() == tmp_path
    with pytest.raises(FileNotFoundError, match="secondwind.download_model"):
        load_model()


def test_shared_float32_copy_matches_and_is_refreshed(tmp_path, monkeypatch):
    source, target = tmp_path / "source", tmp_path / "shared"
    source.mkdir()
    monkeypatch.setenv("SECONDWIND_MODEL_DIR", str(source))
    saved = bf16_state()
    write_checkpoint(source, saved)
    loaded = load_model(shared_weights_dir(target)).state_dict()
    assert all(torch.equal(value, saved[name].float()) for name, value in loaded.items())

    inode = (target / "model.safetensors").stat().st_ino
    shared_weights_dir(target)
    assert (target / "model.safetensors").stat().st_ino == inode  # Reused, not rewritten.

    saved["model.norm.weight"] += 1
    write_checkpoint(source, saved)
    refreshed = load_model(shared_weights_dir(target)).state_dict()
    assert torch.equal(refreshed["model.norm.weight"], saved["model.norm.weight"].float())
    assert [path.name for path in target.glob("partial-*")] == []
