from __future__ import annotations

import pytest

from src.core.model.transformer_bot import (
    VGCBehaviorCloner,
    VGCBehaviorClonerConfig,
    assert_runtime_feature_contract,
    load_model,
    save_model,
)
from src.core.training.data_contract import build_feature_contract, contract_fingerprint


def test_feature_contract_rejects_missing_typed_vocab(tmp_path):
    with pytest.raises(FileNotFoundError, match="does not exist"):
        build_feature_contract(typed_vocab_path=tmp_path / "missing.json")


def test_feature_contract_uses_model_action_size_for_singles(tmp_path):
    model = VGCBehaviorCloner(
        VGCBehaviorClonerConfig(action_space="singles", action_size=18, n_tokens=13)
    )
    path = tmp_path / "singles.pt"
    save_model(model, path)
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=False)
    contract = payload["extra"]["feature_contract"]
    assert contract["action_size"] == 18
    assert contract["n_tokens"] == 13
    assert payload["extra"]["feature_contract_sha256"] == contract_fingerprint(contract)


def test_save_model_rejects_stale_contract_hash(tmp_path):
    model = VGCBehaviorCloner()
    with pytest.raises(ValueError, match="hash does not match"):
        save_model(
            model,
            tmp_path / "bad.pt",
            extra={
                "feature_contract": build_feature_contract(),
                "feature_contract_sha256": "stale",
            },
        )


def test_load_model_rejects_stale_contract_hash(tmp_path):
    model = VGCBehaviorCloner()
    path = tmp_path / "model.pt"
    save_model(model, path)
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=False)
    payload["extra"]["feature_contract_sha256"] = "stale"
    torch.save(payload, path)
    with pytest.raises(ValueError, match="hash mismatch"):
        load_model(path)


def test_runtime_contract_rejects_changed_tokenizer_settings(tmp_path, monkeypatch):
    vocab = tmp_path / "vocab.json"
    vocab.write_text(
        '{"fields":{"species":{"pikachu":1},"move":{},"ability":{},"item":{}}}',
        encoding="utf-8",
    )
    monkeypatch.setenv("POKEMON_TYPED_VOCAB", str(vocab))
    monkeypatch.setenv("POKEMON_MECHANICS_ENCODING", "1")
    model = VGCBehaviorCloner()
    path = tmp_path / "typed.pt"
    save_model(
        model,
        path,
        extra={
            "feature_contract": build_feature_contract(
                typed_vocab_path=vocab,
                mechanics_encoding=True,
            )
        },
    )
    restored = load_model(path)
    assert assert_runtime_feature_contract(restored)
    monkeypatch.delenv("POKEMON_TYPED_VOCAB")
    monkeypatch.delenv("POKEMON_MECHANICS_ENCODING")
    with pytest.raises(ValueError, match="feature contract mismatch"):
        assert_runtime_feature_contract(restored)
