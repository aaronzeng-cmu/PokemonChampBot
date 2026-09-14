from __future__ import annotations

from scripts.run_ma_sequential_ablation import _base_train_command


def test_base_command_keeps_mb_authoritative_and_conditioned(tmp_path) -> None:
    command = _base_train_command(
        manifest=tmp_path / "manifest.json",
        source="reg_mb_typed_v3",
        seed=7,
        epochs=3,
        max_updates=500,
        batch_size=512,
        learning_rate=2e-5,
        init_model=tmp_path / "init.pt",
        out=tmp_path / "out.pt",
        checkpoint_dir=tmp_path / "checkpoints",
        log_dir=tmp_path / "logs",
        typed_vocab=tmp_path / "vocab.json",
        device="cpu",
    )
    assert command[command.index("--measurement-source") + 1] == "reg_mb_typed_v3"
    assert "--slot1-conditioned" in command
    assert "--mechanics-encoding" in command
    assert command[command.index("--max-updates") + 1] == "500"
    assert "--pretrain-source" not in command
