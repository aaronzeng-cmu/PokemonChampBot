# Action Output Space

The active doubles policy predicts one canonical action for each active Pokémon.

## Model outputs

Each Transformer forward pass returns two logits tensors:

- Slot A: 107 action scores
- Slot B: 107 action scores

The canonical per-slot indices follow poke-env's Gen 9 doubles layout:

| Range | Meaning |
|-------|---------|
| `0` | Pass |
| `1–6` | Switch to a roster slot |
| `7–106` | Move slot, target, and optional transformation offset |

Training stores two labels and two 107-entry legality masks. Inference selects
Slot A under its mask, rebuilds Slot B's mask with the selected Slot A action,
then selects Slot B. That second masking step enforces joint constraints such as
preventing both active Pokémon from switching to the same bench Pokémon.

## Compatibility helpers

`src/doubles/data/action_space_spec.py` retains `encode_combo` and
`decode_combo` helpers because replay metadata, request auditing, and some
poke-env team-preview utilities still serialize an action pair as
`slot_a * 107 + slot_b`. This flattened value is not the model's output head.

The executable sources of truth are:

- `src/doubles/data/action_space_spec.py` for index semantics
- `src/doubles/data/log_action_mask.py` for structured-state masks
- `src/doubles/battle/canonical_inference.py` for poke-env translation
- `src/cv_bridge/bc_policy.py` for live masked inference
