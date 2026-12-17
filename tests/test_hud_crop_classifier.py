"""Unit tests for lightweight Switch HUD crop classifier and temperature calibration."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.cv_bridge.hud_crop_classifier import (
    BATTLE_HUD_CARD_ROIS_1080P,
    CARD_STATE_CLASSES,
    CalibratedCropClassifier,
    TinyCropCNN,
    compute_ece,
    crop_roi_1080p,
    fit_temperature,
)


def test_tiny_crop_cnn_calibration_and_roundtrip(tmp_path: Path):
    torch.manual_seed(42)
    mdl = TinyCropCNN(len(CARD_STATE_CLASSES), base_channels=16).eval()
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    frame[760:860, 50:450] = (180, 90, 40)
    crop = crop_roi_1080p(frame, BATTLE_HUD_CARD_ROIS_1080P["ally_a"])
    assert crop.shape == (40, 144, 3)

    # Fit temperature scaling on synthetic overconfident logits
    logits = torch.tensor([[6.0, -2.0, -3.0], [-2.0, 5.0, -1.0], [3.0, 1.0, -2.0], [-1.0, -2.0, 4.0]])
    labels = torch.tensor([0, 1, 1, 2], dtype=torch.long)
    temp = fit_temperature(logits, labels)
    assert 0.15 <= temp <= 10.0

    probs_before = torch.softmax(logits, dim=-1).numpy()
    probs_after = torch.softmax(logits / temp, dim=-1).numpy()
    ece_before = compute_ece(probs_before, labels.numpy())
    ece_after = compute_ece(probs_after, labels.numpy())
    assert 0.0 <= ece_before <= 1.0
    assert 0.0 <= ece_after <= 1.0

    clf = CalibratedCropClassifier(mdl, CARD_STATE_CLASSES, temperature=temp)
    pred1 = clf.predict_rgb(crop)
    assert pred1.label in CARD_STATE_CLASSES
    assert abs(sum(pred1.probs.values()) - 1.0) < 0.01

    ckpt = tmp_path / "crop_cnn.pt"
    clf.save(ckpt)
    loaded = CalibratedCropClassifier.load(ckpt)
    pred2 = loaded.predict_rgb(crop)
    assert pred2.label == pred1.label
    assert abs(pred2.confidence - pred1.confidence) < 1e-5
