"""Lightweight session-grouped Switch 1.3.0 HUD/Party crop classifier with temperature calibration.

Designed for targeted visual component experiments under
``docs/AGENT_HANDOFF.md#decide-what-to-learn-from-switch-footage`` (Steps 3 & 4):
  - Ultra-compact 3-block depthwise/conv CNN (~20k parameters, <0.5 ms CPU inference per crop).
  - Supports temperature scaling (Guo et al., ICML 2017) fit on a held-out calibration split so
    low-confidence frames can abstain / preserve previous state cleanly.
  - Provides exact 1080p-scaled ROI extractors for Switch 1.3.0 battle-HUD cards
    (``ally_a``, ``ally_b``, ``opp_a``, ``opp_b``) and party-screen rows (``row_1..4``).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch import nn

# Switch 1.3.0 battle HUD full-card ROIs (header + HP bar) in 1920x1080 coordinates: (x1, y1, x2, y2)
BATTLE_HUD_CARD_ROIS_1080P: dict[str, tuple[int, int, int, int]] = {
    "ally_a": (45, 755, 455, 865),
    "ally_b": (45, 895, 455, 1005),
    "opp_a": (1465, 755, 1875, 865),
    "opp_b": (1465, 895, 1875, 1005),
}

# Switch 1.3.0 left-column party-screen card ROIs (rows 1..4) in 1920x1080 coordinates: (x1, y1, x2, y2)
PARTY_ROW_ROIS_1080P: dict[int, tuple[int, int, int, int]] = {
    1: (45, 220, 565, 320),
    2: (45, 345, 565, 445),
    3: (45, 470, 565, 570),
    4: (45, 595, 565, 695),
}

CARD_STATE_CLASSES: tuple[str, ...] = ("readable_occupied", "occluded_or_transition", "vacant_empty")
PARTY_ROW_CLASSES: tuple[str, ...] = ("active_card", "bench_alive", "fainted_card", "non_party")


def crop_roi_1080p(frame: np.ndarray, roi: tuple[int, int, int, int], *, size_hw: tuple[int, int] = (40, 144)) -> np.ndarray:
    """Extract a resolution-scaled BGR crop and resize to ``(H, W)`` RGB uint8."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = roi
    sx1 = max(0, min(w - 1, int(round(x1 * w / 1920.0))))
    sy1 = max(0, min(h - 1, int(round(y1 * h / 1080.0))))
    sx2 = max(sx1 + 1, min(w, int(round(x2 * w / 1920.0))))
    sy2 = max(sy1 + 1, min(h, int(round(y2 * h / 1080.0))))
    crop = frame[sy1:sy2, sx1:sx2]
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (size_hw[1], size_hw[0]), interpolation=cv2.INTER_AREA)
    return resized


def preprocess_crop_rgb(rgb_uint8: np.ndarray) -> torch.Tensor:
    """Convert ``(H, W, 3)`` uint8 RGB crop to normalized float32 ``(3, H, W)`` tensor."""
    arr = np.asarray(rgb_uint8, dtype=np.float32) / 255.0
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())


class TinyCropCNN(nn.Module):
    """Compact 3-stage CNN (~22k params) for Switch 1.3.0 HUD/party crop state classification."""

    def __init__(self, num_classes: int, *, base_channels: int = 16):
        super().__init__()
        c = int(base_channels)
        self.num_classes = int(num_classes)
        self.features = nn.Sequential(
            nn.Conv2d(3, c, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
            nn.Conv2d(c, c * 2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(c * 2, c * 4, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c * 4),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.head = nn.Linear(c * 4, self.num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.features(x).flatten(1)
        return self.head(z)


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Fit post-hoc scalar temperature ``T > 0`` minimizing NLL on a calibration split (Guo et al. 2017)."""
    if len(labels) < 4:
        return 1.0
    with torch.inference_mode(False):
        with torch.enable_grad():
            logits_det = logits.detach().clone().to(dtype=torch.float32)
            labels_det = labels.detach().clone().to(dtype=torch.long)
            log_t = torch.zeros(1, dtype=torch.float32, requires_grad=True)
            opt = torch.optim.LBFGS([log_t], lr=0.25, max_iter=40)
            loss_fn = nn.CrossEntropyLoss()

            def _closure():
                opt.zero_grad()
                t = torch.exp(log_t).clamp(0.15, 10.0)
                loss = loss_fn(logits_det / t, labels_det)
                loss.backward()
                return loss

            opt.step(_closure)
            return float(torch.exp(log_t.detach()).clamp(0.15, 10.0).item())


def compute_ece(probs: np.ndarray, labels: np.ndarray, *, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) over ``n_bins`` confidence bins."""
    if len(labels) == 0:
        return 0.0
    confs = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    accs = (preds == labels).astype(np.float64)
    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        in_bin = (confs > lo) & (confs <= hi) if b > 0 else (confs >= lo) & (confs <= hi)
        if np.any(in_bin):
            ece += (in_bin.mean()) * abs(float(accs[in_bin].mean()) - float(confs[in_bin].mean()))
    return round(float(ece), 5)


@dataclass
class CropPrediction:
    label: str
    confidence: float
    probs: dict[str, float]


class CalibratedCropClassifier:
    """CPU-fast inference wrapper for a saved ``TinyCropCNN`` checkpoint."""

    def __init__(
        self,
        model: TinyCropCNN,
        classes: tuple[str, ...],
        *,
        temperature: float = 1.0,
        size_hw: tuple[int, int] = (40, 144),
        device: str = "cpu",
    ):
        self.model = model.to(device).eval()
        self.classes = tuple(classes)
        self.temperature = float(temperature)
        self.size_hw = tuple(size_hw)
        self.device = device

    @classmethod
    def load(cls, path: Path, *, device: str = "cpu") -> "CalibratedCropClassifier":
        raw = torch.load(path, weights_only=True, map_location="cpu")
        classes = tuple(raw["classes"])
        mdl = TinyCropCNN(len(classes), base_channels=int(raw.get("base_channels", 16)))
        mdl.load_state_dict(raw["model"], strict=True)
        return cls(
            mdl,
            classes,
            temperature=float(raw.get("temperature", 1.0)),
            size_hw=tuple(raw.get("size_hw", (40, 144))),
            device=device,
        )

    def save(self, path: Path, extra_meta: dict[str, Any] | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": self.model.state_dict(),
            "classes": list(self.classes),
            "temperature": self.temperature,
            "size_hw": list(self.size_hw),
            "base_channels": 16,
            **(extra_meta or {}),
        }
        torch.save(payload, path)

    @torch.inference_mode()
    def predict_rgb(self, rgb_uint8: np.ndarray) -> CropPrediction:
        if rgb_uint8.shape[:2] != self.size_hw:
            rgb_uint8 = cv2.resize(rgb_uint8, (self.size_hw[1], self.size_hw[0]), interpolation=cv2.INTER_AREA)
        x = preprocess_crop_rgb(rgb_uint8)[None].to(self.device)
        logits = self.model(x) / max(self.temperature, 1e-4)
        p = torch.softmax(logits, dim=-1)[0].cpu().numpy()
        best = int(np.argmax(p))
        return CropPrediction(
            label=self.classes[best],
            confidence=float(p[best]),
            probs={c: round(float(p[i]), 4) for i, c in enumerate(self.classes)},
        )
