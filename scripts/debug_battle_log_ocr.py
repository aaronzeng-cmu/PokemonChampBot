"""Compare battle-log OCR preprocessing on saved screenshots or synthetic frames.

Usage (from repo root, PokemonChampBot env active):

    python scripts/debug_battle_log_ocr.py
    python scripts/debug_battle_log_ocr.py --image path/to/crop.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cv_bridge.log_ocr_preprocess import preprocess_log_box_for_ocr  # noqa: E402
from src.cv_bridge.battle_log_parser import refine_ocr_log_text  # noqa: E402


def _synthetic_frames(n: int = 8) -> list[np.ndarray]:
    rng = np.random.default_rng(42)
    h, w = 48, 240
    frames = []
    for i in range(n):
        bg = rng.integers(30, 200, (h, w, 3), dtype=np.uint8)
        bg = np.roll(bg, i * 4, axis=1)
        cv2.putText(
            bg,
            "Gyarados used Whirlpool!",
            (4, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        frames.append(bg)
    return frames


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="Single BGR crop to preprocess")
    parser.add_argument("--out", type=Path, default=Path("logs/cv_bridge/debug_log_ocr.png"))
    args = parser.parse_args()

    if args.image and args.image.is_file():
        img = cv2.imread(str(args.image))
        frames = [img] if img is not None else []
    else:
        frames = _synthetic_frames()

    if not frames:
        print("No frames to process.")
        return

    processed = preprocess_log_box_for_ocr(frames)
    if processed is None:
        print("Preprocess returned None.")
        return

    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), processed)
    print(f"Wrote preprocessed image to {args.out.resolve()}")

    try:
        import easyocr

        reader = easyocr.Reader(["en"], gpu=False, verbose=False)
        rgb = cv2.cvtColor(processed, cv2.COLOR_GRAY2RGB)
        raw = " ".join(reader.readtext(rgb, detail=0)).strip()
        refined = refine_ocr_log_text(raw, species_hints=["gyarados"], move_hints=["whirlpool"])
        print(f"raw OCR:     {raw!r}")
        print(f"refined:     {refined!r}")
    except Exception as exc:
        print(f"(EasyOCR skipped: {exc})")


if __name__ == "__main__":
    main()
