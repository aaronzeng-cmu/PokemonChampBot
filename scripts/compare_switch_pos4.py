"""Click Switch in on the pos-4 reference screenshot and compare to bot tap.

Usage (PokemonChampBot env)::

    python scripts/compare_switch_pos4.py
    python scripts/compare_switch_pos4.py --image logs/cv_bridge/screenshots/20260629_234436_switch_pos4.png
    python scripts/compare_switch_pos4.py --apply

Left-click = your Switch in point (green).
Shows current bot tap in red and slot_4 in yellow.
Press S to print offset, A to apply into ui_coordinates.json, Q to quit.

Uses tkinter (not OpenCV highgui) so it works with headless opencv-python builds.
"""

from __future__ import annotations

import argparse
import json
import sys
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import cv2
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cv_bridge.action_executor import ActionExecutor  # noqa: E402

_DEFAULT_IMAGE = ROOT / "logs/cv_bridge/screenshots/20260629_234436_switch_pos4.png"
_COORDS = ROOT / "src/cv_bridge/ui_coordinates.json"


def _apply_offset(ox: int, oy: int) -> None:
    data = json.loads(_COORDS.read_text(encoding="utf-8"))
    for section in ("force_switch", "switch"):
        popup = data["shared"]["battle"][section]["popup_offset"]
        popup.setdefault("above", {})
        popup["above"]["switch_in"] = [ox, oy]
        # Keep cancel y unless user also annotated it; only update switch_in here.
    _COORDS.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote above.switch_in = [{ox}, {oy}] into force_switch + switch popup_offset")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=_DEFAULT_IMAGE)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="After click, write offset into ui_coordinates.json (also press A in the window).",
    )
    args = parser.parse_args()

    if not args.image.is_file():
        raise SystemExit(f"Image not found: {args.image}")

    frame = cv2.imread(str(args.image))
    if frame is None:
        raise SystemExit(f"Could not read {args.image}")

    img_h, img_w = frame.shape[:2]
    ex = ActionExecutor(battle_format="doubles")
    force = ex.coords["shared"]["battle"]["force_switch"]
    sx, sy = int(force["slot_4"][0]), int(force["slot_4"][1])
    bot = ex.switch_row_confirm_taps(4)[-1]
    bx, by = bot.x, bot.y

    manual: list[int | None] = [None, None]  # mutable for closures
    auto_apply = args.apply

    print(f"Image: {args.image}")
    print(f"BOT switch_in tap: ({bx}, {by})  [= slot_4 ({sx},{sy}) + offset]")
    print("Click the center of the Switch in button.")
    print("Keys: S=print offset | A=apply | Q=quit")

    root = tk.Tk()
    root.title("compare_switch_pos4 — click Switch in | S=print | A=apply | Q=quit")

    header = ttk.Frame(root, padding=8)
    header.pack(fill=tk.X)
    status_var = tk.StringVar(
        value="Left-click Switch in center | S=print | A=apply offset | Q=quit"
    )
    ttk.Label(header, textvariable=status_var, font=("Segoe UI", 10)).pack(anchor=tk.W)
    ttk.Label(
        header,
        text=f"slot_4=({sx},{sy})  BOT=({bx},{by})  image={args.image.name}",
        foreground="#666666",
    ).pack(anchor=tk.W)

    canvas_frame = ttk.Frame(root, padding=8)
    canvas_frame.pack(fill=tk.BOTH, expand=True)

    max_w, max_h = 1280, 720
    scale = min(max_w / img_w, max_h / img_h, 1.0)
    disp_w, disp_h = int(img_w * scale), int(img_h * scale)

    canvas = tk.Canvas(
        canvas_frame,
        width=disp_w,
        height=disp_h,
        highlightthickness=1,
        highlightbackground="#444",
    )
    canvas.pack()

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb).resize((disp_w, disp_h), Image.Resampling.LANCZOS)
    photo = ImageTk.PhotoImage(pil_image)
    canvas.create_image(0, 0, anchor=tk.NW, image=photo, tags="bg")
    canvas.image = photo  # keep reference

    marker_ids: list[int] = []

    def to_image(cx: int, cy: int) -> tuple[int, int]:
        return int(round(cx / scale)), int(round(cy / scale))

    def to_canvas(x: int, y: int) -> tuple[int, int]:
        return int(round(x * scale)), int(round(y * scale))

    def add_marker(x: int, y: int, *, outline: str, label: str) -> None:
        cx, cy = to_canvas(x, y)
        r = max(6, int(round(12 * scale)))
        marker_ids.append(
            canvas.create_oval(cx - r, cy - r, cx + r, cy + r, outline=outline, width=2)
        )
        marker_ids.append(
            canvas.create_text(
                cx + 14,
                cy,
                text=label,
                fill=outline,
                anchor=tk.W,
                font=("Segoe UI", 10, "bold"),
            )
        )

    def redraw_markers() -> None:
        for mid in marker_ids:
            canvas.delete(mid)
        marker_ids.clear()
        add_marker(sx, sy, outline="#ffff00", label=f"slot_4 ({sx},{sy})")
        add_marker(bx, by, outline="#ff4444", label=f"BOT switch_in ({bx},{by})")
        mx, my = manual
        if mx is not None and my is not None:
            add_marker(mx, my, outline="#44ff44", label=f"YOU ({mx},{my})")
            bcx, bcy = to_canvas(bx, by)
            mcx, mcy = to_canvas(mx, my)
            marker_ids.append(
                canvas.create_line(bcx, bcy, mcx, mcy, fill="#ffffff", width=1)
            )
            status_var.set(
                f"YOU=({mx},{my}) offset=({mx - sx},{my - sy})  "
                f"delta bot->you=({mx - bx},{my - by}) px  | S=print A=apply Q=quit"
            )

    def on_click(event: tk.Event) -> None:  # type: ignore[type-arg]
        x, y = to_image(int(event.x), int(event.y))
        x = max(0, min(img_w - 1, x))
        y = max(0, min(img_h - 1, y))
        manual[0], manual[1] = x, y
        ox, oy = x - sx, y - sy
        print(f"YOU click  ({x}, {y})")
        print(f"slot_4     ({sx}, {sy})")
        print(f"BOT tap    ({bx}, {by})  offset from slot_4 ({bx - sx}, {by - sy})")
        print(f"YOU offset ({ox}, {oy})  from slot_4")
        print(f"delta bot->you ({x - bx}, {y - by}) px")
        print(f"pixel BGR at YOU: {frame[y, x].tolist()}  at BOT: {frame[by, bx].tolist()}")
        redraw_markers()
        if auto_apply:
            _apply_offset(ox, oy)

    def on_key(event: tk.Event) -> None:  # type: ignore[type-arg]
        key = (event.keysym or "").lower()
        char = (event.char or "").lower()
        mx, my = manual
        if key in ("q", "escape") or char == "q":
            root.destroy()
            return
        if (key == "s" or char == "s") and mx is not None and my is not None:
            print(f"offset to use: [{mx - sx}, {my - sy}]")
        if (key == "a" or char == "a") and mx is not None and my is not None:
            _apply_offset(mx - sx, my - sy)

    canvas.bind("<Button-1>", on_click)
    root.bind("<Key>", on_key)
    redraw_markers()
    root.mainloop()


if __name__ == "__main__":
    main()
