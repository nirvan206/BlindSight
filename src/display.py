"""
display.py — OpenCV window management + bounding box drawing.

Draws:
  - Coloured bounding boxes labelled with class + direction + distance.
  - A status bar at the bottom showing the last spoken phrase.
  - FPS counter top-left.
"""

from __future__ import annotations

import time
from typing import Optional

import cv2
import numpy as np

from detector import Detection

# ── Palette (BGR) ─────────────────────────────────────────────────────────────
_VEHICLE_COLOR = (50, 50, 230)    # red-ish  → vehicles
_PERSON_COLOR  = (50, 200, 50)    # green    → people
_DEFAULT_COLOR = (200, 160, 50)   # blue     → everything else
_TEXT_COLOR    = (255, 255, 255)
_BAR_COLOR     = (20, 20, 20)

_VEHICLE_LABELS = {"motorcycle", "bicycle", "car", "bus", "truck"}

WINDOW_NAME = "BlindSight — Obstacle View"


def _box_color(label: str) -> tuple[int, int, int]:
    if label in _VEHICLE_LABELS:
        return _VEHICLE_COLOR
    if label == "person":
        return _PERSON_COLOR
    return _DEFAULT_COLOR


class DisplayWindow:
    """Wraps OpenCV named window. Call update() every frame."""

    def __init__(self) -> None:
        self._fps_times: list[float] = []
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_NAME, 960, 560)

    def update(
        self,
        frame: np.ndarray,
        detections: list[Detection],
        last_phrase: Optional[str],
    ) -> bool:
        """
        Draw boxes and overlay onto *frame*, show in window.
        Returns False if the user pressed 'q' (quit signal).
        """
        canvas = frame.copy()
        self._draw_boxes(canvas, detections)
        self._draw_fps(canvas)
        self._draw_status_bar(canvas, last_phrase)

        cv2.imshow(WINDOW_NAME, canvas)
        key = cv2.waitKey(1) & 0xFF
        return key != ord("q")

    def close(self) -> None:
        cv2.destroyAllWindows()

    # ── Private helpers ───────────────────────────────────────────────────────

    def _draw_boxes(self, canvas: np.ndarray, detections: list[Detection]) -> None:
        for det in detections:
            x1, y1, x2, y2 = det.box_xyxy
            color = _box_color(det.label)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

            label_text = f"{det.label} | {det.direction} | {det.distance}"
            text_size, _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            tw, th = text_size

            # Background pill for text
            cv2.rectangle(canvas, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
            cv2.putText(
                canvas, label_text,
                (x1 + 3, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, _TEXT_COLOR, 1, cv2.LINE_AA,
            )

    def _draw_fps(self, canvas: np.ndarray) -> None:
        now = time.monotonic()
        self._fps_times.append(now)
        self._fps_times = [t for t in self._fps_times if now - t < 1.0]
        fps = len(self._fps_times)
        cv2.putText(
            canvas, f"FPS: {fps}",
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 120), 1, cv2.LINE_AA,
        )

    def _draw_status_bar(self, canvas: np.ndarray, phrase: Optional[str]) -> None:
        h, w = canvas.shape[:2]
        bar_h = 32
        cv2.rectangle(canvas, (0, h - bar_h), (w, h), _BAR_COLOR, -1)
        text = phrase if phrase else "Listening…"
        cv2.putText(
            canvas, text,
            (10, h - 9),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, _TEXT_COLOR, 1, cv2.LINE_AA,
        )
