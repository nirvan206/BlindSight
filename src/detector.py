"""
detector.py — YOLOv8 obstacle detection wrapper.

Responsibilities:
  - Run YOLOv8n inference on a single BGR frame.
  - Estimate distance (bounding-box height ratio) and direction (x-centre ratio).
  - Return a prioritised list of Detection dataclasses, capped at MAX_DETECTIONS.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import cv2
import numpy as np
from ultralytics import YOLO

# ── Constants ─────────────────────────────────────────────────────────────────

MODEL_PATH: Final[Path] = Path(__file__).parent.parent / "models" / "yolov8n.pt"
CONF_THRESHOLD: Final[float] = 0.45
MAX_DETECTIONS: Final[int] = 3
IOU_THRESHOLD: Final[float] = 0.50

# COCO classes we care about, ordered by hazard priority (lower index = higher priority)
PRIORITY_CLASSES: Final[list[str]] = [
    "motorcycle", "bicycle", "car", "bus", "truck",  # moving vehicles
    "person",                                          # people
    "dog", "cat",                                      # animals
    "chair", "bench", "potted plant", "fire hydrant",  # stationary obstacles
    "traffic light", "stop sign",                      # road signs
]

# Relative box height → distance bucket
_DISTANCE_BUCKETS: Final[list[tuple[float, str]]] = [
    (0.55, "less than 1 metre"),
    (0.35, "about 1 metre"),
    (0.20, "1 to 2 metres"),
    (0.10, "2 to 3 metres"),
]


# ── Dataclass ─────────────────────────────────────────────────────────────────

@dataclass(frozen=True, order=False)
class Detection:
    label: str
    priority: int          # lower = more urgent
    direction: str         # "on your left" | "ahead" | "on your right"
    distance: str          # human-readable distance string
    confidence: float
    box_xyxy: tuple[int, int, int, int]  # for drawing


# ── Helper functions ──────────────────────────────────────────────────────────

def _estimate_distance(box_h: int, frame_h: int) -> str:
    ratio = box_h / frame_h
    for threshold, label in _DISTANCE_BUCKETS:
        if ratio >= threshold:
            return label
    return "far away"


def _estimate_direction(box_cx: int, frame_w: int) -> str:
    third = frame_w / 3
    if box_cx < third:
        return "on your left"
    if box_cx > 2 * third:
        return "on your right"
    return "ahead"


def _priority(label: str) -> int:
    try:
        return PRIORITY_CLASSES.index(label)
    except ValueError:
        return len(PRIORITY_CLASSES)  # unknown class — lowest priority


# ── Main class ────────────────────────────────────────────────────────────────

class ObstacleDetector:
    """Thin wrapper around YOLOv8n that returns prioritised Detection objects."""

    def __init__(self) -> None:
        self._model = YOLO(str(MODEL_PATH))  # auto-downloads on first call

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """
        Run inference on *frame* (BGR numpy array).
        Returns up to MAX_DETECTIONS detections sorted by priority.
        """
        h, w = frame.shape[:2]
        results = self._model(
            frame,
            conf=CONF_THRESHOLD,
            iou=IOU_THRESHOLD,
            verbose=False,
        )

        detections: list[Detection] = []
        for box in results[0].boxes:
            label: str = results[0].names[int(box.cls[0])]
            x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
            cx = (x1 + x2) // 2
            box_h = y2 - y1
            conf = float(box.conf[0])

            detections.append(Detection(
                label=label,
                priority=_priority(label),
                direction=_estimate_direction(cx, w),
                distance=_estimate_distance(box_h, h),
                confidence=conf,
                box_xyxy=(x1, y1, x2, y2),
            ))

        # Sort by priority, then by confidence descending, cap at MAX_DETECTIONS
        detections.sort(key=lambda d: (d.priority, -d.confidence))
        return detections[:MAX_DETECTIONS]
