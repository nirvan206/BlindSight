"""
narrator.py — Builds a short spoken sentence from detections + OCR text.

Rules:
  - Max 2 YOLO detections mentioned per cycle (to keep it brief).
  - OCR text appended if present: "Sign reads <text>."
  - Deduplication: skip TTS if the sentence matches the last one spoken.
  - All output strings are imperative and positional.
"""

from __future__ import annotations

from typing import Optional

from detector import Detection

# ── Constants ─────────────────────────────────────────────────────────────────
MAX_SPOKEN_DETECTIONS: int = 2


class Narrator:
    """Stateful narrator that deduplicates consecutive identical phrases."""

    def __init__(self) -> None:
        self._last_phrase: Optional[str] = None

    def build(
        self,
        detections: list[Detection],
        ocr_text: Optional[str],
    ) -> Optional[str]:
        """
        Combine YOLO detections and OCR text into one short sentence.
        Returns None if the result is identical to the previous phrase
        (to avoid repeating the same thing twice in a row).
        """
        parts: list[str] = []

        for det in detections[:MAX_SPOKEN_DETECTIONS]:
            parts.append(f"{det.label} {det.direction}, {det.distance}")

        if ocr_text:
            parts.append(f"sign reads: {ocr_text}")

        if not parts:
            return None

        phrase = ". ".join(parts) + "."
        phrase = phrase[0].upper() + phrase[1:]  # sentence-case

        if phrase == self._last_phrase:
            return None  # skip duplicate

        self._last_phrase = phrase
        return phrase
