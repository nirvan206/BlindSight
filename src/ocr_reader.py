"""
ocr_reader.py — EasyOCR sign reading, designed to run on a background thread.

Design:
  - OCRReader owns a threading.Thread that is started once.
  - The main pipeline posts frames via post_frame(); the thread reads them.
  - Results are written to a shared slot; the main loop reads via get_latest().
  - Runs every OCR_INTERVAL_FRAMES frames to avoid blocking the pipeline.
"""

from __future__ import annotations

import threading
from typing import Optional

import easyocr
import numpy as np

# ── Constants ─────────────────────────────────────────────────────────────────
OCR_INTERVAL_FRAMES: int = 30   # run OCR once every N frames
MIN_CONFIDENCE: float = 0.55    # discard low-confidence text detections
MAX_TEXT_LENGTH: int = 60       # cap to avoid overly verbose narration


class OCRReader:
    """
    Thread-safe EasyOCR wrapper.

    Usage:
        reader = OCRReader()
        reader.start()
        # in main loop:
        reader.post_frame(frame)          # non-blocking
        text = reader.get_latest()        # non-blocking, may be None
        reader.stop()
    """

    def __init__(self) -> None:
        self._reader: easyocr.Reader = easyocr.Reader(
            ["en"],
            gpu=False,
            verbose=False,
        )
        self._frame_slot: Optional[np.ndarray] = None
        self._result_slot: Optional[str] = None
        self._frame_lock = threading.Lock()
        self._result_lock = threading.Lock()
        self._frame_event = threading.Event()
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="ocr-thread")
        self._frame_counter: int = 0

    # ── Public API ────────────────────────────────────────────────────────────

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._frame_event.set()  # unblock thread if waiting

    def post_frame(self, frame: np.ndarray) -> None:
        """Called from main thread every frame; only forwards every OCR_INTERVAL_FRAMES."""
        self._frame_counter += 1
        if self._frame_counter % OCR_INTERVAL_FRAMES != 0:
            return
        with self._frame_lock:
            self._frame_slot = frame.copy()
        self._frame_event.set()

    def get_latest(self) -> Optional[str]:
        """Returns the most recent OCR result, or None if nothing new."""
        with self._result_lock:
            result = self._result_slot
            self._result_slot = None  # consume it
        return result

    # ── Worker ────────────────────────────────────────────────────────────────

    def _run(self) -> None:
        while not self._stop_event.is_set():
            self._frame_event.wait()
            self._frame_event.clear()
            if self._stop_event.is_set():
                break

            with self._frame_lock:
                frame = self._frame_slot

            if frame is None:
                continue

            text = self._read_text(frame)
            if text:
                with self._result_lock:
                    self._result_slot = text

    def _read_text(self, frame: np.ndarray) -> Optional[str]:
        try:
            results = self._reader.readtext(frame, detail=1, paragraph=False)
        except Exception:
            return None

        # Filter by confidence, join all readable fragments
        fragments: list[str] = [
            text.strip()
            for (_bbox, text, conf) in results
            if conf >= MIN_CONFIDENCE and text.strip()
        ]
        if not fragments:
            return None

        joined = " ".join(fragments)
        return joined[:MAX_TEXT_LENGTH] if len(joined) > MAX_TEXT_LENGTH else joined
