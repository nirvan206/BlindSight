"""
pipeline.py — Main loop: camera → YOLO → OCR (background) → narrate → TTS.

Cycle:
  1. Grab frame from webcam.
  2. Run YOLO on every frame.
  3. Post frame to OCR thread (fires every OCR_INTERVAL_FRAMES).
  4. Every NARRATION_INTERVAL seconds, build phrase and speak it.
  5. Draw bounding boxes and update display.
  6. Exit on 'q' keypress.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Optional

import cv2

# Allow src/ imports when run from project root
sys.path.insert(0, str(Path(__file__).parent))

from detector import ObstacleDetector
from display import DisplayWindow
from narrator import Narrator
from ocr_reader import OCRReader
from tts_engine import TTSEngine

# ── Constants ─────────────────────────────────────────────────────────────────
NARRATION_INTERVAL: float = 2.5   # seconds between narrations
CAMERA_INDEX: int = 0             # 0 = default webcam


def run() -> None:
    print("[BlindSight] Initialising models — this may take 30–60 s on first launch…")

    detector = ObstacleDetector()
    ocr = OCRReader()
    narrator = Narrator()
    tts = TTSEngine()
    display = DisplayWindow()

    ocr.start()
    tts.start()

    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print(f"[BlindSight] ERROR — could not open camera index {CAMERA_INDEX}.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    print("[BlindSight] Running. Press 'q' in the video window to quit.")

    last_narration_time: float = 0.0
    last_phrase: Optional[str] = None

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[BlindSight] WARNING — failed to grab frame, retrying…")
                time.sleep(0.05)
                continue

            # ── Detection ─────────────────────────────────────────────────────
            detections = detector.detect(frame)

            # ── OCR (non-blocking post) ───────────────────────────────────────
            ocr.post_frame(frame)
            ocr_text = ocr.get_latest()   # None if no new result

            # ── Narration (rate-limited) ──────────────────────────────────────
            now = time.monotonic()
            if now - last_narration_time >= NARRATION_INTERVAL:
                phrase = narrator.build(detections, ocr_text)
                if phrase:
                    tts.speak(phrase)
                    last_phrase = phrase
                last_narration_time = now

            # ── Display ───────────────────────────────────────────────────────
            keep_running = display.update(frame, detections, last_phrase)
            if not keep_running:
                break

    finally:
        print("[BlindSight] Shutting down…")
        cap.release()
        ocr.stop()
        tts.stop()
        display.close()
        print("[BlindSight] Done.")
