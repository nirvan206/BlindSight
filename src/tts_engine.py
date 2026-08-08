"""
tts_engine.py — pyttsx3 (Windows SAPI) TTS with a non-blocking audio queue.

pyttsx3 owns its own engine thread internally; we drive it from a dedicated
daemon thread so speak() is always non-blocking to the main pipeline loop.

Note: pyttsx3's runAndWait() must be called from the same thread that called
      engine.say() — hence the single dedicated worker thread.
"""

from __future__ import annotations

import queue
import threading
import time
from typing import Final

import pyttsx3

# ── Constants ─────────────────────────────────────────────────────────────────
MIN_GAP_SECONDS: Final[float] = 0.3    # silence between utterances
QUEUE_MAX: Final[int] = 2              # drop stale phrases if queue backs up
SPEECH_RATE: Final[int] = 165          # words per minute (default ~200, slightly slower)
SPEECH_VOLUME: Final[float] = 1.0      # 0.0 – 1.0


class TTSEngine:
    """
    Offline Windows SAPI TTS with a queued, non-blocking speak() interface.

    Usage:
        engine = TTSEngine()
        engine.start()
        engine.speak("Person ahead, 1 metre.")
        engine.stop()
    """

    def __init__(self) -> None:
        self._queue: queue.Queue[str] = queue.Queue(maxsize=QUEUE_MAX)
        self._stop_event = threading.Event()
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="tts-thread"
        )

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        try:
            self._queue.put_nowait("__STOP__")
        except queue.Full:
            pass

    def speak(self, phrase: str) -> None:
        """Post phrase to queue. Drops oldest if queue is full."""
        try:
            self._queue.put_nowait(phrase)
        except queue.Full:
            try:
                self._queue.get_nowait()  # discard oldest
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(phrase)
            except queue.Full:
                pass

    # ── Worker ────────────────────────────────────────────────────────────────

    def _run(self) -> None:
        # pyttsx3 engine must be created on the same thread it's used from.
        engine = pyttsx3.init()
        engine.setProperty("rate", SPEECH_RATE)
        engine.setProperty("volume", SPEECH_VOLUME)

        # Pick a clear English voice if available
        voices = engine.getProperty("voices")
        for voice in voices:
            if "zira" in voice.name.lower() or "david" in voice.name.lower():
                engine.setProperty("voice", voice.id)
                break

        while not self._stop_event.is_set():
            try:
                phrase = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue

            if phrase == "__STOP__" or self._stop_event.is_set():
                break

            engine.say(phrase)
            engine.runAndWait()
            time.sleep(MIN_GAP_SECONDS)

        engine.stop()
