"""
mic.py — Microphone Capture
=============================
Opens a sounddevice InputStream and routes frames to a callback.

This module handles the low-level PortAudio interaction so higher-level
code (the VAD loop) never touches sounddevice directly.

Usage
-----
    mic = MicStream(sample_rate=16000, frame_duration_ms=30)
    mic.start(on_frame=my_callback)   # callback receives np.ndarray
    ...
    mic.stop()
"""

from __future__ import annotations

import threading
from typing import Callable

import numpy as np
import sounddevice as sd


class MicStream:
    """
    Microphone capture wrapper around sounddevice.InputStream.

    Parameters
    ----------
    sample_rate : int
        Audio sample rate in Hz.  16 kHz is the standard for speech.
    frame_duration_ms : int
        Duration of each audio frame passed to the callback (default 30 ms).
        Shorter = lower latency but more CPU overhead.
    channels : int
        Number of mic channels (1 = mono, which is all we need for speech).
    device : int | str | None
        PortAudio device index or name.  None = system default mic.
    """

    def __init__(
        self,
        sample_rate: int = 16_000,
        frame_duration_ms: int = 30,
        channels: int = 1,
        device: int | str | None = None,
    ):
        self.sample_rate = sample_rate
        self.frame_duration_ms = frame_duration_ms
        self.channels = channels
        self.device = device
        self.block_size = int(sample_rate * frame_duration_ms / 1000)

        self._stream: sd.InputStream | None = None
        self._on_frame: Callable[[np.ndarray], None] | None = None
        self._running = threading.Event()

    # ── Public API ────────────────────────────────────────────────────────────

    def start(self, on_frame: Callable[[np.ndarray], None]) -> None:
        """
        Open the mic and begin streaming.

        Parameters
        ----------
        on_frame : callable(np.ndarray) -> None
            Called for every captured frame.  The array is 1-D float32
            in the range [-1.0, 1.0].  This callback runs on the
            PortAudio audio thread — keep it fast and non-blocking.
        """
        if self._running.is_set():
            raise RuntimeError("MicStream is already running")

        self._on_frame = on_frame

        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            blocksize=self.block_size,
            channels=self.channels,
            dtype="float32",
            device=self.device,
            callback=self._audio_callback,
        )
        self._stream.start()
        self._running.set()

    def stop(self) -> None:
        """Stop the mic stream and release the device."""
        self._running.clear()
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    @property
    def is_running(self) -> bool:
        return self._running.is_set()

    # ── Private ───────────────────────────────────────────────────────────────

    def _audio_callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info: object,
        status: sd.CallbackFlags,
    ) -> None:
        """
        sounddevice callback — runs on the PortAudio thread.

        ``indata`` shape is (frames, channels).  We squeeze to 1-D mono.
        """
        if status:
            # Log overflows / underflows but don't crash
            import sys
            print(f"[mic] PortAudio status: {status}", file=sys.stderr)

        if self._on_frame is not None:
            # Squeeze to 1-D: (frames, 1) → (frames,)
            mono = indata[:, 0].copy()
            self._on_frame(mono)
