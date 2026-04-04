"""
vad_loop.py — The complete VAD loop
=====================================
Wires MicStream → VAD → utterance Queue in a single blocking call.

This is the primary entry-point for higher-level code (ASR, LLM pipeline).

Typical usage
-------------
    from audio.vad_loop import VADLoop

    def handle_utterance(audio: np.ndarray, sample_rate: int):
        # send to Whisper / Google STT / etc.
        ...

    loop = VADLoop(on_utterance=handle_utterance)
    loop.run()          # blocks; Ctrl-C to stop

Or in a thread:
    loop = VADLoop(on_utterance=handle_utterance)
    t = threading.Thread(target=loop.run, daemon=True)
    t.start()
    ...
    loop.stop()
"""

from __future__ import annotations

import signal
import sys
import threading
import time
from typing import Callable

import numpy as np

from audio.mic import MicStream
from audio.vad import VAD


# ─── Defaults ────────────────────────────────────────────────────────────────
SAMPLE_RATE       = 16_000   # Hz  — best for speech models
FRAME_DURATION_MS = 30       # ms  — one frame delivered to VAD at a time
SILENCE_TIMEOUT   = 500      # ms  — silence gap that closes an utterance
ENERGY_THRESHOLD  = 0.01     # RMS  — tune up in noisy environments
PRE_ROLL_MS       = 150      # ms  — audio captured before speech onset


class VADLoop:
    """
    Continuously listens on the microphone, detects speech boundaries
    using energy-based VAD, and calls ``on_utterance`` with each captured
    audio segment.

    Parameters
    ----------
    on_utterance : callable(audio: np.ndarray, sample_rate: int) -> None
        Called in a dedicated dispatch thread each time a complete
        utterance (speech + 500 ms silence) is captured.
        ``audio`` is a 1-D float32 array normalised to [-1, 1].

    sample_rate : int
        Mic / VAD sample rate (default 16 000 Hz).

    silence_timeout_ms : int
        Milliseconds of silence that end an utterance (default 500).

    energy_threshold : float
        RMS threshold above which audio is classified as speech.

    device : int | str | None
        PortAudio device index or name for the microphone.
        ``None`` = system default.

    verbose : bool
        Print state transitions to stdout (useful during development).
    """

    def __init__(
        self,
        on_utterance: Callable[[np.ndarray, int], None],
        sample_rate: int = SAMPLE_RATE,
        silence_timeout_ms: int = SILENCE_TIMEOUT,
        energy_threshold: float = ENERGY_THRESHOLD,
        device: int | str | None = None,
        verbose: bool = True,
    ):
        self._on_utterance = on_utterance
        self._sample_rate = sample_rate
        self._verbose = verbose
        self._stop_event = threading.Event()

        self._vad = VAD(
            sample_rate=sample_rate,
            silence_timeout_ms=silence_timeout_ms,
            energy_threshold=energy_threshold,
            pre_roll_ms=PRE_ROLL_MS,
        )

        self._mic = MicStream(
            sample_rate=sample_rate,
            frame_duration_ms=FRAME_DURATION_MS,
            device=device,
        )

        # Tracks last-known VAD state for console logging
        self._last_state: str = "IDLE"

    # ── Public API ────────────────────────────────────────────────────────────

    def run(self) -> None:
        """
        Start the mic, run the VAD loop, block until stop() is called
        or a KeyboardInterrupt / SIGINT is received.
        """
        self._stop_event.clear()

        # Dispatch thread: pulls utterances off the queue and calls the handler
        dispatch = threading.Thread(
            target=self._dispatch_loop,
            name="vad-dispatch",
            daemon=True,
        )
        dispatch.start()

        # Register SIGINT handler so Ctrl-C cleanly stops everything
        original_sigint = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, self._on_sigint)

        self._log("VAD loop starting — speak into the mic (Ctrl-C to stop)")

        try:
            self._mic.start(on_frame=self._on_frame)
            # Main thread just spins waiting for the stop signal
            while not self._stop_event.is_set():
                time.sleep(0.05)
        finally:
            self._stop()
            dispatch.join(timeout=2.0)
            signal.signal(signal.SIGINT, original_sigint)
            self._log("VAD loop stopped")

    def stop(self) -> None:
        """Signal the loop to stop (thread-safe)."""
        self._stop_event.set()

    # ── Private ───────────────────────────────────────────────────────────────

    def _on_frame(self, frame: np.ndarray) -> None:
        """Called on every mic frame from the PortAudio thread."""
        prev_state = self._vad.state
        self._vad.process_frame(frame)
        new_state = self._vad.state

        # Print state transitions only when they change
        if self._verbose and new_state != prev_state:
            if new_state == "SPEAKING":
                self._log("🎙  Speech detected  ── recording …")
            else:
                self._log("🔇  Silence — utterance captured")

    def _dispatch_loop(self) -> None:
        """
        Runs in a background thread.
        Blocks on the VAD queue and calls the user's on_utterance handler.
        """
        while not self._stop_event.is_set():
            utterance = self._vad.get_utterance(block=True, timeout=0.1)
            if utterance is not None:
                duration_ms = len(utterance) / self._sample_rate * 1000
                self._log(
                    f"📤  Dispatching utterance  "
                    f"[{duration_ms:.0f} ms / {len(utterance)} samples]"
                )
                try:
                    self._on_utterance(utterance, self._sample_rate)
                except Exception as exc:
                    print(f"[vad_loop] on_utterance raised: {exc}", file=sys.stderr)

        # Flush any partial utterance on exit
        leftover = self._vad.flush()
        if leftover is not None and self._on_utterance:
            try:
                self._on_utterance(leftover, self._sample_rate)
            except Exception:
                pass

    def _stop(self) -> None:
        self._stop_event.set()
        self._mic.stop()

    def _on_sigint(self, sig, frame) -> None:
        self._log("\n[Ctrl-C] Stopping …")
        self.stop()

    def _log(self, msg: str) -> None:
        if self._verbose:
            ts = time.strftime("%H:%M:%S")
            print(f"[{ts}] {msg}", flush=True)
