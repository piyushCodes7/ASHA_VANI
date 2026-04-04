"""
vad.py — Voice Activity Detector
=================================
Energy-based VAD using an RMS amplitude threshold.

State machine
-------------
  IDLE  ──(energy > threshold)──►  SPEAKING
  SPEAKING  ──(energy > threshold)──►  SPEAKING   (resets silence timer)
  SPEAKING  ──(silence ≥ SILENCE_TIMEOUT)──►  IDLE  (emits buffer)

Usage
-----
    vad = VAD(sample_rate=16000, silence_timeout_ms=500)
    vad.process_frame(frame_np_array)      # call from mic callback
    utterance = vad.get_utterance()        # returns np.ndarray or None
"""

import queue
import threading
import time
import numpy as np


# ─── State constants ────────────────────────────────────────────────────────
_IDLE = "IDLE"
_SPEAKING = "SPEAKING"


class VAD:
    """
    Voice Activity Detector.

    Parameters
    ----------
    sample_rate : int
        Audio sample rate in Hz (must match the mic stream).
    silence_timeout_ms : int
        How many milliseconds of silence mark end-of-utterance (default 500).
    energy_threshold : float
        RMS amplitude above which audio is considered speech.
        Range 0.0–1.0 for float32 audio.  Default 0.01 is deliberately
        conservative — tune louder if you get false triggers in a noisy env.
    pre_roll_ms : int
        Milliseconds of audio to prepend before the detected speech onset,
        so the very first syllable is never clipped.
    """

    def __init__(
        self,
        sample_rate: int = 16_000,
        silence_timeout_ms: int = 500,
        energy_threshold: float = 0.01,
        pre_roll_ms: int = 150,
        _clock=None,
    ):
        # ``_clock`` is injectable for testing (allows fast-forward without sleep).
        # In production it is always time.monotonic.
        self._clock = _clock if _clock is not None else time.monotonic
        self.sample_rate = sample_rate
        self.silence_timeout_s = silence_timeout_ms / 1000.0
        self.energy_threshold = energy_threshold

        # Pre-roll ring buffer (keeps the last `pre_roll_ms` of audio so the
        # first phoneme is never lost when transitioning IDLE → SPEAKING).
        pre_roll_frames = int(sample_rate * pre_roll_ms / 1000)
        self._pre_roll: list[np.ndarray] = []
        self._pre_roll_max_samples = pre_roll_frames

        # Active speech buffer
        self._buffer: list[np.ndarray] = []

        # State
        self._state = _IDLE
        self._last_speech_time: float = self._clock()
        self._lock = threading.Lock()

        # Completed utterances land here for the consumer
        self._utterance_queue: queue.Queue[np.ndarray] = queue.Queue()

    # ── Public API ────────────────────────────────────────────────────────────

    def process_frame(self, frame: np.ndarray) -> None:
        """
        Feed one audio frame (any length) from the mic callback.

        The frame must be a 1-D float32 numpy array normalised to [-1, 1].
        This method is thread-safe and non-blocking.
        """
        rms = _rms(frame)
        now = self._clock()

        with self._lock:
            if self._state == _IDLE:
                # Always keep a rolling pre-roll window
                self._update_pre_roll(frame)

                if rms >= self.energy_threshold:
                    # ── IDLE → SPEAKING ──────────────────────────────────────
                    self._state = _SPEAKING
                    self._last_speech_time = now
                    # Seed buffer with pre-roll so onset isn't clipped
                    self._buffer = list(self._pre_roll) + [frame]
                    self._pre_roll = []

            elif self._state == _SPEAKING:
                self._buffer.append(frame)

                if rms >= self.energy_threshold:
                    # Genuine speech — reset the silence clock
                    self._last_speech_time = now
                else:
                    # Silence frame — check timeout
                    silence_duration = now - self._last_speech_time
                    if silence_duration >= self.silence_timeout_s:
                        # ── SPEAKING → IDLE (emit) ───────────────────────────
                        utterance = np.concatenate(self._buffer)
                        self._utterance_queue.put_nowait(utterance)
                        self._buffer = []
                        self._state = _IDLE

    def get_utterance(self, block: bool = False, timeout: float | None = None) -> np.ndarray | None:
        """
        Return the next completed utterance, or None if the queue is empty.

        Parameters
        ----------
        block : bool
            If True, wait until an utterance is available.
        timeout : float | None
            Seconds to wait when block=True (None = wait forever).
        """
        try:
            return self._utterance_queue.get(block=block, timeout=timeout)
        except queue.Empty:
            return None

    def flush(self) -> np.ndarray | None:
        """
        Force-emit whatever is in the buffer right now (e.g., on shutdown).
        Returns the audio array or None if the buffer was empty.
        """
        with self._lock:
            if self._state == _SPEAKING and self._buffer:
                utterance = np.concatenate(self._buffer)
                self._utterance_queue.put_nowait(utterance)
                self._buffer = []
                self._state = _IDLE
                return utterance
        return None

    @property
    def state(self) -> str:
        """Current VAD state string ('IDLE' or 'SPEAKING')."""
        with self._lock:
            return self._state

    @property
    def queue_size(self) -> int:
        """Number of completed utterances waiting to be consumed."""
        return self._utterance_queue.qsize()

    # ── Private helpers ───────────────────────────────────────────────────────

    def _update_pre_roll(self, frame: np.ndarray) -> None:
        """Maintain a rolling buffer of up to `_pre_roll_max_samples`."""
        self._pre_roll.append(frame)
        # Trim pre-roll so it doesn't grow unbounded
        total = sum(f.shape[0] for f in self._pre_roll)
        while total > self._pre_roll_max_samples and self._pre_roll:
            removed = self._pre_roll.pop(0)
            total -= removed.shape[0]


# ─── Utilities ───────────────────────────────────────────────────────────────

def _rms(frame: np.ndarray) -> float:
    """Root-mean-square amplitude of an audio frame."""
    return float(np.sqrt(np.mean(frame.astype(np.float64) ** 2)))
