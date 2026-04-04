# vad_stt_week2.py — Person B | Week 2 | ASHA-VANI
# Hardened VAD pipeline with background noise resilience + barge-in queue
# DELIVERABLE: Robust VAD with barge-in queue. 20-sample latency log.

import sounddevice as sd
import numpy as np
import torch
import time
import json
import queue
import threading
import wave
from pathlib import Path

# ── CONFIG ──────────────────────────────────────────────────────────────────
SAMPLE_RATE        = 16000
CHUNK_MS           = 32
SILENCE_TIMEOUT_MS = 500
CHUNK_SAMPLES      = int(SAMPLE_RATE * CHUNK_MS / 1000)
SILENCE_CHUNKS     = int(SILENCE_TIMEOUT_MS / CHUNK_MS)
VAD_THRESHOLD      = 0.5        # Silero confidence threshold

# ── LOAD SILERO VAD ──────────────────────────────────────────────────────────
print("[VAD] Loading Silero VAD...")
vad_model, utils = torch.hub.load(
    'snakers4/silero-vad', 'silero_vad', force_reload=False
)
vad_model.eval()
print("[VAD] Ready.")

# ── LOAD FASTER-WHISPER ──────────────────────────────────────────────────────
from faster_whisper import WhisperModel
print("[STT] Loading Faster-Whisper (tiny)...")
whisper_model = WhisperModel("tiny", device="cpu", compute_type="int8")
print("[STT] Ready.")

# ── BARGE-IN QUEUE ───────────────────────────────────────────────────────────
# While the pipeline is processing a previous utterance, new speech is
# captured into this queue so nothing is dropped.
barge_in_queue: queue.Queue[bytes] = queue.Queue(maxsize=5)
_processing_lock = threading.Lock()  # True when STT is busy

# ── LATENCY LOG (20 samples) ────────────────────────────────────────────────
LATENCY_LOG_FILE = Path("latency_log_week2.json")
_latency_log: list[dict] = []


def _log_latency(sample_id: int, duration_s: float, latency_ms: float,
                 noise_env: str = "clean") -> None:
    entry = {
        "sample_id": sample_id,
        "audio_duration_s": round(duration_s, 3),
        "stt_latency_ms": round(latency_ms, 1),
        "noise_env": noise_env,
    }
    _latency_log.append(entry)
    with open(LATENCY_LOG_FILE, "w") as f:
        json.dump(_latency_log, f, indent=2)


# ── CORE STT ─────────────────────────────────────────────────────────────────
def transcribe(audio_bytes: bytes) -> str:
    """CONTRACT: bytes (16kHz mono int16 PCM) -> Hinglish string.
    Never raises. Week 2: same Faster-Whisper backend, hardened around it.
    """
    try:
        audio_np = (
            np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        )
        segments, _ = whisper_model.transcribe(
            audio_np, language="hi", beam_size=1, vad_filter=False
        )
        return " ".join(seg.text for seg in segments).strip()
    except Exception as e:
        print(f"[STT ERROR] {e}")
        return ""


# ── VAD CAPTURE WORKER ───────────────────────────────────────────────────────
class VADCapture:
    """Runs in a background thread.
    Continuously listens on mic, segments utterances,
    puts audio_bytes into barge_in_queue.
    """

    def __init__(self):
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()
        print("[VAD] Capture thread started.")

    def stop(self):
        self._stop_event.set()
        self._thread.join()
        print("[VAD] Capture thread stopped.")

    def _run(self):
        audio_buffer: list[np.ndarray] = []
        silence_counter = 0
        in_speech = False

        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
            blocksize=CHUNK_SAMPLES,
        ) as stream:
            while not self._stop_event.is_set():
                chunk, _ = stream.read(CHUNK_SAMPLES)
                chunk_np = chunk.flatten().astype(np.float32) / 32768.0
                chunk_tensor = torch.from_numpy(chunk_np)

                with torch.no_grad():
                    vad_conf = vad_model(chunk_tensor, SAMPLE_RATE).item()

                is_speech = vad_conf > VAD_THRESHOLD

                if is_speech:
                    if not in_speech:
                        print("[VAD] Speech start detected.")
                        # If pipeline is busy, this is a barge-in event
                        if _processing_lock.locked():
                            print("[VAD] ⚡ Barge-in detected while processing!")
                        in_speech = True
                    audio_buffer.append(chunk.flatten())
                    silence_counter = 0

                elif in_speech:
                    audio_buffer.append(chunk.flatten())
                    silence_counter += 1
                    if silence_counter >= SILENCE_CHUNKS:
                        # Utterance complete — push to queue
                        full_audio = np.concatenate(audio_buffer).astype(np.int16)
                        audio_bytes = full_audio.tobytes()
                        try:
                            barge_in_queue.put_nowait(audio_bytes)
                            print(f"[VAD] Utterance queued ({len(audio_bytes)//2} samples). "
                                  f"Queue depth: {barge_in_queue.qsize()}")
                        except queue.Full:
                            print("[VAD] WARNING: barge_in_queue full — utterance dropped.")
                        audio_buffer = []
                        silence_counter = 0
                        in_speech = False


# ── PIPELINE CONSUMER ────────────────────────────────────────────────────────
def pipeline_consumer() -> None:
    """Reads from barge_in_queue and transcribes.
    Simulates Person E's pipeline integration.
    """
    print("[PIPELINE] Consumer started. Waiting for utterances...")
    sample_id = 0
    while True:
        audio_bytes = barge_in_queue.get()
        sample_id += 1
        duration_s = len(audio_bytes) / 2 / SAMPLE_RATE

        with _processing_lock:
            t0 = time.perf_counter()
            text = transcribe(audio_bytes)
            latency_ms = (time.perf_counter() - t0) * 1000

        _log_latency(sample_id, duration_s, latency_ms, "live_mic")
        print(f"[RESULT #{sample_id}] {latency_ms:.1f}ms | {text!r}")
        barge_in_queue.task_done()


# ── NOISE STRESS TEST (20 WAV samples) ───────────────────────────────────────
def noise_stress_test(test_files: list[str], noise_env: str = "noisy") -> None:
    """Test VAD pipeline with background-noise WAV files.
    Logs 20 samples with noise_env label.
    """
    print(f"\n[STRESS TEST] {noise_env} | {len(test_files)} files")
    for i, path in enumerate(test_files[:20], start=1):
        with wave.open(path, "rb") as wf:
            audio_bytes = wf.readframes(wf.getnframes())
        duration_s = wf.getnframes() / SAMPLE_RATE

        t0 = time.perf_counter()
        text = transcribe(audio_bytes)
        latency_ms = (time.perf_counter() - t0) * 1000

        _log_latency(i, duration_s, latency_ms, noise_env)
        print(f"  [{i:02d}] {latency_ms:6.1f}ms | {text[:60]!r}")

    avg = sum(e["stt_latency_ms"] for e in _latency_log) / len(_latency_log)
    print(f"\n[STRESS TEST] Average: {avg:.1f}ms | Log: {LATENCY_LOG_FILE}")


# ── ENTRY POINT ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        # Offline stress test mode
        noise_stress_test(sys.argv[2:], noise_env="fan_noise")
    else:
        # Live mic mode with barge-in
        capture = VADCapture()
        capture.start()
        try:
            pipeline_consumer()     # blocks main thread
        except KeyboardInterrupt:
            print("\n[MAIN] Stopping...")
            capture.stop()
