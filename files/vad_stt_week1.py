# vad_stt_week1.py — Person B | Week 1 | ASHA-VANI
# VAD with Silero + STT with Faster-Whisper (tiny model)
# DELIVERABLE: Working VAD + Faster-Whisper. transcribe() committed.

import sounddevice as sd
import numpy as np
import torch
import time
import json
import wave
import io
from pathlib import Path

# ── CONFIG ──────────────────────────────────────────────────────────────────
SAMPLE_RATE       = 16000       # Hz — fixed contract with Person E
CHUNK_MS          = 32          # Silero VAD window size (ms)
SILENCE_TIMEOUT_MS = 500        # ms of silence before utterance ends
CHUNK_SAMPLES     = int(SAMPLE_RATE * CHUNK_MS / 1000)
SILENCE_CHUNKS    = int(SILENCE_TIMEOUT_MS / CHUNK_MS)  # ~17 chunks

# ── LOAD SILERO VAD (once at startup) ───────────────────────────────────────
print("[VAD] Loading Silero VAD model...")
vad_model, utils = torch.hub.load(
    'snakers4/silero-vad', 'silero_vad', force_reload=False
)
(get_speech_timestamps, _, read_audio, *_) = utils
vad_model.eval()
print("[VAD] Silero VAD loaded.")

# ── LOAD FASTER-WHISPER (tiny model — dev/fallback) ─────────────────────────
from faster_whisper import WhisperModel

print("[STT] Loading Faster-Whisper (tiny)...")
whisper_model = WhisperModel("tiny", device="cpu", compute_type="int8")
print("[STT] Faster-Whisper loaded.")

# ── LATENCY LOG ─────────────────────────────────────────────────────────────
LATENCY_LOG_FILE = Path("latency_log_week1.json")
_latency_log: list[dict] = []


def _log_latency(sample_id: int, duration_s: float, latency_ms: float) -> None:
    entry = {
        "sample_id": sample_id,
        "audio_duration_s": round(duration_s, 3),
        "stt_latency_ms": round(latency_ms, 1),
    }
    _latency_log.append(entry)
    with open(LATENCY_LOG_FILE, "w") as f:
        json.dump(_latency_log, f, indent=2)


# ── CORE STT FUNCTION ───────────────────────────────────────────────────────
def transcribe(audio_bytes: bytes) -> str:
    """CONTRACT: bytes (16kHz mono WAV/PCM int16) -> Hinglish text string.
    Never raises — returns empty string on failure.
    Uses Faster-Whisper tiny model (Week 1 dev baseline).
    """
    try:
        audio_np = (
            np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        )
        # Faster-Whisper expects float32 numpy array at 16kHz
        segments, _ = whisper_model.transcribe(
            audio_np,
            language="hi",          # Hindi / Hinglish
            beam_size=1,            # fastest for dev
            vad_filter=False,       # VAD already applied upstream
        )
        text = " ".join(seg.text for seg in segments).strip()
        return text
    except Exception as e:
        print(f"[STT ERROR] {e}")
        return ""


# ── VAD CAPTURE LOOP ────────────────────────────────────────────────────────
def listen_and_transcribe() -> str:
    """Blocking: listens on mic, detects speech via Silero VAD,
    captures until 500ms silence, then calls transcribe().
    Returns transcribed text.
    """
    print("[VAD] Listening for speech...")
    audio_buffer: list[np.ndarray] = []
    silence_counter = 0
    in_speech = False

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16",
        blocksize=CHUNK_SAMPLES,
    ) as stream:
        while True:
            chunk, _ = stream.read(CHUNK_SAMPLES)
            chunk_np = chunk.flatten().astype(np.float32) / 32768.0
            chunk_tensor = torch.from_numpy(chunk_np)

            # Silero VAD confidence
            with torch.no_grad():
                vad_confidence = vad_model(chunk_tensor, SAMPLE_RATE).item()

            is_speech = vad_confidence > 0.5

            if is_speech:
                if not in_speech:
                    print("[VAD] Speech detected — capturing...")
                    in_speech = True
                audio_buffer.append(chunk.flatten())
                silence_counter = 0
            elif in_speech:
                audio_buffer.append(chunk.flatten())
                silence_counter += 1
                if silence_counter >= SILENCE_CHUNKS:
                    print(f"[VAD] Silence timeout reached ({SILENCE_TIMEOUT_MS}ms). Ending utterance.")
                    break

    # Concatenate and convert to bytes
    full_audio = np.concatenate(audio_buffer, axis=0).astype(np.int16)
    audio_bytes = full_audio.tobytes()
    return transcribe(audio_bytes)


# ── LATENCY BENCHMARK (10 test recordings) ──────────────────────────────────
def benchmark_latency(test_files: list[str]) -> None:
    """Run transcribe() on up to 10 WAV files and log latency.
    Pass list of 16kHz mono WAV file paths.
    """
    print(f"\n[BENCHMARK] Running latency test on {len(test_files)} files...")
    for i, path in enumerate(test_files[:10], start=1):
        with wave.open(path, "rb") as wf:
            audio_bytes = wf.readframes(wf.getnframes())
        duration_s = wf.getnframes() / SAMPLE_RATE

        t0 = time.perf_counter()
        result = transcribe(audio_bytes)
        latency_ms = (time.perf_counter() - t0) * 1000

        _log_latency(i, duration_s, latency_ms)
        print(f"  [{i:02d}] {latency_ms:6.1f}ms | {result[:60]!r}")

    avg = sum(e["stt_latency_ms"] for e in _latency_log) / len(_latency_log)
    print(f"\n[BENCHMARK] Average latency: {avg:.1f}ms")
    print(f"[BENCHMARK] Log saved to {LATENCY_LOG_FILE}")


# ── ENTRY POINT ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        # Benchmark mode: pass WAV files as arguments
        benchmark_latency(sys.argv[1:])
    else:
        # Live mic mode
        text = listen_and_transcribe()
        print(f"\n[RESULT] {text}")
