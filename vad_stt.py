# vad_stt.py
# Person B — VAD + STT module
# Week 1: Faster-Whisper (tiny) on CUDA
# Week 3: Will swap to IndicConformer

import numpy as np
import torch
import time
import os
import soundfile as sf
from faster_whisper import WhisperModel

# ── Config ─────────────────────────────────────────────────────────────────
SAMPLE_RATE      = 16000
SILENCE_TIMEOUT  = 0.500   # 500ms silence = end of utterance (per contract)
DEVICE           = "cuda" if torch.cuda.is_available() else "cpu"
COMPUTE_TYPE     = "float16" if DEVICE == "cuda" else "int8"

print(f"[STT] Device: {DEVICE.upper()} | Compute: {COMPUTE_TYPE}")

# ── Load Faster-Whisper once at startup ────────────────────────────────────
print("[STT] Loading Faster-Whisper (tiny)...")
asr_model = WhisperModel(
    "tiny",
    device=DEVICE,
    compute_type=COMPUTE_TYPE
)
print("[STT] Model ready.")

# ── Core transcribe() — YOUR TEAM CONTRACT ────────────────────────────────
def transcribe(audio_bytes: bytes) -> str:
    """CONTRACT: bytes (16kHz mono WAV int16 PCM) -> Hinglish text string.
    Never raises — returns empty string on failure.
    DO NOT change this signature."""
    try:
        # Convert bytes to float32 array
        audio = (
            np.frombuffer(audio_bytes, dtype=np.int16)
            .astype(np.float32) / 32768.0
        )
        # Run inference
        segments, info = asr_model.transcribe(
            audio,
            language="hi",       # Hindi/Hinglish
            beam_size=1,         # fastest setting
            vad_filter=True,     # built-in VAD filter for clean output
        )
        result = " ".join(s.text for s in segments).strip()
        return result
    except Exception as e:
        print(f"[STT ERROR] {e}")
        return ""


# ── Load WAV helper (since we have no mic) ────────────────────────────────
def load_wav_as_bytes(filepath: str) -> bytes:
    """Load a WAV file and return it as int16 PCM bytes.
    Automatically resamples/converts to 16kHz mono int16."""
    audio, sr = sf.read(filepath, dtype='int16', always_2d=False)
    if len(audio.shape) > 1:
        audio = audio[:, 0]   # take left channel if stereo
    # Basic sanity check
    assert sr == SAMPLE_RATE, f"Expected 16kHz, got {sr}Hz in {filepath}"
    return audio.tobytes()


# ── Latency Benchmark ──────────────────────────────────────────────────────
def run_latency_benchmark(test_dir: str = "person_b/test_audio") -> list:
    """
    Run transcribe() on all WAV files in test_dir.
    Prints per-file latency + result.
    Returns list of latency values in ms.
    Week 1 target: 10 files. Week 2 target: 20 files.
    """
    wav_files = sorted([
        os.path.join(test_dir, f)
        for f in os.listdir(test_dir)
        if f.endswith(".wav")
    ])

    if not wav_files:
        print(f"[BENCH] No WAV files found in {test_dir}")
        return []

    print(f"\n{'='*60}")
    print(f"[BENCH] Running benchmark on {len(wav_files)} files")
    print(f"[BENCH] Device: {DEVICE.upper()}")
    print(f"{'='*60}")

    latencies = []
    results   = []

    for path in wav_files:
        audio_bytes = load_wav_as_bytes(path)
        t0          = time.perf_counter()
        text        = transcribe(audio_bytes)
        ms          = (time.perf_counter() - t0) * 1000
        latencies.append(ms)
        results.append((os.path.basename(path), ms, text))
        print(f"  [{ms:6.0f}ms] {os.path.basename(path)}: {text}")

    # Summary
    print(f"\n{'='*60}")
    print(f"[BENCH SUMMARY]")
    print(f"  Files tested : {len(latencies)}")
    print(f"  Avg latency  : {np.mean(latencies):.0f}ms")
    print(f"  Max latency  : {max(latencies):.0f}ms")
    print(f"  Min latency  : {min(latencies):.0f}ms")
    print(f"  <150ms count : {sum(1 for l in latencies if l < 150)}/{len(latencies)}")
    print(f"{'='*60}\n")

    # Save log
    save_latency_log(results)
    return latencies


def save_latency_log(results: list, path: str = "person_b/latency_log_week1.md"):
    """Save benchmark results to markdown for Person E."""
    with open(path, "w", encoding="utf-8") as f:
        f.write("# STT Latency Benchmark — Week 1\n\n")
        f.write(f"Device: {DEVICE.upper()} | Model: faster-whisper tiny\n\n")
        f.write("| File | Latency (ms) | Transcript |\n")
        f.write("|------|-------------|------------|\n")
        for filename, ms, text in results:
            f.write(f"| {filename} | {ms:.0f} | {text} |\n")
        latencies = [r[1] for r in results]
        f.write(f"\n**Avg:** {np.mean(latencies):.0f}ms | ")
        f.write(f"**Max:** {max(latencies):.0f}ms | ")
        f.write(f"**Target:** <150ms\n")
    print(f"[BENCH] Log saved → {path}")


# ── Main: run benchmark if executed directly ───────────────────────────────
if __name__ == "__main__":
    run_latency_benchmark()