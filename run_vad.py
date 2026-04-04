"""
run_vad.py — Entry point to run the VAD loop
=============================================
Starts the microphone listener, detects speech using VAD, and
prints metadata about each captured utterance.

Replace the `handle_utterance` stub below with your ASR call
(e.g. Whisper, Google STT) once the pipeline is wired up.

Usage
-----
    python run_vad.py                  # uses default mic
    python run_vad.py --device 2       # use device index 2
    python run_vad.py --threshold 0.02 # stricter speech threshold
    python run_vad.py --list-devices   # show available audio devices
"""

from __future__ import annotations

import argparse
import sys
import wave
import os
import time

import numpy as np

from audio.vad_loop import VADLoop


# ─── Utterance handler ───────────────────────────────────────────────────────

def handle_utterance(audio: np.ndarray, sample_rate: int) -> None:
    """
    Receives each captured speech segment as a float32 numpy array.

    Currently just saves each utterance to a timestamped .wav file in
    ./recordings/ so you can inspect what was captured.

    Replace / extend this with your ASR call.
    """
    os.makedirs("recordings", exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    filename = f"recordings/utt_{ts}.wav"

    # Convert float32 → int16 PCM for .wav
    pcm = (audio * 32767).astype(np.int16)
    with wave.open(filename, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)          # 16-bit = 2 bytes
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())

    duration_ms = len(audio) / sample_rate * 1000
    print(
        f"  ✅  Saved  {filename}  "
        f"({duration_ms:.0f} ms, {len(audio):,} samples)",
        flush=True,
    )


# ─── CLI ─────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Asha Vani — VAD loop demo",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--device",
        default=None,
        help="Mic device index or name (omit for system default)",
    )
    p.add_argument(
        "--rate",
        type=int,
        default=16_000,
        metavar="HZ",
        help="Sample rate in Hz",
    )
    p.add_argument(
        "--silence",
        type=int,
        default=500,
        metavar="MS",
        help="Silence timeout in milliseconds to end an utterance",
    )
    p.add_argument(
        "--threshold",
        type=float,
        default=0.01,
        metavar="RMS",
        help="Energy threshold (0.0–1.0) for speech detection",
    )
    p.add_argument(
        "--list-devices",
        action="store_true",
        help="Print available audio devices and exit",
    )
    return p.parse_args()


# ─── Main ────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    if args.list_devices:
        import sounddevice as sd
        print(sd.query_devices())
        sys.exit(0)

    device = int(args.device) if args.device and args.device.isdigit() else args.device

    loop = VADLoop(
        on_utterance=handle_utterance,
        sample_rate=args.rate,
        silence_timeout_ms=args.silence,
        energy_threshold=args.threshold,
        device=device,
        verbose=True,
    )

    loop.run()   # blocks until Ctrl-C


if __name__ == "__main__":
    main()
