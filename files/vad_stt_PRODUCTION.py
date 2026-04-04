# vad_stt.py — Person B | PRODUCTION | ASHA-VANI
# Eclipse 6.0 Hackathon | March 2026
# Owner: Person B (STT Lead)
#
# EXPORTS (the only contract with the team):
#   transcribe(audio_bytes: bytes) -> str
#   save_transcript(session: dict) -> None   [re-exported from transcript_logger]
#
# Audio format contract (see /shared/CONTRACTS.md):
#   sample_rate=16000, channels=1, dtype=int16 PCM

import os
import numpy as np
import torch
import tempfile
import time
from pathlib import Path

# ── OFFLINE MODE (set after weights downloaded) ──────────────────────────────
# Uncomment before demo:
# os.environ["TRANSFORMERS_OFFLINE"] = "1"
# os.environ["HF_DATASETS_OFFLINE"]  = "1"

# ── CONFIG ───────────────────────────────────────────────────────────────────
SAMPLE_RATE        = 16000
CHUNK_MS           = 30
SILENCE_TIMEOUT_MS = 500
CHUNK_SAMPLES      = int(SAMPLE_RATE * CHUNK_MS / 1000)
SILENCE_CHUNKS     = int(SILENCE_TIMEOUT_MS / CHUNK_MS)
VAD_THRESHOLD      = 0.5
DEVICE             = "cuda" if torch.cuda.is_available() else "cpu"

# ── SILERO VAD ────────────────────────────────────────────────────────────────
_SILERO_PATH   = os.environ.get("SILERO_LOCAL_PATH", "snakers4/silero-vad")
_SILERO_SOURCE = "local" if os.path.isdir(_SILERO_PATH) else "github"

print(f"[VAD] Loading Silero VAD from {_SILERO_SOURCE}...")
vad_model, _vad_utils = torch.hub.load(
    _SILERO_PATH, "silero_vad",
    force_reload=False,
    source=_SILERO_SOURCE,
)
vad_model.eval()
print("[VAD] Ready.")

# ── STT MODEL: IndicConformer (primary) or Faster-Whisper (fallback) ─────────
_USE_INDICCONFORMER = False
_asr = None

if DEVICE == "cuda":
    try:
        from nemo.collections.asr.models import EncDecRNNTBPEModel
        print("[STT] Loading IndicConformer (CUDA)...")
        _asr = EncDecRNNTBPEModel.from_pretrained(
            "ai4bharat/indicconformer_stt_hi_hybrid_rnnt_large"
        ).to(DEVICE).eval()
        _USE_INDICCONFORMER = True
        print("[STT] IndicConformer ready on CUDA.")
    except Exception as _e:
        print(f"[STT] IndicConformer unavailable ({_e}) — using Faster-Whisper.")

if not _USE_INDICCONFORMER:
    from faster_whisper import WhisperModel as _WhisperModel
    _compute = "float16" if DEVICE == "cuda" else "int8"
    print(f"[STT] Loading Faster-Whisper (small, {_compute})...")
    _asr = _WhisperModel(
        "small", device=DEVICE, compute_type=_compute,
        cpu_threads=os.cpu_count() or 4,
    )
    print(f"[STT] Faster-Whisper ready on {DEVICE}.")

_backend_name = "IndicConformer" if _USE_INDICCONFORMER else "Faster-Whisper"
print(f"[ASHA-VANI STT] Active backend: {_backend_name} | Device: {DEVICE}")


# ═══════════════════════════════════════════════════════════════════════════════
#  PUBLIC API — Person E calls ONLY these two functions
# ═══════════════════════════════════════════════════════════════════════════════

def transcribe(audio_bytes: bytes) -> str:
    """TEAM CONTRACT — DO NOT CHANGE SIGNATURE.

    INPUT:  audio_bytes — raw PCM int16, 16kHz mono (bytes)
    OUTPUT: Hinglish text string. Empty string on silence or error.
    GUARANTEES: Never raises an exception.
    """
    if not audio_bytes:
        return ""
    try:
        audio_np = (
            np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        )
        if _USE_INDICCONFORMER:
            return _run_indicconformer(audio_np)
        return _run_whisper(audio_np)
    except Exception as e:
        print(f"[STT ERROR] {e}")
        return ""


# Re-export save_transcript so Person E has one import point
from transcript_logger import save_transcript  # noqa: E402


# ═══════════════════════════════════════════════════════════════════════════════
#  INTERNAL BACKENDS
# ═══════════════════════════════════════════════════════════════════════════════

def _run_indicconformer(audio_np: np.ndarray) -> str:
    import soundfile as sf
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        sf.write(tmp.name, audio_np, SAMPLE_RATE)
        tmp_path = tmp.name
    try:
        result = _asr.transcribe([tmp_path])
        return (result[0] if result else "").strip()
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def _run_whisper(audio_np: np.ndarray) -> str:
    segments, _ = _asr.transcribe(
        audio_np, language="hi", beam_size=1, vad_filter=False
    )
    return " ".join(seg.text for seg in segments).strip()


# ═══════════════════════════════════════════════════════════════════════════════
#  VAD LIVE CAPTURE (standalone — not needed when Person E drives capture)
# ═══════════════════════════════════════════════════════════════════════════════

def listen_once() -> str:
    """Block until one complete utterance is captured and transcribed."""
    import sounddevice as sd
    import queue as _queue

    audio_buf: list[np.ndarray] = []
    silence_cnt = 0
    in_speech = False
    print("[VAD] Listening...")

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1,
                         dtype="int16", blocksize=CHUNK_SAMPLES) as stream:
        while True:
            chunk, _ = stream.read(CHUNK_SAMPLES)
            f32 = chunk.flatten().astype(np.float32) / 32768.0
            with torch.no_grad():
                conf = vad_model(torch.from_numpy(f32), SAMPLE_RATE).item()
            if conf > VAD_THRESHOLD:
                if not in_speech:
                    in_speech = True
                    print("[VAD] Speech start.")
                audio_buf.append(chunk.flatten())
                silence_cnt = 0
            elif in_speech:
                audio_buf.append(chunk.flatten())
                silence_cnt += 1
                if silence_cnt >= SILENCE_CHUNKS:
                    print("[VAD] Utterance end.")
                    break

    pcm = np.concatenate(audio_buf).astype(np.int16).tobytes()
    return transcribe(pcm)


# ═══════════════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys, wave

    if len(sys.argv) > 1:
        path = sys.argv[1]
        with wave.open(path, "rb") as wf:
            audio_bytes = wf.readframes(wf.getnframes())
        t0 = time.perf_counter()
        text = transcribe(audio_bytes)
        ms = (time.perf_counter() - t0) * 1000
        status = "✅" if ms < 150 else "⚠️"
        print(f"[RESULT] {ms:.1f}ms {status} | {text!r}")
    else:
        text = listen_once()
        print(f"[RESULT] {text!r}")
