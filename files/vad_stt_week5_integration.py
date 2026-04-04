# vad_stt.py — Person B | Week 5 | ASHA-VANI
# INTEGRATION WEEK — This is the file Person E wires into the full pipeline.
# Target: STT latency <150ms in live pipeline.
# Exports: transcribe(audio_bytes: bytes) -> str

import numpy as np
import torch
import time
import os
import tempfile
from pathlib import Path

# ── CONFIG (shared with Person E via /shared/CONTRACTS.md) ───────────────────
SAMPLE_RATE        = 16000      # Hz — FIXED. Person E must match.
CHANNELS           = 1          # Mono — FIXED.
DTYPE              = np.int16   # PCM int16 — FIXED.
CHUNK_MS           = 32
SILENCE_TIMEOUT_MS = 500
CHUNK_SAMPLES      = int(SAMPLE_RATE * CHUNK_MS / 1000)
SILENCE_CHUNKS     = int(SILENCE_TIMEOUT_MS / CHUNK_MS)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ── LOAD SILERO VAD ──────────────────────────────────────────────────────────
print("[VAD] Loading Silero VAD...")
_SILERO_LOCAL = os.environ.get("SILERO_LOCAL_PATH", "snakers4/silero-vad")
_SILERO_SOURCE = "local" if os.path.isdir(_SILERO_LOCAL) else "github"
vad_model, utils = torch.hub.load(
    _SILERO_LOCAL, 'silero_vad',
    force_reload=False,
    source=_SILERO_SOURCE,
)
vad_model.eval()
print("[VAD] Silero VAD ready.")

# ── LOAD STT MODEL ────────────────────────────────────────────────────────────
# Priority: IndicConformer (CUDA) > Faster-Whisper (CPU fallback)

_USE_INDICCONFORMER = False
asr_model = None

if DEVICE == "cuda":
    try:
        from nemo.collections.asr.models import EncDecRNNTBPEModel
        print("[STT] Loading IndicConformer...")
        asr_model = EncDecRNNTBPEModel.from_pretrained(
            "ai4bharat/indicconformer_stt_hi_hybrid_rnnt_large"
        )
        asr_model = asr_model.to(DEVICE).eval()
        _USE_INDICCONFORMER = True
        print("[STT] IndicConformer ready on CUDA.")
    except Exception as e:
        print(f"[STT] IndicConformer unavailable ({e}). Using Faster-Whisper.")

if not _USE_INDICCONFORMER:
    from faster_whisper import WhisperModel
    print("[STT] Loading Faster-Whisper (small)...")
    _compute = "float16" if DEVICE == "cuda" else "int8"
    asr_model = WhisperModel("small", device=DEVICE, compute_type=_compute)
    print(f"[STT] Faster-Whisper ready on {DEVICE}.")

_backend_name = "IndicConformer" if _USE_INDICCONFORMER else "Faster-Whisper"
print(f"[STT] Active backend: {_backend_name}")


# ── PUBLIC CONTRACT ───────────────────────────────────────────────────────────
def transcribe(audio_bytes: bytes) -> str:
    """PUBLIC CONTRACT — Person E calls this directly.

    INPUT:  audio_bytes — raw PCM int16, 16kHz, mono (bytes)
    OUTPUT: Hinglish text string (may be empty on silence/error)
    NEVER RAISES — always returns a str.

    Audio format guaranteed by CONTRACTS.md:
        sample_rate=16000, channels=1, dtype=int16
    """
    if not audio_bytes:
        return ""

    try:
        audio_np = (
            np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        )

        if _USE_INDICCONFORMER:
            return _transcribe_indicconformer(audio_np)
        else:
            return _transcribe_whisper(audio_np)

    except Exception as e:
        print(f"[STT ERROR] {e}")
        return ""


# ── INTERNAL BACKENDS ────────────────────────────────────────────────────────
def _transcribe_indicconformer(audio_np: np.ndarray) -> str:
    import soundfile as sf
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        sf.write(tmp.name, audio_np, SAMPLE_RATE)
        tmp_path = tmp.name
    try:
        result = asr_model.transcribe([tmp_path])
        return (result[0] if result else "").strip()
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def _transcribe_whisper(audio_np: np.ndarray) -> str:
    segments, _ = asr_model.transcribe(
        audio_np, language="hi", beam_size=1, vad_filter=False
    )
    return " ".join(seg.text for seg in segments).strip()


# ── AUDIO FORMAT VALIDATION (for Person E debugging) ─────────────────────────
def validate_audio_bytes(audio_bytes: bytes) -> dict:
    """Helper for Person E to verify audio format compliance.
    Returns: {'ok': bool, 'issues': [str], 'n_samples': int, 'duration_s': float}
    """
    issues = []
    n_samples = len(audio_bytes) // 2  # int16 = 2 bytes
    if len(audio_bytes) % 2 != 0:
        issues.append("Odd byte count — not valid int16 PCM")
    duration_s = n_samples / SAMPLE_RATE
    if duration_s < 0.1:
        issues.append(f"Audio too short ({duration_s:.3f}s) — may be empty capture")
    if duration_s > 30:
        issues.append(f"Audio very long ({duration_s:.1f}s) — check VAD segmentation")
    return {
        "ok": len(issues) == 0,
        "issues": issues,
        "n_samples": n_samples,
        "duration_s": round(duration_s, 3),
    }


# ── LATENCY SELF-TEST ────────────────────────────────────────────────────────
def _self_test_latency(n_runs: int = 5) -> float:
    """Generate synthetic silence and measure transcribe() latency.
    Returns average latency in ms.
    """
    synthetic = (np.zeros(SAMPLE_RATE * 2, dtype=np.int16)).tobytes()  # 2s silence
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        transcribe(synthetic)
        times.append((time.perf_counter() - t0) * 1000)
    avg = sum(times) / len(times)
    print(f"[SELF-TEST] avg latency over {n_runs} runs: {avg:.1f}ms")
    return avg


# ── ENTRY POINT ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys, wave

    if "--selftest" in sys.argv:
        avg = _self_test_latency()
        status = "✅ PASS" if avg < 150 else "❌ FAIL — >150ms target"
        print(f"[INTEGRATION] Latency target <150ms: {status}")
    elif len(sys.argv) > 1:
        path = sys.argv[1]
        with wave.open(path, "rb") as wf:
            audio_bytes = wf.readframes(wf.getnframes())
        info = validate_audio_bytes(audio_bytes)
        print(f"[VALIDATE] {info}")
        t0 = time.perf_counter()
        text = transcribe(audio_bytes)
        ms = (time.perf_counter() - t0) * 1000
        print(f"[RESULT] {ms:.1f}ms | {text!r}")
    else:
        print("Usage:")
        print("  python vad_stt.py --selftest")
        print("  python vad_stt.py recording.wav")
