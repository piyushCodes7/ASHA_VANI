# vad_stt_week3.py — Person B | Week 3 | ASHA-VANI
# IndicConformer (AI4Bharat) integration — CUDA required
# Faster-Whisper as documented fallback if latency >200ms
# DELIVERABLE: IndicConformer integrated (or documented fallback decision).

import sounddevice as sd
import numpy as np
import torch
import time
import json
import os
from pathlib import Path

# ── CONFIG ───────────────────────────────────────────────────────────────────
SAMPLE_RATE        = 16000
CHUNK_MS           = 32
SILENCE_TIMEOUT_MS = 500
CHUNK_SAMPLES      = int(SAMPLE_RATE * CHUNK_MS / 1000)
SILENCE_CHUNKS     = int(SILENCE_TIMEOUT_MS / CHUNK_MS)
INDICONFORMER_MAX_LATENCY_MS = 200  # If exceeded, fall back to Faster-Whisper

# IMPORTANT: Set TRANSFORMERS_OFFLINE=1 after downloading weights
# os.environ["TRANSFORMERS_OFFLINE"] = "1"

# ── CUDA CHECK ───────────────────────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE == "cpu":
    print("[WARNING] CUDA not available — IndicConformer will run on CPU (expect >200ms).")
    print("[WARNING] Faster-Whisper fallback will activate automatically.")
else:
    print(f"[CUDA] Using GPU: {torch.cuda.get_device_name(0)}")

# ── LOAD SILERO VAD ──────────────────────────────────────────────────────────
print("[VAD] Loading Silero VAD...")
vad_model, utils = torch.hub.load(
    'snakers4/silero-vad', 'silero_vad', force_reload=False
)
vad_model.eval()
print("[VAD] Ready.")

# ── LOAD INDICCONFORMER ──────────────────────────────────────────────────────
# Model: ai4bharat/indicconformer on HuggingFace
# Download once: python -c "from nemo.collections.asr.models import EncDecRNNTBPEModel; EncDecRNNTBPEModel.from_pretrained('ai4bharat/indicconformer_stt_hi_hybrid_rnnt_large')"
# Then set TRANSFORMERS_OFFLINE=1

_indicconformer_available = False
_indicconformer_latency_ok = True  # Assume OK until benchmarked
asr_model = None

try:
    from nemo.collections.asr.models import EncDecRNNTBPEModel
    print("[STT] Loading IndicConformer (ai4bharat/indicconformer)...")
    asr_model = EncDecRNNTBPEModel.from_pretrained(
        "ai4bharat/indicconformer_stt_hi_hybrid_rnnt_large"
    )
    asr_model = asr_model.to(DEVICE)
    asr_model.eval()
    _indicconformer_available = True
    print(f"[STT] IndicConformer loaded on {DEVICE}.")
except Exception as e:
    print(f"[STT] IndicConformer load failed: {e}")
    print("[STT] Falling back to Faster-Whisper.")

# ── LOAD FASTER-WHISPER FALLBACK ─────────────────────────────────────────────
from faster_whisper import WhisperModel
print("[STT-FALLBACK] Loading Faster-Whisper (small)...")
whisper_model = WhisperModel(
    "small",
    device="cuda" if DEVICE == "cuda" else "cpu",
    compute_type="float16" if DEVICE == "cuda" else "int8",
)
print("[STT-FALLBACK] Faster-Whisper ready.")

# ── LATENCY LOG ──────────────────────────────────────────────────────────────
LATENCY_LOG_FILE = Path("latency_log_week3.json")
_latency_log: list[dict] = []
FALLBACK_DECISION_FILE = Path("fallback_decision.md")


def _log(sample_id: int, duration_s: float, latency_ms: float, backend: str) -> None:
    entry = {
        "sample_id": sample_id,
        "audio_duration_s": round(duration_s, 3),
        "stt_latency_ms": round(latency_ms, 1),
        "backend": backend,
    }
    _latency_log.append(entry)
    with open(LATENCY_LOG_FILE, "w") as f:
        json.dump(_latency_log, f, indent=2)


def _write_fallback_decision(reason: str, avg_latency_ms: float) -> None:
    doc = f"""# IndicConformer vs Faster-Whisper Fallback Decision

**Date:** {time.strftime('%Y-%m-%d')}  
**GPU:** {torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'None (CPU)'}  
**IndicConformer available:** {_indicconformer_available}  
**Decision:** {'USE INDICCONFORMER' if _indicconformer_latency_ok else 'FALL BACK TO FASTER-WHISPER'}  

## Reason
{reason}

## Benchmark Results
- Average STT latency: {avg_latency_ms:.1f}ms  
- Threshold: {INDICONFORMER_MAX_LATENCY_MS}ms  
- Verdict: {'PASS ✅' if avg_latency_ms <= INDICONFORMER_MAX_LATENCY_MS else 'FAIL ❌ — using Faster-Whisper'}

## Notes
- transcribe() signature unchanged — Person E unaffected.
- Fallback is seamless and automatic.
"""
    with open(FALLBACK_DECISION_FILE, "w") as f:
        f.write(doc)
    print(f"[DECISION] Written to {FALLBACK_DECISION_FILE}")


# ── CORE STT — UNCHANGED SIGNATURE ───────────────────────────────────────────
def transcribe(audio_bytes: bytes) -> str:
    """CONTRACT: bytes (16kHz mono int16 PCM) -> Hinglish string.
    Never raises. Tries IndicConformer first; auto-falls back to Faster-Whisper.
    Signature unchanged from Week 1 — Person E integration unaffected.
    """
    try:
        audio_np = (
            np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        )

        # ── Try IndicConformer ────────────────────────────────────────────────
        if _indicconformer_available and _indicconformer_latency_ok:
            try:
                import tempfile, soundfile as sf
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                    sf.write(tmp.name, audio_np, SAMPLE_RATE)
                    tmp_path = tmp.name
                result = asr_model.transcribe([tmp_path])
                os.unlink(tmp_path)
                text = result[0] if result else ""
                return text.strip()
            except Exception as ic_err:
                print(f"[STT IndicConformer ERROR] {ic_err} — falling back to Whisper")

        # ── Faster-Whisper fallback ───────────────────────────────────────────
        segments, _ = whisper_model.transcribe(
            audio_np, language="hi", beam_size=1, vad_filter=False
        )
        return " ".join(seg.text for seg in segments).strip()

    except Exception as e:
        print(f"[STT ERROR] {e}")
        return ""


# ── BENCHMARK: 10 RECORDINGS ─────────────────────────────────────────────────
def benchmark_indicconformer(test_files: list[str]) -> None:
    """Run same 10 test recordings as Week 1 through IndicConformer.
    If avg latency >200ms, documents fallback decision.
    """
    global _indicconformer_latency_ok

    if not _indicconformer_available:
        _write_fallback_decision("IndicConformer failed to load (see startup log).", 9999.0)
        return

    print(f"\n[BENCHMARK] Testing IndicConformer on {len(test_files)} files...")
    import wave

    results = []
    for i, path in enumerate(test_files[:10], start=1):
        with wave.open(path, "rb") as wf:
            audio_bytes = wf.readframes(wf.getnframes())
        duration_s = wf.getnframes() / SAMPLE_RATE

        t0 = time.perf_counter()
        text = transcribe(audio_bytes)
        latency_ms = (time.perf_counter() - t0) * 1000

        results.append(latency_ms)
        _log(i, duration_s, latency_ms, "indicconformer" if _indicconformer_available else "faster-whisper")
        print(f"  [{i:02d}] {latency_ms:6.1f}ms | {text[:60]!r}")

    avg = sum(results) / len(results)
    print(f"\n[BENCHMARK] Average: {avg:.1f}ms")

    if avg > INDICONFORMER_MAX_LATENCY_MS:
        _indicconformer_latency_ok = False
        _write_fallback_decision(
            f"IndicConformer avg latency {avg:.1f}ms exceeds {INDICONFORMER_MAX_LATENCY_MS}ms threshold on this GPU.",
            avg,
        )
        print("[DECISION] Falling back to Faster-Whisper as primary STT.")
    else:
        _write_fallback_decision(
            f"IndicConformer passes latency threshold ({avg:.1f}ms < {INDICONFORMER_MAX_LATENCY_MS}ms).",
            avg,
        )
        print("[DECISION] IndicConformer confirmed as primary STT.")


# ── ENTRY POINT ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        benchmark_indicconformer(sys.argv[1:])
    else:
        print("Usage: python vad_stt_week3.py recording1.wav recording2.wav ...")
        print("Runs benchmark on provided WAV files and writes fallback_decision.md")
