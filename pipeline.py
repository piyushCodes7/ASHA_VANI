"""
pipeline.py
===========
Person E (Integration + Demo Lead) File
Main local orchestration pipeline for end-to-end execution.
Records latency splits and executes local demonstration.
"""
import time

# Attempt to load real models, fallback to stubs
try:
    from vad_stt import transcribe
except ImportError:
    from shared.stubs.stub_transcribe import transcribe

try:
    from infer_rag import load_model, load_rag, infer, warmup
except ImportError:
    from shared.stubs.stub_infer import infer

try:
    from tts import speak
except ImportError:
    from shared.stubs.stub_speak import speak

# Urgency keywords - Person E ownership
URGENCY_KEYWORDS = {
    'seizure','jhatke','khoon','bleeding',
    'saans nahi','not breathing','behosh',
    'unconscious','nahi uth raha','convulsion',
    'postpartum','prasav ke baad khoon'
}

def urgency_check(text: str) -> str:
    """Zero-latency string search for emergency triggers."""
    text_lower = text.lower()
    if any(k in text_lower for k in URGENCY_KEYWORDS):
        return "high"
    return "normal"

def run_pipeline(audio_bytes: bytes, model=None, tok=None, rag=None):
    """
    End-to-End Orchestration Loop for Demo Machine
    mic/audio -> transcribe -> urgency_check -> infer -> speak -> play
    """
    t_start = time.perf_counter()

    # == 1. VAD represents audio capture time (mocked for file input) ==
    t_vad = 0 # In a live mic demo, capture time would be measured here

    # == 2. STT ==
    t0 = time.perf_counter()
    transcribed_text = transcribe(audio_bytes)
    t_stt = (time.perf_counter() - t0) * 1000

    # == 3. Urgency ==
    urgency_level = urgency_check(transcribed_text)

    # == 4. SLM ==
    t0 = time.perf_counter()
    response_text = infer(transcribed_text, model, tok, rag, urgency=urgency_level)
    t_slm = (time.perf_counter() - t0) * 1000

    # == 5. TTS ==
    t0 = time.perf_counter()
    audio_output = speak(response_text)
    t_tts = (time.perf_counter() - t0) * 1000

    # == 6. Summary ==
    total_time = (time.perf_counter() - t_start) * 1000

    print(f"\n[USER]: {transcribed_text}  [URG:{urgency_level}]")
    print(f"[ASHA]: {response_text}")
    print(f"\n[VAD: {t_vad:.0f}ms | STT: {t_stt:.0f}ms | SLM: {t_slm:.0f}ms | TTS: {t_tts:.0f}ms | TOTAL: {total_time:.0f}ms]")

    return audio_output, response_text, total_time

if __name__ == "__main__":
    print("[ASHA-VANI] Starting demo pipeline setup...")
    # Just running a mock stub loop test
    dummy_wav = b'\x00' * 16000 # 1 second empty 16kHz audio
    run_pipeline(dummy_wav)
