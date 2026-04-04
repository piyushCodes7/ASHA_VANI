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
#
# TRANSCRIPT OUTPUT:
#   Devanagari text is written to transcript_out.py (UTF-8) — not printed to
#   terminal, which mangles non-ASCII on most Windows/Linux consoles.
#   Format: TRANSCRIPTS = ["<utterance1>", "<utterance2>", ...]
#
# WAKE-WORD LOOP (CLI mode):
#   Always-on VAD listens for "hey asha" → captures full utterance →
#   writes Devanagari to transcript_out.py → sleeps back to wake-word
#   detection. Never terminates on its own (Ctrl-C to quit).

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
CHUNK_MS           = 32
SILENCE_TIMEOUT_MS = 2000
CHUNK_SAMPLES      = int(SAMPLE_RATE * CHUNK_MS / 1000)
SILENCE_CHUNKS     = int(SILENCE_TIMEOUT_MS / CHUNK_MS)
VAD_THRESHOLD      = 0.5
DEVICE             = "cuda" if torch.cuda.is_available() else "cpu"

# Wake-word matching — any of these substrings in the lowercased transcript
# will trigger Asha. Keep it loose so accent variation still works.
# Expanded WAKE_WORDS for maximum sensitivity during live demo
# Includes common phonetic shifts (v->b, sh->s) and STT misinterpretations
WAKE_WORDS = [
    # --- Standard & English Variants ---
    "hey asha", "hey aasha", "hey asha asha", "hi asha", "hello asha", 
    "ok asha", "okay asha", "hey asha listen", "asha", "aasha", "asha vani",
    "hay asha", "haye asha", "hey assa", "hey asha ji", "aasha didi",

    # --- Devanagari Script Variants ---
    "हे आशा", "हे आसा", "अरे आशा", "सुनो आशा", "आशा", "आसा", "हे आसा",
    "नमस्ते आशा", "हेलो आशा", "ओए आशा", "ऐ आशा", "असा",

    # --- Phonetic Misspellings (Hinglish) ---
    "hey aska", "hey aksha", "hey ashaaa", "hey ash", "hey asha help",
    "hey asha batao", "hey asha suno", "hey aasa", "he asha", "hae asha",

    # --- Specific Captures from your Debug Logs ---
    "ये आशा", "प्याशा", "अशा", "अशाशा", "भी भाजिखा", "तेद वोड़", 
    "तो थो", "अख़ा", "नुब नासानगार्सु", "स्वाश्टीवाशा", "असाशा",
    "प्यास", "आशाशा", "ये आसा", "तेद वोड़ यार",

    # --- Bhojpuri & Haryanvi Dialect Shifts (sh -> s) ---
    "hey asa", "hey aasa", "hey sasa", "asa didi", "hey assa",
    "hey asu", "hey aasu", "he asa", "hey saas", "hey sasa",

    # --- Common STT "Hallucinations" (Short Phonetic Sounds) ---
    "ay asha", "pay asha", "yaha asha", "e asha", "o asha", "u asha",
    "the asha", "they asha", "may asha", "kay asha", "say asha",
    "tai asha", "rai asha", "pai asha", "bhai asha", "dai asha",

    # --- Background Noise Mismatches (Commonly misheard patterns) ---
    "heysha", "haysha", "aisha", "aysha", "eesha", "isha", "usha",
    "asha asha", "asha vani", "asha help", "asha emergency",
    "asha didi suno", "hey asha didi", "hey asha g", "hey asha ji",
    "hey asha 108", "hey asha fever", "hey asha bukhar",
    
    # --- Aggressive Catch-alls (Common 2-3 syllable patterns) ---
    "hey aasa", "hay aasa", "he aasa", "hi aasa", "okay aasa",
    "asha suno", "asha suniye", "asha ji suno", "asha batayie",
    "hey asha please", "asha help me", "asha check", "asha fever"
]
# Where transcripts are written (UTF-8 Python literal file)
TRANSCRIPT_OUT     = Path("transcript_out.py")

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
    OUTPUT: Hinglish / Devanagari text string. Empty string on silence or error.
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
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "files"))
from transcript_logger import save_transcript  # noqa: E402


# ═══════════════════════════════════════════════════════════════════════════════
#  TRANSCRIPT FILE WRITER
#  Writes/appends Devanagari strings to transcript_out.py as a Python list.
#  Open that file in any editor — it displays correctly because it is stored
#  as UTF-8 source, not rendered through a Windows/Linux console code-page.
# ═══════════════════════════════════════════════════════════════════════════════

def _write_transcript(text: str) -> None:
    """Append *text* to TRANSCRIPT_OUT as a UTF-8 Python source file.

    The file keeps a running TRANSCRIPTS list so every session is preserved
    and Person E can simply `from transcript_out import TRANSCRIPTS`.
    """
    if not text:
        return

    # Read existing entries so we can append without clobbering history.
    existing: list[str] = []
    if TRANSCRIPT_OUT.exists():
        try:
            import ast
            src = TRANSCRIPT_OUT.read_text(encoding="utf-8")
            # Pull out the list literal after "TRANSCRIPTS = "
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Assign)
                    and any(
                        isinstance(t, ast.Name) and t.id == "TRANSCRIPTS"
                        for t in node.targets
                    )
                ):
                    existing = ast.literal_eval(node.value)
                    break
        except Exception:
            pass  # If the file is corrupt, start fresh

    existing.append(text)

    lines = ["# -*- coding: utf-8 -*-",
             "# Auto-generated by vad_stt_PRODUCTION.py — ASHA-VANI",
             "# Open in any UTF-8 editor to read Devanagari correctly.",
             "# DO NOT edit manually.",
             "",
             "TRANSCRIPTS = ["]
    for entry in existing:
        # repr() produces a safe ASCII-escaped or native Unicode literal
        # depending on Python's default; force unicode-escape off by using
        # ensure_ascii=False equivalent: just write the raw string with quotes.
        safe = entry.replace("\\", "\\\\").replace('"', '\\"')
        lines.append(f'    "{safe}",')
    lines.append("]")
    lines.append("")

    TRANSCRIPT_OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"[TRANSCRIPT] Written to {TRANSCRIPT_OUT.resolve()} ({len(existing)} total)")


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
#  VAD HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def _vad_score(chunk_int16: np.ndarray) -> float:
    """Return Silero VAD confidence for a single chunk."""
    f32 = chunk_int16.flatten().astype(np.float32) / 32768.0
    with torch.no_grad():
        return vad_model(torch.from_numpy(f32), SAMPLE_RATE).item()


def _capture_utterance(stream) -> bytes:
    audio_buf: list[np.ndarray] = []
    silence_cnt = 0
    print("[VAD] Listening... (Speak now)")

    while True:
        chunk, _ = stream.read(CHUNK_SAMPLES)
        flat = chunk.flatten()
        conf = _vad_score(flat)
        audio_buf.append(flat)
        
        if conf > VAD_THRESHOLD:
            silence_cnt = 0
        else:
            silence_cnt += 1
            if silence_cnt >= SILENCE_CHUNKS:
                # NEW INDICATOR: Tell the user conversion is starting
                print("\n[VAD] End of speech detected. Converting to text... Please wait.")
                break

    return np.concatenate(audio_buf).astype(np.int16).tobytes()

def _is_wake_word(text: str) -> bool:
    """Return True if *text* contains any configured wake-word variant."""
    lower = text.lower()
    return any(w in lower for w in WAKE_WORDS)


# ═══════════════════════════════════════════════════════════════════════════════
#  WAKE-WORD LOOP  (replaces the old listen_once for CLI use)
# ═══════════════════════════════════════════════════════════════════════════════

def listen_once() -> str:
    """Backward-compatible: capture one utterance (no wake-word, no loop).

    Still used when Person E calls this module as a library.
    """
    import sounddevice as sd

    audio_buf: list[np.ndarray] = []
    silence_cnt = 0
    in_speech = False
    print("[VAD] Listening (single-shot)...")

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1,
                         dtype="int16", blocksize=CHUNK_SAMPLES) as stream:
        while True:
            chunk, _ = stream.read(CHUNK_SAMPLES)
            flat = chunk.flatten()
            conf = _vad_score(flat)
            if conf > VAD_THRESHOLD:
                if not in_speech:
                    in_speech = True
                    print("[VAD] Speech start.")
                audio_buf.append(flat)
                silence_cnt = 0
            elif in_speech:
                audio_buf.append(flat)
                silence_cnt += 1
                if silence_cnt >= SILENCE_CHUNKS:
                    print("[VAD] Utterance end.")
                    break

    pcm = np.concatenate(audio_buf).astype(np.int16).tobytes()
    return transcribe(pcm)


def run_wake_word_loop() -> None:
    """Infinite wake-word loop:

    ┌─────────────────────────────────────────────────────────┐
    │  SLEEPING  →  speech detected  →  transcribe chunk      │
    │      ↑              ↓                    ↓              │
    │      └──── no wake ──┘         wake-word found          │
    │                                          ↓              │
    │                              capture full utterance      │
    │                                          ↓              │
    │                              transcribe → write file     │
    │                                          ↓              │
    │                                      SLEEPING  ←────────┘
    └─────────────────────────────────────────────────────────┘

    Never terminates — press Ctrl-C to quit.
    """
    import sounddevice as sd

    print("[ASHA] Wake-word loop started.  Say 'Hey Asha' to begin.")
    print(f"[ASHA] Transcripts will be written to: {TRANSCRIPT_OUT.resolve()}")
    print("[ASHA] Press Ctrl-C to quit.\n")

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1,
                         dtype="int16", blocksize=CHUNK_SAMPLES) as stream:
        while True:
            # ── PHASE 1: sleeping — lightweight VAD scanning ──────────────
            chunk, _ = stream.read(CHUNK_SAMPLES)
            conf = _vad_score(chunk.flatten())

            if conf <= VAD_THRESHOLD:
                continue  # silence — keep scanning

            # ── PHASE 2: speech burst detected — quick transcribe to check
            #    for wake-word. We capture just this one chunk's worth.
            wake_buf: list[np.ndarray] = [chunk.flatten()]
            silence_cnt = 0

            # Read a short window (~1 s) to catch the full wake phrase
            _wake_window_chunks = int(1000 / CHUNK_MS)  # 1 second
            for _ in range(_wake_window_chunks):
                c, _ = stream.read(CHUNK_SAMPLES)
                flat = c.flatten()
                wake_buf.append(flat)
                if _vad_score(flat) <= VAD_THRESHOLD:
                    silence_cnt += 1
                    if silence_cnt >= SILENCE_CHUNKS:
                        break
                else:
                    silence_cnt = 0

            wake_pcm = np.concatenate(wake_buf).astype(np.int16).tobytes()
            wake_text = transcribe(wake_pcm)
            print(f"[WAKE] Heard: {wake_text!r}")

            if not _is_wake_word(wake_text):
                print("[ASHA] Not a wake-word — going back to sleep.\n")
                continue

            # ── PHASE 3: wake-word confirmed — capture real utterance ─────
            print("[ASHA] Wake-word detected! Listening for command...")
            utterance_pcm = _capture_utterance(stream)
            utterance_text = transcribe(utterance_pcm)

            if utterance_text:
                print(f"[ASHA] Transcribed: {utterance_text!r}")
                _write_transcript(utterance_text)
            else:
                print("[ASHA] Nothing transcribed (silence or error).")

            print("[ASHA] Going back to sleep...\n")
            # Loop continues — back to PHASE 1


# ═══════════════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys
    import wave

    if len(sys.argv) > 1:
        # ── FILE MODE: transcribe a WAV and write result to transcript_out.py
        path = sys.argv[1]
        with wave.open(path, "rb") as wf:
            audio_bytes = wf.readframes(wf.getnframes())
        t0 = time.perf_counter()
        text = transcribe(audio_bytes)
        ms = (time.perf_counter() - t0) * 1000
        status = "OK" if ms < 150 else "SLOW"
        print(f"[RESULT] {ms:.1f}ms [{status}]")
        _write_transcript(text)
    else:
        # ── LIVE MODE: infinite wake-word loop
        try:
            run_wake_word_loop()
        except KeyboardInterrupt:
            print("\n[ASHA] Stopped by user.")
# stub_transcribe.py
# Person B — Day 1 stub. Replace with real implementation by Week 3.
# This file exists so Person E can wire the pipeline immediately.

def transcribe(audio_bytes: bytes) -> str:
    """CONTRACT: bytes (16kHz mono WAV int16 PCM) -> Hinglish text string.
    Never raises. Always returns a string."""
    return "Didi, bachche ko 104 bukhar hai aur jhatke aa rahe hain"
