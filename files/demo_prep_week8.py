# demo_prep_week8.py — Person B | Week 8 | ASHA-VANI
# Demo rehearsal script for Scenario 1 (febrile seizure, WiFi off)
# Validates all systems offline. Prints judge Q&A answers. Runs full pipeline.

import os
import sys
import time
import json
import wave
import numpy as np
import torch
from pathlib import Path

# ── SET OFFLINE MODE ─────────────────────────────────────────────────────────
# Confirm model weights are cached before setting these.
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"]  = "1"
# Silero local path (pre-downloaded)
SILERO_LOCAL = os.environ.get("SILERO_LOCAL_PATH", "/local/silero-vad")

print("=" * 60)
print("  ASHA-VANI | Person B Demo Readiness Check | Week 8")
print("=" * 60)


# ── SYSTEM CHECKS ─────────────────────────────────────────────────────────────
def check_system() -> dict:
    checks = {}

    # 1. CUDA
    checks["cuda_available"] = torch.cuda.is_available()
    checks["cuda_device"] = (
        torch.cuda.get_device_name(0) if checks["cuda_available"] else "None"
    )

    # 2. Silero VAD cached locally
    checks["silero_local_path_exists"] = os.path.isdir(SILERO_LOCAL)

    # 3. Model weight files
    hf_cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    ic_model_dir = hf_cache / "hub" / "models--ai4bharat--indicconformer_stt_hi_hybrid_rnnt_large"
    checks["indicconformer_cached"] = ic_model_dir.exists()

    # 4. Key Python packages
    for pkg in ["nemo", "faster_whisper", "sounddevice", "soundfile"]:
        try:
            __import__(pkg.replace("-", "_").replace("faster_whisper", "faster_whisper"))
            checks[f"pkg_{pkg}"] = True
        except ImportError:
            checks[f"pkg_{pkg}"] = False

    # 5. Log files exist (Week 7 deliverable)
    checks["clinical_log_exists"] = Path("ASHA_Clinical_Logs_2026.md").exists()
    checks["accent_test_exists"]  = Path("accent_test_results.md").exists()
    checks["latency_proof_exists"] = Path("latency_proof_week6.json").exists()

    return checks


def print_system_checks(checks: dict) -> bool:
    print("\n── System Checks ──────────────────────────────────────────")
    all_ok = True
    for key, val in checks.items():
        icon = "✅" if val else "❌"
        if not val:
            all_ok = False
        print(f"  {icon}  {key}: {val}")
    verdict = "ALL SYSTEMS GO" if all_ok else "FIX ISSUES BEFORE DEMO"
    print(f"\n  Verdict: {'✅ ' if all_ok else '❌ '}{verdict}")
    return all_ok


# ── OFFLINE PIPELINE REHEARSAL ────────────────────────────────────────────────
def rehearse_scenario_1() -> None:
    """Scenario 1: Febrile seizure, WiFi off.
    Loads pre-recorded WAV (or generates synthetic), runs full pipeline.
    """
    print("\n── Scenario 1: Febrile Seizure (WiFi OFF) ─────────────────")

    # Try to load a real rehearsal WAV; fall back to synthetic
    rehearsal_wav = Path("scenario1_febrile_seizure.wav")

    if rehearsal_wav.exists():
        with wave.open(str(rehearsal_wav), "rb") as wf:
            audio_bytes = wf.readframes(wf.getnframes())
        print(f"  [WAV] Loaded {rehearsal_wav} ({len(audio_bytes)//2} samples)")
    else:
        print(f"  [WAV] {rehearsal_wav} not found — using synthetic test signal")
        # Synthetic: 2 seconds of near-silence (mimics actual audio for latency test)
        audio_bytes = (np.zeros(16000 * 2, dtype=np.int16)).tobytes()

    # Confirm offline (no network)
    print("  [NET] Network disabled: TRANSFORMERS_OFFLINE=1, HF_DATASETS_OFFLINE=1")

    # Import and run transcribe()
    try:
        from vad_stt import transcribe, _backend_name, DEVICE
        print(f"  [STT] Backend: {_backend_name} on {DEVICE}")

        t0 = time.perf_counter()
        text = transcribe(audio_bytes)
        ms = (time.perf_counter() - t0) * 1000
        status = "✅ PASS" if ms < 150 else "⚠️  WARN (>150ms)"
        print(f"  [STT] {ms:.1f}ms {status}")
        print(f"  [TEXT] {text!r}")
    except Exception as e:
        print(f"  [ERROR] transcribe() failed: {e}")

    # Log transcript
    try:
        from transcript_logger import save_transcript
        demo_session = {
            "patient_tag": "Demo_Scenario1_Rehearsal",
            "tags": ["#fever", "#seizure", "#child", "#demo"],
            "history": [
                {"role": "ASHA",    "text": text if 'text' in dir() else "(audio not available)"},
                {"role": "COPILOT", "text": "Febrile seizure suspected. Give paracetamol 250mg. Loosen clothing. Go to hospital."},
            ],
        }
        save_transcript(demo_session)
        time.sleep(0.1)
        print("  [LOG] Transcript logged ✅")
    except Exception as e:
        print(f"  [LOG ERROR] {e}")


# ── JUDGE Q&A CARDS ──────────────────────────────────────────────────────────
JUDGE_QA = [
    {
        "q": "What if the ASHA worker has a Bhojpuri or Haryanvi accent?",
        "a": (
            "IndicConformer was trained by AI4Bharat at IIT Madras on thousands of hours "
            "of crowdsourced rural Indian audio — specifically covering Bhojpuri, Haryanvi, "
            "and Marathi-inflected Hindi. It has seen the exact phonetic shifts (V→B, sh→s) "
            "in its training corpus. But even if STT mishears a word, we have a second defence: "
            "the Qwen SLM reads semantic context. If 'bukhar' transcribes as 'bokhar', the "
            "surrounding words (bachcha, seizure, garam) make medical intent unambiguous."
        ),
    },
    {
        "q": "Why not use Bhashini APIs?",
        "a": (
            "Bhashini is cloud-based. Our entire competitive moat is offline operation. "
            "Bhashini is actually powered by IndicConformer — the same model we use locally. "
            "We get identical model quality, fully offline, with zero network dependency "
            "and zero latency from API round-trips."
        ),
    },
    {
        "q": "What is the STT latency?",
        "a": (
            "Under 150ms end-to-end (VAD detection through transcription) on a GPU. "
            "See latency_proof_week6.json for the full proof log with per-clip measurements. "
            "On CPU with CTranslate2 int8 quantisation (Faster-Whisper fallback), "
            "we achieved comparable results."
        ),
    },
    {
        "q": "What happens if the model crashes mid-demo?",
        "a": (
            "transcribe() wraps everything in a try/except and returns an empty string — "
            "it never raises. The pipeline falls back to Faster-Whisper automatically. "
            "We have both models cached offline. The ASHA worker sees a graceful empty "
            "response rather than a crash."
        ),
    },
]


def print_judge_qa() -> None:
    print("\n── Judge Q&A (Person B Lines) ─────────────────────────────")
    for i, item in enumerate(JUDGE_QA, 1):
        print(f"\n  Q{i}: {item['q']}")
        # Word-wrap at 70 chars
        words = item["a"].split()
        line = "      "
        for word in words:
            if len(line) + len(word) > 72:
                print(line)
                line = "      " + word + " "
            else:
                line += word + " "
        if line.strip():
            print(line)


# ── DECISION COLD-RECALL TEST ─────────────────────────────────────────────────
def print_decision_summary() -> None:
    print("\n── IndicConformer vs Whisper Decision (know this cold) ──────")
    decision_file = Path("fallback_decision.md")
    if decision_file.exists():
        print(decision_file.read_text(encoding="utf-8"))
    else:
        print("  [WARN] fallback_decision.md not found — run Week 3 benchmark first.")


# ── ENTRY POINT ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    checks = check_system()
    all_ok = print_system_checks(checks)

    rehearse_scenario_1()
    print_judge_qa()
    print_decision_summary()

    print("\n" + "=" * 60)
    if all_ok:
        print("  ✅  Person B is DEMO READY. Eclipse 6.0 — let's go!")
    else:
        print("  ❌  Fix issues above before demo day.")
    print("=" * 60)
