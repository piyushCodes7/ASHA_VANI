"""
transcript_logger.py
====================
Person B (STT Lead) - Background logging component.
Must not add any latency to the main pipeline.
"""
import threading
import datetime
import os

def _write(session: dict):
    """Internal write function running on a daemon thread."""
    try:
        log_file = "ASHA_Clinical_Logs_2026.md"
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(f"\n## Session: {session.get('patient_tag', 'Unknown')} | {timestamp}\n")
            f.write(f"**Tags**: {', '.join(session.get('tags', []))}\n\n")
            
            for item in session.get('history', []):
                role = item.get('role', 'unknown')
                text = item.get('text', '')
                f.write(f"- **{role}**: {text}\n")
            f.write("---\n")
    except Exception as e:
        print(f"[ASHA-VANI LOGGER ERROR] {e}")

def save_transcript(session: dict) -> None:
    """
    Fire-and-forget save mechanism. ZERO latency impact.
    Expects session format: { 'patient_tag': str, 'tags': [str], 'history': [{'role': str, 'text': str}] }
    """
    # Start a daemon thread so it dies gracefully if the main process exits
    threading.Thread(target=_write, args=(session,), daemon=True).start()
