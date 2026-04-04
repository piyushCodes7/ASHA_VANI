# ASHA-VANI — Interface Contracts
# Every team member signs off on this by end of Week 4.
# NOTHING in this file changes without a team sync.

## Function signatures (FROZEN)

```python
# Person B
transcribe(audio_bytes: bytes) -> str

# Person A
infer(prompt: str, model, tokenizer) -> str

# Person C
speak(text: str) -> bytes

# Person B
save_transcript(session: dict) -> None
```

## Audio format (FROZEN)
- Sample rate:  16000 Hz
- Channels:     1 (mono)
- Encoding:     int16 PCM
- Container:    raw bytes (no WAV header) inside pipeline

## File paths (FROZEN)
```
/shared/data/golden_100.jsonl          ← Person D
/shared/stubs/stub_transcribe.py       ← Person B  (commit Day 1)
/shared/stubs/stub_infer.py            ← Person A  (commit Day 1)
/shared/stubs/stub_speak.py            ← Person C  (commit Day 1)
./adapters/asha_vani_lora/             ← Person A  (deliver Week 4)
./logs/baseline_inference_log.json     ← Person A  (deliver Week 1)
./logs/eval_results.json               ← Person A  (deliver Week 4)
ASHA_Clinical_Logs_2026.md             ← Person B  (runtime, Week 7)
```

## Urgency keywords (FROZEN — source of truth in infer.py)
Import from infer.py: `from infer import URGENCY_KEYWORDS`
Do NOT duplicate this list in pipeline.py or any other file.

## IDK refusal phrase (FROZEN — exact string, copy-paste only)
```
Mujhe iski jaankari nahi hai. Kripya turant PHC jayein ya 108 par call karein.
```

## Sign-off
- [ ] Person A confirmed
- [ ] Person B confirmed
- [ ] Person C confirmed
- [ ] Person D confirmed
- [ ] Person E confirmed
