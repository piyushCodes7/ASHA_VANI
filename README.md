## WORK DISTRO


# Person A — AI/ML Lead (Govind Jindal)

- Best hardware: Mac (Apple Silicon) or Linux. Apple MPS works perfectly for Qwen2.5-3B
development; Colab T4 handles the actual LoRA training run.
- Install oumi, transformers, bitsandbytes, peft. Download
Qwen/Qwen2.5-3B-Instruct. Write a local inference test: load the base model, pass in a
dummy Hinglish prompt, print the output. Get cold-start inference time on your machine. This is
your baseline.
- Write train.yaml. The key fields: model.name_or_path, peft.type: lora,
peft.r: 8, peft.lora_alpha: 32, peft.target_modules: [q_proj, v_proj,
k_proj, o_proj], data.dataset_name: path/to/golden_100.jsonl,
training.max_steps: 300, training.per_device_train_batch_size: 4,
training.bf16: true. Load Person D's first 50 pairs and do a dry-run to confirm Oumi
reads them without errors.
- Full training run on Google Colab T4. Export the adapter as adapter.safetensors.
Write the production inference function with the exact signature infer(prompt: str) ->
str — this is your contract with Person E. Apply INT8 quantisation via BitsAndBytesConfig.
Test with 20 sample queries and check that all critical emergencies trigger 108 escalation.
- Constrained decoding via outlines library. This mathematically locks output to the
4-step NHM schema. Plug in contrastive decoding — run base model logits alongside LoRA
logits and amplify the LoRA distribution.


# Person B — STT Lead (Manan)

- Best hardware: Windows (CUDA) or Linux. IndicConformer runs significantly faster on CUDA
than CPU.
- Start with faster-whisper (tiny model) as a stub so you can test your pipeline
shape immediately — no GPU required. Build the complete VAD + STT module: Silero VAD
listens on the mic, triggers on speech, captures audio bytes, passes to Whisper, returns a
Hinglish string. Target: transcribe(audio_bytes: bytes) -> str. Test with 10 recorded
voice samples. Measure latency. Log every result.
- Swap Faster-Whisper for IndicConformer from AI4Bharat's HuggingFace repo. This
requires CUDA. Run the same 10 test samples. If latency exceeds 200ms per utterance, keep
Faster-Whisper as the production fallback and flag it to Person E. The swap is drop-in because
your interface contract doesn't change.
- Add transcript logging. At the end of every transcription, append to
ASHA_Clinical_Logs_2026.md with timestamp, #tags, and raw transcript. The logging is a
fire-and-forget background thread — it must never add latency to the main pipeline.


# Person C — TTS + Backend Lead (Bhavishya Grover)

Best hardware: Mac (Apple Silicon) or Windows. Piper TTS is CPU-only, so platform doesn't
matter for TTS. FastAPI runs anywhere.
- Install piper-tts and download the hi_IN-priyamvada-medium voice model.
Write speak(text: str) -> bytes — takes a string, returns raw WAV bytes. Separately,
scaffold the FastAPI app with a single POST /query endpoint that accepts {"text":
"..."} and returns {"response": "..."}. Use a stub SLM (just echo the input) so the API
works end-to-end immediately.
- Implement the sentence splitter. The core logic: as tokens stream from the SLM,
accumulate them until you hit a ., !, or ?. At that point, fire Piper TTS on that first sentence
immediately — don't wait for the full response. Queue remaining sentences. This is the
mechanism that gets you under 500ms perceived latency.
- Wire the sentence splitter into the FastAPI streaming endpoint using
StreamingResponse. The endpoint should stream audio chunks as they are generated, not
wait for the full TTS to complete.
- Telemetry strip. Set TRANSFORMERS_OFFLINE=1, HF_DATASETS_OFFLINE=1 as
environment variables. Test Piper with network disabled — it must not call home. If any library
crashes, wrap its import in a try/except that falls back gracefully. Build the Docker container or at
minimum an air_gap_test.sh that disables the network interface and runs the full pipeline.


# Person D — Dataset Lead (Asmit Chitkara)

Hardware: Any machine. This role requires zero GPU and zero model downloads. It's a text
creation + verification task.
- Generate the first 50 JSONL pairs. Use the WHO constitution (it's fully written in your
Gemini doc — copy-paste it directly into Claude or Gemini as the system prompt). Cover the 3
core emergencies: febrile seizure, postpartum hemorrhage, neonatal hypothermia. Each
emergency gets 5 emotional tones × 3 protocols = 15 pairs minimum per emergency. Manually
read every single pair. Delete any where the Hinglish sounds robotic or where the AI
added/removed a medical step.
- Complete the Golden 100. Add "baby not breathing" as Protocol 4. Add 15–20
adversarial IDK pairs — out-of-scope queries (treating cancer, asking for a diagnosis) where the
correct answer is always exactly: "Mujhe iski jaankari nahi hai. Kripya turant
PHC jayein ya 108 par call karein." Validate the complete file loads in Oumi's
dataset loader without errors — Person A can confirm this.
Ongoing: You are also the judge Q&A prep lead. Build the answer sheet from Section 15 of
your Word document into a physical cue card for demo day. You know every attack vector —
febrile seizure protocol steps, Bhojpuri accent defence, dataset size defence, VRAM constraint defence.


# Person E — Integration + Demo Lead (Piyush Sharma)

Hardware: The machine that will be used for the live demo. Ideally Linux or Windows with the
best NVIDIA GPU in the group, since that's closest to a real PHC clinic laptop.
- This is your entire week. Pull Person A's infer() function, Person B's
transcribe() function, and Person C's speak() + FastAPI endpoint. Wire them: mic →
VAD → transcribe() → urgency keyword check → infer() → sentence
splitter → speak(). Measure end-to-end latency on 20 real voice queries. Log every
millisecond split: VAD detection time, STT time, SLM first-token time, TTS first-audio time. If the
total exceeds 800ms, immediately escalate to Person A (quantisation) and Person C (streaming
fix).
- Implement the FastAPI warm-start: on server boot, run one dummy query to pre-load
all model weights into VRAM. This eliminates the cold-start delay during the demo. Add the live
latency counter to the terminal output — every query should print VAD: 28ms | STT: 142ms
| SLM: 95ms | TTS: 180ms | TOTAL: 445ms.
- Rehearse all three demo scenarios until they are muscle memory. Scenario 1 is the
most important — febrile seizure query, WiFi killed mid-demo, agent responds offline in under
500ms. Record a backup video of the full pipeline running cleanly. Prepare the side-by-side
terminal showing base Qwen vs LoRA for the Oumi sponsor judges.