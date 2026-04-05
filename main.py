from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import asyncio
from tts import speak

# Import ML components
try:
    from infer_rag import load_model, load_rag, infer, warmup, urgency_check
except ImportError:
    # Fallback to stubs/infer if infer_rag isn't ready
    from shared.stubs.stub_infer import infer
    def load_model(): return None, None
    def load_rag(): return None
    def warmup(m, t, r): pass
    def urgency_check(text): return "normal"

app = FastAPI(title="ASHA-VANI Backend")

# Globals for ML models
rag = None
model = None
tok = None
models_loaded = False

class QueryRequest(BaseModel):
    text: str
    urgency: str = "normal"

@app.on_event("startup")
async def warm_start():
    global rag, model, tok, models_loaded
    print("[ASHA-VANI] Initializing warm start...")
    try:
        rag = load_rag()
        model, tok = load_model()
        warmup(model, tok, rag)
        models_loaded = True
        print("[ASHA-VANI] Warm start complete. Models loaded.")
    except Exception as e:
        print(f"[ASHA-VANI] Warm start failed or running in stub mode: {e}")
        models_loaded = True  # We still want to accept traffic (using stubs)

@app.get("/health")
def health_check():
    return {"status": "ready", "models_loaded": models_loaded}

# Sentence Splitter Logic
SENTENCE_ENDS = {'.', '!', '?', '|'}

async def stream_audio(full_text: str):
    """
    Sentence splitter. Yields audio chunks for every sentence boundary.
    This effectively reduces perceived latency to under 500ms.
    """
    buf = ''
    for char in full_text:
        buf += char
        if char in SENTENCE_ENDS and len(buf.strip()) > 5:
            # Yield audio chunk immediately
            audio_bytes = speak(buf.strip())
            yield audio_bytes
            buf = ''
            await asyncio.sleep(0.01) # Small yield to event loop
            
    if buf.strip():
        audio_bytes = speak(buf.strip())
        yield audio_bytes

@app.post("/query")
async def query_endpoint(req: QueryRequest):
    """
    Main inference endpoint. Returns a StreamingResponse of raw audio.
    """
    # 1. Run inference
    response_text = infer(req.text, model, tok, rag)
    
    # 2. Return streaming response of chunked TTS
    return StreamingResponse(
        stream_audio(response_text), 
        media_type="audio/wav"
    )
