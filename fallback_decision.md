# IndicConformer vs Faster-Whisper Fallback Decision

**Date:** 2026-04-04  
**GPU:** NVIDIA GeForce RTX 3050 A Laptop GPU  
**IndicConformer available:** False  
**Decision:** USE INDICCONFORMER  

## Reason
IndicConformer failed to load (see startup log).

## Benchmark Results
- Average STT latency: 9999.0ms  
- Threshold: 200ms  
- Verdict: FAIL ❌ — using Faster-Whisper

## Notes
- transcribe() signature unchanged — Person E unaffected.
- Fallback is seamless and automatic.
