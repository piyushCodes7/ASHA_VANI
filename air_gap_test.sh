#!/bin/bash
# System air-gap testing harness for offline inference 

echo "[ASHA-VANI] Sourcing strict offline environment variables"
source .env

echo "[ASHA-VANI] Running system offline..."
# We run the basic pipeline test here
python3 pipeline.py

echo "[ASHA-VANI] Offline test completed"