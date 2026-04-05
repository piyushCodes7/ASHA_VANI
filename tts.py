import subprocess

def speak(text: str) -> bytes:
    """
    Person C TTS implementation using Piper.
    Takes Hinglish text, returns 16kHz mono int16 raw PCM bytes.
    Never crashes — returns silence on failure.
    """
    try:
        # Call Piper binary with --output-raw. 
        # Expects ./piper/piper and ./voices/hi_IN-priyamvada-medium.onnx to exist.
        result = subprocess.run(
            [
                "./piper/piper",
                "--model", "./voices/hi_IN-priyamvada-medium.onnx",
                "--output-raw"
            ],
            input=text.encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True
        )
        return result.stdout
    except Exception as e:
        print(f"[ASHA-VANI TTS ERROR] {e}")
        # Return 100ms silence at 16kHz mono int16 on failure
        return b'\x00' * 3200
