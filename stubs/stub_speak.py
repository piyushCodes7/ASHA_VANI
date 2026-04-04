'''100ms silence at 16kHz mono int16'''
def speak(text: str) -> bytes:
    return b'\x00' * 3200