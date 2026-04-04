"""
stubs/stub_infer.py
===================
Person A commits this to /shared/stubs/ on DAY 1.
Person C, E import this until the real adapter is ready (Week 4).

CONTRACT (NEVER change this signature):
    infer(prompt: str, model=None, tokenizer=None) -> str

The model/tokenizer args are optional here (stub ignores them)
but the real infer.py accepts them — this keeps the signature
forward-compatible so Person E's pipeline.py needs zero changes
when the real model swaps in.
"""

# Fixed Hinglish responses per emergency keyword
# Realistic enough for Person C and E to test audio pipeline
_STUB_RESPONSES = {
    "seizure":   "Ghabrao mat. Bachche ko ek karwat par lita do. Munh mein kuch mat daalna. 5 minute se zyada jhatke aaye toh 108 pe call karo.",
    "jhatke":    "Ghabrao mat. Bachche ko ek karwat par lita do. Munh mein kuch mat daalna. 5 minute se zyada jhatke aaye toh 108 pe call karo.",
    "bleeding":  "Turant 108 pe call karo. Uterus ko massage karo. Maa ko garam rakho. Akele mat chodna.",
    "khoon":     "Turant 108 pe call karo. Uterus ko massage karo. Maa ko garam rakho. Akele mat chodna.",
    "thanda":    "Bachche ko maa ki chhaati se lagao. Kamra garam rakho. Agar temperature 35.5 se neeche hai toh PHC le jao.",
    "saans":     "Bachche ko saaf kapde se ponchhkar uthao. Peeth ragdo. Agar phir bhi saans nahi le raha toh turant 108 pe call karo.",
    "bukhar":    "Paracetamol dedo agar available hai. Thande paani ki pattiyan lagao. Zyada ho jaaye ya 3 din se zyada rahe toh PHC le jao.",
}
_DEFAULT = "Mujhe iski jaankari nahi hai. Kripya turant PHC jayein ya 108 par call karein."


def infer(prompt: str, model=None, tokenizer=None) -> str:
    """
    STUB — returns a hardcoded Hinglish response based on keywords.
    Replace with real infer() from infer.py when adapter is ready.
    """
    prompt_lower = prompt.lower()
    for keyword, response in _STUB_RESPONSES.items():
        if keyword in prompt_lower:
            return response
    return _DEFAULT


# ── Quick self-test ──────────────────────────────────────────
if __name__ == "__main__":
    tests = [
        "Didi, bachche ko jhatke aa rahe hain",
        "Bahut zyada khoon aa raha hai delivery ke baad",
        "Naya baby bahut thanda lag raha hai",
        "Random question that should trigger IDK",
    ]
    print("Stub infer() self-test:")
    for t in tests:
        print(f"  IN:  {t}")
        print(f"  OUT: {infer(t)}")
        print()
