"""
stub_infer.py  — FIXED for Person E
====================================
Signature now matches infer_rag.infer() exactly:
    infer(prompt, model, tokenizer, rag, max_new_tokens=80, urgency=None)

This is why pipeline.py was crashing — old stub had only 2 args.
"""

_STUB_RESPONSES = {
    "seizure":  "Ghabrao mat. Bachche ko karwat par lita do. Munh mein kuch mat daalna. 5 minute se zyada jhatke aaye toh 108 call karo.",
    "jhatke":   "Ghabrao mat. Bachche ko karwat par lita do. Munh mein kuch mat daalna. 5 minute se zyada jhatke aaye toh 108 call karo.",
    "bleeding": "Turant 108 call karo. Uterus massage karo. Maa ko garam rakho.",
    "khoon":    "Turant 108 call karo. Uterus massage karo. Maa ko garam rakho.",
    "thanda":   "Bachche ko maa ki chhati se lagao (KMC). Kamra garam rakho. Temperature 35.5 se neeche hai toh PHC le jao.",
    "saans":    "Bacche ko saaf kapde se poncho. Peeth ragdo. Phir bhi saans nahi le raha toh 108 call karo.",
    "bukhar":   "Kapde dheele karo. Thanda paani ki patti lagao. 3 din se zyada ho toh PHC le jao.",
}

IDK_PHRASE = "Mujhe iski jaankari nahi hai. Kripya turant PHC jayein ya 108 par call karein."

IDK_TRIGGERS = {
    "cancer", "diabetes", "insulin", "surgery", "operation",
    "prescription", "x-ray", "xray", "specialist",
}


def infer(prompt: str, model=None, tokenizer=None, rag=None,
          max_new_tokens: int = 80, urgency: str = None) -> str:
    """
    STUB — matches infer_rag.infer() signature exactly.
    Returns hardcoded Hinglish response based on keywords.
    """
    prompt_lower = prompt.lower()

    # IDK gate
    if any(t in prompt_lower for t in IDK_TRIGGERS):
        return IDK_PHRASE

    # Emergency/protocol keywords
    for keyword, response in _STUB_RESPONSES.items():
        if keyword in prompt_lower:
            return response

    return IDK_PHRASE