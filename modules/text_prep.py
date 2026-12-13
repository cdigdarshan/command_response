import re
from typing import List, Tuple


def preprocess_text(text: str) -> Tuple[str, List[str]]:
    """
    Normalizes an ASR transcript while preserving numbers and colons
    needed for time/entity slot filling.
    Returns (clean_text, tokens).
    """
    if not text or not isinstance(text, str):
        return "", []

    cleaned = text.lower().strip()
    # Keep word characters, whitespace, and colons (e.g., 7:30)
    cleaned = re.sub(r"[^\w\s:]", "", cleaned)
    # Remove stray trailing/leading colons not attached to digits
    cleaned = re.sub(r"(?<!\d):|:(?!\d)", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    tokens = cleaned.split() if cleaned else []
    return cleaned, tokens


if __name__ == "__main__":
    samples = [
        "Set an alarm for 7:30 AM!",
        "What is the weather in Tezpur?",
        "Play music by Arijit Singh.",
        "   Call   Rohan...  ",
        "",
    ]
    for s in samples:
        clean_str, toks = preprocess_text(s)
        print(f"Raw: '{s}' -> Clean: '{clean_str}' | Tokens: {toks}")
