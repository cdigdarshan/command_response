import os
import re
from typing import Dict, List, Tuple

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

DEFAULT_BERT_SLOT_DIR = "models/bert_slots"


def bio_tags_to_slots(tokens: List[str], bio_tags: List[str]) -> Dict[str, str]:
    slots: Dict[str, str] = {}
    current_type = None
    current_tokens: List[str] = []

    def _flush():
        nonlocal current_type, current_tokens
        if current_type and current_tokens:
            slots[current_type.title()] = " ".join(current_tokens)
        current_type = None
        current_tokens = []

    for tok, tag in zip(tokens, bio_tags):
        if tag.startswith("B-"):
            _flush()
            current_type = tag[2:]
            current_tokens = [tok]
        elif tag.startswith("I-") and current_type == tag[2:]:
            current_tokens.append(tok)
        else:
            _flush()

    _flush()
    return slots


def slots_to_bio_tags(tokens: List[str], slots: Dict[str, str]) -> List[str]:
    tags = ["O"] * len(tokens)
    lower_tokens = [t.lower() for t in tokens]

    for slot_name, slot_val in slots.items():
        val_tokens = slot_val.lower().split()
        if not val_tokens:
            continue
        tag_type = slot_name.upper()
        n = len(val_tokens)
        for i in range(len(lower_tokens) - n + 1):
            if lower_tokens[i : i + n] == val_tokens and all(t == "O" for t in tags[i : i + n]):
                tags[i] = f"B-{tag_type}"
                for j in range(1, n):
                    tags[i + j] = f"I-{tag_type}"
                break

    return tags


_HOUR = r"(?:\d{1,2}(?::\d{2})?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
_MINUTE = (r"(?:\s+(?:oh (?:one|two|three|four|five|six|seven|eight|nine)|ten|fifteen|"
           r"(?:twenty|thirty|forty|fifty)(?: five)?))?")
_SUFFIX = r"(?:am|pm|a m|p m|oclock)"  # preprocess_text turns "o'clock" into "oclock"
_TIME_PATTERNS = [
    rf"\b({_HOUR}{_MINUTE}\s*{_SUFFIX})\b",
    rf"\b(?:for|at)\s+({_HOUR}{_MINUTE})\b(?!\s+(?:minute|hour|day))",
    r"\b(noon|midnight)\b",
]
_DATE = (r"\b(today|tonight|tomorrow|(?:(?:this|next)\s+)?(?:week|weekend|monday|tuesday|"
         r"wednesday|thursday|friday|saturday|sunday))\b")
_TRAILING = rf"(?:\s+|^)(?:please|right now|now|like|{_DATE}|(?:for|on)$)$"


def _strip_trailing(value: str) -> str:
    previous = None
    while value != previous:
        previous = value
        value = re.sub(_TRAILING, "", value).strip()
    return value


class RuleBasedSlotFiller:
    """Baseline regex slot filler for assistant commands."""

    def predict(self, text: str, intent: str = None) -> Tuple[Dict[str, str], List[str]]:
        if not text or not text.strip():
            return {}, []

        tokens = text.split()
        cleaned = text.lower()
        slots: Dict[str, str] = {}

        if intent in ("Set alarm", "Weather query"):
            date = re.search(_DATE, cleaned)
            if date:
                slots["Date"] = date.group(1)

        if intent == "Set alarm":
            for pattern in _TIME_PATTERNS:
                m = re.search(pattern, cleaned)
                if m:
                    slots["Time"] = m.group(1).strip()
                    break

        elif intent == "Play music":
            m = re.search(r"\b(?:by|from)\s+(?!my\b)(.+)$", cleaned)
            if m and _strip_trailing(m.group(1)):
                slots["Artist"] = _strip_trailing(m.group(1))

        elif intent == "Weather query":
            parts = re.split(r"\b(?:in|for|at)\b", _strip_trailing(cleaned))
            if len(parts) > 1:
                place = _strip_trailing(parts[-1].strip())
                if place:
                    slots["Location"] = place

        elif intent in ("Email contact", "Make call"):
            clause = re.split(r"\b(?:saying|that|about|regarding)\b", cleaned)[0].strip()
            # greedy ".*" picks the last "to/email/call", so "email to john" gives "john"
            m = (re.search(r"\bgive\s+(.+?)\s+a\s+(?:call|ring)\b", clause)
                 or re.search(r".*\b(?:to|email|call|phone|dial|ring)\s+(.+)$", clause))
            if m:
                name = _strip_trailing(re.sub(r"\s+(?:on|over) (?:the |my )?phone\b", "", m.group(1)).strip())
                # "make a phone call" names nobody
                if name not in ("", "call", "someone"):
                    slots["Contact"] = name

        bio_tags = slots_to_bio_tags(tokens, slots)
        return slots, bio_tags


class BERTSlotFiller:
    """Neural slot filler backed by a fine-tuned BERT token-classification checkpoint."""

    def __init__(self, model_dir: str = DEFAULT_BERT_SLOT_DIR):
        self.model_dir = model_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = None
        self.model = None

    def load(self, model_dir: str = None) -> "BERTSlotFiller":
        target = model_dir or self.model_dir
        if not os.path.isdir(target):
            raise FileNotFoundError(f"BERT slot checkpoint not found at '{target}'.")
        self.tokenizer = AutoTokenizer.from_pretrained(target)
        self.model = AutoModelForTokenClassification.from_pretrained(target)
        self.model.to(self.device)
        self.model.eval()
        return self

    def predict(self, text: str, intent: str = None) -> Tuple[Dict[str, str], List[str]]:
        if not text or not text.strip():
            return {}, []

        tokens = text.split()
        encoding = self.tokenizer(
            tokens,
            is_split_into_words=True,
            return_tensors="pt",
            truncation=True,
            max_length=64,
        )
        word_ids = encoding.word_ids(batch_index=0)
        inputs = {k: v.to(self.device) for k, v in encoding.items()}

        with torch.no_grad():
            logits = self.model(**inputs).logits
            pred_ids = torch.argmax(logits, dim=-1)[0].cpu().tolist()

        bio_tags = ["O"] * len(tokens)
        seen_words = set()
        for idx, word_idx in enumerate(word_ids):
            if word_idx is not None and word_idx not in seen_words:
                seen_words.add(word_idx)
                bio_tags[word_idx] = self.model.config.id2label[pred_ids[idx]]

        slots = bio_tags_to_slots(tokens, bio_tags)
        return slots, bio_tags


def load_slot_filler(model_type: str = "rules", fallback_to_rules: bool = True):
    if model_type.lower() == "bert":
        try:
            return BERTSlotFiller().load(), "bert"
        except FileNotFoundError:
            if not fallback_to_rules:
                raise
    return RuleBasedSlotFiller(), "rules"
