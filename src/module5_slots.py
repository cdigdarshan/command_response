import re
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction import DictVectorizer
from sklearn.pipeline import make_pipeline
from src.module3_preprocessing import preprocess_text
from src.module1_dataset import train_df

def extract_slots_rule_based(text, intent):
    slots = {}
    cleaned = preprocess_text(text)
    if intent == "Set alarm":
        m = re.search(r'(?:for|at)\s+(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)', cleaned, re.IGNORECASE)
        if not m:
            m = re.search(r'(\d{1,2}(?::\d{2})?\s*(?:am|pm))', cleaned, re.IGNORECASE)
        if m:
            slots["Time"] = m.group(1).strip().upper()
    elif intent == "Play music":
        m = re.search(r'by\s+([a-zA-Z\s]+)$', cleaned, re.IGNORECASE)
        if m:
            slots["Artist"] = m.group(1).strip().title()
    elif intent == "Weather query":
        m = re.search(r'in\s+([a-zA-Z\s]+)$', cleaned, re.IGNORECASE)
        if m:
            slots["Location"] = m.group(1).strip().title()
    elif intent == "Make call":
        m = re.search(r'(?:call to|call|dial|phone)\s+([a-zA-Z\s]+)$', cleaned, re.IGNORECASE)
        if m:
            slots["Contact"] = m.group(1).strip().title()
    return slots

def create_bio_tags(cleaned_text, slot_type, slot_value):
    tokens = cleaned_text.split()
    val_tokens = preprocess_text(str(slot_value)).split()
    tags = ["O"] * len(tokens)
    n = len(val_tokens)
    for i in range(len(tokens) - n + 1):
        if tokens[i:i + n] == val_tokens:
            tags[i] = f"B-{slot_type}"
            for j in range(1, n):
                tags[i + j] = f"I-{slot_type}"
            break
    return tokens, tags

def token_features(tokens, index):
    word = tokens[index]
    prev_word = tokens[index - 1] if index > 0 else "<START>"
    prev2_word = tokens[index - 2] if index > 1 else "<START>"
    next_word = tokens[index + 1] if index < len(tokens) - 1 else "<END>"
    return {
        "word": word,
        "prev_word": prev_word,
        "prev2_word": prev2_word,
        "next_word": next_word,
        "is_digit": any(c.isdigit() for c in word),
        "has_colon": ":" in word,
        "is_am_pm": word in ("am", "pm"),
        "prefix_2": word[:2],
        "suffix_2": word[-2:]
    }

X_token_dicts, y_token_tags = [], []
for _, row in train_df.iterrows():
    tokens, tags = create_bio_tags(row["cleaned_text"], row["slot_type"], row["slot_value"])
    for idx in range(len(tokens)):
        X_token_dicts.append(token_features(tokens, idx))
        y_token_tags.append(tags[idx])

token_clf = make_pipeline(
    DictVectorizer(),
    LogisticRegression(max_iter=500, C=5.0, random_state=42)
)
token_clf.fit(X_token_dicts, y_token_tags)

def extract_slots_token_model(text):
    cleaned = preprocess_text(text)
    tokens = cleaned.split()
    if not tokens:
        return {}
    feats = [token_features(tokens, i) for i in range(len(tokens))]
    pred_tags = token_clf.predict(feats)
    slots = {}
    current_type = None
    current_words = []
    for token, tag in zip(tokens, pred_tags):
        if tag.startswith("B-"):
            if current_type and current_words:
                val = " ".join(current_words)
                slots[current_type] = val.upper() if current_type == "Time" else val.title()
            current_type = tag[2:]
            current_words = [token]
        elif tag.startswith("I-") and current_type == tag[2:]:
            current_words.append(token)
        else:
            if current_type and current_words:
                val = " ".join(current_words)
                slots[current_type] = val.upper() if current_type == "Time" else val.title()
            current_type = None
            current_words = []
    if current_type and current_words:
        val = " ".join(current_words)
        slots[current_type] = val.upper() if current_type == "Time" else val.title()
    return slots

def extract_slots(text, intent, approach="rule"):
    if approach == "rule":
        return extract_slots_rule_based(text, intent)
    return extract_slots_token_model(text)
