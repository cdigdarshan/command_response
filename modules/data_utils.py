import json
import os
import re
from typing import Dict, List, Tuple
from sklearn.model_selection import train_test_split

DEFAULT_INTENTS = ["Set alarm", "Play music", "Weather query", "Make call"]

DEFAULT_BIO_TAGS = [
    "O",
    "B-TIME", "I-TIME",
    "B-ARTIST", "I-ARTIST",
    "B-LOCATION", "I-LOCATION",
    "B-CONTACT", "I-CONTACT",
]

REQUIRED_FIELDS = {
    "id", "speaker_id", "audio_path", "transcript",
    "intent", "slots", "tokens", "bio_tags"
}


def tokenize_clean(text: str) -> List[str]:
    text = text.lower().strip()
    text = re.sub(r"[^\w\s:]", "", text)
    text = re.sub(r"(?<!\d):|:(?!\d)", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.split() if text else []


def get_label_vocab(data: List[Dict]) -> Tuple[List[str], List[str]]:
    """Extracts sorted intent labels and BIO tags present in a dataset."""
    intents = sorted({item["intent"] for item in data})
    tags = {"O"}
    for item in data:
        tags.update(item["bio_tags"])
    bio_tags = ["O"] + sorted(t for t in tags if t != "O")
    return intents, bio_tags


def load_extra_commands(path: str = "data/call_commands.json") -> List[Dict]:
    """Hand-written text commands used for training only, never for testing."""
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        rows = json.load(f)
    for row in rows:
        tokens = tokenize_clean(row["transcript"])
        tags = ["O"] * len(tokens)
        for name, value in row["slots"].items():
            val = tokenize_clean(value)
            for i in range(len(tokens) - len(val) + 1):
                if tokens[i : i + len(val)] == val:
                    tags[i] = f"B-{name.upper()}"
                    tags[i + 1 : i + len(val)] = [f"I-{name.upper()}"] * (len(val) - 1)
                    break
        row["tokens"], row["bio_tags"] = tokens, tags
    return rows


def validate_dataset(
    dataset_path: str = "data/dataset.json",
    check_audio_exists: bool = True,
) -> List[str]:
    """Validates schema, BIO alignment, and audio file paths."""
    errors = []
    if not os.path.exists(dataset_path):
        return [f"Dataset file not found: {dataset_path}"]

    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list) or len(data) == 0:
        return ["Dataset must be a non-empty JSON list."]

    for i, item in enumerate(data):
        item_id = item.get("id", f"index_{i}")
        missing = REQUIRED_FIELDS - set(item.keys())
        if missing:
            errors.append(f"[{item_id}] Missing fields: {missing}")
            continue

        if not item["intent"]:
            errors.append(f"[{item_id}] Empty intent label")

        if len(item["tokens"]) != len(item["bio_tags"]):
            errors.append(
                f"[{item_id}] Token/BIO length mismatch: "
                f"{len(item['tokens'])} tokens vs {len(item['bio_tags'])} tags"
            )

        if check_audio_exists and not os.path.exists(item["audio_path"]):
            errors.append(f"[{item_id}] Audio file missing: {item['audio_path']}")

    return errors


def load_and_split_dataset(
    dataset_path: str = "data/dataset.json",
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[List[Dict], List[Dict]]:
    """Loads dataset.json and returns a stratified train/test split."""
    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    intents = [item["intent"] for item in data]
    train_data, test_data = train_test_split(
        data,
        test_size=test_size,
        stratify=intents,
        random_state=random_state,
    )
    return train_data, test_data


if __name__ == "__main__":
    issues = validate_dataset("data/dataset.json", check_audio_exists=True)
    if issues:
        print(f"Found {len(issues)} validation issues (showing first 10):")
        for err in issues[:10]:
            print(" -", err)
    else:
        train_split, test_split = load_and_split_dataset("data/dataset.json")
        intents, bio_tags = get_label_vocab(train_split + test_split)
        print(f"Validation passed! Train: {len(train_split)}, Test: {len(test_split)}")
        print(f"Intents ({len(intents)}): {intents}")
        print(f"BIO Tags ({len(bio_tags)}): {bio_tags}")
