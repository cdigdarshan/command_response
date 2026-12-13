import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.data_utils import tokenize_clean, validate_dataset

# Default SLURP intent mapping to your project's target intents
SLURP_INTENT_MAP = {
    "alarm_set": "Set alarm",
    "play_music": "Play music",
    "weather_query": "Weather query",
    "calendar_set": "Set calendar",
}

SLURP_SLOT_MAP = {
    "time": "Time",
    "artist_name": "Artist",
    "place_name": "Location",
    "person": "Contact",
    "date": "Date",
}


def align_bio_tags(transcript: str, slots: Dict[str, str]) -> Tuple[List[str], List[str]]:
    tokens = tokenize_clean(transcript)
    bio_tags = ["O"] * len(tokens)

    for slot_type, slot_val in slots.items():
        slot_tokens = tokenize_clean(slot_val)
        if not slot_tokens:
            continue
        tag_upper = slot_type.upper()
        n = len(slot_tokens)
        for i in range(len(tokens) - n + 1):
            if tokens[i : i + n] == slot_tokens:
                bio_tags[i] = f"B-{tag_upper}"
                for j in range(1, n):
                    bio_tags[i + j] = f"I-{tag_upper}"
                break

    return tokens, bio_tags


def parse_slurp_annotation(annotation: str) -> Dict[str, str]:
    """Parses SLURP bracket annotations like '[time : eight]' into a slot dict."""
    slots: Dict[str, str] = {}
    for raw_type, raw_val in re.findall(r"\[([^:\]]+)\s*:\s*([^\]]+)\]", annotation):
        raw_type = raw_type.strip().lower()
        raw_val = raw_val.strip()
        mapped_type = SLURP_SLOT_MAP.get(raw_type, raw_type.title())
        slots[mapped_type] = raw_val
    return slots


def convert_slurp(
    jsonl_path: str,
    audio_dir: str,
    output_path: str,
    max_per_intent: int = 50,
    keep_all_intents: bool = False,
) -> List[Dict]:
    dataset: List[Dict] = []
    counts: Dict[str, int] = {}

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            raw_intent = row.get("intent", "")
            if not keep_all_intents and raw_intent not in SLURP_INTENT_MAP:
                continue

            intent = SLURP_INTENT_MAP.get(raw_intent, raw_intent)
            if counts.get(intent, 0) >= max_per_intent:
                continue

            recordings = row.get("recordings", [])
            if not recordings:
                continue

            # Prefer close-talk headset recording if available
            chosen = next(
                (r for r in recordings if "headset" in r.get("file", "")),
                recordings[0],
            )
            audio_file = os.path.join(audio_dir, chosen["file"])
            if not os.path.exists(audio_file):
                continue

            transcript = row.get("sentence", "").strip()
            slots = parse_slurp_annotation(row.get("sentence_annotation", ""))
            tokens, bio_tags = align_bio_tags(transcript, slots)
            if not tokens:
                continue

            sample_id = f"slurp_{row.get('slurp_id', len(dataset) + 1)}"
            dataset.append({
                "id": sample_id,
                "speaker_id": str(chosen.get("usrid", "unknown")),
                "audio_path": audio_file,
                "transcript": transcript,
                "intent": intent,
                "slots": slots,
                "tokens": tokens,
                "bio_tags": bio_tags,
            })
            counts[intent] = counts.get(intent, 0) + 1

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2)
    return dataset


def convert_csv(
    csv_path: str,
    audio_dir: str,
    output_path: str,
) -> List[Dict]:
    """
    Converts a CSV with columns:
    audio_path, transcript, intent, slot_type (optional), slot_value (optional), speaker_id (optional)
    """
    dataset: List[Dict] = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader, 1):
            rel_audio = row["audio_path"].strip()
            audio_file = rel_audio if os.path.exists(rel_audio) else os.path.join(audio_dir, rel_audio)
            if not os.path.exists(audio_file):
                continue

            transcript = row["transcript"].strip()
            intent = row["intent"].strip()
            slots = {}
            if row.get("slot_type") and row.get("slot_value"):
                slots[row["slot_type"].strip()] = row["slot_value"].strip()

            tokens, bio_tags = align_bio_tags(transcript, slots)
            if not tokens:
                continue

            dataset.append({
                "id": row.get("id", f"sample_{idx:04d}"),
                "speaker_id": row.get("speaker_id", "spk1"),
                "audio_path": audio_file,
                "transcript": transcript,
                "intent": intent,
                "slots": slots,
                "tokens": tokens,
                "bio_tags": bio_tags,
            })

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2)
    return dataset


def main():
    parser = argparse.ArgumentParser(description="Convert an existing real-audio SLU dataset to data/dataset.json")
    parser.add_argument("--format", choices=["slurp", "csv"], required=True)
    parser.add_argument("--annotations", required=True, help="Path to SLURP .jsonl or custom .csv file")
    parser.add_argument("--audio-dir", required=True, help="Directory containing the .flac/.wav audio files")
    parser.add_argument("--output", default="data/dataset.json")
    parser.add_argument("--max-per-intent", type=int, default=50, help="Max samples per intent (SLURP mode)")
    parser.add_argument("--keep-all-intents", action="store_true", help="Keep all SLURP intents instead of the 4 mapped ones")
    args = parser.parse_args()

    if args.format == "slurp":
        data = convert_slurp(
            jsonl_path=args.annotations,
            audio_dir=args.audio_dir,
            output_path=args.output,
            max_per_intent=args.max_per_intent,
            keep_all_intents=args.keep_all_intents,
        )
    else:
        data = convert_csv(
            csv_path=args.annotations,
            audio_dir=args.audio_dir,
            output_path=args.output,
        )

    print(f"Wrote {len(data)} real-audio samples to {args.output}")
    issues = validate_dataset(args.output, check_audio_exists=True)
    if issues:
        print(f"Validation warnings ({len(issues)}):")
        for err in issues[:10]:
            print(" -", err)
    else:
        print("Validation passed with 0 errors (all audio files verified).")


if __name__ == "__main__":
    main()
