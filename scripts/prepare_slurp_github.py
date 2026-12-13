import argparse
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Tuple

import librosa
import numpy as np
import soundfile as sf

TARGET_SR = 16000

SLURP_INTENT_MAP = {
    "alarm_set": "Set alarm",
    "play_music": "Play music",
    "weather_query": "Weather query",
    "email_sendemail": "Email contact",
}

SLURP_ENTITY_MAP = {
    "time": "Time",
    "date": "Date",
    "artist_name": "Artist",
    "place_name": "Location",
    "person": "Contact",
    "relation": "Contact",
}


def tokenize_clean(text: str) -> List[str]:
    text = text.lower().strip()
    text = re.sub(r"[^\w\s:]", "", text)
    text = re.sub(r"(?<!\d):|:(?!\d)", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.split() if text else []


def parse_annotation(annotation: str, map_entities: bool = True) -> Dict[str, str]:
    if not annotation:
        return {}
    slots: Dict[str, str] = {}
    for raw_type, raw_val in re.findall(r"\[([^:\]]+)\s*:\s*([^\]]+)\]", annotation):
        etype = raw_type.strip().lower()
        val = raw_val.strip()
        if not val:
            continue
        if map_entities:
            if etype not in SLURP_ENTITY_MAP:
                continue
            slot_name = SLURP_ENTITY_MAP[etype]
        else:
            slot_name = etype.upper()
        if slot_name not in slots:
            slots[slot_name] = val
    return slots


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
            if tokens[i : i + n] == slot_tokens and all(t == "O" for t in bio_tags[i : i + n]):
                bio_tags[i] = f"B-{tag_upper}"
                for j in range(1, n):
                    bio_tags[i + j] = f"I-{tag_upper}"
                break
    return tokens, bio_tags


def pick_best_recording(recordings: List[Dict], audio_dir: str):
    """Prefers close-talk (-headset) recordings with the lowest WER."""
    if not recordings:
        return None, ""

    def sort_key(rec: Dict):
        fname = rec.get("file", "")
        is_distant = 0 if "-headset" in fname else 1
        try:
            wer = float(rec.get("wer", 999.0))
        except (TypeError, ValueError):
            wer = 999.0
        return (is_distant, wer)

    for rec in sorted(recordings, key=sort_key):
        full_path = os.path.join(audio_dir, rec.get("file", ""))
        if os.path.exists(full_path):
            return rec, full_path
    return None, ""


def convert_to_wav(src_path: str, dst_wav_path: str) -> bool:
    """Converts a .flac (or other audio) clip into 16 kHz mono .wav."""
    try:
        y, sr = sf.read(src_path, dtype="float32")
    except Exception:
        y, sr = librosa.load(src_path, sr=TARGET_SR, mono=True)

    if y.ndim > 1:
        y = np.mean(y, axis=1)
    if sr != TARGET_SR:
        y = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=TARGET_SR)

    Path(dst_wav_path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(dst_wav_path, y.astype(np.float32), TARGET_SR)
    return True


def main():
    parser = argparse.ArgumentParser(description="Export SLURP GitHub data with 16 kHz mono .wav files")
    parser.add_argument("--jsonl", default="data/raw/slurp/dataset/slurp/train.jsonl")
    parser.add_argument("--audio-dir", default="data/raw/slurp/audio/slurp_real")
    parser.add_argument("--wav-out-dir", default="data/audio")
    parser.add_argument("--output", default="data/dataset.json")
    parser.add_argument("--max-per-intent", type=int, default=50)
    parser.add_argument("--all-intents", action="store_true")
    args = parser.parse_args()

    if not os.path.exists(args.jsonl):
        raise FileNotFoundError(f"Missing {args.jsonl}. Clone pswietojanski/slurp first.")

    dataset: List[Dict] = []
    counts: Dict[str, int] = {}

    with open(args.jsonl, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            row = json.loads(line)
            raw_intent = (row.get("intent") or f"{row.get('scenario', '')}_{row.get('action', '')}").strip()

            if not args.all_intents and raw_intent not in SLURP_INTENT_MAP:
                continue

            intent = raw_intent if args.all_intents else SLURP_INTENT_MAP[raw_intent]
            if args.max_per_intent > 0 and counts.get(intent, 0) >= args.max_per_intent:
                continue

            chosen_rec, flac_path = pick_best_recording(row.get("recordings", []), args.audio_dir)
            if chosen_rec is None:
                continue

            transcript = str(row.get("sentence", "")).strip()
            if not transcript:
                continue

            slots = parse_annotation(row.get("sentence_annotation", ""), map_entities=not args.all_intents)
            tokens, bio_tags = align_bio_tags(transcript, slots)
            if not tokens:
                continue

            sample_id = f"slurp_{row.get('slurp_id', line_num)}"
            wav_path = os.path.join(args.wav_out_dir, f"{sample_id}.wav")
            convert_to_wav(flac_path, wav_path)

            dataset.append({
                "id": sample_id,
                "speaker_id": str(chosen_rec.get("usrid", "unknown")),
                "audio_path": wav_path,
                "transcript": transcript,
                "intent": intent,
                "slots": slots,
                "tokens": tokens,
                "bio_tags": bio_tags,
            })
            counts[intent] = counts.get(intent, 0) + 1

    valid_intents = {k for k, v in counts.items() if v >= 5}
    dataset = [item for item in dataset if item["intent"] in valid_intents]

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2)

    print(f"Exported {len(dataset)} samples with 16 kHz mono .wav files -> {args.wav_out_dir}/ and {args.output}")
    for k in sorted(valid_intents):
        print(f"  - {k}: {counts[k]}")


if __name__ == "__main__":
    main()
