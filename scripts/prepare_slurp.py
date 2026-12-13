import argparse
import io
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")

import librosa
import numpy as np
import soundfile as sf
from datasets import Audio, load_dataset

TARGET_SR = 16000

INTENT_MAP = {
    "alarm_set": "Set alarm",
    "play_music": "Play music",
    "weather_query": "Weather query",
    "email_sendemail": "Email contact",
    "calendar_set": "Set calendar",
    "iot_hue_lightoff": "Lights off",
    "iot_hue_lighton": "Lights on",
    "lists_createoradd": "Add to list",
    "datetime_query": "Date and time",
    "transport_taxi": "Book taxi",
}

ENTITY_TYPE_MAP = {
    "time": "Time",
    "date": "Date",
    "artist_name": "Artist",
    "place_name": "Location",
    "person": "Contact",
    "relation": "Contact",
    "event_name": "Event",
    "house_place": "Room",
    "list_name": "List",
}


def tokenize_clean(text: str) -> List[str]:
    text = text.lower().strip()
    text = re.sub(r"[^\w\s:]", "", text)
    text = re.sub(r"(?<!\d):|:(?!\d)", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.split() if text else []


def get_intent_names(ds, parquet_paths: List[str]) -> List[str]:
    feat = ds.features.get("intent")
    if hasattr(feat, "names") and feat.names:
        return list(feat.names)

    if parquet_paths:
        try:
            import pyarrow.parquet as pq

            meta = pq.read_schema(parquet_paths[0]).metadata or {}
            if b"huggingface" in meta:
                hf_info = json.loads(meta[b"huggingface"].decode("utf-8"))
                names = (
                    hf_info.get("info", {})
                    .get("features", {})
                    .get("intent", {})
                    .get("names")
                )
                if names:
                    return list(names)
        except Exception:
            pass
    return []


def parse_slurp_annotation(annotation: str) -> Dict[str, str]:
    if not annotation or not isinstance(annotation, str):
        return {}
    slots: Dict[str, str] = {}
    for raw_type, raw_val in re.findall(r"\[([^:\]]+)\s*:\s*([^\]]+)\]", annotation):
        etype = raw_type.strip().lower()
        val = raw_val.strip()
        if etype in ENTITY_TYPE_MAP and val:
            slot_name = ENTITY_TYPE_MAP[etype]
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


def save_audio_wav(audio_entry: Dict, out_path: str) -> bool:
    raw_bytes = audio_entry.get("bytes")
    raw_path = audio_entry.get("path")
    if raw_bytes is not None:
        try:
            y, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        except Exception:
            y, sr = librosa.load(io.BytesIO(raw_bytes), sr=TARGET_SR, mono=True)
    elif raw_path and os.path.exists(raw_path):
        y, sr = librosa.load(raw_path, sr=TARGET_SR, mono=True)
    else:
        return False

    if y.ndim > 1:
        y = np.mean(y, axis=1)
    if sr != TARGET_SR:
        y = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=TARGET_SR)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(out_path, y.astype(np.float32), TARGET_SR)
    return True


def main():
    parser = argparse.ArgumentParser(description="Prepare 10-intent SLURP subset with 16 kHz .wav audio.")
    parser.add_argument("--per-intent", type=int, default=30, help="30 x 10 = 300 utterances")
    parser.add_argument("--split", default="train", choices=["train", "devel", "test"])
    parser.add_argument("--audio-dir", default="data/audio")
    parser.add_argument("--output", default="data/dataset.json")
    args = parser.parse_args()

    cache_root = Path.home() / ".cache" / "huggingface" / "hub" / "datasets--qmeeus--slurp" / "snapshots"
    cached_parquets = sorted(str(p) for p in cache_root.glob(f"*/data/{args.split}-*.parquet"))

    if cached_parquets:
        print(f"Found {len(cached_parquets)} cached SLURP shard(s). Loading offline...")
        ds = load_dataset("parquet", data_files=cached_parquets, split="train")
    else:
        print(f"Streaming qmeeus/slurp ({args.split} split)...")
        ds = load_dataset("qmeeus/slurp", split=args.split, streaming=True)

    ds = ds.cast_column("audio", Audio(decode=False))
    intent_names = get_intent_names(ds, cached_parquets)

    dataset: List[Dict] = []
    counts: Dict[str, int] = {v: 0 for v in INTENT_MAP.values()}
    seen_slurp_ids = set()

    for idx, row in enumerate(ds):
        raw_intent = row.get("intent")
        if isinstance(raw_intent, int) and 0 <= raw_intent < len(intent_names):
            intent_str = intent_names[raw_intent]
        else:
            intent_str = str(raw_intent or "").strip()

        if intent_str not in INTENT_MAP:
            continue

        mapped_intent = INTENT_MAP[intent_str]
        if counts[mapped_intent] >= args.per_intent:
            continue

        slurp_id = row.get("slurp_id", idx)
        if slurp_id in seen_slurp_ids:
            continue

        transcript = str(row.get("sentence") or "").strip()
        if not transcript:
            continue

        annotation = row.get("annotation") or row.get("sentence_annotation") or ""
        slots = parse_slurp_annotation(annotation)
        tokens, bio_tags = align_bio_tags(transcript, slots)
        if not tokens:
            continue

        sample_id = f"slurp_{slurp_id}"
        wav_path = os.path.join(args.audio_dir, f"{sample_id}.wav")
        if not save_audio_wav(row["audio"], wav_path):
            continue

        seen_slurp_ids.add(slurp_id)
        dataset.append({
            "id": sample_id,
            "speaker_id": f"slurp_spk_{slurp_id}",
            "audio_path": wav_path,
            "transcript": transcript,
            "intent": mapped_intent,
            "slots": slots,
            "tokens": tokens,
            "bio_tags": bio_tags,
        })
        counts[mapped_intent] += 1

        if all(c >= args.per_intent for c in counts.values()):
            break

    if not dataset:
        print("ERROR: Exported 0 samples.")
        sys.exit(1)

    valid_intents = {k for k, v in counts.items() if v >= 5}
    dataset = [item for item in dataset if item["intent"] in valid_intents]

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2)

    with_slots = sum(1 for item in dataset if item["slots"])
    print(f"\nExported {len(dataset)} unique .wav samples ({with_slots} with gold slots) -> {args.output}:")
    for k, v in counts.items():
        print(f"  - {k}: {v}")


if __name__ == "__main__":
    main()
