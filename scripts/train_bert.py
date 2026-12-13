import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
)

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.data_utils import get_label_vocab, load_and_split_dataset
from modules.intent_model import DEFAULT_BERT_INTENT_DIR
from modules.slot_filler import DEFAULT_BERT_SLOT_DIR
from modules.text_prep import preprocess_text


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class IntentDataset(Dataset):
    def __init__(self, data: List[Dict], tokenizer, label2id: Dict[str, int], max_len: int = 64):
        texts = [preprocess_text(item["transcript"])[0] for item in data]
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=max_len,
            return_tensors="pt",
        )
        self.labels = torch.tensor([label2id[item["intent"]] for item in data], dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


class SlotDataset(Dataset):
    def __init__(self, data: List[Dict], tokenizer, label2id: Dict[str, int], max_len: int = 64):
        token_lists = [item["tokens"] for item in data]
        tag_lists = [item["bio_tags"] for item in data]

        self.encodings = tokenizer(
            token_lists,
            is_split_into_words=True,
            truncation=True,
            padding=True,
            max_length=max_len,
            return_tensors="pt",
        )

        aligned_labels = []
        for i, tags in enumerate(tag_lists):
            word_ids = self.encodings.word_ids(batch_index=i)
            prev_word_idx = None
            label_ids = []
            for word_idx in word_ids:
                if word_idx is None:
                    label_ids.append(-100)
                elif word_idx != prev_word_idx:
                    label_ids.append(label2id[tags[word_idx]])
                else:
                    label_ids.append(-100)
                prev_word_idx = word_idx
            aligned_labels.append(label_ids)

        self.labels = torch.tensor(aligned_labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def train_intent_model(
    train_data: List[Dict],
    intents: List[str],
    model_name: str,
    output_dir: str,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
) -> None:
    print(f"\n--- Training BERT Intent Classifier ({model_name}) on {device} ---")
    label2id = {label: i for i, label in enumerate(intents)}
    id2label = {i: label for label, i in label2id.items()}

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(intents),
        id2label=id2label,
        label2id=label2id,
    ).to(device)

    dataset = IntentDataset(train_data, tokenizer, label2id)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    model.train()
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for batch in loader:
            optimizer.zero_grad()
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch}/{epochs} | Intent Loss: {total_loss / len(loader):.4f}")

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Saved BERT intent model to {output_dir}")


def train_slot_model(
    train_data: List[Dict],
    bio_tags: List[str],
    model_name: str,
    output_dir: str,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
) -> None:
    print(f"\n--- Training BERT Slot Filler ({model_name}) on {device} ---")
    label2id = {tag: i for i, tag in enumerate(bio_tags)}
    id2label = {i: tag for tag, i in label2id.items()}

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForTokenClassification.from_pretrained(
        model_name,
        num_labels=len(bio_tags),
        id2label=id2label,
        label2id=label2id,
    ).to(device)

    dataset = SlotDataset(train_data, tokenizer, label2id)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    model.train()
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for batch in loader:
            optimizer.zero_grad()
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch}/{epochs} | Slot Loss: {total_loss / len(loader):.4f}")

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Saved BERT slot model to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Fine-tune BERT intent and slot models.")
    parser.add_argument("--dataset", default="data/dataset.json")
    parser.add_argument("--model-name", default="bert-base-uncased")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    args = parser.parse_args()

    torch.manual_seed(42)
    device = get_device()
    train_data, test_data = load_and_split_dataset(args.dataset)
    intents, bio_tags = get_label_vocab(train_data + test_data)
    print(f"Loaded {len(train_data)} train samples | {len(intents)} intents | {len(bio_tags)} BIO tags")

    train_intent_model(
        train_data=train_data,
        intents=intents,
        model_name=args.model_name,
        output_dir=DEFAULT_BERT_INTENT_DIR,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=device,
    )
    train_slot_model(
        train_data=train_data,
        bio_tags=bio_tags,
        model_name=args.model_name,
        output_dir=DEFAULT_BERT_SLOT_DIR,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=device,
    )
    print("\nDone. Run `python modules/evaluate.py --asr` to compare Ground-Truth vs. Whisper ASR.")


if __name__ == "__main__":
    main()
