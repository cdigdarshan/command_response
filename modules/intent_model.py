import os
from pathlib import Path
from typing import List, Tuple

import joblib
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DEFAULT_SVM_PATH = "models/intent_svm.joblib"
DEFAULT_BERT_INTENT_DIR = "models/bert_intent"


class SVMIntentClassifier:
    """Baseline intent classifier using TF-IDF (1-2 n-grams) + linear SVM."""

    def __init__(self, model_path: str = DEFAULT_SVM_PATH):
        self.model_path = model_path
        self.pipeline: Pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
            ("svm", SVC(kernel="linear", probability=True, random_state=42)),
        ])

    def train(self, texts: List[str], labels: List[str]) -> None:
        self.pipeline.fit(texts, labels)

    def save(self, path: str = None) -> str:
        target = path or self.model_path
        Path(target).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, target)
        return target

    def load(self, path: str = None) -> "SVMIntentClassifier":
        target = path or self.model_path
        if not os.path.exists(target):
            raise FileNotFoundError(
                f"SVM model not found at '{target}'. Run `python scripts/train_baseline.py` first."
            )
        self.pipeline = joblib.load(target)
        return self

    def predict(self, text: str) -> Tuple[str, float]:
        if not text or not text.strip():
            return "Unknown", 0.0
        probs = self.pipeline.predict_proba([text])[0]
        best_idx = int(probs.argmax())
        label = str(self.pipeline.classes_[best_idx])
        confidence = float(probs[best_idx])
        return label, confidence


class BERTIntentClassifier:
    """Neural intent classifier backed by a fine-tuned BERT checkpoint."""

    def __init__(self, model_dir: str = DEFAULT_BERT_INTENT_DIR):
        self.model_dir = model_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = None
        self.model = None

    def load(self, model_dir: str = None) -> "BERTIntentClassifier":
        target = model_dir or self.model_dir
        if not os.path.isdir(target):
            raise FileNotFoundError(f"BERT intent checkpoint not found at '{target}'.")
        self.tokenizer = AutoTokenizer.from_pretrained(target)
        self.model = AutoModelForSequenceClassification.from_pretrained(target)
        self.model.to(self.device)
        self.model.eval()
        return self

    def predict(self, text: str) -> Tuple[str, float]:
        if not text or not text.strip():
            return "Unknown", 0.0
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=64,
        ).to(self.device)
        with torch.no_grad():
            logits = self.model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)[0]
            best_idx = int(torch.argmax(probs).item())
            confidence = float(probs[best_idx].item())
        label = self.model.config.id2label[best_idx]
        return label, confidence


def load_intent_classifier(
    model_type: str = "svm",
    fallback_to_svm: bool = True,
):
    """
    Loads either 'svm' or 'bert' intent classifier.
    If 'bert' checkpoint is missing and fallback_to_svm is True, loads SVM instead.
    """
    if model_type.lower() == "bert":
        try:
            return BERTIntentClassifier().load(), "bert"
        except FileNotFoundError:
            if not fallback_to_svm:
                raise
    return SVMIntentClassifier().load(), "svm"
