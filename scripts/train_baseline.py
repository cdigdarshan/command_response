import os
import sys

# Ensure project root is on sys.path when running as `python scripts/train_baseline.py`
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.metrics import accuracy_score
from modules.data_utils import load_and_split_dataset
from modules.intent_model import SVMIntentClassifier
from modules.text_prep import preprocess_text


def main():
    train_data, test_data = load_and_split_dataset("data/dataset.json")

    X_train = [preprocess_text(item["transcript"])[0] for item in train_data]
    y_train = [item["intent"] for item in train_data]

    X_test = [preprocess_text(item["transcript"])[0] for item in test_data]
    y_test = [item["intent"] for item in test_data]

    clf = SVMIntentClassifier()
    clf.train(X_train, y_train)
    saved_path = clf.save()
    print(f"Saved TF-IDF + SVM model to {saved_path}")

    preds = [clf.predict(text)[0] for text in X_test]
    acc = accuracy_score(y_test, preds)
    print(f"Test Intent Accuracy ({len(y_test)} samples): {acc:.4f}")

    # Quick inference sanity check
    samples = [
        "set an alarm for 6 am",
        "play songs by arijit singh",
        "how is the weather in tezpur",
        "please call rohan",
    ]
    print("\nSample predictions:")
    for s in samples:
        intent, conf = clf.predict(s)
        print(f"  '{s}' -> {intent} (confidence: {conf:.2f})")


if __name__ == "__main__":
    main()
