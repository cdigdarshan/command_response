import argparse
import os
import sys
from typing import Dict, List

import pandas as pd
from sklearn.metrics import accuracy_score

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.audio_asr import transcribe_audio
from modules.data_utils import load_and_split_dataset
from modules.intent_model import load_intent_classifier
from modules.slot_filler import load_slot_filler
from modules.text_prep import preprocess_text


def slot_scores(gold: List[Dict[str, str]], pred: List[Dict[str, str]]):
    """Precision, recall and F1 over (slot type, value) pairs.

    Comparing values, not tag positions, stays valid when the ASR transcript
    has a different number of words from the reference.
    """
    tp = n_gold = n_pred = 0
    for g, p in zip(gold, pred):
        g_set = {(k.lower(), preprocess_text(v)[0]) for k, v in g.items()}
        p_set = {(k.lower(), preprocess_text(v)[0]) for k, v in p.items()}
        tp += len(g_set & p_set)
        n_gold += len(g_set)
        n_pred += len(p_set)
    precision = tp / n_pred if n_pred else 0.0
    recall = tp / n_gold if n_gold else 0.0
    f1 = 2 * tp / (n_pred + n_gold) if n_pred + n_gold else 0.0
    return precision, recall, f1


def evaluate_pipeline(
    intent_model_type: str = "svm",
    slot_model_type: str = "rules",
    dataset_path: str = "data/dataset.json",
    use_asr: bool = False,
) -> Dict:
    """Evaluates an intent + slot configuration on the stratified test split."""
    _, test_data = load_and_split_dataset(dataset_path)

    intent_clf, active_intent = load_intent_classifier(
        intent_model_type, fallback_to_svm=False
    )
    slot_filler, active_slot = load_slot_filler(
        slot_model_type, fallback_to_rules=False
    )

    y_true_intents: List[str] = []
    y_pred_intents: List[str] = []
    gold_slots: List[Dict[str, str]] = []
    pred_slots: List[Dict[str, str]] = []

    for item in test_data:
        if use_asr:
            # Fail loudly: falling back to the reference text would inflate ASR scores
            if not os.path.exists(item["audio_path"]):
                raise RuntimeError(f"Audio file missing: {item['audio_path']}")
            raw_text = transcribe_audio(item["audio_path"])
        else:
            raw_text = item["transcript"]

        clean_text, _ = preprocess_text(raw_text)
        pred_intent, _ = intent_clf.predict(clean_text)
        slots, _ = slot_filler.predict(clean_text, pred_intent)

        y_true_intents.append(item["intent"])
        y_pred_intents.append(pred_intent)
        gold_slots.append(item["slots"])
        pred_slots.append(slots)

    precision, recall, f1 = slot_scores(gold_slots, pred_slots)

    return {
        "Pipeline": f"{active_intent.upper()} + {active_slot.upper()}",
        "Input": "ASR Audio" if use_asr else "Ground-Truth Text",
        "Samples": len(test_data),
        "Intent Accuracy": round(accuracy_score(y_true_intents, y_pred_intents), 4),
        "Slot Precision": round(precision, 4),
        "Slot Recall": round(recall, 4),
        "Slot F1-Score": round(f1, 4),
    }


def run_comparison(
    dataset_path: str = "data/dataset.json", use_asr: bool = False
) -> pd.DataFrame:
    """Runs evaluation across all available model combinations."""
    configs = [("svm", "rules"), ("bert", "bert")]
    results = []

    for intent_type, slot_type in configs:
        try:
            res = evaluate_pipeline(
                intent_model_type=intent_type,
                slot_model_type=slot_type,
                dataset_path=dataset_path,
                use_asr=use_asr,
            )
            results.append(res)
        except FileNotFoundError:
            continue

    return pd.DataFrame(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate SLU models on test split.")
    parser.add_argument("--dataset", default="data/dataset.json")
    parser.add_argument("--asr", action="store_true", help="Also evaluate end-to-end using Whisper ASR on real audio")
    args = parser.parse_args()

    df_text = run_comparison(args.dataset, use_asr=False)
    if args.asr:
        df_asr = run_comparison(args.dataset, use_asr=True)
        df = pd.concat([df_text, df_asr], ignore_index=True)
    else:
        df = df_text

    print("\n=== SLU Evaluation Results ===")
    print(df.to_string(index=False))
