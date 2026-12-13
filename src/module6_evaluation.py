from sklearn.metrics import accuracy_score
from src.module1_dataset import test_df
from src.module4_intent import svm_intent_model, mlp_intent_model
from src.module5_slots import extract_slots_rule_based, extract_slots_token_model

def compute_slot_metrics(true_slots_list, pred_slots_list):
    tp, fp, fn = 0, 0, 0
    for true_dict, pred_dict in zip(true_slots_list, pred_slots_list):
        true_set = {(k, str(v).lower().strip()) for k, v in true_dict.items()}
        pred_set = {(k, str(v).lower().strip()) for k, v in pred_dict.items()}
        tp += len(true_set & pred_set)
        fp += len(pred_set - true_set)
        fn += len(true_set - pred_set)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1

def evaluate_all_models():
    y_true_intent = test_df["intent"].tolist()
    y_pred_svm = svm_intent_model.predict(test_df["cleaned_text"]).tolist()
    y_pred_mlp = mlp_intent_model.predict(test_df["cleaned_text"]).tolist()

    svm_acc = accuracy_score(y_true_intent, y_pred_svm)
    mlp_acc = accuracy_score(y_true_intent, y_pred_mlp)

    true_slots = [{row["slot_type"]: row["slot_value"]} for _, row in test_df.iterrows()]
    rule_preds = [
        extract_slots_rule_based(row["utterance"], pred_i)
        for (_, row), pred_i in zip(test_df.iterrows(), y_pred_svm)
    ]
    token_preds = [
        extract_slots_token_model(row["utterance"])
        for _, row in test_df.iterrows()
    ]

    r_prec, r_rec, r_f1 = compute_slot_metrics(true_slots, rule_preds)
    t_prec, t_rec, t_f1 = compute_slot_metrics(true_slots, token_preds)

    return {
        "Approach 1 (TF-IDF + SVM & Rule-Based Slots)": {
            "Intent Accuracy": round(svm_acc * 100, 2),
            "Slot Precision": round(r_prec * 100, 2),
            "Slot Recall": round(r_rec * 100, 2),
            "Slot F1-Score": round(r_f1 * 100, 2)
        },
        "Approach 2 (Neural MLP & BIO Token-Classification)": {
            "Intent Accuracy": round(mlp_acc * 100, 2),
            "Slot Precision": round(t_prec * 100, 2),
            "Slot Recall": round(t_rec * 100, 2),
            "Slot F1-Score": round(t_f1 * 100, 2)
        }
    }
