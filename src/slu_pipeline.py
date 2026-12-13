from src.module3_preprocessing import preprocess_text
from src.module4_intent import predict_intent
from src.module5_slots import extract_slots
from src.module6_evaluation import evaluate_all_models

def process_command(spoken_text, intent_approach="svm", slot_approach="rule"):
    cleaned = preprocess_text(spoken_text)
    intent = predict_intent(cleaned, approach=intent_approach)
    slots = extract_slots(spoken_text, intent, approach=slot_approach)
    return {
        "Command": spoken_text,
        "Cleaned_Text": cleaned,
        "Intent": intent,
        "Slots": slots
    }

if __name__ == "__main__":
    print("=== Testing Modular SLU Pipeline ===")
    for cmd in ["Set an alarm for 6 AM", "Play music by Arijit Singh", "What is the weather in Tezpur?", "Call Rohan"]:
        print(process_command(cmd))
    print("\n=== Evaluation Metrics ===")
    for model_name, scores in evaluate_all_models().items():
        print(f"{model_name}: {scores}")
