from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from src.module1_dataset import train_df

svm_intent_model = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2)),
    SVC(kernel="linear", probability=True, random_state=42)
)
svm_intent_model.fit(train_df["cleaned_text"], train_df["intent"])

mlp_intent_model = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2)),
    MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)
)
mlp_intent_model.fit(train_df["cleaned_text"], train_df["intent"])

def predict_intent(cleaned_text, approach="svm"):
    if approach == "svm":
        return svm_intent_model.predict([cleaned_text])[0]
    return mlp_intent_model.predict([cleaned_text])[0]
