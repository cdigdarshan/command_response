import re

def preprocess_text(text):
    text = str(text).lower().strip()
    text = re.sub(r'[^\w\s:]', '', text)
    return re.sub(r'\s+', ' ', text)
