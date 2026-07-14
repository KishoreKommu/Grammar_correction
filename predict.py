import joblib
import nltk
import re

from nltk.tokenize import word_tokenize

# ==================================
# DOWNLOAD NLTK DATA
# ==================================

nltk.download('punkt')

# ==================================
# LOAD MODEL
# ==================================

model = joblib.load(
    "models/grammar_model.pkl"
)

vectorizer = joblib.load(
    "models/vectorizer.pkl"
)

print("Model Loaded Successfully")

# ==================================
# PREPROCESSING
# MUST MATCH TRAINING CODE
# ==================================

def preprocess(text):

    text = str(text)

    # lowercase
    text = text.lower()

    # remove numbers
    text = re.sub(r'\d+', '', text)

    # remove punctuation
    text = re.sub(r'[^\w\s]', '', text)

    # tokenize
    tokens = word_tokenize(text)

    return " ".join(tokens)

# ==================================
# SIMPLE RULE-BASED CORRECTION
# ==================================

def correct_sentence(sentence):

    sentence = sentence.strip()

    corrections = {

        "she go": "she goes",
        "he go": "he goes",

        "he have": "he has",
        "she have": "she has",

        "they was": "they were",
        "we was": "we were",

        "i has": "i have",

        "an university": "a university",

        "dont": "don't",
        "everyday": "every day"
    }

    corrected = sentence

    for wrong, right in corrections.items():

        corrected = re.sub(
            wrong,
            right,
            corrected,
            flags=re.IGNORECASE
        )

    return corrected

# ==================================
# USER INPUT
# ==================================

while True:

    sentence = input(
        "\nEnter Sentence (or type quit): "
    )

    if sentence.lower() == "quit":
        break

    # ==============================
    # PREPROCESS
    # ==============================

    cleaned_sentence = preprocess(
        sentence
    )

    # ==============================
    # TF-IDF
    # ==============================

    sentence_vector = vectorizer.transform(
        [cleaned_sentence]
    )

    # ==============================
    # ERROR TYPE PREDICTION
    # ==============================

    prediction = model.predict(
        sentence_vector
    )

    print("\nDetected Error Type:")
    print(prediction[0])

    # ==============================
    # CORRECTION
    # ==============================

    corrected_sentence = correct_sentence(
        sentence
    )

    print("\nCorrected Sentence:")
    print(corrected_sentence)

    print("\n==========================")

print("\nPROGRAM CLOSED")