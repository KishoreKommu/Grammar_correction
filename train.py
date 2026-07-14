import pandas as pd
import nltk
import re
import joblib

from nltk.tokenize import word_tokenize

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report


nltk.download('punkt')

df = pd.read_csv("data/grammar.csv")

print("Dataset Loaded Successfully\n")

print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumns:")
print(df.columns)

print("\nMissing Values:")
print(df.isnull().sum())

df.dropna(inplace=True)

df = df[
    [
        'Ungrammatical Statement',
        'Standard English',
        'Error Type'
    ]
]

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

print("\nPreprocessing Text...")

df['Ungrammatical Statement'] = (
    df['Ungrammatical Statement']
    .apply(preprocess)
)

X = df['Ungrammatical Statement']
y = df['Error Type']

print("\nError Type Distribution:")
print(y.value_counts())

print("\nApplying TF-IDF...")

vectorizer = TfidfVectorizer(
    ngram_range=(1, 3),
    max_features=10000,
    sublinear_tf=True
)

X_vectorized = vectorizer.fit_transform(X)

print("TF-IDF Shape:")
print(X_vectorized.shape)

# ==================================
# TRAIN TEST SPLIT
# ==================================

X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ==================================
# TRAIN MODEL
# ==================================

print("\nTraining SVM Model...")

model = LinearSVC(
    class_weight='balanced',
    max_iter=5000
)

model.fit(X_train, y_train)

print("Model Training Completed")

# ==================================
# EVALUATION
# ==================================

y_pred = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    y_pred
)

print("\nAccuracy:")
print(f"{accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ==================================
# SAVE MODEL
# ==================================

joblib.dump(
    model,
    "models/grammar_model.pkl"
)

joblib.dump(
    vectorizer,
    "models/vectorizer.pkl"
)

print("\nModel Saved Successfully")

# ==================================
# TEST SENTENCES
# ==================================

test_sentences = [
    "She go to school everyday",
    "He have a car",
    "I am engineer",
    "They was playing cricket",
    "She don't like coffee",
    "An university is nearby",
    "He don't know the answer",
    "The childrens are playing",
    "I has completed my work",
    "She were absent yesterday"
]

print("\n==========================")
print("SAMPLE PREDICTIONS")
print("==========================")

for sentence in test_sentences:

    cleaned = preprocess(sentence)

    vector = vectorizer.transform(
        [cleaned]
    )

    prediction = model.predict(
        vector
    )

    print("\nSentence:", sentence)
    print("Predicted Error Type:", prediction[0])

print("\nTRAINING COMPLETED SUCCESSFULLY")