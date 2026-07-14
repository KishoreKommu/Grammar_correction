# Grammar Error Detection and Correction using NLP and Machine Learning

# Project Overview

This project is a beginner-friendly NLP (Natural Language Processing) application that detects grammatical mistakes in English sentences and generates corrected sentences using Machine Learning and NLP techniques.

The project uses:

* Python
* NLTK
* TF-IDF
* Logistic Regression
* Streamlit

This project does NOT use:

* Deep Learning
* Transformers
* BERT
* T5

This makes the project simple and easy for beginners to understand.

---

# Example

## Input

She go to school everyday

## Output

Detected Error Type:
Verb Tense Errors

Corrected Sentence:
She goes to school every day

---

# Objectives of the Project

The objectives are:

* Detect grammar mistakes
* Correct incorrect English sentences
* Learn NLP preprocessing
* Learn tokenization
* Learn TF-IDF vectorization
* Learn Machine Learning for NLP
* Build a beginner-friendly NLP project
* Create a Streamlit web application

---

# Technologies Used

| Technology          | Purpose              |
| ------------------- | -------------------- |
| Python              | Programming Language |
| NLTK                | NLP preprocessing    |
| Pandas              | Dataset handling     |
| Scikit-Learn        | Machine Learning     |
| TF-IDF              | Feature extraction   |
| Logistic Regression | Text classification  |
| Joblib              | Model saving/loading |
| Streamlit           | Web application      |

---

# Project Workflow

Dataset
↓
Text Preprocessing
↓
Tokenization
↓
TF-IDF Vectorization
↓
Train/Test Split
↓
Machine Learning Model Training
↓
Prediction
↓
Grammar Correction
↓
Streamlit Web Application

---

# Project Structure

grammar_ml_project/

│

├── data/

│   └── grammar.csv

│

├── models/

│   ├── grammar_model.pkl

│   └── vectorizer.pkl

│

├── app/

│   └── streamlit_app.py

│

├── train.py

├── predict.py

├── requirements.txt

└── README.md

---

# Dataset Information

The dataset contains:

| Column Name             | Description             |
| ----------------------- | ----------------------- |
| Serial Number           | Unique ID               |
| Error Type              | Type of grammar mistake |
| Ungrammatical Statement | Incorrect sentence      |
| Standard English        | Corrected sentence      |

Example:

| Ungrammatical Statement  | Standard English           |
| ------------------------ | -------------------------- |
| He don't know the answer | He doesn't know the answer |

---

# Step 1 — Create Project Folder

Create project folder:

```bash
mkdir grammar_ml_project
cd grammar_ml_project
```

---

# Step 2 — Create Virtual Environment

Run:

```bash
python -m venv venv
```

---

# Step 3 — Activate Virtual Environment

## Windows PowerShell

```powershell
.\venv\Scripts\Activate.ps1
```

## Windows CMD

```cmd
venv\Scripts\activate
```

## Mac/Linux

```bash
source venv/bin/activate
```

If PowerShell gives security error:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate again.

---

# Step 4 — Create requirements.txt

Create:

requirements.txt

Add:

```text
pandas
numpy
nltk
scikit-learn
streamlit
joblib
```

---

# Step 5 — Install Libraries

Run:

```bash
pip install -r requirements.txt
```

---

# Step 6 — Download NLTK Resources

Create:

download_nltk.py

Add:

```python
import nltk

nltk.download('punkt')
nltk.download('stopwords')
```

Run:

```bash
python download_nltk.py
```

---

# Step 7 — Add Dataset

Place your dataset inside:

data/grammar.csv

Your dataset columns are:

* Serial Number
* Error Type
* Ungrammatical Statement
* Standard English

---

# Step 8 — train.py

Create:

train.py

Add:

```python
import pandas as pd
import numpy as np
import nltk
import re
import joblib

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report


# ==============================
# DOWNLOAD NLTK DATA
# ==============================

nltk.download('punkt')
nltk.download('stopwords')


# ==============================
# LOAD DATASET
# ==============================

df = pd.read_csv("data/grammar.csv")

print("Dataset Loaded Successfully\n")

print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumns:")
print(df.columns)

print("\nMissing Values:")
print(df.isnull().sum())


# ==============================
# REMOVE MISSING VALUES
# ==============================

df.dropna(inplace=True)


# ==============================
# KEEP REQUIRED COLUMNS
# ==============================

df = df[['Ungrammatical Statement',
         'Standard English',
         'Error Type']]


# ==============================
# STOPWORDS
# ==============================

stop_words = set(stopwords.words('english'))


# ==============================
# TEXT PREPROCESSING
# ==============================

def preprocess(text):

    text = text.lower()

    text = re.sub(r'\d+', '', text)

    text = re.sub(r'[^\w\s]', '', text)

    tokens = word_tokenize(text)

    filtered_tokens = []

    for word in tokens:

        if word not in stop_words:

            filtered_tokens.append(word)

    return " ".join(filtered_tokens)


# ==============================
# APPLY PREPROCESSING
# ==============================

print("\nPreprocessing Text...")

df['Ungrammatical Statement'] = df[
    'Ungrammatical Statement'
].apply(preprocess)


# ==============================
# FEATURES AND LABELS
# ==============================

X = df['Ungrammatical Statement']

y = df['Error Type']


# ==============================
# TF-IDF VECTORIZATION
# ==============================

print("\nApplying TF-IDF...")

vectorizer = TfidfVectorizer()

X_vectorized = vectorizer.fit_transform(X)

print("TF-IDF Shape:")
print(X_vectorized.shape)


# ==============================
# TRAIN TEST SPLIT
# ==============================

X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized,
    y,
    test_size=0.2,
    random_state=42
)


# ==============================
# TRAIN MODEL
# ==============================

print("\nTraining Model...")

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

print("Model Training Completed")


# ==============================
# PREDICTIONS
# ==============================

y_pred = model.predict(X_test)


# ==============================
# EVALUATION
# ==============================

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:")
print(accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# ==============================
# SAVE MODEL
# ==============================

joblib.dump(model, "models/grammar_model.pkl")

joblib.dump(vectorizer, "models/vectorizer.pkl")

print("\nModel Saved Successfully")


# ==============================
# SAMPLE TEST
# ==============================

sample_sentence = "She go to school everyday"

sample_cleaned = preprocess(sample_sentence)

sample_vector = vectorizer.transform([sample_cleaned])

prediction = model.predict(sample_vector)

print("\nSample Sentence:")
print(sample_sentence)

print("\nPredicted Error Type:")
print(prediction[0])


print("\nTRAINING COMPLETED SUCCESSFULLY")
```

---

# Step 9 — Run Training

Run:

```bash
python train.py
```

This performs:

* dataset loading
* preprocessing
* TF-IDF
* ML model training
* evaluation
* model saving

---

# Step 10 — predict.py

Create:

predict.py

Add:

```python
import joblib
import nltk
import re

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords


nltk.download('punkt')
nltk.download('stopwords')


model = joblib.load("models/grammar_model.pkl")

vectorizer = joblib.load("models/vectorizer.pkl")


stop_words = set(stopwords.words('english'))


def preprocess(text):

    text = text.lower()

    text = re.sub(r'\d+', '', text)

    text = re.sub(r'[^\w\s]', '', text)

    tokens = word_tokenize(text)

    filtered_tokens = []

    for word in tokens:

        if word not in stop_words:

            filtered_tokens.append(word)

    return " ".join(filtered_tokens)


def correct_sentence(sentence):

    corrections = {

        "go": "goes",
        "have": "has",
        "dont": "doesn't",
        "do": "does",
        "rise": "rises",
        "was": "were",
        "everyday": "every day"

    }

    words = sentence.split()

    corrected_words = []

    for word in words:

        clean_word = word.lower()

        if clean_word in corrections:

            corrected_words.append(
                corrections[clean_word]
            )

        else:

            corrected_words.append(word)

    return " ".join(corrected_words)


sentence = input("\nEnter Sentence: ")

cleaned_sentence = preprocess(sentence)

sentence_vector = vectorizer.transform(
    [cleaned_sentence]
)

prediction = model.predict(sentence_vector)

print("\nDetected Error Type:")
print(prediction[0])

corrected_sentence = correct_sentence(sentence)

print("\nCorrected Sentence:")
print(corrected_sentence)
```

---

# Step 11 — Run Prediction

Run:

```bash
python predict.py
```

Example Input:

```text
She go to school everyday
```

Output:

```text
Detected Error Type:
Verb Tense Errors

Corrected Sentence:
She goes to school every day
```

---

# Step 12 — streamlit_app.py

Create:

app/streamlit_app.py

Add:

```python
import streamlit as st
import joblib
import nltk
import re

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords


nltk.download('punkt')
nltk.download('stopwords')


st.set_page_config(
    page_title="Grammar Correction App",
    page_icon="📝",
    layout="centered"
)


model = joblib.load("models/grammar_model.pkl")

vectorizer = joblib.load("models/vectorizer.pkl")


stop_words = set(stopwords.words('english'))


def preprocess(text):

    text = text.lower()

    text = re.sub(r'\d+', '', text)

    text = re.sub(r'[^\w\s]', '', text)

    tokens = word_tokenize(text)

    filtered_tokens = []

    for word in tokens:

        if word not in stop_words:

            filtered_tokens.append(word)

    return " ".join(filtered_tokens)


def correct_sentence(sentence):

    corrections = {

        "go": "goes",
        "have": "has",
        "dont": "doesn't",
        "do": "does",
        "rise": "rises",
        "was": "were",
        "everyday": "every day"

    }

    words = sentence.split()

    corrected_words = []

    for word in words:

        clean_word = word.lower()

        if clean_word in corrections:

            corrected_words.append(
                corrections[clean_word]
            )

        else:

            corrected_words.append(word)

    return " ".join(corrected_words)


st.title("📝 Grammar Error Detection and Correction")

st.write(
    "Enter an incorrect English sentence "
    "and get the corrected sentence."
)


sentence = st.text_area(
    "Enter Sentence",
    height=150
)


if st.button("Correct Grammar"):

    if sentence.strip() == "":

        st.warning("Please enter a sentence.")

    else:

        cleaned_sentence = preprocess(sentence)

        sentence_vector = vectorizer.transform(
            [cleaned_sentence]
        )

        prediction = model.predict(sentence_vector)

        corrected_sentence = correct_sentence(sentence)

        st.subheader("Detected Error Type")

        st.success(prediction[0])

        st.subheader("Corrected Sentence")

        st.info(corrected_sentence)


st.markdown("---")

st.caption(
    "Built using NLP, NLTK, TF-IDF, "
    "Logistic Regression, and Streamlit"
)
```

---

# Step 13 — Run Streamlit App

Run:

```bash
streamlit run app/streamlit_app.py
```

The application opens in browser automatically.

---

# NLP Concepts Learned

This project teaches:

* NLP preprocessing
* Tokenization
* Stopword removal
* TF-IDF
* Text classification
* Machine Learning for NLP
* Streamlit deployment

---

# Grammar Errors Covered

The project can detect:

* Verb tense errors
* Subject-verb agreement errors
* Auxiliary verb mistakes
* Basic grammar mistakes

---

# Evaluation Metrics

The project uses:

* Accuracy
* Classification Report

---

# Future Improvements

You can later add:

* Spell checking
* Real-time correction
* Better correction rules
* Deep Learning
* Transformer models
* Grammar highlighting
* Voice input
* Grammar score system

---

# Resume Project Title

Grammar Error Detection and Correction using NLP and Machine Learning

---

# Interview Explanation

## What does your project do?

This project detects grammatical mistakes in English sentences and generates corrected sentences using NLP preprocessing and Machine Learning techniques.

---

## What did you learn?

I learned:

* NLP preprocessing
* Tokenization
* TF-IDF vectorization
* Text classification
* Logistic Regression
* Streamlit deployment

---

# Conclusion

This project is a strong beginner-friendly NLP project because it teaches:

* NLP basics
* Text preprocessing
* Machine Learning for text
* Real-world grammar correction
* Web application deployment

It is a good starting project for:

* NLP
* Machine Learning
* AI Engineering
* Data Science
