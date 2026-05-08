import pandas as pd
import numpy as np
import re
import nltk
import pickle
import streamlit as st

from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Download stopwords
nltk.download('stopwords')

# -----------------------------
# LOAD DATASET
# -----------------------------
df = pd.read_csv("IMDB Dataset.csv")

# -----------------------------
# TEXT CLEANING
# -----------------------------
stop_words = set(stopwords.words('english'))

def clean_text(text):

    # lowercase
    text = text.lower()

    # remove html
    text = re.sub(r'<.*?>', '', text)

    # remove special characters
    text = re.sub(r'[^a-zA-Z]', ' ', text)

    # split words
    words = text.split()

    # remove stopwords
    words = [word for word in words if word not in stop_words]

    return " ".join(words)

# Apply cleaning
df['clean_review'] = df['review'].apply(clean_text)

# -----------------------------
# TF-IDF VECTORIZATION
# -----------------------------
tfidf = TfidfVectorizer(max_features=5000)

X = tfidf.fit_transform(df['clean_review'])

# Convert labels
y = df['sentiment']

# -----------------------------
# TRAIN TEST SPLIT
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------
# MODEL TRAINING
# -----------------------------
model = LogisticRegression()

model.fit(X_train, y_train)

# -----------------------------
# MODEL EVALUATION
# -----------------------------
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

# -----------------------------
# SAVE MODEL
# -----------------------------
pickle.dump(model, open("sentiment_model.pkl", "wb"))

pickle.dump(tfidf, open("tfidf_vectorizer.pkl", "wb"))

# -----------------------------
# STREAMLIT UI
# -----------------------------
st.title("Sentiment Analysis App")

st.write("Enter a movie review below:")

review = st.text_area("Movie Review")

if st.button("Predict"):

    # Clean text
    cleaned_review = clean_text(review)

    # Convert to vector
    vector_input = tfidf.transform([cleaned_review])

    # Prediction
    prediction = model.predict(vector_input)

    # Output
    if prediction[0] == "positive":
        st.success("Positive Review 😊")

    else:
        st.error("Negative Review 😞")