import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ---------------------------------
# Load Dataset
# ---------------------------------

data = pd.read_csv("spam.csv", encoding='latin-1')

data = data[['v1', 'v2']]
data.columns = ['label', 'text']

# Convert labels
data['label'] = data['label'].map({
    'ham': 0,
    'spam': 1
})

# ---------------------------------
# Train Test Split
# ---------------------------------

X = data['text']
y = data['label']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ---------------------------------
# TF-IDF
# ---------------------------------

vectorizer = TfidfVectorizer(
    stop_words='english',
    max_features=5000
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# ---------------------------------
# Train Models
# ---------------------------------

nb_model = MultinomialNB()
nb_model.fit(X_train_tfidf, y_train)

svm_model = SVC(kernel='linear')
svm_model.fit(X_train_tfidf, y_train)

lr_model = LogisticRegression()
lr_model.fit(X_train_tfidf, y_train)

# ---------------------------------
# Predictions
# ---------------------------------

nb_pred = nb_model.predict(X_test_tfidf)
svm_pred = svm_model.predict(X_test_tfidf)
lr_pred = lr_model.predict(X_test_tfidf)

# ---------------------------------
# Streamlit UI
# ---------------------------------

st.title("SMS Spam Detection System")

st.write("TF-IDF + Multiple Machine Learning Models")

# ---------------------------------
# Accuracy Scores
# ---------------------------------

st.subheader("Model Accuracy")

nb_acc = accuracy_score(y_test, nb_pred)
svm_acc = accuracy_score(y_test, svm_pred)
lr_acc = accuracy_score(y_test, lr_pred)

st.write(f"Naive Bayes Accuracy: {nb_acc:.2f}")
st.write(f"SVM Accuracy: {svm_acc:.2f}")
st.write(f"Logistic Regression Accuracy: {lr_acc:.2f}")

# ---------------------------------
# User Input
# ---------------------------------

st.subheader("Test Your Message")

message = st.text_area("Enter SMS Message")

model_option = st.selectbox(
    "Choose Model",
    ("Naive Bayes", "SVM", "Logistic Regression")
)

# ---------------------------------
# Prediction Function
# ---------------------------------

def predict_message(model, message):

    message_tfidf = vectorizer.transform([message])

    prediction = model.predict(message_tfidf)[0]

    return "SPAM" if prediction == 1 else "HAM"

# ---------------------------------
# Predict Button
# ---------------------------------

if st.button("Predict"):

    if model_option == "Naive Bayes":
        result = predict_message(nb_model, message)

    elif model_option == "SVM":
        result = predict_message(svm_model, message)

    else:
        result = predict_message(lr_model, message)

    st.success(f"Prediction: {result}")

# ---------------------------------
# Confusion Matrix
# ---------------------------------

st.subheader("Confusion Matrix")

model_for_cm = st.selectbox(
    "Select Model for Confusion Matrix",
    ("Naive Bayes", "SVM", "Logistic Regression"),
    key="cm"
)

if model_for_cm == "Naive Bayes":
    cm = confusion_matrix(y_test, nb_pred)

elif model_for_cm == "SVM":
    cm = confusion_matrix(y_test, svm_pred)

else:
    cm = confusion_matrix(y_test, lr_pred)

fig, ax = plt.subplots()

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['Ham', 'Spam'],
    yticklabels=['Ham', 'Spam']
)

plt.xlabel("Predicted")
plt.ylabel("Actual")

st.pyplot(fig)

# ---------------------------------
# Classification Report
# ---------------------------------

st.subheader("Classification Report")

if model_for_cm == "Naive Bayes":
    report = classification_report(y_test, nb_pred)

elif model_for_cm == "SVM":
    report = classification_report(y_test, svm_pred)

else:
    report = classification_report(y_test, lr_pred)

st.text(report)