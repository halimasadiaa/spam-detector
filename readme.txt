# SMS Spam Detection System

A Machine Learning based SMS Spam Detection System developed using TF-IDF and multiple classification algorithms. The project classifies SMS messages as **Spam** or **Ham (Not Spam)** through an interactive Streamlit web application.

---

# Features

- TF-IDF Feature Extraction
- Multiple Machine Learning Models
  - Naive Bayes
  - Support Vector Machine (SVM)
  - Logistic Regression
- Real-time SMS Prediction
- Confusion Matrix Visualization
- Classification Report
- Accuracy Comparison
- Interactive Streamlit GUI

---

# Technologies Used

- Python
- Pandas
- Scikit-learn
- Streamlit
- Matplotlib
- Seaborn

---

# Dataset

This project uses the SMS Spam Collection Dataset.

Dataset columns:
- `v1` → Label (ham/spam)
- `v2` → SMS Message

---

# Project Structure

```bash
sms-spam-detection/
│
├── app.py
├── spam.csv
├── requirements.txt
└── README.md