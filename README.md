# 🩺 Diabetes Risk Prediction System

An end-to-end **Machine Learning project** that predicts diabetes risk using patient health indicators and Logistic Regression.

## 🔍 Project Overview
This project focuses on building a **real-world healthcare ML application**, covering the complete pipeline:
- Data preprocessing & cleaning
- Feature scaling
- Model training & evaluation
- Deployment as an interactive web app

## 📊 Model Performance
Measured on a held-out test set of 154 patients (20% of the data):

- **Recall:** 83.3% (found 45 of the 54 patients with diabetes)
- **ROC-AUC:** 0.813
- **Accuracy:** 72.1%
- **Precision:** 57.0% (34 of the 79 patients flagged did not have diabetes)

> The decision threshold is 0.4 instead of the usual 0.5, to prioritize recall for medical safety. The model misses fewer real cases, but raises more false alarms.

## 🧠 Features Used
- Pregnancies
- Glucose Level
- Blood Pressure
- Skin Thickness
- Insulin
- BMI
- Diabetes Pedigree Function
- Age

## 🖥️ Web Application
The trained model is deployed using **Streamlit**, allowing users to:
- Enter health parameters
- Get real-time diabetes risk prediction
- View probability-based risk assessment

## 🛠 Tech Stack
- Python
- Scikit-learn
- Pandas, NumPy
- Streamlit
- Matplotlib, Seaborn

## ▶️ How to Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## ⚠️ Disclaimer

This project is for educational purposes only and should not be used as a medical diagnostic tool.
