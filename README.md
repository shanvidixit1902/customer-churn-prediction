# Customer Churn Prediction

An end-to-end machine learning pipeline for predicting telecom customer churn—covering exploratory data analysis (EDA), data visualization, feature engineering, model training (**Support Vector Classifier**), and an interactive **Streamlit** web application for real-time predictions.

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-SVC-F7931E?logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)

---

## 📌 Project Overview

Customer retention is far more cost-effective than acquisition. This project builds a predictive solution using telecom customer data to identify at-risk customers early, enabling proactive retention strategies.

- **Exploratory Data Analysis & Visualization:**Uncovers churn patterns, correlations, and key drivers in the dataset.
- **Feature Engineering & Preprocessing:** Prepares and scales input features using a fitted scaler (`scaler.pkl`) to prevent data leakage.
- **Machine Learning Modeling:** Trains and evaluates a Support Vector Classifier (SVC), exported as `model.pkl` for inference.
- **Interactive Web App:** Deploys the trained model in a user-friendly Streamlit dashboard (`app.py`) for instant churn predictions.

---

## 📂 Repository Structure

```text
customer-churn-prediction/
├── app.py                   # Interactive Streamlit web application for predictions
├── customer_churn_data.csv  # Telecom customer churn dataset
├── master.ipynb             # EDA, visualization, feature engineering & model training notebook
├── model.pkl                # Serialized trained SVC model
├── scaler.pkl               # Serialized feature scaler
└── .gitignore               # Git ignore rules
