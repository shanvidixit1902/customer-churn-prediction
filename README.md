## Customer Churn Prediction Model

An end-to-end machine learning pipeline for predicting telecom customer churn—covering exploratory data analysis (EDA), data visualization, feature engineering, model training (**Support Vector Classifier**), and an interactive **Streamlit** web application for real-time predictions.

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-SVC-F7931E?logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)

---

### Project Overview

Customer retention is far more cost-effective and crucial than acquisition. This project builds a predictive solution using telecom customer data to identify at-risk customers early, enabling proactive retention strategies in time. It was carried out through the following steps-

- **Exploratory Data Analysis & Visualization:** Uncovers churn patterns, correlations, and key drivers in the dataset.
- **Feature Engineering & Preprocessing:** Prepares and scales input features using a fitted scaler (`scaler.pkl`) to prevent data leakage.
- **Machine Learning Modeling:** Trains and evaluates a Support Vector Classifier (SVC), exported as `model.pkl` for inference.
- **Interactive Web App:** Deploys the trained model in a user-friendly Streamlit dashboard (`app.py`) for instant churn predictions.

---

### Repository Structure

```text
customer-churn-prediction/
├── app.py                   # Interactive Streamlit web application for predictions
├── customer_churn_data.csv  # Telecom customer churn dataset
├── master.ipynb             # EDA, visualization, feature engineering & model training notebook
├── model.pkl                # Serialized trained SVC model
├── scaler.pkl               # Serialized feature scaler
└── .gitignore               # Git ignore rules
```

---

### Dataset

- **Source:** [Telecom Customer Churn Insights for Analysis (Kaggle)](https://www.kaggle.com/datasets/abdullah0a/telecom-customer-churn-insights-for-analysis/data)
- **Local File:** `customer_churn_data.csv`
- **Target Variable:** Customer Churn *(add brief note on class distribution if helpful)*

---

### Model & Performance

The final model exported to `model.pkl` is a **Support Vector Classifier (SVC)** paired with a serialized scaler (`scaler.pkl`), achieving an accuracy of 90%.

---

### Local Setup

#### Prerequisites

Make sure you have Python 3.8+ installed along with `pip`.

#### 1. Clone the repository

```bash
git clone [https://github.com/shanvidixit1902/customer-churn-prediction.git](https://github.com/shanvidixit1902/customer-churn-prediction.git)
cd customer-churn-prediction
```

#### 2. Install dependencies

```bash
pip install streamlit scikit-learn pandas numpy matplotlib seaborn joblib
```

#### 3. Run the Streamlit web app

```bash
streamlit run app.py
```

The application will open automatically in your browser (typically at `http://localhost:8501`).

#### 4. Explore the notebook

To review the full EDA, visualizations, and model training steps:

```bash
jupyter notebook master.ipynb
```

---

### Usage

1. Launch the Streamlit app (`streamlit run app.py`).
2. Enter the customer's details using the interactive inputs in the dashboard.
3. Click **Predict** to see whether the customer is likely to **churn** or **stay**, powered by `scaler.pkl` and `model.pkl`.

---

### Future Enhancements

- Handle class imbalance using techniques like `class_weight='balanced'` and **SMOTE** to improve minority-class detection.
- Improve the **F1-score** (especially macro and minority-class F1) by tuning decision thresholds and tracking **PR-AUC** alongside accuracy.
- Deploy the app publicly on Streamlit Community Cloud.
- Experiment with ensemble models (e.g., Random Forest, XGBoost) and hyperparameter tuning to compare against the SVC baseline.

---

### Contributing

Contributions, issues, and feature requests are welcome! Feel free to check the [issues page](https://github.com/shanvidixit1902/customer-churn-prediction/issues) or submit a pull request.
