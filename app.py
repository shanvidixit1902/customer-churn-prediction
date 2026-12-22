# Gender - Male=> 0 Female=> 1
# Churn - Yes => 1 No => 0
# Scaler is exported as scaler.pkl
# model is exported as model.pkl
# order of x : Index(['Age', 'Gender', 'Tenure', 'MonthlyCharges'], dtype='str')

import streamlit as st
import joblib
import numpy as np

scaler = joblib.load("scaler.pkl")
model = joblib.load("model.pkl")

st.title("Customer Churn Prediction App")

st.write("Please enter the values and press predict button for prediction")

age = st.number_input("Enter age", min_value=10, max_value=100, value=30)
gender = st.selectbox("Enter the gender", ["Female", "Male"])
tenure = st.number_input("Enter tenure (in months)", min_value=0, max_value=130, value=10)
monthly_charge = st.number_input("Enter monthly charge", min_value=30, max_value=150)

predict_button = st.button("Predict")
if predict_button :
    gender = 1 if gender=="Female" else 0
    x = [age, gender, tenure, monthly_charge]
    x1 = np.array([x])
    x_arr = scaler.transform(x1)

    prediction = model.predict(x_arr)[0]
    predicted = "Churn." if prediction==1 else "Won't Churn."
    st.write("Prediction : ", predicted)

    if predicted == "Not Churn." :
        st.balloons()
else : 
    st.write("Please give required input!")