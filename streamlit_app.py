import streamlit as st
import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

# Load model + features
model = joblib.load("models/loan_model.pkl")
features_list = joblib.load("models/features.pkl")

st.title("🏦 Credit Risk Prediction System")

st.write("Enter applicant details")

# Create empty input
input_data = pd.DataFrame(columns=features_list)

# Inputs
income = st.number_input("Applicant Income", value=5000)
loan_amount = st.number_input("Loan Amount", value=100)
credit_history = st.selectbox("Credit History", [1, 0])

if st.button("Predict Risk"):

    # Fill all features with 0
    input_data.loc[0] = 0

    # Map inputs
    if 'ApplicantIncome' in input_data.columns:
        input_data['ApplicantIncome'] = income

    if 'LoanAmount' in input_data.columns:
        input_data['LoanAmount'] = loan_amount

    if 'Credit_History' in input_data.columns:
        input_data['Credit_History'] = credit_history

    # Prediction
    prediction = model.predict(input_data)[0]
    prob = model.predict_proba(input_data)[0][1]

    if prediction == 1:
        st.success(f"✅ Loan Approved (Prob: {prob:.2f})")
    else:
        st.error(f"❌ Loan Rejected (Prob: {prob:.2f})")

    # 🔥 SHAP Explanation
    st.subheader("🔍 Model Explanation (SHAP)")

    explainer = shap.Explainer(model, input_data)
    shap_values = explainer(input_data)

    fig, ax = plt.subplots()
    shap.plots.waterfall(shap_values[0], show=False)

    st.pyplot(fig)