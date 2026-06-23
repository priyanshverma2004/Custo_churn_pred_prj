import streamlit as st
import joblib
import os
import pandas as pd

# ----------------------------------
# Page Configuration
# ----------------------------------
st.set_page_config(page_title="Customer Churn Prediction", layout="centered")

st.title("📊 Customer Churn Prediction System")
st.write("This app predicts whether a customer is likely to churn or stay.")

# ----------------------------------
# Load Model Safely
# ----------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "churn_model.pkl")

if not os.path.exists(model_path):
    st.error("❌ Model file not found! Please run your training code first.")
    st.stop()

model = joblib.load(model_path)

# ----------------------------------
# Input Section
# ----------------------------------
st.subheader("Enter Customer Details")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    senior = st.selectbox("Senior Citizen", [0, 1])
    partner = st.selectbox("Partner", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["Yes", "No"])
    tenure = st.slider("Tenure (Months)", 1, 72, 12)

with col2:
    phone = st.selectbox("Phone Service", ["Yes", "No"])
    internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    monthly = st.number_input("Monthly Charges", 20.0, 120.0, 70.0)
    total = st.number_input("Total Charges", 100.0, 8000.0, 2000.0)

# ----------------------------------
# Prediction Button
# ----------------------------------
if st.button("🔍 Predict"):

    input_data = pd.DataFrame([{
        "Gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "Tenure": tenure,
        "PhoneService": phone,
        "InternetService": internet,
        "Contract": contract,
        "MonthlyCharges": monthly,
        "TotalCharges": total
    }])

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("⚠️ Customer is likely to CHURN")
    else:
        st.success("✅ Customer is likely to STAY")

    st.write(f"📈 Churn Probability: {round(probability * 100, 2)}%")

    # Business Insight
    if probability > 0.7:
        st.warning("High risk customer. Offer discount or retention plan.")
    elif probability > 0.4:
        st.info("Moderate risk. Monitor engagement.")
    else:
        st.success("Low risk customer.")
