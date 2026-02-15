import os
import streamlit as st
import pandas as pd
import joblib

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "best_model.pkl")
model = joblib.load(MODEL_PATH)

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📊")

st.title("📊 Customer Churn Prediction")
st.markdown("Predict whether a customer will churn based on their profile.")

st.sidebar.header("Customer Information")

gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
senior = st.sidebar.selectbox("Senior Citizen", ["No", "Yes"])
partner = st.sidebar.selectbox("Partner", ["No", "Yes"])
dependents = st.sidebar.selectbox("Dependents", ["No", "Yes"])
tenure = st.sidebar.slider("Tenure (months)", 0, 72, 12)
phone_service = st.sidebar.selectbox("Phone Service", ["No", "Yes"])
multiple_lines = st.sidebar.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
internet = st.sidebar.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
security = st.sidebar.selectbox("Online Security", ["No", "Yes", "No internet service"])
backup = st.sidebar.selectbox("Online Backup", ["No", "Yes", "No internet service"])
device_protection = st.sidebar.selectbox("Device Protection", ["No", "Yes", "No internet service"])
techsupport = st.sidebar.selectbox("Tech Support", ["No", "Yes", "No internet service"])
streaming_tv = st.sidebar.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
streaming_movies = st.sidebar.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
contract = st.sidebar.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
paperless = st.sidebar.selectbox("Paperless Billing", ["No", "Yes"])
payment = st.sidebar.selectbox("Payment Method", [
    "Electronic check", "Mailed check",
    "Bank transfer (automatic)", "Credit card (automatic)"
])
monthly = st.sidebar.slider("Monthly Charges ($)", 18.0, 120.0, 50.0)
total = st.sidebar.number_input("Total Charges ($)", value=monthly * tenure)

if st.sidebar.button("Predict Churn"):
    yes_no = {"Yes": 1, "No": 0}
    gender_enc = 1 if gender == "Male" else 0

    input_data = pd.DataFrame([{
        "gender": gender_enc,
        "SeniorCitizen": yes_no[senior],
        "Partner": yes_no[partner],
        "Dependents": yes_no[dependents],
        "tenure": tenure,
        "PhoneService": yes_no[phone_service],
        "PaperlessBilling": yes_no[paperless],
        "MonthlyCharges": monthly,
        "TotalCharges": total,
        "MultipleLines_No phone service": 1 if multiple_lines == "No phone service" else 0,
        "MultipleLines_Yes": 1 if multiple_lines == "Yes" else 0,
        "InternetService_Fiber optic": 1 if internet == "Fiber optic" else 0,
        "InternetService_No": 1 if internet == "No" else 0,
        "OnlineSecurity_No internet service": 1 if security == "No internet service" else 0,
        "OnlineSecurity_Yes": 1 if security == "Yes" else 0,
        "OnlineBackup_No internet service": 1 if backup == "No internet service" else 0,
        "OnlineBackup_Yes": 1 if backup == "Yes" else 0,
        "DeviceProtection_No internet service": 1 if device_protection == "No internet service" else 0,
        "DeviceProtection_Yes": 1 if device_protection == "Yes" else 0,
        "TechSupport_No internet service": 1 if techsupport == "No internet service" else 0,
        "TechSupport_Yes": 1 if techsupport == "Yes" else 0,
        "StreamingTV_No internet service": 1 if streaming_tv == "No internet service" else 0,
        "StreamingTV_Yes": 1 if streaming_tv == "Yes" else 0,
        "StreamingMovies_No internet service": 1 if streaming_movies == "No internet service" else 0,
        "StreamingMovies_Yes": 1 if streaming_movies == "Yes" else 0,
        "Contract_One year": 1 if contract == "One year" else 0,
        "Contract_Two year": 1 if contract == "Two year" else 0,
        "PaymentMethod_Credit card (automatic)": 1 if payment == "Credit card (automatic)" else 0,
        "PaymentMethod_Electronic check": 1 if payment == "Electronic check" else 0,
        "PaymentMethod_Mailed check": 1 if payment == "Mailed check" else 0,
    }])

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]

    col1, col2 = st.columns(2)
    with col1:
        if prediction == 1:
            st.error("HIGH CHURN RISK")
        else:
            st.success("LOW CHURN RISK")
    with col2:
        st.metric("Churn Probability", f"{probability[1]:.1%}")

    # Actionable insights
    st.subheader("Key Risk Factors")
    if contract == "Month-to-month":
        st.warning("Month-to-month contract — consider offering a long-term plan discount")
    if tenure < 12:
        st.warning("New customer (<1 year) — prioritize onboarding experience")
    if internet == "Fiber optic" and security == "No":
        st.warning("No online security — upsell security package")
