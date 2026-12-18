# ============================================================
# Step 8b: Streamlit UI  ->  streamlit run app.py
# (Start the FastAPI server first: uvicorn api:app --reload)
# ============================================================
import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000/predict"

st.set_page_config(page_title="Churn Predictor", page_icon="📉", layout="wide")
st.title("📉 Customer Churn Prediction")
st.write("Enter customer details to estimate the probability that the customer will leave.")

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Customer profile")
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior = st.selectbox("Senior citizen", ["No", "Yes"])
    partner = st.selectbox("Partner", ["No", "Yes"])
    dependents = st.selectbox("Dependents", ["No", "Yes"])
    tenure = st.slider("Tenure (months)", 0, 72, 5)

with col2:
    st.subheader("Services")
    phone = st.selectbox("Phone service", ["Yes", "No"])
    multiple = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
    internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
    opts = ["No", "Yes", "No internet service"]
    security = st.selectbox("Online security", opts)
    backup = st.selectbox("Online backup", opts)
    protection = st.selectbox("Device protection", opts)
    support = st.selectbox("Tech support", opts)
    tv = st.selectbox("Streaming TV", opts)
    movies = st.selectbox("Streaming movies", opts)

with col3:
    st.subheader("Billing")
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless = st.selectbox("Paperless billing", ["Yes", "No"])
    payment = st.selectbox("Payment method", ["Electronic check", "Mailed check",
                                              "Bank transfer (automatic)", "Credit card (automatic)"])
    monthly = st.number_input("Monthly charges ($)", 0.0, 200.0, 80.0)
    total = st.number_input("Total charges ($)", 0.0, 10000.0, float(monthly * max(tenure, 1)))

if st.button("Predict churn", type="primary"):
    payload = {
        "gender": gender, "SeniorCitizen": int(senior == "Yes"), "Partner": partner,
        "Dependents": dependents, "tenure": tenure, "PhoneService": phone,
        "MultipleLines": multiple, "InternetService": internet, "OnlineSecurity": security,
        "OnlineBackup": backup, "DeviceProtection": protection, "TechSupport": support,
        "StreamingTV": tv, "StreamingMovies": movies, "Contract": contract,
        "PaperlessBilling": paperless, "PaymentMethod": payment,
        "MonthlyCharges": monthly, "TotalCharges": total,
    }
    try:
        res = requests.post(API_URL, json=payload, timeout=10).json()
        prob = res["churn_probability"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Churn probability", f"{prob:.1%}")
        c2.metric("Prediction", res["prediction"])
        c3.metric("Risk level", res["risk_level"])
        st.progress(min(prob, 1.0))
        if res["risk_level"] == "High":
            st.error("High risk: offer a retention discount or a long-term contract upgrade.")
        elif res["risk_level"] == "Medium":
            st.warning("Medium risk: consider a proactive check-in or bundle offer.")
        else:
            st.success("Low risk: customer is likely to stay.")
    except Exception as e:
        st.error(f"Could not reach the API. Is FastAPI running? ({e})")
