# ============================================================
# Step 8a: FastAPI service  ->  run with:  uvicorn api:app --reload
# Docs available at http://127.0.0.1:8000/docs
# ============================================================
import json
import joblib
import pandas as pd
from typing import Literal
from fastapi import FastAPI
from pydantic import BaseModel, Field

# ---- feature engineering: SAME logic as train.py ----
def add_features(data: pd.DataFrame) -> pd.DataFrame:
    d = data.copy()
    d["tenure_group"] = pd.cut(d["tenure"], bins=[-1, 12, 24, 48, 72],
                               labels=["0-1yr", "1-2yr", "2-4yr", "4-6yr"]).astype(str)
    service_cols = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                    "TechSupport", "StreamingTV", "StreamingMovies"]
    d["num_services"] = (d[service_cols] == "Yes").sum(axis=1)
    d["avg_monthly_spend"] = d["TotalCharges"] / (d["tenure"] + 1)
    d["charge_ratio"] = d["MonthlyCharges"] / (d["avg_monthly_spend"] + 1)
    d["is_month_to_month"] = (d["Contract"] == "Month-to-month").astype(int)
    d["auto_pay"] = d["PaymentMethod"].str.contains("automatic").astype(int)
    d["has_support"] = ((d["TechSupport"] == "Yes") | (d["OnlineSecurity"] == "Yes")).astype(int)
    return d


model = joblib.load("models/churn_model.joblib")
with open("models/metadata.json") as f:
    meta = json.load(f)

app = FastAPI(title="Customer Churn Prediction API", version="1.0")

YesNo = Literal["Yes", "No"]
YesNoNoInternet = Literal["Yes", "No", "No internet service"]


class Customer(BaseModel):
    gender: Literal["Male", "Female"] = "Female"
    SeniorCitizen: int = Field(0, ge=0, le=1)
    Partner: YesNo = "No"
    Dependents: YesNo = "No"
    tenure: int = Field(5, ge=0, le=72)
    PhoneService: YesNo = "Yes"
    MultipleLines: Literal["Yes", "No", "No phone service"] = "No"
    InternetService: Literal["DSL", "Fiber optic", "No"] = "Fiber optic"
    OnlineSecurity: YesNoNoInternet = "No"
    OnlineBackup: YesNoNoInternet = "No"
    DeviceProtection: YesNoNoInternet = "No"
    TechSupport: YesNoNoInternet = "No"
    StreamingTV: YesNoNoInternet = "No"
    StreamingMovies: YesNoNoInternet = "No"
    Contract: Literal["Month-to-month", "One year", "Two year"] = "Month-to-month"
    PaperlessBilling: YesNo = "Yes"
    PaymentMethod: Literal["Electronic check", "Mailed check",
                           "Bank transfer (automatic)", "Credit card (automatic)"] = "Electronic check"
    MonthlyCharges: float = Field(80.0, ge=0)
    TotalCharges: float = Field(400.0, ge=0)


def risk_level(p: float) -> str:
    if p >= 0.7:
        return "High"
    if p >= 0.4:
        return "Medium"
    return "Low"


@app.get("/")
def home():
    return {"message": "Churn Prediction API is running", "model": meta["best_model"]}


@app.get("/model-info")
def model_info():
    return meta


@app.post("/predict")
def predict(customer: Customer):
    df = pd.DataFrame([customer.model_dump()])
    df = add_features(df)
    proba = float(model.predict_proba(df)[0, 1])
    pred = int(proba >= meta["threshold"])
    return {
        "churn_probability": round(proba, 4),
        "prediction": "Will Churn" if pred else "Will Stay",
        "risk_level": risk_level(proba),
    }
