from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import json
import numpy as np
import pandas as pd
from pathlib import Path

app = FastAPI(title="Employee Attrition API", version="1.0")

BASE = Path(__file__).parent.parent
model = joblib.load(BASE / "models" / "rf_model.pkl")
scaler = joblib.load(BASE / "models" / "scaler.pkl")
with open(BASE / "models" / "features.json") as f:
    features = json.load(f)


class EmployeeInput(BaseModel):
    Age: int
    OverTime: str  # "Yes" or "No"
    BusinessTravel: str  # "Non-Travel", "Travel_Rarely", "Travel_Frequently"
    Department: str  # "Sales", "Research & Development", "Human Resources"
    DistanceFromHome: int
    EducationField: str
    EnvironmentSatisfaction: int
    Gender: str
    JobInvolvement: int
    JobLevel: int
    JobRole: str
    JobSatisfaction: int
    MaritalStatus: str
    MonthlyIncome: int
    NumCompaniesWorked: int
    PercentSalaryHike: int
    PerformanceRating: int
    RelationshipSatisfaction: int
    StockOptionLevel: int
    TotalWorkingYears: int
    TrainingTimesLastYear: int
    WorkLifeBalance: int
    YearsAtCompany: int
    YearsInCurrentRole: int
    YearsSinceLastPromotion: int
    YearsWithCurrManager: int
    Education: int = 3


def preprocess(emp: EmployeeInput) -> pd.DataFrame:
    d = emp.dict()
    df = pd.DataFrame([d])

    df["OverTime"] = (df["OverTime"] == "Yes").astype(int)
    df["Gender"] = (df["Gender"] == "Male").astype(int)

    cat_cols = ["BusinessTravel", "Department", "EducationField", "JobRole", "MaritalStatus"]
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    df["SatisfactionScore"] = (
        df.get("JobSatisfaction", 3)
        + df.get("EnvironmentSatisfaction", 3)
        + df.get("RelationshipSatisfaction", 3)
        + df.get("WorkLifeBalance", 3)
    ) / 4
    df["IncomePerYear"] = df["MonthlyIncome"] / (df["TotalWorkingYears"] + 1)
    df["PromotionLag"] = df["YearsSinceLastPromotion"] - df["YearsInCurrentRole"]
    df["ManagerLoyalty"] = df["YearsWithCurrManager"] / (df["YearsAtCompany"] + 1)

    # Ensure all expected features exist, fill missing with 0
    for feat in features:
        if feat not in df.columns:
            df[feat] = 0

    return df[features]


@app.get("/")
def root():
    return {"message": "Employee Attrition Prediction API", "status": "running"}


@app.post("/predict")
def predict(emp: EmployeeInput):
    X = preprocess(emp)
    prob = model.predict_proba(X)[0][1]
    prediction = "Yes" if prob >= 0.5 else "No"
    risk = "High" if prob >= 0.6 else ("Medium" if prob >= 0.35 else "Low")

    return {
        "attrition_prediction": prediction,
        "attrition_probability": round(float(prob), 3),
        "risk_level": risk,
    }


@app.get("/health")
def health():
    return {"status": "ok", "model": "RandomForestClassifier", "features": len(features)}
