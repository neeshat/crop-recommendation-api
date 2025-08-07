from fastapi import FastAPI
from pydantic import BaseModel
from catboost import CatBoostClassifier
import numpy as np

app = FastAPI()

# মডেল লোড করুন
model = CatBoostClassifier()
model.load_model("crop_recommendation.cbm")

# ইনপুট ডেটার জন্য স্কিমা
class CropInput(BaseModel):
    N: float
    P: float
    K: float
    temperature: float
    humidity: float
    ph: float
    rainfall: float

@app.post("/predict")
def predict_crop(data: CropInput):
    features = np.array([[data.N, data.P, data.K, data.temperature, data.humidity, data.ph, data.rainfall]])
    prediction = model.predict(features)[0]
    risk = float(max(model.predict_proba(features)[0]))  # Simple risk estimation
    importances = model.get_feature_importance(prettified=True)
    major_factors = importances[:5].to_dict('records')  # Top 5 features

    return {
        "recommended_crop": prediction,
        "risk_factor": risk,
        "major_factors": major_factors
    }