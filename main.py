from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np

# Load model
model, target_names, feature_names = joblib.load("model.pkl")

app = FastAPI(
    title="Iris Classifier API",
    description="Predict iris flower species using sepal/petal features",
    version="1.0"
)

class PredictionInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

class PredictionOutput(BaseModel):
    prediction: str
    confidence: float

@app.get("/")
def health_check():
    return {"status": "healthy", "message": "ML Model API is running"}

@app.post("/predict", response_model=PredictionOutput)
def predict(input_data: PredictionInput):
    try:
        features = np.array([[input_data.sepal_length,
                              input_data.sepal_width,
                              input_data.petal_length,
                              input_data.petal_width]])
        prediction = model.predict(features)[0]
        proba = model.predict_proba(features).max()
        return PredictionOutput(prediction=target_names[prediction], confidence=round(float(proba), 4))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/model-info")
def model_info():
    return {
        "model_type": "RandomForestClassifier",
        "problem_type": "Classification",
        "features": feature_names,
        "classes": list(target_names)
    }
