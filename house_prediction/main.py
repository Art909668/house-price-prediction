from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from house_prediction.models import *
import pandas as pd
import numpy as np
from pathlib import Path
import joblib

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "house_price_pipeline.pkl"

ml_models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    ml_models["house_price"] = joblib.load(MODEL_PATH)
    yield
    ml_models.clear()

app = FastAPI(lifespan=lifespan)



@app.post("/predict", response_model=PredictionResponse)
def predict_price(features: HouseFeatures):
    pipeline = ml_models.get("house_price")
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Модель не загружена")

    input_df = pd.DataFrame([features.model_dump(by_alias=True)])
    prediction = pipeline.predict(input_df)
    return PredictionResponse(predicted_price=float(np.expm1(prediction[0])))

@app.get("/")
def root():
    return 'work'







