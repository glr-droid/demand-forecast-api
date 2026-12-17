## Assignment 2: API for predicting product demand (units sold in the next 3 months) with the model from Assignment #1.
import logging
import os

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Security
from fastapi.security import APIKeyHeader

from app.model_utils import FEATURES, TRAINING_MAX, load_model
from app.schemas import ProductFeatures

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("demand-api")

app = FastAPI(title="Product Demand Forecast API")

## Loading the model when the API starts (if it fails, the API still starts and /predict returns 503)
try:
    model = load_model()
    logger.info("Model loaded")
except Exception as e:
    model = None
    logger.error(f"Model could not be loaded: {e}")

## API key security: the key is read from the API_KEY environment variable (if it is not set, no key is required)
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

def check_api_key(api_key: str | None = Security(api_key_header)):
    expected_key = os.getenv("API_KEY")
    if expected_key and api_key != expected_key:
        raise HTTPException(status_code=401, detail="Invalid or missing API key. Send it in the X-API-Key header.")

## Home page with links to the documentation and health check
@app.get("/")
def home():
    return {"message": "Product Demand Forecast API", "docs": "/docs", "health": "/health"}

## Checking that the API is running and the model is loaded
@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}

## Predicting units sold in the next 3 months for one product (requires the API key)
@app.post("/predict", dependencies=[Depends(check_api_key)])
def predict(product: ProductFeatures):
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not available. Check that models/demand_model.pkl exists.")

    values = product.model_dump()

    ## Warning for values above the maximum seen in the training data
    warnings = [
        f"{name}={values[name]} is above the training maximum ({limit}); prediction may be less reliable"
        for name, limit in TRAINING_MAX.items()
        if values[name] is not None and values[name] > limit
    ]

    ## Converting to float so empty values become NaN and are filled by the pipeline imputer
    try:
        features = pd.DataFrame([values])[FEATURES].astype(float)
        prediction = model.predict(features)[0]
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail="Prediction failed due to an internal error.")

    return {"predicted_units_next_3m": round(float(prediction), 1), "warnings": warnings}