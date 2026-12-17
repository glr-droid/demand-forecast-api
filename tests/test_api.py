### Testing the API: unit, model validation, integration and input validation tests
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.model_utils import FEATURES, load_model

client = TestClient(app)

## Valid input (sample product 21218 from Assignment #1), modified in each test case
VALID_PRODUCT = {
    "units_last_1m": 235, "units_last_3m": 474, "units_last_6m": 1135,
    "units_same_q_last_year": 561, "n_orders_3m": 84, "n_customers_3m": 37,
    "avg_qty_per_line_3m": 5.690476190476191, "price": 3.75,
    "product_age_days": 638, "days_since_last_sale": 0,
    "return_rate": 0.011181434599156118,
}


## ---------- Unit tests ----------
def test_model_loads():
    model = load_model()
    assert hasattr(model, "predict")


def test_features_list_has_11_features():
    assert len(FEATURES) == 11


## ---------- Model validation: validating that predictions match the Assignment #1 notebook----------
def test_predictions_match_assignment_1():
    examples = pd.read_csv("models/example_predictions.csv")
    for _, row in examples.iterrows():
        product = {f: (None if pd.isna(row[f]) else float(row[f])) for f in FEATURES}
        for f in ["n_orders_3m", "n_customers_3m", "product_age_days", "days_since_last_sale"]:
            product[f] = int(product[f])
        response = client.post("/predict", json=product)
        assert response.status_code == 200
        assert response.json()["predicted_units_next_3m"] == round(row["predicted_units_next_3m"], 1)


## ---------- Integration tests: API endpoints ----------
def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


def test_predict_valid_input():
    response = client.post("/predict", json=VALID_PRODUCT)
    assert response.status_code == 200
    assert response.json()["predicted_units_next_3m"] >= 0
    assert response.json()["warnings"] == []


def test_new_product_without_last_year_sales():
    product = {**VALID_PRODUCT, "units_same_q_last_year": None}
    response = client.post("/predict", json=product)
    assert response.status_code == 200


## ---------- Input validation and edge cases ----------
@pytest.mark.parametrize("field, value", [
    ("units_last_1m", -500),       # negative sales
    ("price", 0),                  # price must be > 0
    ("return_rate", 1.5),          # rate must be between 0 and 1
    ("price", "hola"),             # text instead of number
])
def test_invalid_values_are_rejected(field, value):
    product = {**VALID_PRODUCT, field: value}
    response = client.post("/predict", json=product)
    assert response.status_code == 422


def test_missing_field_is_rejected():
    product = {k: v for k, v in VALID_PRODUCT.items() if k != "price"}
    response = client.post("/predict", json=product)
    assert response.status_code == 422


def test_unknown_field_is_rejected():
    product = {**VALID_PRODUCT, "colour": "red"}
    response = client.post("/predict", json=product)
    assert response.status_code == 422


def test_business_rule_customers_greater_than_orders():
    product = {**VALID_PRODUCT, "n_customers_3m": 500}
    response = client.post("/predict", json=product)
    assert response.status_code == 422
    assert "n_customers_3m cannot be greater than n_orders_3m" in response.text


def test_value_above_training_range_gives_warning():
    product = {**VALID_PRODUCT, "units_last_1m": 50000}
    response = client.post("/predict", json=product)
    assert response.status_code == 200
    assert len(response.json()["warnings"]) == 1

    
## ---------- Security: API key ----------
def test_predict_without_api_key_is_rejected(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-key")
    response = client.post("/predict", json=VALID_PRODUCT)
    assert response.status_code == 401


def test_predict_with_correct_api_key(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-key")
    response = client.post("/predict", json=VALID_PRODUCT, headers={"X-API-Key": "test-key"})
    assert response.status_code == 200
    