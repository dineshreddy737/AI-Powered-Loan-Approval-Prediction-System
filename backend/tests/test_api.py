"""API contract checks. Run after training the model."""
from fastapi.testclient import TestClient
from app import app
client = TestClient(app)
PROFILE = {"no_of_dependents": 2, "self_employed": "No",
           "income_annum": 5400000, "loan_amount": 13000000,
           "loan_term": 12, "cibil_score": 710,
           "residential_assets_value": 3000000,
           "commercial_assets_value": 1500000,
           "luxury_assets_value": 4000000,
           "bank_asset_value": 1000000}

def test_health():
    assert client.get("/api/health").json()["status"] == "ok"

def test_predict():
    response = client.post("/api/predict", json=PROFILE)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["outcome"] in ["Approved", "Rejected"]
    assert abs(result["approval_probability"] + result["rejection_probability"] - 1) < 1e-5
    assert 0 <= result["approval_probability"] <= 1

def test_invalid_input():
    assert client.post("/api/predict", json={**PROFILE, "cibil_score": -1}).status_code == 422
    assert client.post("/api/predict", json={**PROFILE, "loan_amount": 0}).status_code == 422

def test_explain_and_simulate():
    assert client.post("/api/explain", json=PROFILE).status_code == 200
    res = client.post("/api/simulate", json={"original": PROFILE, "modified": {**PROFILE, "income_annum": 6500000}})
    assert res.status_code == 200
    assert -1 <= res.json()["delta_probability"] <= 1

def test_model_metadata():
    assert len(client.get("/api/models").json()["models"]) == 4
    assert client.get("/api/analytics").json()["total"] >= 100
