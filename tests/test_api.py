import numpy as np
from fastapi.testclient import TestClient
from scipy.stats import ks_2samp
from src.app import app

client = TestClient(app)


def test_health_endpoint_returns_200():
    response = client.get("/health")
    assert response.status_code == 200


def test_predict_low_risk_routine_bugfix():
    payload = {
        "gh_src_churn": 12,
        "gh_test_churn": 8,
        "gh_files_added": 0,
        "gh_files_deleted": 0,
        "gh_files_modified": 2,
        "gh_team_size": 6,
        "gh_commits_on_files_touched": 1,
        "git_prev_commit_resolution_status": 1,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert "failure_probability" in body
    assert 0.0 <= body["failure_probability"] <= 1.0


def test_predict_high_risk_large_refactor():
    payload = {
        "gh_src_churn": 1850,
        "gh_test_churn": 0,
        "gh_files_added": 14,
        "gh_files_deleted": 9,
        "gh_files_modified": 32,
        "gh_team_size": 1,
        "gh_commits_on_files_touched": 19,
        "git_prev_commit_resolution_status": 0,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert "failure_probability" in body
    assert "computed_test_to_src_ratio" in body


def test_predict_rejects_malformed_json_schema():
    response = client.post(
        "/predict",
        content="{invalid_json_payload",
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422


def test_ks_drift_detector_flags_shifted_distribution():
    rng = np.random.default_rng(42)
    baseline = rng.normal(loc=50, scale=10, size=500)
    drifted = rng.normal(loc=140, scale=15, size=500)
    _, p_value = ks_2samp(baseline, drifted)
    assert p_value < 0.05


def test_ks_drift_detector_passes_stable_distribution():
    rng = np.random.default_rng(42)
    baseline = rng.normal(loc=50, scale=10, size=500)
    stable = rng.normal(loc=51, scale=10, size=500)
    _, p_value = ks_2samp(baseline, stable)
    assert p_value >= 0.05