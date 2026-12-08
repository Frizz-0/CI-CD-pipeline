import json
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

TRAIN_PATH = Path("data/processed/train.parquet")
TEST_PATH = Path("data/processed/test.parquet")
MODEL_PATH = Path("models/production_model.joblib")
ARTIFACTS_PATH = Path("data/processed/preprocess_artifacts.joblib")
AUDIT_PATH = Path("reports/metrics/training_audit.json")


def test_data_contract_and_no_leakage():
    assert TRAIN_PATH.exists() and TEST_PATH.exists(), "Processed Parquet files missing."
    train_df = pd.read_parquet(TRAIN_PATH)
    test_df = pd.read_parquet(TEST_PATH)

    # Zero nulls
    assert train_df.isnull().sum().sum() == 0, "Null values found in train split."
    assert test_df.isnull().sum().sum() == 0, "Null values found in test split."

    # Schema alignment & feature count (26 features + 1 target = 27 columns)
    assert list(train_df.columns) == list(test_df.columns), "Train/test schema mismatch."
    assert train_df.shape[1] == 27, f"Expected 27 columns, found {train_df.shape[1]}."

    # Strict anti-leakage check: no post-build 'tr_' columns allowed
    leaked = [c for c in train_df.columns if c.startswith("tr_")]
    assert len(leaked) == 0, f"Post-build leakage columns detected: {leaked}"

    # Valid binary target domain
    assert set(train_df["target_failure"].unique()) == {0, 1}
    assert set(test_df["target_failure"].unique()) == {0, 1}


def test_model_regression_gate_and_latency():
    assert MODEL_PATH.exists(), "Production model artifact was not promoted."
    assert ARTIFACTS_PATH.exists(), "Preprocessing artifacts missing."

    with open(AUDIT_PATH) as f:
        audit = json.load(f)

    assert audit["regression_gate"]["passed"] is True, "Regression gate did not pass."
    assert audit["iteration_2"]["metrics"]["f1_score"] >= 0.65
    assert audit["iteration_2"]["metrics"]["pr_auc"] >= 0.75

    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    features = bundle["features"]

    test_df = pd.read_parquet(TEST_PATH)
    X_sample = test_df[features].iloc[:100]

    start = time.perf_counter()
    probs = model.predict_proba(X_sample)[:, 1]
    elapsed_ms = (time.perf_counter() - start) * 1000

    assert probs.shape == (100,)
    assert np.all((probs >= 0.0) & (probs <= 1.0)), "Predicted probabilities out of [0, 1] range."
    assert elapsed_ms < 500.0, f"Batch inference too slow: {elapsed_ms:.2f} ms"