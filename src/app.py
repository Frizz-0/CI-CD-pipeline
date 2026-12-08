from pathlib import Path
import time
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

MODEL_PATH = Path("models/production_model.joblib")
ARTIFACTS_PATH = Path("data/processed/preprocess_artifacts.joblib")

app = FastAPI(
    title="COM774 Predictive CI/CD Triage API",
    description="Decoupled ML inference microservice for pre-build failure risk scoring.",
    version="1.2.0",
)

# Allow separate frontend origins (local file, localhost port, or cloud domain)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model_bundle = joblib.load(MODEL_PATH)
prep_artifacts = joblib.load(ARTIFACTS_PATH)


class CommitBuildRequest(BaseModel):
    git_num_all_built_commits: float = Field(1.0, ge=0)
    gh_team_size: float = Field(4.0, ge=0)
    gh_num_commit_comments: float = Field(0.0, ge=0)
    git_diff_src_churn: float = Field(45.0, ge=0)
    git_diff_test_churn: float = Field(12.0, ge=0)
    gh_diff_files_added: float = Field(1.0, ge=0)
    gh_diff_files_deleted: float = Field(0.0, ge=0)
    gh_diff_files_modified: float = Field(3.0, ge=0)
    gh_diff_tests_added: float = Field(1.0, ge=0)
    gh_diff_tests_deleted: float = Field(0.0, ge=0)
    gh_diff_src_files: float = Field(2.0, ge=0)
    gh_diff_doc_files: float = Field(0.0, ge=0)
    gh_diff_other_files: float = Field(1.0, ge=0)
    gh_num_commits_on_files_touched: float = Field(5.0, ge=0)
    gh_sloc: float = Field(12000.0, ge=0)
    gh_test_lines_per_kloc: float = Field(180.0, ge=0)
    gh_asserts_cases_per_kloc: float = Field(25.0, ge=0)
    gh_repo_age: float = Field(450.0, ge=0)
    gh_repo_num_commits: float = Field(1500.0, ge=0)
    gh_is_pr: bool = True
    gh_by_core_team_member: bool = True
    gh_lang: str = "ruby"
    build_hour: int = Field(14, ge=0, le=23)
    build_day_of_week: int = Field(2, ge=0, le=6)


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "mlflow_run_id": model_bundle["run_id"],
        "feature_count": len(model_bundle["features"]),
    }


@app.post("/predict")
def predict_build_failure(payload: CommitBuildRequest):
    t0 = time.perf_counter()
    try:
        row = pd.DataFrame([payload.model_dump()])
        row["is_weekend"] = int(payload.build_day_of_week >= 5)
        row["gh_is_pr"] = int(payload.gh_is_pr)
        row["gh_by_core_team_member"] = int(payload.gh_by_core_team_member)

        for col, cap in prep_artifacts["upper_caps"].items():
            if col in row.columns:
                row[col] = row[col].clip(upper=cap)

        ratio = float(row["git_diff_test_churn"].iloc[0] / (row["git_diff_src_churn"].iloc[0] + 1.0))
        row["test_to_src_churn_ratio"] = ratio
        row["total_files_touched"] = (
            row["gh_diff_files_added"] + row["gh_diff_files_deleted"] + row["gh_diff_files_modified"]
        )

        row = pd.get_dummies(row, columns=["gh_lang"], dtype=int)
        expected_features = model_bundle["features"]
        row = row.reindex(columns=expected_features, fill_value=0)

        scale_cols = prep_artifacts["scale_cols"]
        row[scale_cols] = prep_artifacts["scaler"].transform(row[scale_cols])

        prob = float(model_bundle["model"].predict_proba(row)[0, 1])
        risk_tier = "HIGH" if prob >= 0.65 else ("MEDIUM" if prob >= 0.45 else "LOW")
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

        return {
            "failure_probability": round(prob, 4),
            "predicted_failure": int(prob >= 0.50),
            "risk_tier": risk_tier,
            "fast_fail_recommended": prob >= 0.65,
            "computed_test_to_src_ratio": round(ratio, 4),
            "inference_ms": elapsed_ms,
            "model_run_id": model_bundle["run_id"],
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))