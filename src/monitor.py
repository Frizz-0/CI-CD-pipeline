import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

TEST_PATH = Path("data/processed/test.parquet")
METRICS_DIR = Path("reports/metrics")


def run_drift_monitor() -> None:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    ref_df = pd.read_parquet(TEST_PATH).drop(columns=["target_failure"])

    # Simulate incoming production batch with high code-churn & late-night release drift
    rng = np.random.default_rng(42)
    prod_df = ref_df.sample(n=500, replace=True, random_state=42).copy()
    prod_df["git_diff_src_churn"] = prod_df["git_diff_src_churn"] + rng.normal(1.8, 0.6, size=len(prod_df))
    prod_df["total_files_touched"] = prod_df["total_files_touched"] + rng.normal(1.5, 0.5, size=len(prod_df))

    monitored_features = [
        "git_diff_src_churn",
        "git_diff_test_churn",
        "total_files_touched",
        "gh_sloc",
        "gh_repo_num_commits",
    ]

    drift_results = {}
    drifted_count = 0
    for col in monitored_features:
        stat, p_val = ks_2samp(ref_df[col], prod_df[col])
        is_drifted = bool(p_val < 0.01 and stat > 0.15)
        if is_drifted:
            drifted_count += 1
        drift_results[col] = {
            "ks_statistic": round(float(stat), 4),
            "p_value": round(float(p_val), 6),
            "drift_detected": is_drifted,
        }

    drift_share = round(drifted_count / len(monitored_features), 2)
    retrain_triggered = drift_share >= 0.30

    report = {
        "reference_samples": len(ref_df),
        "production_window_samples": len(prod_df),
        "drifted_feature_share": drift_share,
        "retraining_pipeline_triggered": retrain_triggered,
        "feature_drift_details": drift_results,
    }

    with open(METRICS_DIR / "drift_report.json", "w") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run_drift_monitor()