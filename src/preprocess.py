import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
import joblib

RAW_PATH = Path("data/raw/travistorrent_data.csv")
PROCESSED_DIR = Path("data/processed")
FIGURES_DIR = Path("reports/figures")
METRICS_DIR = Path("reports/metrics")

# Strict allowlist of pre-build commit & repository features (zero post-build leakage)
PRE_BUILD_NUMERIC = [
    "gh_num_commits_in_push",
    "git_num_all_built_commits",
    "gh_team_size",
    "gh_num_issue_comments",
    "gh_num_commit_comments",
    "gh_num_pr_comments",
    "git_diff_src_churn",
    "git_diff_test_churn",
    "gh_diff_files_added",
    "gh_diff_files_deleted",
    "gh_diff_files_modified",
    "gh_diff_tests_added",
    "gh_diff_tests_deleted",
    "gh_diff_src_files",
    "gh_diff_doc_files",
    "gh_diff_other_files",
    "gh_num_commits_on_files_touched",
    "gh_sloc",
    "gh_test_lines_per_kloc",
    "gh_test_cases_per_kloc",
    "gh_asserts_cases_per_kloc",
    "gh_description_complexity",
    "gh_repo_age",
    "gh_repo_num_commits",
]

PRE_BUILD_BOOL = ["gh_is_pr", "gh_by_core_team_member"]
PRE_BUILD_CAT = ["gh_lang"]
TIMESTAMP_COL = "gh_build_started_at"


def run_preprocessing() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    df_raw = pd.read_csv(RAW_PATH, low_memory=False)
    raw_rows, raw_cols = df_raw.shape

    # 1. Target mapping & filtering valid CI outcomes
    valid_statuses = ["passed", "failed", "errored"]
    df = df_raw[df_raw["tr_status"].isin(valid_statuses)].copy()
    df["target_failure"] = (df["tr_status"] != "passed").astype(int)

    # 2. Deduplicate matrix sub-jobs on unique tr_build_id
    before_dedup = len(df)
    df.drop_duplicates(subset=["tr_build_id"], keep="first", inplace=True)
    duplicates_removed = before_dedup - len(df)

    # 3. Leakage Guard: Retain ONLY pre-build allowlisted columns + timestamp + target
    available_num = [c for c in PRE_BUILD_NUMERIC if c in df.columns]
    available_bool = [c for c in PRE_BUILD_BOOL if c in df.columns]
    available_cat = [c for c in PRE_BUILD_CAT if c in df.columns]

    leaked_cols_dropped = [
        c for c in df.columns
        if c.startswith("tr_") and c != "tr_build_id"
    ]
    keep_cols = available_num + available_bool + available_cat + [TIMESTAMP_COL, "target_failure"]
    df = df[keep_cols].copy()

    # 4. Temporal feature extraction (deterministic row-level transform)
    dt = pd.to_datetime(df[TIMESTAMP_COL], errors="coerce")
    df["build_hour"] = dt.dt.hour.fillna(-1).astype(int)
    df["build_day_of_week"] = dt.dt.dayofweek.fillna(-1).astype(int)
    df["is_weekend"] = (df["build_day_of_week"] >= 5).astype(int)
    df.drop(columns=[TIMESTAMP_COL], inplace=True)

    # 5. Stratified Train/Test Split BEFORE fitting imputers, clippers, or scalers
    X = df.drop(columns=["target_failure"])
    y = df["target_failure"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Figure 1: Empirical Class Distribution
    plt.figure(figsize=(6.5, 4.2))
    counts = y.value_counts().sort_index()
    bars = plt.bar(["Passed (0)", "Failed / Errored (1)"], counts.values, color=["#1B365D", "#C59B27"], width=0.55)
    plt.title(f"Figure 1: Deduplicated Build Target Distribution (n = {len(y):,})", fontweight="bold")
    plt.ylabel("Unique Build Count")
    plt.ylim(0, max(counts.values) * 1.15)
    for bar in bars:
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 120,
            f"{int(bar.get_height()):,} ({bar.get_height() / len(y):.1%})",
            ha="center",
            fontsize=9.5,
            fontweight="bold",
        )
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig1_class_distribution.png", dpi=300)
    plt.close()

    # 6. High-Missingness Drop Rule (>95% nulls on X_train) + Median Imputation
    null_ratios = X_train[available_num].isnull().mean()
    high_null_drop = null_ratios[null_ratios > 0.95].index.tolist()
    X_train.drop(columns=high_null_drop, inplace=True)
    X_test.drop(columns=high_null_drop, inplace=True)
    active_num = [c for c in available_num if c not in high_null_drop]

    null_audit_remaining = X_train[active_num + available_cat].isnull().sum().to_dict()

    medians = X_train[active_num].median()
    X_train[active_num] = X_train[active_num].fillna(medians)
    X_test[active_num] = X_test[active_num].fillna(medians)

    for col in available_bool:
        X_train[col] = X_train[col].fillna(False).astype(int)
        X_test[col] = X_test[col].fillna(False).astype(int)

    for col in available_cat:
        X_train[col] = X_train[col].fillna("Unknown").astype(str)
        X_test[col] = X_test[col].fillna("Unknown").astype(str)

    # 7. Outlier Winsorization (99th percentile cap fitted on X_train)
    upper_caps = X_train[active_num].quantile(0.99)
    raw_churn_train = X_train["git_diff_src_churn"].copy()

    X_train[active_num] = X_train[active_num].clip(upper=upper_caps, axis=1)
    X_test[active_num] = X_test[active_num].clip(upper=upper_caps, axis=1)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    sns.histplot(np.log1p(raw_churn_train), bins=35, ax=axes[0], color="#8B2635")
    axes[0].set_title(f"Before Winsorization (Max: {raw_churn_train.max():,.0f} lines)")
    axes[0].set_xlabel("log1p(git_diff_src_churn)")
    sns.histplot(np.log1p(X_train["git_diff_src_churn"]), bins=35, ax=axes[1], color="#1B365D")
    axes[1].set_title(f"After 99th-Pct Cap ({upper_caps['git_diff_src_churn']:,.0f} lines)")
    axes[1].set_xlabel("log1p(git_diff_src_churn)")
    plt.suptitle("Figure 2: Outlier Winsorization on Source Code Churn", fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig2_outlier_winsorization.png", dpi=300)
    plt.close()

    # 8. Multicollinearity Filtering (|r| > 0.85 on X_train)
    corr_matrix = X_train[active_num].corr().abs()
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr_matrix, cmap="Blues", cbar_kws={"shrink": 0.8})
    plt.title("Figure 3: Pre-Build Numeric Feature Correlation Matrix", fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig3_collinearity_heatmap.png", dpi=300)
    plt.close()

    upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    collinear_drop = [col for col in upper_tri.columns if any(upper_tri[col] > 0.85)]
    X_train.drop(columns=collinear_drop, inplace=True)
    X_test.drop(columns=collinear_drop, inplace=True)
    retained_num = [c for c in active_num if c not in collinear_drop]

    # 9. Domain Feature Engineering (post-clipping & collinearity filter)
    for split_df in (X_train, X_test):
        split_df["test_to_src_churn_ratio"] = (
            split_df["git_diff_test_churn"] / (split_df["git_diff_src_churn"] + 1.0)
        )
        split_df["total_files_touched"] = (
            split_df["gh_diff_files_added"]
            + split_df["gh_diff_files_deleted"]
            + split_df["gh_diff_files_modified"]
        )

    engineered_cols = ["test_to_src_churn_ratio", "total_files_touched"]
    scale_cols = retained_num + engineered_cols

    # 10. One-Hot Encoding (aligning train/test columns safely)
    X_train = pd.get_dummies(X_train, columns=available_cat, drop_first=True, dtype=int)
    X_test = pd.get_dummies(X_test, columns=available_cat, drop_first=True, dtype=int)
    X_train, X_test = X_train.align(X_test, join="left", axis=1, fill_value=0)

    # 11. RobustScaler fitted strictly on X_train
    scaler = RobustScaler()
    X_train[scale_cols] = scaler.fit_transform(X_train[scale_cols])
    X_test[scale_cols] = scaler.transform(X_test[scale_cols])

    # Save artifacts & processed datasets
    train_out = X_train.copy()
    train_out["target_failure"] = y_train.values
    test_out = X_test.copy()
    test_out["target_failure"] = y_test.values

    train_out.to_parquet(PROCESSED_DIR / "train.parquet", index=False)
    test_out.to_parquet(PROCESSED_DIR / "test.parquet", index=False)

    artifacts = {
        "high_null_drop": high_null_drop,
        "medians": medians.to_dict(),
        "upper_caps": upper_caps.to_dict(),
        "collinear_drop": collinear_drop,
        "retained_num": retained_num,
        "scale_cols": scale_cols,
        "feature_columns": list(X_train.columns),
        "scaler": scaler,
    }
    joblib.dump(artifacts, PROCESSED_DIR / "preprocess_artifacts.joblib")

    audit_report = {
        "raw_shape": [int(raw_rows), int(raw_cols)],
        "duplicates_removed": int(duplicates_removed),
        "clean_total_rows": int(len(df)),
        "train_rows": int(len(train_out)),
        "test_rows": int(len(test_out)),
        "final_feature_count": int(X_train.shape[1]),
        "class_balance": {
            "passed_0": int((y == 0).sum()),
            "failed_1": int((y == 1).sum()),
            "failure_rate": round(float(y.mean()), 4),
        },
        "leaked_columns_purged_count": len(leaked_cols_dropped),
        "high_null_columns_dropped": high_null_drop,
        "collinear_features_dropped": collinear_drop,
        "null_audit_active_features": {k: int(v) for k, v in null_audit_remaining.items()},
        "null_count_after": int(train_out.isnull().sum().sum() + test_out.isnull().sum().sum()),
    }
    with open(METRICS_DIR / "preprocess_audit.json", "w") as f:
        json.dump(audit_report, f, indent=2)

    print(json.dumps(audit_report, indent=2))


if __name__ == "__main__":
    run_preprocessing()