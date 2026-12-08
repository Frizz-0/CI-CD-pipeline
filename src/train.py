import json
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from xgboost import XGBClassifier

TRAIN_PATH = Path("data/processed/train.parquet")
TEST_PATH = Path("data/processed/test.parquet")
FIGURES_DIR = Path("reports/figures")
METRICS_DIR = Path("reports/metrics")
MODELS_DIR = Path("models")

EXPERIMENT_NAME = "COM774_TravisTorrent_Failure_Prediction"


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
    }


def run_training() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(TRAIN_PATH)
    test_df = pd.read_parquet(TEST_PATH)

    X_train_full = train_df.drop(columns=["target_failure"])
    y_train = train_df["target_failure"].values
    X_test_full = test_df.drop(columns=["target_failure"])
    y_test = test_df["target_failure"].values

    # Iteration 1 uses baseline features (without engineered interaction ratios)
    engineered_cols = ["test_to_src_churn_ratio", "total_files_touched"]
    baseline_cols = [c for c in X_train_full.columns if c not in engineered_cols]

    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment(EXPERIMENT_NAME)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    results = {}

    # ---------------------------------------------------------
    # ITERATION 1: Baseline Logistic Regression (No Imbalance Tuning)
    # ---------------------------------------------------------
    with mlflow.start_run(run_name="Iter1_Baseline_LogisticRegression") as run1:
        lr_params = {"C": 1.0, "max_iter": 1000, "random_state": 42, "class_weight": None}
        lr_model = LogisticRegression(**lr_params)

        cv_f1 = cross_val_score(lr_model, X_train_full[baseline_cols], y_train, cv=cv, scoring="f1")
        lr_model.fit(X_train_full[baseline_cols], y_train)

        y_prob_1 = lr_model.predict_proba(X_test_full[baseline_cols])[:, 1]
        metrics_1 = evaluate_predictions(y_test, y_prob_1)
        metrics_1["cv_f1_mean"] = round(float(cv_f1.mean()), 4)
        metrics_1["cv_f1_std"] = round(float(cv_f1.std()), 4)

        mlflow.log_params({**lr_params, "feature_count": len(baseline_cols), "iteration": 1})
        mlflow.log_metrics(metrics_1)
        mlflow.sklearn.log_model(lr_model, artifact_path="model")

        results["iteration_1"] = {
            "run_id": run1.info.run_id,
            "model_type": "LogisticRegression",
            "features_used": len(baseline_cols),
            "metrics": metrics_1,
        }

    # ---------------------------------------------------------
    # ITERATION 2: Cost-Sensitive XGBoost + Domain Features
    # ---------------------------------------------------------
    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = round(neg_count / pos_count, 4)

    with mlflow.start_run(run_name="Iter2_Refined_XGBoost") as run2:
        xgb_params = {
            "n_estimators": 250,
            "max_depth": 5,
            "learning_rate": 0.05,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "scale_pos_weight": scale_pos_weight,
            "eval_metric": "logloss",
            "random_state": 42,
            "n_jobs": -1,
        }
        xgb_model = XGBClassifier(**xgb_params)

        cv_f1_2 = cross_val_score(xgb_model, X_train_full, y_train, cv=cv, scoring="f1")
        xgb_model.fit(X_train_full, y_train)

        y_prob_2 = xgb_model.predict_proba(X_test_full)[:, 1]
        metrics_2 = evaluate_predictions(y_test, y_prob_2)
        metrics_2["cv_f1_mean"] = round(float(cv_f1_2.mean()), 4)
        metrics_2["cv_f1_std"] = round(float(cv_f1_2.std()), 4)

        mlflow.log_params({**xgb_params, "feature_count": X_train_full.shape[1], "iteration": 2})
        mlflow.log_metrics(metrics_2)
        mlflow.sklearn.log_model(xgb_model, artifact_path="model")

        results["iteration_2"] = {
            "run_id": run2.info.run_id,
            "model_type": "XGBClassifier",
            "features_used": int(X_train_full.shape[1]),
            "metrics": metrics_2,
        }

    # ---------------------------------------------------------
    # AUTOMATED REGRESSION GATE
    # ---------------------------------------------------------
    gate_checks = {
        "beats_baseline_f1": metrics_2["f1_score"] > metrics_1["f1_score"],
        "beats_baseline_pr_auc": metrics_2["pr_auc"] > metrics_1["pr_auc"],
        "min_pr_auc_threshold": metrics_2["pr_auc"] >= 0.55,
        "min_roc_auc_threshold": metrics_2["roc_auc"] >= 0.65,
    }
    gate_passed = all(gate_checks.values())
    results["regression_gate"] = {"passed": gate_passed, "checks": gate_checks}

    if gate_passed:
        joblib.dump(
            {"model": xgb_model, "features": list(X_train_full.columns), "run_id": run2.info.run_id},
            MODELS_DIR / "production_model.joblib",
        )
    else:
        raise RuntimeError(f"Regression Gate FAILED: {gate_checks}")

    # ---------------------------------------------------------
    # DIAGNOSTIC FIGURES (Exported for Slides & MLflow Artifacts)
    # ---------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for label, probs, color in [
        (f"Iter 1: LogisticReg (AUC={metrics_1['roc_auc']:.3f})", y_prob_1, "#8B2635"),
        (f"Iter 2: XGBoost (AUC={metrics_2['roc_auc']:.3f})", y_prob_2, "#1B365D"),
    ]:
        fpr, tpr, _ = roc_curve(y_test, probs)
        axes[0].plot(fpr, tpr, label=label, color=color, linewidth=2)
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_title("ROC Curve Comparison")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", fontsize=8.5)

    for label, probs, color in [
        (f"Iter 1: LogisticReg (AP={metrics_1['pr_auc']:.3f})", y_prob_1, "#8B2635"),
        (f"Iter 2: XGBoost (AP={metrics_2['pr_auc']:.3f})", y_prob_2, "#1B365D"),
    ]:
        prec, rec, _ = precision_recall_curve(y_test, probs)
        axes[1].plot(rec, prec, label=label, color=color, linewidth=2)
    axes[1].axhline(y_test.mean(), color="gray", linestyle="--", label=f"No-Skill ({y_test.mean():.2f})")
    axes[1].set_title("Precision-Recall Curve Comparison")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left", fontsize=8.5)

    plt.suptitle("Figure 4: Iterative Model Performance Evaluation (Held-Out Test Set, n=1,665)", fontweight="bold")
    plt.tight_layout()
    fig4_path = FIGURES_DIR / "fig4_model_comparison_curves.png"
    plt.savefig(fig4_path, dpi=300)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4))
    for ax, title, probs in [
        (axes[0], "Iteration 1: Logistic Regression", y_prob_1),
        (axes[1], "Iteration 2: Cost-Sensitive XGBoost", y_prob_2),
    ]:
        cm = confusion_matrix(y_test, (probs >= 0.5).astype(int))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax,
            xticklabels=["Pred Pass (0)", "Pred Fail (1)"],
            yticklabels=["Actual Pass (0)", "Actual Fail (1)"],
        )
        ax.set_title(title, fontsize=10)
    plt.suptitle("Figure 5: Confusion Matrix Shift Across Pipeline Iterations", fontweight="bold")
    plt.tight_layout()
    fig5_path = FIGURES_DIR / "fig5_confusion_matrices.png"
    plt.savefig(fig5_path, dpi=300)
    plt.close()

    importances = pd.Series(xgb_model.feature_importances_, index=X_train_full.columns).sort_values(ascending=True).tail(12)
    plt.figure(figsize=(8, 4.8))
    importances.plot(kind="barh", color="#1B365D")
    plt.title("Figure 6: Top 12 Pre-Build Feature Importances (Iteration 2 XGBoost)", fontweight="bold")
    plt.xlabel("Gain Importance")
    plt.tight_layout()
    fig6_path = FIGURES_DIR / "fig6_feature_importance.png"
    plt.savefig(fig6_path, dpi=300)
    plt.close()

    with mlflow.start_run(run_id=run2.info.run_id):
        mlflow.log_artifact(str(fig4_path), artifact_path="plots")
        mlflow.log_artifact(str(fig5_path), artifact_path="plots")
        mlflow.log_artifact(str(fig6_path), artifact_path="plots")

    with open(METRICS_DIR / "training_audit.json", "w") as f:
        json.dump(results, f, indent=2)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    run_training()
