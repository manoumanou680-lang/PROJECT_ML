"""Train, evaluate, and persist the project's only estimator: KNN regression."""
from __future__ import annotations

import json
from importlib.metadata import version

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from sgemm import FEATURES, TARGET, get_artifacts_dir, get_data_path, get_model_path, prepare_data, read_raw_data, sha256_file

ARTIFACTS = get_artifacts_dir()
PLOTS = ARTIFACTS / "plots"
MODEL_PATH = get_model_path()
SEED = 42
MAX_MODEL_ROWS = 50_000
MAX_TUNING_ROWS = 10_000
MAX_TEST_EVAL_ROWS = 5_000


def _json_value(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def run_training() -> dict:
    raw = read_raw_data()
    source_path = get_data_path()
    source_sha256 = sha256_file(source_path)
    X_all, y_all, validity = prepare_data(raw)

    if len(X_all) < 10:
        raise ValueError("At least 10 valid rows are required for training and evaluation")

    # Keep all rows for EDA, but cap training/evaluation workload for an
    # interactive academic project. Sampling is deterministic and unbiased.
    if len(X_all) > MAX_MODEL_ROWS:
        X, _, y, _ = train_test_split(
            X_all, y_all, train_size=MAX_MODEL_ROWS, random_state=SEED
        )
        X = X.reset_index(drop=True)
        y = y.reset_index(drop=True)
    else:
        X, y = X_all, y_all

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED
    )

    tune_count = min(MAX_TUNING_ROWS, len(X_train))
    if tune_count < len(X_train):
        X_tune, _, y_tune, _ = train_test_split(
            X_train, y_train, train_size=tune_count, random_state=SEED
        )
    else:
        X_tune, y_tune = X_train, y_train

    pipeline = Pipeline([
        ("scale", StandardScaler()),
        ("knn", KNeighborsRegressor(algorithm="auto", n_jobs=1)),
    ])
    min_fold_rows = len(X_tune) - int(np.ceil(len(X_tune) / 3))
    candidate_neighbors = [n for n in (3, 5, 9, 15) if n <= min_fold_rows]
    if not candidate_neighbors:
        candidate_neighbors = [1]
    search = GridSearchCV(
        pipeline,
        {
            "knn__n_neighbors": candidate_neighbors,
            "knn__weights": ["uniform", "distance"],
            "knn__p": [1, 2],
        },
        scoring="neg_mean_absolute_error",
        cv=3,
        n_jobs=1,
        refit=True,
    )
    search.fit(X_tune, y_tune)
    best_model = search.best_estimator_
    # Refit the selected KNN configuration on the complete training split.
    best_model.fit(X_train, y_train)
    best_model.sgemm_feature_bounds_ = {name: [float(X_train[name].min()), float(X_train[name].max())] for name in FEATURES}
    best_model.sgemm_feature_values_ = {name: sorted(map(float, X_train[name].unique())) for name in FEATURES}
    best_model.sgemm_library_versions_ = {name: version(name) for name in ("scikit-learn", "numpy", "pandas", "joblib")}

    eval_count = min(MAX_TEST_EVAL_ROWS, len(X_test))
    if eval_count < len(X_test):
        X_eval, _, y_eval, _ = train_test_split(
            X_test, y_test, train_size=eval_count, random_state=SEED
        )
    else:
        X_eval, y_eval = X_test, y_test
    predictions = best_model.predict(X_eval)
    residuals = y_eval.to_numpy() - predictions
    mse = mean_squared_error(y_eval, predictions)
    metrics = {
        "mae_ms": float(mean_absolute_error(y_eval, predictions)),
        "median_baseline_mae_ms": float(mean_absolute_error(y_eval, np.full(len(y_eval), y_train.median()))),
        "runtime_quartile_mae_ms": {str(i + 1): float(mean_absolute_error(y_eval.iloc[idx], predictions[idx]))
            for i, idx in enumerate(np.array_split(np.argsort(y_eval.to_numpy()), 4)) if len(idx)},
        "library_versions": best_model.sgemm_library_versions_,
        "mse_ms2": float(mse),
        "rmse_ms": float(np.sqrt(mse)),
        "r2": float(r2_score(y_eval, predictions)),
        "train_rows": int(len(X_train)),
        "test_split_rows": int(len(X_test)),
        "evaluated_test_rows": int(len(X_eval)),
        "valid_dataset_rows": int(len(X_all)),
        "model_development_rows": int(len(X)),
        "tuning_sample_rows": int(len(X_tune)),
        "search_candidates": {
            "n_neighbors": candidate_neighbors,
            "weights": ["uniform", "distance"],
            "p": [1, 2],
        },
        "best_params": {key.replace("knn__", ""): _json_value(value)
                        for key, value in search.best_params_.items()},
        "cv_best_mae_ms": float(-search.best_score_),
        "random_state": SEED,
        "estimator": "KNeighborsRegressor",
        "features": FEATURES,
        "target": TARGET,
        "target_definition": "mean of four measured runtime columns, in milliseconds",
        "source_file": source_path.name,
        "source_sha256": source_sha256,
        "model_sample_cap": MAX_MODEL_ROWS,
        "tuning_sample_cap": MAX_TUNING_ROWS,
        "test_evaluation_sample_cap": MAX_TEST_EVAL_ROWS,
        "data_validation": validity.iloc[0].to_dict(),
    }

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(predictions, residuals, s=14, alpha=0.45, color="#376dce", edgecolors="none")
    ax.axhline(0, color="#d04a45", linestyle="--", linewidth=1.5)
    ax.set(title="KNN regression residuals", xlabel="Predicted runtime (ms)", ylabel="Residual (actual − predicted, ms)")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(PLOTS / "residuals.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_eval, predictions, s=14, alpha=0.45, color="#376dce", edgecolors="none")
    low = float(min(y_eval.min(), predictions.min()))
    high = float(max(y_eval.max(), predictions.max()))
    ax.plot([low, high], [low, high], color="#d04a45", linestyle="--", linewidth=1.5)
    ax.set(title="Actual vs predicted runtime", xlabel="Actual runtime (ms)", ylabel="Predicted runtime (ms)")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(PLOTS / "actual_vs_predicted.png", dpi=160)
    plt.close(fig)

    metrics["plot_sha256"] = {name: sha256_file(PLOTS / name) for name in ("residuals.png", "actual_vs_predicted.png")}
    (ARTIFACTS / "metrics.json").write_text(
        json.dumps(metrics, indent=2, default=_json_value), encoding="utf-8"
    )

    print(json.dumps(metrics, indent=2, default=_json_value))
    print(f"\nSaved model: {MODEL_PATH}")
    print(f"Saved metrics and plots: {ARTIFACTS}")
    return metrics


if __name__ == "__main__":
    run_training()
