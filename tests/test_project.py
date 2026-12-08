import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app import create_app
from sgemm import FEATURES, RUN_COLUMNS, prepare_data, sha256_file


def example_frame():
    row = {name: float(index + 1) for index, name in enumerate(FEATURES)}
    row.update({name: value for name, value in zip(RUN_COLUMNS, [1.0, 2.0, 3.0, 4.0])})
    return pd.DataFrame([row])


def test_prepare_data_averages_four_runs_and_excludes_run_columns():
    X, y, summary = prepare_data(example_frame())
    assert FEATURES == [
        "MWG", "NWG", "KWG", "MDIMC", "NDIMC", "MDIMA", "NDIMB",
        "KWI", "VWM", "VWN", "STRM", "STRN", "SA", "SB",
    ]
    assert X.columns.tolist() == FEATURES
    assert len(X.columns) == 14
    assert y.iloc[0] == 2.5
    assert summary.loc[0, "valid_rows"] == 1


def test_prepare_data_drops_invalid_runtime_rows():
    frame = pd.concat([example_frame(), example_frame()], ignore_index=True)
    frame.loc[1, "Run2 (ms)"] = 0
    X, y, summary = prepare_data(frame)
    assert len(X) == len(y) == 1
    assert summary.loc[0, "dropped_rows"] == 1


def test_api_predicts_with_all_inputs():
    X = pd.DataFrame([{name: float(index + 1) for index, name in enumerate(FEATURES)}])
    y = np.array([3.25])
    model = Pipeline([("scale", StandardScaler()), ("knn", KNeighborsRegressor(n_neighbors=1))])
    model.fit(X, y)
    client = create_app(model=model).test_client()
    response = client.post("/api/predict", json=X.iloc[0].to_dict())
    assert response.status_code == 200
    assert response.get_json()["prediction_ms"] == 3.25
    assert "lower values indicate faster" in response.get_json()["interpretation"]


def test_api_rejects_missing_or_non_numeric_values():
    client = create_app(model=object()).test_client()
    missing = client.post("/api/predict", json={"MWG": 64})
    assert missing.status_code == 400
    values = {name: 1 for name in FEATURES}
    values["MWG"] = "not a number"
    invalid = client.post("/api/predict", json=values)
    assert invalid.status_code == 400


def test_health_reports_untrained_service(tmp_path, monkeypatch):
    import app as app_module

    # Isolate this test from a locally trained model artifact, if one exists.
    monkeypatch.setattr(app_module, "MODEL_PATH", tmp_path / "missing-model.joblib")
    client = create_app(model=None).test_client()
    response = client.get("/api/health")
    assert response.status_code == 503
    assert response.get_json()["model_ready"] is False


def test_api_cors_allows_only_configured_origins(monkeypatch):
    origin = "https://gallery3688.wordpress.com"
    monkeypatch.setenv("ALLOWED_ORIGINS", origin)
    client = create_app(model=None).test_client()

    allowed = client.get("/api/health", headers={"Origin": origin})
    blocked = client.get("/api/health", headers={"Origin": "https://example.com"})
    preflight = client.options(
        "/api/predict",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )

    assert allowed.headers["Access-Control-Allow-Origin"] == origin
    assert "Access-Control-Allow-Origin" not in blocked.headers
    assert preflight.headers["Access-Control-Allow-Methods"] == "GET, POST, OPTIONS"
    assert preflight.headers["Access-Control-Allow-Headers"] == "Content-Type"


def test_report_generates_a_transparent_draft_without_artifacts(tmp_path, monkeypatch):
    import report

    monkeypatch.setattr(report, "ARTIFACTS", tmp_path / "artifacts")
    output = report.generate_report(tmp_path / "rapport.pdf")

    assert output.is_file()
    assert output.read_bytes().startswith(b"%PDF-")


def test_report_can_require_real_analysis_and_training_results(tmp_path, monkeypatch):
    import pytest
    import report

    monkeypatch.setattr(report, "ARTIFACTS", tmp_path / "artifacts")
    with pytest.raises(FileNotFoundError, match="Run `python analysis.py` and `python train.py`"):
        report.generate_report(tmp_path / "rapport.pdf", require_results=True)


def test_report_uses_generated_eda_and_metrics_artifacts(tmp_path, monkeypatch):
    import json
    import report

    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    summary = {
        "source_rows": 4,
        "valid_rows": 4,
        "feature_count": 14,
        "descriptive_statistics": {
            "runtime_ms": {
                "mean": 2.5,
                "std": 1.0,
                "min": 1.0,
                "50%": 2.5,
                "max": 4.0,
            }
        },
        "missing_values_by_source_column": {"MWG": 0},
    }
    metrics = {
        "mae_ms": 0.1,
        "mse_ms2": 0.02,
        "rmse_ms": 0.1414,
        "r2": 0.9,
        "cv_best_mae_ms": 0.12,
        "best_params": {"n_neighbors": 3, "weights": "distance", "p": 2},
        "train_rows": 3,
        "test_split_rows": 1,
        "evaluated_test_rows": 1,
        "valid_dataset_rows": 4,
        "model_development_rows": 4,
        "tuning_sample_rows": 2,
    }
    (artifacts / "eda_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (artifacts / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    monkeypatch.setattr(report, "ARTIFACTS", artifacts)

    output = report.generate_report(tmp_path / "rapport_complet.pdf", require_results=True)

    assert output.is_file()
    assert output.read_bytes().startswith(b"%PDF-")


def test_sha256_file_uses_streaming_file_content(tmp_path):
    import hashlib

    source = tmp_path / "source.csv"
    source.write_bytes(b"header\n1,2,3\n")
    assert sha256_file(source) == hashlib.sha256(source.read_bytes()).hexdigest()


def test_report_rejects_eda_and_metrics_from_different_csvs(tmp_path, monkeypatch):
    import json
    import pytest
    import report

    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    summary = {"source_file": "one.csv", "source_sha256": "a" * 64}
    metrics = {"source_file": "two.csv", "source_sha256": "b" * 64}
    (artifacts / "eda_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (artifacts / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    monkeypatch.setattr(report, "ARTIFACTS", artifacts)

    with pytest.raises(ValueError, match="source_sha256 mismatch"):
        report.generate_report(tmp_path / "rapport.pdf", require_results=True)
