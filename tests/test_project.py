import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app import create_app
from sgemm import FEATURES, FLAGS, RUN_COLUMNS, prepare_data, sha256_file


def example_frame():
    row = {name: float(index + 1) for index, name in enumerate(FEATURES)}
    row.update({name: 1.0 for name in FLAGS})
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
    for name in FLAGS:
        X[name] = 1.0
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
        "source_sha256": "a" * 64,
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
        "source_sha256": "a" * 64,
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


def valid_payload():
    return {name: 1 for name in FEATURES}


def test_api_validates_domains_and_overflow():
    client = create_app(model=object()).test_client()
    for name, value in [("MWG", 10**309), ("MWG", 0), ("MWG", 1.5),
                        ("MWG", True), ("MWG", float("inf")), ("SA", 2), ("SA", -1)]:
        body = valid_payload()
        body[name] = value
        assert client.post("/api/predict", json=body).status_code == 400


def test_api_limits_body_and_request_rate(monkeypatch):
    monkeypatch.setenv("PREDICTION_RATE_LIMIT", "2 per minute")
    client = create_app(model=object()).test_client()
    assert client.post("/api/predict", data="x" * 17000, content_type="application/json").status_code == 413
    assert client.post("/api/predict", json={}).status_code == 400
    assert client.post("/api/predict", json={}).status_code == 429


def test_api_does_not_disclose_prediction_exception():
    class BrokenModel:
        def predict(self, _):
            raise RuntimeError("secret server detail")
    client = create_app(model=BrokenModel()).test_client()
    response = client.post("/api/predict", json=valid_payload())
    assert response.status_code == 500
    assert "secret server detail" not in response.get_data(as_text=True)


def test_prepare_data_rejects_invalid_dimensions_and_flags():
    frame = pd.concat([example_frame(), example_frame(), example_frame()], ignore_index=True)
    frame.loc[1, "MWG"] = 1.5
    frame.loc[2, "SA"] = 2
    X, _, summary = prepare_data(frame)
    assert len(X) == 1 and summary.loc[0, "dropped_rows"] == 2


def test_report_rejects_missing_source_hashes_and_skips_stale_plots(tmp_path, monkeypatch):
    import report
    import pytest
    artifacts = tmp_path / "artifacts"
    plots = artifacts / "plots"
    plots.mkdir(parents=True)
    (plots / "residuals.png").write_bytes(b"stale figure")
    monkeypatch.setattr(report, "ARTIFACTS", artifacts)
    with pytest.raises(ValueError, match="must both contain source_sha256"):
        report._source_provenance({"source_sha256": "a" * 64}, {})
    verified, rejected = report._verified_plots({}, {"plot_sha256": {"residuals.png": "wrong"}})
    assert "residuals.png" not in verified and "residuals.png" in rejected
    verified, rejected = report._verified_plots({}, {"plot_sha256": {"residuals.png": sha256_file(plots / "residuals.png")}})
    assert "residuals.png" in verified and not rejected


def test_training_and_serving_end_to_end(tmp_path, monkeypatch):
    import app as app_module
    import train
    rows = []
    for i in range(10):
        row = {name: 1 + i % 4 for name in FEATURES}
        row.update({name: i % 2 for name in FLAGS})
        row.update({name: 1.0 + i / 10 for name in RUN_COLUMNS})
        rows.append(row)
    source = tmp_path / "input.csv"
    pd.DataFrame(rows).to_csv(source, index=False)
    artifacts = tmp_path / "artifacts"
    monkeypatch.setenv("SGEMM_DATA_PATH", str(source))
    monkeypatch.setattr(train, "ARTIFACTS", artifacts)
    monkeypatch.setattr(train, "PLOTS", artifacts / "plots")
    monkeypatch.setattr(train, "MODEL_PATH", artifacts / "knn_pipeline.joblib")
    metrics = train.run_training()
    assert metrics["median_baseline_mae_ms"] >= 0
    assert max(metrics["search_candidates"]["n_neighbors"]) <= 5
    assert metrics["source_sha256"] == sha256_file(source)
    assert metrics["plot_sha256"]["residuals.png"] == sha256_file(artifacts / "plots" / "residuals.png")
    monkeypatch.setattr(app_module, "MODEL_PATH", train.MODEL_PATH)
    client = create_app().test_client()
    assert client.get("/api/health").get_json()["model_ready"]
    response = client.post("/api/predict", json=valid_payload())
    assert response.status_code == 200
    body = valid_payload()
    body["MWG"] = 99
    assert "MWG" in client.post("/api/predict", json=body).get_json()["warnings"][0]


def test_small_training_set_gives_clear_error(tmp_path, monkeypatch):
    import pytest
    import train
    source = tmp_path / "small.csv"
    example_frame().to_csv(source, index=False)
    monkeypatch.setenv("SGEMM_DATA_PATH", str(source))
    with pytest.raises(ValueError, match="At least 10 valid rows"):
        train.run_training()


def test_download_checks_checksum_before_writing(tmp_path, monkeypatch):
    import hashlib
    import io
    import zipfile
    import pytest
    import sgemm
    csv = b"example,data\n1,2\n"
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("sgemm_product.csv", csv)
    monkeypatch.setattr(sgemm.urllib.request, "urlopen", lambda *_args, **_kwargs: io.BytesIO(archive.getvalue()))
    path = tmp_path / "data.csv"
    monkeypatch.setattr(sgemm, "UCI_CSV_SHA256", "bad")
    with pytest.raises(RuntimeError, match="SHA-256"):
        sgemm.download_dataset(path)
    assert not path.exists() and list(tmp_path.iterdir()) == []
    monkeypatch.setattr(sgemm, "UCI_CSV_SHA256", hashlib.sha256(csv).hexdigest())
    assert sgemm.download_dataset(path).read_bytes() == csv


def test_shared_model_path_respects_overrides(tmp_path, monkeypatch):
    import sgemm
    monkeypatch.delenv("MODEL_PATH", raising=False)
    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path / "outputs"))
    assert sgemm.get_model_path() == tmp_path / "outputs" / "knn_pipeline.joblib"
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "override.joblib"))
    assert sgemm.get_model_path() == tmp_path / "override.joblib"


def test_analysis_and_report_end_to_end(tmp_path, monkeypatch):
    import analysis
    import json
    import report
    import train
    rows = []
    for i in range(15):
        row = {name: 1 + i % 4 for name in FEATURES}
        row.update({name: i % 2 for name in FLAGS})
        row.update({name: 1 + i / 10 for name in RUN_COLUMNS})
        rows.append(row)
    source = tmp_path / "source.csv"
    pd.DataFrame(rows).to_csv(source, index=False)
    artifacts = tmp_path / "outputs"
    monkeypatch.setenv("SGEMM_DATA_PATH", str(source))
    for module in (analysis, train):
        monkeypatch.setattr(module, "ARTIFACTS", artifacts)
        monkeypatch.setattr(module, "PLOTS", artifacts / "plots")
    monkeypatch.setattr(train, "MODEL_PATH", artifacts / "model.joblib")
    analysis.run_analysis()
    train.run_training()
    monkeypatch.setattr(report, "ARTIFACTS", artifacts)
    monkeypatch.setattr(report, "DEFAULT_OUTPUT", artifacts / "rapport_final.pdf")
    summary = json.loads((artifacts / "eda_summary.json").read_text())
    metrics = json.loads((artifacts / "metrics.json").read_text())
    verified, rejected = report._verified_plots(summary, metrics)
    assert len(verified) == 4 and not rejected
    output = report.generate_report(require_results=True)
    assert output == artifacts / "rapport_final.pdf" and output.read_bytes().startswith(b"%PDF-")


def test_api_cors_varies_by_origin_even_when_origin_not_allowed(monkeypatch):
    monkeypatch.setenv("ALLOWED_ORIGINS", "https://allowed.example")
    response = create_app(model=object()).test_client().get("/api/health", headers={"Origin": "https://other.example"})
    assert "Origin" in response.headers.get("Vary", "")
