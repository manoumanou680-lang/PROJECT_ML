import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app import create_app
from sgemm import FEATURES, RUN_COLUMNS, prepare_data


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


def test_health_reports_untrained_service():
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
