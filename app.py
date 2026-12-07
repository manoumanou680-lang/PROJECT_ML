"""Flask web interface and JSON prediction API for the saved KNN regressor."""
from __future__ import annotations

import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

from sgemm import FEATURES

ROOT = Path(__file__).resolve().parent
MODEL_PATH = Path(os.environ.get("MODEL_PATH", ROOT / "artifacts" / "knn_pipeline.joblib")).resolve()


def create_app(model=None) -> Flask:
    app = Flask(__name__)
    app.config["MODEL"] = model
    app.config["MODEL_LOAD_ERROR"] = None
    app.config["ALLOWED_ORIGINS"] = {
        origin.strip().rstrip("/")
        for origin in os.environ.get("ALLOWED_ORIGINS", "").split(",")
        if origin.strip()
    }

    @app.after_request
    def add_api_cors_headers(response):
        origin = request.headers.get("Origin", "").rstrip("/")
        if request.path.startswith("/api/") and origin in app.config["ALLOWED_ORIGINS"]:
            response.headers["Access-Control-Allow-Origin"] = origin
            response.headers.add("Vary", "Origin")
            if request.method == "OPTIONS":
                response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
                response.headers["Access-Control-Allow-Headers"] = "Content-Type"
                response.headers["Access-Control-Max-Age"] = "600"
        return response
    if model is None and MODEL_PATH.is_file():
        try:
            app.config["MODEL"] = joblib.load(MODEL_PATH)
        except Exception as exc:  # surface a useful status, never crash page load
            app.config["MODEL_LOAD_ERROR"] = str(exc)

    @app.get("/")
    def index():
        return render_template("index.html", features=FEATURES)

    @app.get("/api/health")
    def health():
        ready = app.config["MODEL"] is not None
        payload = {"status": "ok" if ready else "model_not_trained", "model_ready": ready}
        if app.config["MODEL_LOAD_ERROR"]:
            payload["model_error"] = app.config["MODEL_LOAD_ERROR"]
        return jsonify(payload), (200 if ready else 503)

    @app.post("/api/predict")
    def predict():
        model = app.config["MODEL"]
        if model is None:
            return jsonify({
                "error": "Model is not trained yet. Run `python train.py` and restart the service.",
                "model_ready": False,
            }), 503

        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Request body must be a JSON object."}), 400
        missing = [name for name in FEATURES if name not in payload]
        extra = sorted(set(payload) - set(FEATURES))
        if missing or extra:
            return jsonify({
                "error": "Input must contain exactly the 14 SGEMM feature fields.",
                "missing_fields": missing,
                "unexpected_fields": extra,
            }), 400

        values = []
        for name in FEATURES:
            value = payload[name]
            if isinstance(value, bool):
                return jsonify({"error": f"{name} must be a finite, non-negative number."}), 400
            try:
                number = float(value)
            except (TypeError, ValueError):
                return jsonify({"error": f"{name} must be a finite, non-negative number."}), 400
            if not np.isfinite(number) or number < 0:
                return jsonify({"error": f"{name} must be a finite, non-negative number."}), 400
            values.append(number)

        try:
            predicted_ms = float(model.predict(pd.DataFrame([values], columns=FEATURES))[0])
        except Exception as exc:
            app.logger.exception("Prediction failed")
            return jsonify({"error": f"Prediction failed: {exc}"}), 500
        return jsonify({
            "prediction_ms": predicted_ms,
            "interpretation": "Estimated execution time; lower values indicate faster kernel performance.",
        })

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")), debug=False)
