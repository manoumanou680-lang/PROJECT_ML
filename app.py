"""Flask web interface and JSON prediction API for the saved KNN regressor."""
from __future__ import annotations

import os

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

from sgemm import FEATURES, FLAGS, get_model_path

MODEL_PATH = get_model_path()


def create_app(model=None) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024
    app.config["MODEL"] = model
    app.config["MODEL_LOAD_ERROR"] = None
    app.config["ALLOWED_ORIGINS"] = {
        origin.strip().rstrip("/")
        for origin in os.environ.get("ALLOWED_ORIGINS", "").split(",")
        if origin.strip()
    }
    # The default in-memory store is per process, appropriate for the demo only.
    limiter = Limiter(
        key_func=get_remote_address, app=app,
        storage_uri=os.environ.get("RATELIMIT_STORAGE_URI", "memory://"),
        headers_enabled=True,
    )

    @app.errorhandler(413)
    def too_large(_error):
        return jsonify(error="Request body is too large."), 413

    @app.errorhandler(429)
    def rate_limited(_error):
        return jsonify(error="Prediction rate limit exceeded. Try again later."), 429

    @app.after_request
    def add_api_cors_headers(response):
        origin = request.headers.get("Origin", "").rstrip("/")
        if request.path.startswith("/api/"):
            response.headers.add("Vary", "Origin")
            if origin in app.config["ALLOWED_ORIGINS"]:
                response.headers["Access-Control-Allow-Origin"] = origin
                if request.method == "OPTIONS":
                    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
                    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
                    response.headers["Access-Control-Max-Age"] = "600"
        return response

    if model is None and MODEL_PATH.is_file():
        try:
            # joblib/pickle is executable: MODEL_PATH must point to a trusted file.
            app.config["MODEL"] = joblib.load(MODEL_PATH)
        except Exception:
            app.logger.exception("Failed to load model")
            app.config["MODEL_LOAD_ERROR"] = True

    @app.get("/")
    def index():
        return render_template("index.html", features=FEATURES, flags=FLAGS)

    @app.get("/api/health")
    def health():
        ready = app.config["MODEL"] is not None
        payload = {"status": "ok" if ready else "model_not_trained", "model_ready": ready}
        if app.config["MODEL_LOAD_ERROR"]:
            payload["model_error"] = "Model could not be loaded; check server logs."
        return jsonify(payload), (200 if ready else 503)

    @app.post("/api/predict")
    @limiter.limit(os.environ.get("PREDICTION_RATE_LIMIT", "30 per minute"))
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
                "missing_fields": missing, "unexpected_fields": extra,
            }), 400

        values = []
        for name in FEATURES:
            value = payload[name]
            try:
                if isinstance(value, bool):
                    raise ValueError
                number = float(value)
                # Bound magnitudes before scaling to prevent overflow and pathological inputs.
                if not np.isfinite(number) or not number.is_integer() or number > 1_000_000_000:
                    raise ValueError
                if name in FLAGS and number not in (0, 1):
                    raise ValueError
                if name not in FLAGS and number <= 0:
                    raise ValueError
            except (TypeError, ValueError, OverflowError):
                rule = "0 or 1" if name in FLAGS else "a positive integer no larger than 1000000000"
                return jsonify({"error": f"{name} must be {rule}."}), 400
            values.append(number)

        bounds = getattr(model, "sgemm_feature_bounds_", None)
        warnings = []
        if bounds:
            outside = [name for name, value in zip(FEATURES, values)
                       if name in bounds and not bounds[name][0] <= value <= bounds[name][1]]
            if outside:
                warnings.append("Outside the training range: " + ", ".join(outside) + ".")
            observed = getattr(model, "sgemm_feature_values_", {})
            unseen = [name for name, value in zip(FEATURES, values)
                      if name in observed and value not in observed[name] and name not in outside]
            if unseen:
                warnings.append("Values not seen in training: " + ", ".join(unseen) + ".")
        else:
            warnings.append("Training ranges are unavailable for this model; retrain to enable range warnings.")
        try:
            predicted_ms = float(model.predict(pd.DataFrame([values], columns=FEATURES))[0])
            if not np.isfinite(predicted_ms):
                raise ValueError("Model returned a non-finite prediction")
        except Exception:
            app.logger.exception("Prediction failed")
            return jsonify({"error": "Prediction failed; check server logs."}), 500
        return jsonify({
            "prediction_ms": predicted_ms,
            "interpretation": "Estimated execution time; lower values indicate faster kernel performance.",
            "warnings": warnings,
        })

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")), debug=False)
