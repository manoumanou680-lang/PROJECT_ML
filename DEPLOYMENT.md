# Deploy the Flask API on Render

The repository already contains a Flask API: `GET /api/health` and `POST /api/predict`. `render.yaml` defines a Render web service that installs the locked Python 3.11 dependencies, downloads/prepares the UCI dataset, trains the KNN pipeline during the build, and starts the app with Gunicorn.

## Deploy

1. Push or merge this branch so `render.yaml` and the API changes are in the branch you plan to deploy.
2. In Render, create a **Blueprint** and connect this GitHub repository. Select the branch containing `render.yaml` if it is not the default branch.
3. Review the service settings and deploy. The first build can take several minutes because it trains the model. Render must be able to reach the official UCI dataset URL during the build.
4. When deployment succeeds, Render gives the service a stable `onrender.com` URL. Verify `https://<service-url>/api/health` returns HTTP 200 with `model_ready: true`.
5. Use that URL as the API base when adding the prediction form to the WordPress project page. The Blueprint allows browser API calls from `https://gallery3688.wordpress.com`; update `ALLOWED_ORIGINS` if the WordPress site uses a different domain.

## Prediction request

`POST /api/predict` expects exactly the 14 numeric feature keys. Example:

```json
{
  "MWG": 64, "NWG": 64, "KWG": 16,
  "MDIMC": 8, "NDIMC": 8, "MDIMA": 8, "NDIMB": 8,
  "KWI": 2, "VWM": 1, "VWN": 1,
  "STRM": 0, "STRN": 0, "SA": 1, "SB": 1
}
```

A successful response includes `prediction_ms` and a short interpretation. Invalid input returns HTTP 400; the API returns HTTP 503 until the trained model is available.

## Deployment notes

- The trusted model artifact is generated during the Render build at `artifacts/knn_pipeline.joblib`; it is not checked into Git.
- The build needs access to the UCI archive configured in `sgemm.py`. If that download fails, the build fails rather than deploying an API without a trained model.
- The download is checked against the official CSV SHA-256 recorded in `sgemm.py`; a changed UCI file requires an intentional checksum review. `SGEMM_DATA_PATH` may point to a manually supplied CSV, which is not checksum-pinned by the loader.
- `ARTIFACTS_DIR` controls generated outputs and the default model path; `MODEL_PATH` overrides that path for both training and serving. Only use trusted joblib artifacts, because loading them can execute code.
- Prediction requests are capped at 16 KiB and default to `30 per minute` per client IP (`PREDICTION_RATE_LIMIT`). The default `memory://` store is per worker and resets on restart; use a shared Redis store via `RATELIMIT_STORAGE_URI` and verify trusted reverse-proxy/client-IP handling before production. Do not blindly trust forwarded headers from arbitrary clients. Limits do not replace authentication, WAF protection, monitoring, or load tests.
- The free web-service plan may sleep when idle and can have cold starts. The URL remains stable, but use an always-on plan if predictable response times are required.
- The project API is an academic demo. Add authentication, shared and proxy-aware rate limiting, monitoring and an appropriate production plan before exposing it to unrestricted public traffic.
