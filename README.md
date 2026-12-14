# SGEMM GPU Kernel Performance — KNN Regression

A complete, reproducible machine-learning mini-project for the UCI **SGEMM GPU kernel performance** dataset. The only predictive model used is **K-Nearest Neighbors regression** (`KNeighborsRegressor`). It predicts kernel execution time (lower is faster) from the kernel configuration.

The course project covers data description/EDA, model construction and evaluation, an API, a web app, and a final report. Source data, trained artifacts, and generated plots are created locally and are intentionally not committed.

**Authors:** Dhia Eddin Mouelhi and Youssef Karoud

**Project site:** [SGEMM KNN Project](https://gallery3688.wordpress.com/sgemm-knn-project/)

**Live estimator:** [Open the SGEMM runtime form](https://sgemm-knn-api.onrender.com/)

## Project structure

```text
.
├── app.py                  # Flask UI and JSON API
├── train.py                # download, prepare, tune, evaluate, persist KNN pipeline
├── analysis.py             # descriptive statistics and EDA plots
├── sgemm.py                # dataset schema, download, validation and preparation
├── report.py               # French academic-style PDF report generator
├── rapport_final.pdf       # measured report snapshot for this run
├── templates/index.html    # interactive prediction form
├── static/app.css
├── static/app.js
├── tests/test_project.py
├── requirements.txt
└── artifacts/              # created by the scripts (ignored by git)
```

## Setup and run

The tested and locked environment is Python 3.11 (the Render deployment uses 3.11.11).

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements-lock.txt
python analysis.py
python train.py
python report.py  # generates artifacts/rapport_final.pdf; preserves the checked-in snapshot
python app.py
```

Open <http://127.0.0.1:5000>. The dataset is downloaded on first use from the official UCI archive, verified against the CSV SHA-256 below, and saved under `data/` (also git-ignored). If the environment cannot reach UCI, download the UCI SGEMM GPU kernel performance CSV manually and place it at `data/sgemm_product.csv` before running the scripts.

The scripts honor `SGEMM_DATA_PATH` for a local CSV and `ARTIFACTS_DIR` for generated artifacts. Training and the API both use `MODEL_PATH` if set; otherwise they use `knn_pipeline.joblib` under `ARTIFACTS_DIR`. A manually supplied CSV is validated for schema/content but is not compared with the official checksum. Only load trusted joblib files: deserialization can execute code. `requirements.txt` contains dependency ranges for maintainers; `requirements-lock.txt` captures the tested Python 3.11 environment and is used by CI and Render. Update the lock in a clean Python 3.11 environment when changing dependencies; training records library versions in the model and metrics.

## Dataset and target

The source table contains 14 kernel-configuration inputs and four repeated runtime measurements (`Run1`–`Run4`). The project target is the arithmetic mean of those four measurements, in milliseconds. The four run columns are excluded from the feature matrix to prevent target leakage. Rows with missing/non-numeric or non-finite values, non-positive runtimes, non-positive/non-integer dimensions, or flags outside 0 and 1 are rejected.

Inputs, in API order:

| Input | Description |
|---|---|
| `MWG`, `NWG`, `KWG` | Tiling parameters for the M, N and K dimensions |
| `MDIMC`, `NDIMC` | Local workgroup dimensions |
| `MDIMA`, `NDIMB` | Local-memory shape parameters |
| `KWI` | Kernel loop-unrolling factor |
| `VWM`, `VWN` | Vector-width parameters |
| `STRM`, `STRN` | Stride flags for off-chip memory access |
| `SA`, `SB` | Local-memory caching flags for matrices A and B |

The exact feature names and order are defined once in `sgemm.py` and used by training, validation, and the API. The code preserves the UCI table's names and values.

## Method

- Deterministic 80/20 train/test split (`random_state=42`). To keep neighbor search and evaluation practical on a laptop, a deterministic sample of at most 50,000 valid rows is used for model development. EDA statistics use all valid rows; feature scatter plots use a deterministic subset of up to 10,000.
- Numeric inputs are standardized inside a scikit-learn `Pipeline`, so the scaler is fitted only on training folds.
- The sole estimator is `KNeighborsRegressor`. `GridSearchCV` selects the neighbor count, distance weighting, and Minkowski distance (`p=1` or `p=2`) using 3-fold cross-validation and negative mean absolute error. Search runs on a training-only subsample; the selected configuration is then fitted to the complete training split.
- Test metrics: MAE, MSE, RMSE and R², plus MAE for a training-median baseline and runtime quartiles on the same evaluation sample. A residual-vs-predicted plot and actual-vs-predicted plot are saved in `artifacts/`.
- The split, sampling, search candidates, scores, best parameters, data shape, and metrics are recorded in `artifacts/metrics.json`.

## API

### `GET /api/health`

Returns service/model status.

### `POST /api/predict`

Send JSON with all 14 numeric fields. Example:

```json
{
  "MWG": 64, "NWG": 64, "KWG": 16,
  "MDIMC": 8, "NDIMC": 8, "MDIMA": 8, "NDIMB": 8,
  "KWI": 2, "VWM": 1, "VWN": 1,
  "STRM": 0, "STRN": 0, "SA": 1, "SB": 1
}
```

Successful response:

```json
{
  "prediction_ms": 1.234,
  "interpretation": "Estimated execution time; lower values indicate faster kernel performance.",
  "warnings": []
}
```

Missing or extra fields, non-numeric or non-finite values, non-integer or non-positive dimensions, and flags other than 0 or 1 receive HTTP 400. Dimensions are limited to 1,000,000,000 to prevent numeric overflow. A trained model also warns about values outside its training ranges or not individually observed; this does not validate combinations or hardware constraints. Models trained before this change return a warning that ranges are unavailable. `GET /api/health` reports `model_ready: false` until `python train.py` has generated the model. The UI and JSON endpoint share the same model pipeline.

## Stable API deployment

A Render Blueprint is provided in [`render.yaml`](render.yaml). It trains the model during the build, starts the Flask API with Gunicorn, and allows CORS only from the project WordPress site. Follow [`DEPLOYMENT.md`](DEPLOYMENT.md) to connect the repository and deploy; Render will provide the stable API URL needed to connect the hosted form. The first build requires access to the official UCI dataset archive.

## Evaluation and report

`python report.py` generates the French academic-style report at `artifacts/rapport_final.pdf`, leaving the checked-in `rapport_final.pdf` snapshot unchanged. When both `artifacts/eda_summary.json` and `artifacts/metrics.json` exist, the report includes the measured statistics, metrics, selected parameters, and plots. If the analysis/training artifacts are absent, it creates a clearly labelled methodology draft and leaves empirical values unreported rather than inventing scores. Use `python report.py --require-results` to require both result files, or `python report.py --output chemin/rapport.pdf` to choose another output path. Combined EDA and training results require matching source hashes; plots without a matching recorded digest are omitted and flagged in the report. To deliberately replace the tracked snapshot, explicitly pass `--output rapport_final.pdf`.

### Mesures de l'exemplaire chiffré

Le PDF livré dans cette branche a été produit à partir du CSV `sgemm_product.csv` (SHA-256 `b545b908c203eaa4d0b78c88e3a7196857efc34da3b6da9be774f017f2b5e960`). Le schéma UCI a été validé : 241,600 lignes sources, 241,600 lignes valides, 14 entrées et aucune ligne rejetée. Avec `random_state=42`, le développement utilise 50,000 lignes (40,000 pour l'apprentissage, 10,000 pour le split de test); la recherche à 3 plis utilise 10,000 lignes d'entraînement et l'évaluation finale 5,000 observations.

| Mesure | Résultat |
|---|---:|
| Meilleurs paramètres KNN | k = 9, pondération par distance, Manhattan (p = 1) |
| MAE de validation croisée | 104.374 ms |
| MAE sur le test évalué | 75.868 ms |
| MSE sur le test évalué | 24,545.4794 ms² |
| RMSE sur le test évalué | 156.670 ms |
| R² sur le test évalué | 0.8112 |

Ces valeurs correspondent à une partition et à un sous-échantillon déterministes; elles ne garantissent pas le runtime sur un autre GPU. Le CSV, le modèle et les JSON intermédiaires restent ignorés par Git. Le rapport suivi conserve le snapshot chiffré; le chemin par défaut produit désormais une copie sous `artifacts/` sans le remplacer. Le générateur vérifie aussi que les artefacts EDA et d'entraînement portent la même empreinte de source.

After running `python analysis.py` and `python train.py`, see:

- `artifacts/eda_summary.json` — dimensions, missingness, summary statistics, and correlation values.
- `artifacts/plots/` — target distribution, feature/target correlation heatmap, and selected feature scatter plots.
- `artifacts/metrics.json` — test results and best KNN parameters.
- `artifacts/plots/residuals.png` and `artifacts/plots/actual_vs_predicted.png` — regression diagnostics.

Interpretation: lower MAE/RMSE means smaller runtime errors in milliseconds. R² indicates the fraction of test-set runtime variance explained by predictions. Residuals should be centered around zero without a clear pattern; widening spread or systematic curvature indicates error heteroscedasticity or underfit. KNN is a local, instance-based model and does not produce linear coefficients; its learned behavior is represented by the scaled training points, selected neighbor count, distance weighting, and Minkowski metric.

## Tests

```bash
pytest -q
```

Tests cover schema/target preparation, API validation and limits, offline training and serialized-model serving, and PDF provenance and generation. They do not require the UCI download.

## Limitations

- Results are estimates for the benchmark's recorded configurations and runtime conditions; they do not guarantee runtime on another GPU or software stack.
- KNN is sensitive to feature scaling and can require substantial memory and prediction time as the reference set grows. This project caps model-development data at 50,000 rows and exposes preprocessing as part of the saved pipeline.
- Basic per-IP prediction rate limits and a request-size cap reduce accidental overload, but are not complete abuse protection. The default in-memory rate-limit store is per process, and reverse-proxy IP handling must be configured and verified for each deployment. Add authentication, shared rate-limit storage, monitoring, load testing, and production security controls before relying on a public deployment.

## Authors

- Dhia Eddin Mouelhi
- Youssef Karoud

## Presentation

The project overview is available as a [PowerPoint presentation](SGEMM_KNN_Presentation.pptx).

## License

This project is licensed under the **GNU General Public License v3.0 (GPL-3.0)**. See [`LICENSE`](LICENSE) for the full license text.
