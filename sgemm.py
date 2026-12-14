"""Shared data contract and preparation helpers for the UCI SGEMM dataset."""
from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.request
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = [
    "MWG", "NWG", "KWG", "MDIMC", "NDIMC", "MDIMA", "NDIMB",
    "KWI", "VWM", "VWN", "STRM", "STRN", "SA", "SB",
]
RUN_COLUMNS = ["Run1 (ms)", "Run2 (ms)", "Run3 (ms)", "Run4 (ms)"]
FLAGS = {"STRM", "STRN", "SA", "SB"}
TARGET = "runtime_ms"
UCI_DATASET_URL = "https://archive.ics.uci.edu/static/public/440/sgemm+gpu+kernel+performance.zip"
UCI_CSV_SHA256 = "b545b908c203eaa4d0b78c88e3a7196857efc34da3b6da9be774f017f2b5e960"
DEFAULT_DATA_PATH = Path(__file__).resolve().parent / "data" / "sgemm_product.csv"


def get_data_path() -> Path:
    """Resolve the optional environment override or the project default."""
    value = os.environ.get("SGEMM_DATA_PATH")
    return Path(value).expanduser().resolve() if value else DEFAULT_DATA_PATH


def get_artifacts_dir() -> Path:
    return Path(os.environ.get("ARTIFACTS_DIR", Path(__file__).resolve().parent / "artifacts")).expanduser().resolve()


def get_model_path() -> Path:
    return Path(os.environ.get("MODEL_PATH", get_artifacts_dir() / "knn_pipeline.joblib")).expanduser().resolve()


def sha256_file(path: Path) -> str:
    """Return a streaming SHA-256 digest for a local data file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_dataset(destination: Path | None = None) -> Path:
    """Download and extract the official UCI CSV when no local CSV exists."""
    destination = destination or get_data_path()
    destination = Path(destination)
    if destination.exists():
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        UCI_DATASET_URL,
        headers={"User-Agent": "SGEMM-KNN-course-project/1.0"},
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            archive = response.read()
    except Exception as exc:
        raise RuntimeError(
            "Could not download the UCI SGEMM dataset. Check internet access or "
            f"place the CSV at {destination}. Original error: {exc}"
        ) from exc

    try:
        with zipfile.ZipFile(BytesIO(archive)) as bundle:
            csv_names = [name for name in bundle.namelist() if name.lower().endswith(".csv")]
            if not csv_names:
                raise ValueError("UCI archive contains no CSV file")
            # The official package contains a single product table; prefer the
            # canonical filename if a future archive adds supporting CSV files.
            chosen = next((n for n in csv_names if "sgemm_product" in n.lower()), csv_names[0])
            payload = bundle.read(chosen)
        if hashlib.sha256(payload).hexdigest() != UCI_CSV_SHA256:
            raise ValueError("Downloaded CSV does not match the expected UCI SHA-256")
        # Write beside the destination and atomically publish only a verified file.
        with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
            temporary = Path(handle.name)
            try:
                handle.write(payload)
            except BaseException:
                temporary.unlink(missing_ok=True)
                raise
        try:
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
    except Exception as exc:
        raise RuntimeError(f"The UCI dataset archive could not be read: {exc}") from exc
    return destination


def read_raw_data(path: Path | None = None) -> pd.DataFrame:
    """Load and validate the original dataset's expected columns."""
    path = Path(path) if path else get_data_path()
    if not path.exists():
        path = download_dataset(path)
    frame = pd.read_csv(path)
    expected = FEATURES + ["Run1 (ms)", "Run2 (ms)", "Run3 (ms)", "Run4 (ms)"]
    missing = [column for column in expected if column not in frame.columns]
    if missing:
        raise ValueError(
            "Dataset is missing required columns: " + ", ".join(missing)
            + ". Expected the official UCI sgemm_product.csv format."
        )
    return frame


def prepare_data(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Return cleaned features, mean runtime target, and a validity summary.

    The four recorded runs are averaged into one continuous regression target.
    All four columns are removed from X to avoid leaking target information.
    """
    expected = FEATURES + ["Run1 (ms)", "Run2 (ms)", "Run3 (ms)", "Run4 (ms)"]
    missing = [column for column in expected if column not in frame.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))

    numeric = frame[expected].apply(pd.to_numeric, errors="coerce")
    valid = np.isfinite(numeric.to_numpy()).all(axis=1)
    valid &= (numeric[RUN_COLUMNS] > 0).all(axis=1).to_numpy()
    dimensions = [name for name in FEATURES if name not in FLAGS]
    valid &= (numeric[dimensions] > 0).all(axis=1).to_numpy()
    valid &= numeric[FEATURES].apply(lambda col: col.isin([0, 1]) if col.name in FLAGS
                                      else col.mod(1).eq(0)).all(axis=1).to_numpy()
    cleaned = numeric.loc[valid].copy()
    X = cleaned[FEATURES].reset_index(drop=True)
    y = cleaned[RUN_COLUMNS].mean(axis=1).rename(TARGET).reset_index(drop=True)
    summary = pd.DataFrame(
        [{
            "input_rows": int(len(frame)),
            "valid_rows": int(len(cleaned)),
            "dropped_rows": int(len(frame) - len(cleaned)),
            "feature_count": len(FEATURES),
            "target_definition": "mean of Run1 (ms) through Run4 (ms)",
        }]
    )
    if X.empty:
        raise ValueError("No valid rows remain after numeric and runtime validation")
    return X, y, summary
