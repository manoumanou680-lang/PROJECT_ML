"""Create descriptive summaries and exploratory graphics for the full valid dataset."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sgemm import FEATURES, RUN_COLUMNS, TARGET, get_artifacts_dir, get_data_path, prepare_data, read_raw_data, sha256_file

ARTIFACTS = get_artifacts_dir()
PLOTS = ARTIFACTS / "plots"
SEED = 42


def run_analysis() -> dict:
    raw = read_raw_data()
    source_path = get_data_path()
    X, y, validity = prepare_data(raw)
    frame = X.copy()
    frame[TARGET] = y

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)
    missingness = raw[FEATURES + RUN_COLUMNS].isna().sum().astype(int).to_dict()
    describe = frame.describe().round(6).to_dict()
    correlations = frame.corr(numeric_only=True)[TARGET].sort_values(ascending=False).to_dict()
    summary = {
        "dataset": "UCI SGEMM GPU kernel performance (dataset id 440)",
        "source_file": source_path.name,
        "source_sha256": sha256_file(source_path),
        "source_rows": int(len(raw)),
        "valid_rows": int(len(frame)),
        "feature_count": len(FEATURES),
        "feature_names": FEATURES,
        "run_columns": RUN_COLUMNS,
        "target": TARGET,
        "target_definition": "row-wise arithmetic mean of the four runtime measurements (ms)",
        "missing_values_by_source_column": missingness,
        "cleaning": validity.iloc[0].to_dict(),
        "descriptive_statistics": describe,
        "feature_target_pearson_correlation": correlations,
    }

    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(data=frame, x=TARGET, bins=60, color="#376dce", ax=ax)
    ax.set(title="Distribution of mean SGEMM runtime", xlabel="Mean runtime (ms)", ylabel="Number of configurations")
    fig.tight_layout()
    fig.savefig(PLOTS / "runtime_distribution.png", dpi=160)
    plt.close(fig)

    corr = frame.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(corr, cmap="vlag", center=0, linewidths=0.15, ax=ax,
                cbar_kws={"label": "Pearson correlation"})
    ax.set_title("Feature and target correlation matrix")
    fig.tight_layout()
    fig.savefig(PLOTS / "correlation_heatmap.png", dpi=160)
    plt.close(fig)

    # A deterministic subset keeps scatter plots readable while the summary
    # statistics and correlation matrix still use every valid observation.
    plot_data = frame.sample(n=min(10_000, len(frame)), random_state=SEED)
    for feature in ("MWG", "NWG", "KWG"):
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.scatterplot(data=plot_data, x=feature, y=TARGET, alpha=0.35,
                        s=18, color="#376dce", ax=ax)
        ax.set_title(f"{feature} configuration vs mean runtime")
        fig.tight_layout()
        fig.savefig(PLOTS / f"{feature.lower()}_vs_runtime.png", dpi=160)
        plt.close(fig)

    summary["plot_sha256"] = {name: sha256_file(PLOTS / name) for name in (
        "runtime_distribution.png", "correlation_heatmap.png", "mwg_vs_runtime.png",
        "nwg_vs_runtime.png", "kwg_vs_runtime.png")}
    (ARTIFACTS / "eda_summary.json").write_text(
        json.dumps(summary, indent=2, default=lambda value: int(value) if isinstance(value, np.integer) else float(value) if isinstance(value, np.floating) else value),
        encoding="utf-8",
    )

    print(f"Analyzed {len(frame):,} valid rows and {len(FEATURES)} features.")
    print(f"Wrote {ARTIFACTS / 'eda_summary.json'} and plots in {PLOTS}")
    return summary


if __name__ == "__main__":
    run_analysis()
