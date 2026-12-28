"""Validation-only thresholding, uncertainty intervals, and saved-result plotting."""

from __future__ import annotations

import json
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from src.data import resolve_path
from src.train import calculate_metrics


def aggregate_metrics(
    results: pd.DataFrame,
    *,
    group_by: tuple[str, ...] = ("experiment", "model", "split"),
    metric_columns: tuple[str, ...] = (
        "pr_auc", "recall", "precision", "f1", "mcc", "fnr",
        "fit_time", "inference_time",
    ),
) -> pd.DataFrame:
    """Return fold/seed mean and sample standard deviation for saved metrics."""
    missing = set(group_by + metric_columns) - set(results.columns)
    if missing:
        raise ValueError(f"Results are missing columns: {sorted(missing)}")
    grouped = results.groupby(list(group_by), dropna=False)[list(metric_columns)]
    return grouped.agg(["mean", "std"]).reset_index()


def bootstrap_confidence_intervals(
    y_true: Any,
    scores: Any,
    *,
    threshold: float,
    n_bootstrap: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Bootstrap row-level validation metrics; do not call with test rows."""
    truth = np.asarray(y_true, dtype=int)
    values = np.asarray(scores, dtype=float)
    if truth.shape[0] != values.shape[0] or truth.size == 0:
        raise ValueError("Labels and scores must have the same nonzero length.")
    if not 0 < confidence < 1 or n_bootstrap < 1:
        raise ValueError("Invalid bootstrap count or confidence level.")
    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {}
    for _ in range(n_bootstrap):
        indices = rng.integers(0, len(truth), len(truth))
        if np.unique(truth[indices]).size < 2:
            continue
        metrics = calculate_metrics(truth[indices], values[indices], threshold)
        for name, value in metrics.items():
            if isinstance(value, float) and np.isfinite(value):
                samples.setdefault(name, []).append(value)
    alpha = (1 - confidence) / 2
    return {
        name: {
            "lower": float(np.quantile(observations, alpha)),
            "upper": float(np.quantile(observations, 1 - alpha)),
        }
        for name, observations in samples.items()
        if observations
    }


def tune_threshold(
    y_validation: Any,
    scores: Any,
    *,
    target_recall: float = 0.80,
) -> dict[str, Any]:
    """Choose the highest-precision validation threshold meeting target recall."""
    truth = np.asarray(y_validation, dtype=int)
    values = np.asarray(scores, dtype=float)
    if truth.shape[0] != values.shape[0] or truth.size == 0:
        raise ValueError("Validation labels and scores must have the same nonzero length.")
    if not 0 <= target_recall <= 1:
        raise ValueError("Target recall must be between 0 and 1.")
    precision, recall, thresholds = precision_recall_curve(truth, values)
    eligible = np.flatnonzero(recall[:-1] >= target_recall)
    if not eligible.size:
        return {
            "threshold": None,
            "target_recall": target_recall,
            "target_reachable": False,
            "message": "No validation threshold meets the target recall.",
        }
    best_precision = np.max(precision[eligible])
    best_candidates = eligible[precision[eligible] == best_precision]
    best_index = best_candidates[np.argmax(thresholds[best_candidates])]
    chosen = float(thresholds[best_index])
    return {
        "threshold": chosen,
        "target_recall": target_recall,
        "target_reachable": True,
        "metrics": calculate_metrics(truth, values, chosen),
    }


def save_threshold_result(
    result: dict[str, Any],
    experiment_id: str,
    *,
    metrics_dir: str | Path = "results/metrics",
) -> Path:
    """Save threshold selection as a uniquely named JSON result."""
    output_dir = resolve_path(metrics_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / f"{experiment_id}_threshold.json"
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite saved result: {destination}")
    with destination.open("w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return destination


def plot_pr_curves(
    curve_jsonl: str | Path,
    experiment_id: str,
    *,
    figures_dir: str | Path = "results/figures",
    output_name: str | None = None,
) -> Path:
    """Plot precision-recall curves from saved run JSONL, with fail-rate baselines."""
    source = resolve_path(curve_jsonl)
    output_dir = resolve_path(figures_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(7, 5))
    plotted = 0
    baseline_splits: set[str] = set()
    curve_labels: set[tuple[str, str]] = set()
    records: list[dict[str, Any]] = []
    with source.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("experiment") != experiment_id:
                continue
            records.append(record)
            precision = record.get("precision_curve")
            recall = record.get("recall_curve")
            if precision is None or recall is None:
                continue
            split_name = str(record["split"])
            model_name = str(record["model"])
            curve_key = (model_name, split_name)
            label = f"{model_name} ({split_name})" if curve_key not in curve_labels else None
            curve_labels.add(curve_key)
            axis.plot(
                recall,
                precision,
                alpha=0.85 if split_name == "validation" else 0.25,
                linewidth=1.5 if split_name == "validation" else 0.8,
                label=label,
            )
            if split_name not in baseline_splits:
                axis.axhline(
                    record["fail_rate"],
                    color="gray",
                    linestyle=":",
                    alpha=0.5,
                    label=f"No-skill fail-rate baseline ({split_name})",
                )
                baseline_splits.add(split_name)
            plotted += 1
    if not plotted:
        plt.close(figure)
        raise ValueError(f"No saved PR curves found for experiment {experiment_id}.")
    split_names = sorted({str(record["split"]) for record in records})
    seeds = sorted({int(record["seed"]) for record in records})
    cv_folds = {
        int(record["fold"])
        for record in records
        if record["split"] == "train_cv" and str(record["fold"]).isdigit()
    }
    fold_text = f"{len(cv_folds)}-fold CV" if cv_folds else "CV fold count unavailable"
    axis.set(
        xlabel="Fail recall",
        ylabel="Precision",
        title=(
            f"{experiment_id}: PR curves | splits={', '.join(split_names)} | "
            f"seeds={', '.join(map(str, seeds))} | {fold_text}"
        ),
        xlim=(0, 1),
        ylim=(0, 1),
    )
    axis.legend(fontsize="small")
    figure.tight_layout()
    destination = output_dir / (output_name or f"{experiment_id}_pr_curves.png")
    if destination.exists():
        plt.close(figure)
        raise FileExistsError(f"Refusing to overwrite figure: {destination}")
    figure.savefig(destination, dpi=160)
    plt.close(figure)
    return destination


def plot_saved_metric(
    metrics_csv: str | Path,
    experiment_id: str,
    metric: str,
    *,
    figures_dir: str | Path = "results/figures",
) -> Path:
    """Plot a scalar metric directly from a saved append-only CSV."""
    results = pd.read_csv(resolve_path(metrics_csv))
    required = {"experiment", "model", "split", metric}
    if not required.issubset(results.columns):
        raise ValueError(f"Saved results must contain columns: {sorted(required)}")
    selected = results.loc[results["experiment"] == experiment_id]
    if selected.empty:
        raise ValueError(f"No saved rows found for experiment {experiment_id}.")
    summary = selected.groupby(["model", "split"])[metric].agg(["mean", "std"])
    output_dir = resolve_path(figures_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(8, 5))
    labels = [f"{model}\n{split}" for model, split in summary.index]
    axis.bar(labels, summary["mean"], yerr=summary["std"].fillna(0), capsize=3)
    axis.set(ylabel=metric.replace("_", " ").title(), title=f"{experiment_id}: {metric}")
    axis.tick_params(axis="x", labelrotation=35)
    figure.tight_layout()
    destination = output_dir / f"{experiment_id}_{metric}.png"
    if destination.exists():
        plt.close(figure)
        raise FileExistsError(f"Refusing to overwrite figure: {destination}")
    figure.savefig(destination, dpi=160)
    plt.close(figure)
    return destination
