"""Train-only cross-validation, validation evaluation, timing, and append-only logs."""

from __future__ import annotations

import csv
import json
import random
import subprocess
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

from src.data import REPO_ROOT, load_config, resolve_path
from src.features import build_pipeline_from_config


CSV_COLUMNS = [
    "run_id", "date", "git_commit", "experiment", "model", "seed", "fold",
    "split", "preprocessing", "params", "threshold", "pr_auc", "recall",
    "precision", "f1", "mcc", "fnr", "tp", "fp", "tn", "fn", "fit_time",
    "inference_time",
]


def set_global_seed(seed: int) -> None:
    """Set Python and NumPy seeds; estimator random states are set separately."""
    random.seed(seed)
    np.random.seed(seed)


def set_estimator_seed(estimator: Any, seed: int) -> Any:
    """Set every sklearn-compatible random_state parameter recursively."""
    parameters = estimator.get_params(deep=True)
    random_parameters = {
        name: seed for name in parameters if name.endswith("random_state")
    }
    if random_parameters:
        estimator.set_params(**random_parameters)
    return estimator


def create_estimator(
    model_name: str,
    models_config: dict[str, Any],
    *,
    seed: int,
) -> Any:
    """Instantiate a configured estimator by its YAML model key."""
    model_config = models_config[model_name]
    estimator_classes: dict[str, Any] = {
        "DummyClassifier": DummyClassifier,
        "LogisticRegression": LogisticRegression,
        "RandomForestClassifier": RandomForestClassifier,
        "SVC": SVC,
        "MLPClassifier": MLPClassifier,
    }
    class_name = model_config["class"]
    if class_name == "XGBClassifier":
        from xgboost import XGBClassifier

        estimator_class = XGBClassifier
    elif class_name == "LGBMClassifier":
        from lightgbm import LGBMClassifier

        estimator_class = LGBMClassifier
    else:
        try:
            estimator_class = estimator_classes[class_name]
        except KeyError as error:
            raise ValueError(f"Unsupported configured estimator: {class_name}") from error
    params = dict(model_config.get("params", {}))
    if class_name == "DummyClassifier":
        params.setdefault("strategy", model_config.get("strategy", "most_frequent"))
    estimator = estimator_class(**params)
    return set_estimator_seed(estimator, seed)


def make_pipeline_factory(
    model_name: str,
    config: dict[str, Any],
) -> Callable[[int], Any]:
    """Create a fresh, seeded estimator and configured full pipeline for each fit."""
    def factory(seed: int) -> Any:
        estimator = create_estimator(model_name, config["models"], seed=seed)
        return build_pipeline_from_config(estimator, config, seed=seed)

    return factory


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError("Unable to record the current git commit.") from error


def _positive_scores(model: Any, X: Any) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(X)[:, 1]
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(X)
    else:
        raise TypeError("Model must provide predict_proba or decision_function.")
    return np.asarray(scores, dtype=float)


def calculate_metrics(
    y_true: Any,
    scores: Any,
    threshold: float = 0.50,
) -> dict[str, float | int | None]:
    """Compute fail-positive metrics and confusion counts at one threshold."""
    truth = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(scores, dtype=float)
    predictions = probabilities >= threshold
    tn, fp, fn, tp = confusion_matrix(truth, predictions, labels=[0, 1]).ravel()
    return {
        "pr_auc": float(average_precision_score(truth, probabilities)),
        "recall": float(recall_score(truth, predictions, zero_division=0)),
        "precision": float(precision_score(truth, predictions, zero_division=0)),
        "f1": float(f1_score(truth, predictions, zero_division=0)),
        "mcc": float(matthews_corrcoef(truth, predictions)),
        "fnr": float(fn / (fn + tp)) if fn + tp else None,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def append_run(
    record: dict[str, Any],
    precision_recall: dict[str, Any],
    *,
    metrics_dir: str | Path = "results/metrics",
) -> None:
    """Append one scalar record to CSV and full record/curve data to JSONL."""
    output_dir = resolve_path(metrics_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "runs.csv"
    jsonl_path = output_dir / "runs.jsonl"
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow(record)
    with jsonl_path.open("a", encoding="utf-8") as stream:
        json.dump({**record, **precision_recall}, stream, allow_nan=False)
        stream.write("\n")


def run_experiment(
    X_train: Any,
    y_train: Any,
    X_validation: Any,
    y_validation: Any,
    pipeline_factory: Callable[[int], Any],
    *,
    experiment: str,
    model_name: str,
    seed: int,
    preprocessing: dict[str, Any],
    params: dict[str, Any],
    threshold: float | None = None,
    config_path: str | Path = "configs/config.yaml",
) -> list[dict[str, Any]]:
    """Run stratified CV on training rows, then one fitted-train validation pass."""
    config = load_config(config_path)
    if threshold is None:
        threshold = float(config["threshold"]["default"])
    fold_count = int(config["training"]["cv_folds"])
    if fold_count < 2:
        raise ValueError("At least two CV folds are required.")
    splitter = StratifiedKFold(n_splits=fold_count, shuffle=True, random_state=seed)
    run_id = str(uuid.uuid4())
    commit = _git_commit()
    timestamp = datetime.now(timezone.utc).isoformat()
    records: list[dict[str, Any]] = []

    def fit_and_log(
        fit_X: Any,
        fit_y: Any,
        score_X: Any,
        score_y: Any,
        *,
        fold: int | str,
        split_name: str,
    ) -> None:
        set_global_seed(seed)
        model = set_estimator_seed(pipeline_factory(seed), seed)
        started = time.perf_counter()
        model.fit(fit_X, fit_y)
        fit_time = time.perf_counter() - started
        started = time.perf_counter()
        scores = _positive_scores(model, score_X)
        inference_time = (time.perf_counter() - started) / len(score_y)
        metrics = calculate_metrics(score_y, scores, threshold)
        precision, recall, _ = precision_recall_curve(np.asarray(score_y), scores)
        record: dict[str, Any] = {
            "run_id": run_id,
            "date": timestamp,
            "git_commit": commit,
            "experiment": experiment,
            "model": model_name,
            "seed": seed,
            "fold": fold,
            "split": split_name,
            "preprocessing": json.dumps(preprocessing, sort_keys=True),
            "params": json.dumps(params, sort_keys=True),
            "threshold": threshold,
            **metrics,
            "fit_time": fit_time,
            "inference_time": inference_time,
        }
        append_run(
            record,
            {
                "precision_curve": precision.tolist(),
                "recall_curve": recall.tolist(),
                "fail_rate": float(np.mean(np.asarray(score_y, dtype=int) == 1)),
            },
            metrics_dir=config["paths"]["metrics"],
        )
        records.append(record)

    y_array = np.asarray(y_train)
    for fold_number, (train_rows, heldout_rows) in enumerate(
        splitter.split(np.zeros(len(y_array)), y_array), start=1
    ):
        fit_and_log(
            _take_rows(X_train, train_rows),
            y_array[train_rows],
            _take_rows(X_train, heldout_rows),
            y_array[heldout_rows],
            fold=fold_number,
            split_name="train_cv",
        )
    fit_and_log(
        X_train,
        y_train,
        X_validation,
        y_validation,
        fold="final_train_fit",
        split_name="validation",
    )
    return records


def _take_rows(data: Any, rows: np.ndarray) -> Any:
    return data.iloc[rows] if hasattr(data, "iloc") else np.asarray(data)[rows]


if __name__ == "__main__":
    raise SystemExit(
        "Import run_experiment and provide train/validation rows; test rows are not accepted."
    )
