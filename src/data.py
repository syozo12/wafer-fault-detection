"""Data loading and leakage-safe row splitting for the UCI SECOM dataset."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


REPO_ROOT = Path(__file__).resolve().parents[1]


def resolve_path(path: str | Path) -> Path:
    """Resolve a configuration path relative to the repository root."""
    candidate = Path(path)
    return candidate if candidate.is_absolute() else REPO_ROOT / candidate


def load_config(path: str | Path = "configs/config.yaml") -> dict[str, Any]:
    """Load YAML configuration without changing the process working directory."""
    import yaml

    with resolve_path(path).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a mapping in configuration file: {path}")
    return config


def load_secom(
    features_path: str | Path = "data/raw/secom.data",
    labels_path: str | Path = "data/raw/secom_labels.data",
) -> tuple[pd.DataFrame, pd.Series]:
    """Load sensor features and binary labels; timestamps are loaded separately."""
    features_file = resolve_path(features_path)
    labels_file = resolve_path(labels_path)
    features = pd.read_csv(
        features_file,
        sep=r"\s+",
        header=None,
        na_values=["NaN", "nan"],
    )
    labels = pd.read_csv(labels_file, sep=r"\s+", header=None, dtype=str)
    if len(features) != len(labels):
        raise ValueError(
            f"Feature/label row counts differ: {len(features)} != {len(labels)}"
        )
    if labels.shape[1] < 2:
        raise ValueError("Labels file must contain a label and day-first timestamp.")

    raw_labels = pd.to_numeric(labels.iloc[:, 0], errors="raise")
    unique_labels = set(raw_labels.unique())
    if not unique_labels.issubset({-1, 1}):
        raise ValueError(f"Expected labels -1 and 1; found {sorted(unique_labels)}")
    y = raw_labels.map({-1: 0, 1: 1}).astype("int8").rename("fail")

    features.columns = [f"sensor_{index}" for index in range(features.shape[1])]
    return features, y


def load_timestamps(
    labels_path: str | Path = "data/raw/secom_labels.data",
    expected_rows: int | None = None,
) -> pd.Series:
    """Parse day-first timestamps for chronological robustness work only."""
    labels_file = resolve_path(labels_path)
    labels = pd.read_csv(labels_file, sep=r"\s+", header=None, dtype=str)
    if expected_rows is not None and len(labels) != expected_rows:
        raise ValueError(
            f"Timestamp/feature row counts differ: {len(labels)} != {expected_rows}"
        )
    if labels.shape[1] < 2:
        raise ValueError("Labels file must contain a label and day-first timestamp.")
    timestamp_text = labels.iloc[:, 1:].astype(str).agg(" ".join, axis=1).str.strip()
    timestamps = pd.to_datetime(
        timestamp_text,
        dayfirst=True,
        errors="raise",
    ).rename("timestamp")
    return timestamps


def create_stratified_split_indices(
    y: pd.Series | np.ndarray,
    seed: int = 42,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
) -> dict[str, list[int]]:
    """Create stratified, disjoint row indices for train, validation, and test."""
    fractions = (train_fraction, validation_fraction, test_fraction)
    if not np.isclose(sum(fractions), 1.0) or any(value <= 0 for value in fractions):
        raise ValueError("Split fractions must be positive and sum to 1.")
    row_indices = np.arange(len(y))
    train_indices, remaining_indices = train_test_split(
        row_indices,
        train_size=train_fraction,
        stratify=np.asarray(y),
        random_state=seed,
    )
    validation_share = validation_fraction / (validation_fraction + test_fraction)
    validation_indices, test_indices = train_test_split(
        remaining_indices,
        train_size=validation_share,
        stratify=np.asarray(y)[remaining_indices],
        random_state=seed,
    )
    return {
        "train": train_indices.tolist(),
        "validation": validation_indices.tolist(),
        "test": test_indices.tolist(),
    }


def save_split_indices(
    split_indices: dict[str, list[int]],
    path: str | Path = "results/metrics/split_indices.json",
    *,
    overwrite: bool = False,
) -> Path:
    """Persist split rows once; do not silently change a previously saved split."""
    output_path = resolve_path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Split file already exists; load and reuse it or explicitly overwrite: "
            f"{output_path}"
        )
    with output_path.open("w", encoding="utf-8") as stream:
        json.dump(split_indices, stream, indent=2)
        stream.write("\n")
    return output_path


def load_split_indices(
    path: str | Path = "results/metrics/split_indices.json",
    n_rows: int | None = None,
) -> dict[str, list[int]]:
    """Load and validate previously persisted row indices."""
    with resolve_path(path).open(encoding="utf-8") as stream:
        splits = json.load(stream)
    required = {"train", "validation", "test"}
    if set(splits) != required:
        raise ValueError(f"Split file must contain exactly: {sorted(required)}")
    arrays = {name: np.asarray(indices, dtype=int) for name, indices in splits.items()}
    combined = np.concatenate(list(arrays.values()))
    if len(np.unique(combined)) != len(combined):
        raise ValueError("Saved split indices overlap.")
    if n_rows is not None and (
        len(combined) != n_rows or not np.array_equal(np.sort(combined), np.arange(n_rows))
    ):
        raise ValueError("Saved split indices do not partition the current dataset.")
    return {name: array.tolist() for name, array in arrays.items()}


def print_class_counts(y: pd.Series, splits: dict[str, list[int]]) -> None:
    """Print per-split total, pass, and fail counts."""
    for split_name, indices in splits.items():
        counts = y.iloc[indices].value_counts().reindex([0, 1], fill_value=0)
        print(
            f"{split_name}: total={len(indices)}, pass={counts.loc[0]}, "
            f"fail={counts.loc[1]}"
        )


def make_chronological_split_indices(
    timestamps: pd.Series,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
) -> dict[str, list[int]]:
    """Create a separate time-ordered robustness split; timestamps are not features."""
    if not np.isclose(train_fraction + validation_fraction + test_fraction, 1.0):
        raise ValueError("Split fractions must sum to 1.")
    order = np.argsort(pd.to_datetime(timestamps).to_numpy(), kind="stable")
    train_end = int(len(order) * train_fraction)
    validation_end = train_end + int(len(order) * validation_fraction)
    return {
        "train": order[:train_end].tolist(),
        "validation": order[train_end:validation_end].tolist(),
        "test": order[validation_end:].tolist(),
    }


def prepare_data(config_path: str | Path = "configs/config.yaml") -> None:
    """Load data, create the initial stratified split, persist it, and show counts."""
    config = load_config(config_path)
    paths = config["paths"]
    seeds = config["seeds"]
    split = config["split"]
    features, labels = load_secom(paths["features"], paths["labels"])
    split_path = resolve_path(paths["split_indices"])
    if split_path.exists():
        split_indices = load_split_indices(paths["split_indices"], n_rows=len(labels))
    else:
        split_indices = create_stratified_split_indices(
            labels,
            seed=seeds["default_seed"],
            train_fraction=split["train"],
            validation_fraction=split["validation"],
            test_fraction=split["test"],
        )
        save_split_indices(split_indices, paths["split_indices"])

    timestamps = load_timestamps(paths["labels"], expected_rows=len(features))
    chronological_path = paths.get(
        "chronological_split_indices",
        "results/metrics/chronological_split_indices.json",
    )
    chronological_indices = make_chronological_split_indices(
        timestamps,
        train_fraction=split["train"],
        validation_fraction=split["validation"],
        test_fraction=split["test"],
    )
    chronological_file = resolve_path(chronological_path)
    if chronological_file.exists():
        saved_chronological = load_split_indices(
            chronological_path,
            n_rows=len(labels),
        )
        if saved_chronological != chronological_indices:
            raise ValueError(
                "Saved chronological indices do not match the current timestamp order."
            )
    else:
        save_split_indices(chronological_indices, chronological_path)

    print_class_counts(labels, split_indices)
    print(f"Loaded {len(features)} rows and {features.shape[1]} sensor features.")
    print(f"Saved separate chronological robustness indices to {chronological_path}.")


if __name__ == "__main__":
    prepare_data()
