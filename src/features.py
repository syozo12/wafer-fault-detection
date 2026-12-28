"""Training-fold-fitted preprocessing steps for a single imbalanced-learn pipeline."""

from __future__ import annotations

from typing import Any

import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import SelectFromModel, SelectKBest, mutual_info_classif
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.validation import check_is_fitted


class DropHighMissingness(BaseEstimator, TransformerMixin):
    """Drop columns over the configured missingness threshold, fitted per training fold."""

    def __init__(self, threshold: float = 0.50):
        self.threshold = threshold

    def fit(self, X: Any, y: Any = None) -> "DropHighMissingness":
        values = np.asarray(X, dtype=float)
        if values.ndim != 2:
            raise ValueError("Expected a two-dimensional feature matrix.")
        if not 0 <= self.threshold <= 1:
            raise ValueError("Missingness threshold must be between 0 and 1.")
        self.n_features_in_ = values.shape[1]
        self.keep_mask_ = np.mean(np.isnan(values), axis=0) <= self.threshold
        if not self.keep_mask_.any():
            raise ValueError("High-missingness filtering removed every feature.")
        return self

    def transform(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "keep_mask_")
        values = np.asarray(X, dtype=float)
        if values.shape[1] != self.n_features_in_:
            raise ValueError("Input feature count differs from fitted data.")
        return values[:, self.keep_mask_]

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        check_is_fitted(self, "keep_mask_")
        names = (
            np.asarray(input_features, dtype=object)
            if input_features is not None
            else np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)
        )
        return names[self.keep_mask_]


class DropConstantFeatures(BaseEstimator, TransformerMixin):
    """Remove features that are constant after training-fold imputation."""

    def fit(self, X: Any, y: Any = None) -> "DropConstantFeatures":
        values = np.asarray(X, dtype=float)
        if values.ndim != 2:
            raise ValueError("Expected a two-dimensional feature matrix.")
        self.n_features_in_ = values.shape[1]
        self.keep_mask_ = np.nanvar(values, axis=0) > 0
        if not self.keep_mask_.any():
            raise ValueError("Constant-feature removal removed every feature.")
        return self

    def transform(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "keep_mask_")
        values = np.asarray(X, dtype=float)
        if values.shape[1] != self.n_features_in_:
            raise ValueError("Input feature count differs from fitted data.")
        return values[:, self.keep_mask_]

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        check_is_fitted(self, "keep_mask_")
        names = (
            np.asarray(input_features, dtype=object)
            if input_features is not None
            else np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)
        )
        return names[self.keep_mask_]


def make_feature_selector(
    method: str = "none",
    k: int = 50,
    *,
    seed: int = 42,
) -> Any:
    """Build a training-fitted selector: mutual information, L1, RF, or passthrough."""
    if method == "none":
        return "passthrough"
    if method == "mutual_information":
        return SelectKBest(
            score_func=lambda X, y: mutual_info_classif(X, y, random_state=seed),
            k=k,
        )
    if method == "l1":
        return SelectFromModel(
            LogisticRegression(
                alpha=1.0,
                l1_ratio=1.0,
                solver="saga",
                class_weight="balanced",
                random_state=seed,
                max_iter=10000,
            ),
            max_features=k,
            threshold=-np.inf,
        )
    if method == "rf_importance":
        return SelectFromModel(
            RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced",
                random_state=seed,
                n_jobs=-1,
            ),
            max_features=k,
            threshold=-np.inf,
        )
    raise ValueError(f"Unknown feature-selection method: {method}")


def make_smote(
    *,
    enabled: bool = False,
    sampling_strategy: str | float = "auto",
    k_neighbors: int = 5,
    seed: int = 42,
) -> Any:
    """Return SMOTE for the pipeline or passthrough when disabled."""
    if not enabled:
        return "passthrough"
    return SMOTE(
        sampling_strategy=sampling_strategy,
        k_neighbors=k_neighbors,
        random_state=seed,
    )


def make_pipeline(
    estimator: Any,
    *,
    missingness_threshold: float = 0.50,
    imputation: str = "median",
    scaling: str = "standard",
    feature_selection: str = "none",
    n_features: int = 50,
    smote_enabled: bool = False,
    smote_sampling_strategy: str | float = "auto",
    smote_k_neighbors: int = 5,
    seed: int = 42,
) -> Pipeline:
    """Compose every fitted preprocessing/model step into one CV-refitted pipeline."""
    if imputation == "median":
        imputer: Any = SimpleImputer(strategy="median")
    elif imputation == "knn":
        imputer = KNNImputer()
    else:
        raise ValueError(f"Unknown imputation strategy: {imputation}")

    if scaling == "standard":
        scaler: Any = StandardScaler()
    elif scaling == "none":
        scaler = "passthrough"
    else:
        raise ValueError(f"Unknown scaling strategy: {scaling}")

    return Pipeline(
        steps=[
            ("high_missingness", DropHighMissingness(missingness_threshold)),
            ("imputer", imputer),
            ("constant_features", DropConstantFeatures()),
            ("scaler", scaler),
            ("feature_selection", make_feature_selector(feature_selection, n_features, seed=seed)),
            (
                "smote",
                make_smote(
                    enabled=smote_enabled,
                    sampling_strategy=smote_sampling_strategy,
                    k_neighbors=smote_k_neighbors,
                    seed=seed,
                ),
            ),
            ("model", estimator),
        ]
    )


def build_pipeline_from_config(
    estimator: Any,
    config: dict[str, Any],
    *,
    seed: int | None = None,
) -> Pipeline:
    """Build the full pipeline using the repository YAML preprocessing settings."""
    preprocessing = config["preprocessing"]
    sampler = preprocessing["smote"]
    return make_pipeline(
        estimator,
        missingness_threshold=preprocessing["high_missingness_threshold"],
        imputation=preprocessing["imputation"],
        scaling=preprocessing["scaling"],
        feature_selection=preprocessing["feature_selection"]["method"],
        n_features=preprocessing["feature_selection"]["k"],
        smote_enabled=sampler["enabled"],
        smote_sampling_strategy=sampler["sampling_strategy"],
        smote_k_neighbors=sampler["k_neighbors"],
        seed=seed if seed is not None else config["seeds"]["default_seed"],
    )
