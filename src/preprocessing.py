"""Data cleaning, label engineering, and preprocessing utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .constants import (
    ATTACK_TYPE_COLUMN,
    BINARY_LABEL_COLUMN,
    CATEGORICAL_FEATURES,
    LABEL_COLUMN,
    NUMERIC_FEATURES,
)


def _normalize_label(value: str) -> str:
    """Normalize raw labels by removing trailing periods and lower-casing."""

    if isinstance(value, str):
        return value.strip().strip(".").lower()
    return str(value).strip().strip(".").lower()


def clean_kdd_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy of the raw KDD dataframe."""

    cleaned = df.copy()

    for column in NUMERIC_FEATURES:
        if column in cleaned.columns:
            cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    numeric_subset = [c for c in NUMERIC_FEATURES if c in cleaned.columns]
    if numeric_subset:
        cleaned[numeric_subset] = cleaned[numeric_subset].fillna(0)

    for column in CATEGORICAL_FEATURES:
        if column in cleaned.columns:
            cleaned[column] = cleaned[column].astype("category")

    if LABEL_COLUMN in cleaned.columns:
        cleaned[LABEL_COLUMN] = cleaned[LABEL_COLUMN].astype(str)

    return cleaned


def add_binary_attack_label(
    df: pd.DataFrame,
    *,
    label_column: str = LABEL_COLUMN,
    attack_type_column: str = ATTACK_TYPE_COLUMN,
    binary_column: str = BINARY_LABEL_COLUMN,
) -> pd.DataFrame:
    """Add normalized attack type and binary label columns to the dataframe."""

    augmented = df.copy()
    augmented[attack_type_column] = augmented[label_column].map(_normalize_label)
    augmented[binary_column] = (
        augmented[attack_type_column].ne("normal").astype(int)
    )
    return augmented


def build_preprocessing_pipeline(
    categorical_features: Optional[Sequence[str]] = None,
    numeric_features: Optional[Sequence[str]] = None,
) -> ColumnTransformer:
    """Create the ColumnTransformer used across all models."""

    categorical = (
        list(categorical_features) if categorical_features else CATEGORICAL_FEATURES
    )
    numeric = list(numeric_features) if numeric_features else NUMERIC_FEATURES

    categorical_transformer = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False,
    )
    numeric_transformer = StandardScaler()

    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", categorical_transformer, categorical),
            ("numeric", numeric_transformer, numeric),
        ],
        remainder="drop",
    )

    return preprocessor


def _feature_names_from_preprocessor(preprocessor: ColumnTransformer) -> List[str]:
    """Extract output feature names from a fitted ColumnTransformer."""

    try:
        return list(preprocessor.get_feature_names_out())
    except AttributeError:
        feature_names: List[str] = []
        for name, transformer, columns in preprocessor.transformers_:
            if name == "remainder" or transformer == "drop":
                continue
            if hasattr(transformer, "get_feature_names_out"):
                names = transformer.get_feature_names_out(columns)  # type: ignore[arg-type]
            else:
                names = columns
            feature_names.extend(names)
        return feature_names


@dataclass
class DatasetSplits:
    """Container for train/validation/test splits and the fitted preprocessor."""

    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series
    preprocessor: ColumnTransformer
    feature_names: Sequence[str]


def prepare_train_val_test(
    df: pd.DataFrame,
    *,
    binary: bool = True,
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: int = 42,
    stratify: bool = True,
    categorical_features: Optional[Sequence[str]] = None,
    numeric_features: Optional[Sequence[str]] = None,
    drop_duplicates: bool = False,
    samples_per_group: Optional[int] = None,
) -> DatasetSplits:
    """
    Build train/validation/test splits with a fitted preprocessing pipeline.

    Parameters
    ----------
    df:
        Cleaned dataframe containing all features and labels.
    binary:
        Whether to create/return the binary attack label. If False, the raw label is used.
    test_size:
        Fraction of the dataset reserved for the test split.
    val_size:
        Fraction of the *entire* dataset reserved for validation.
    random_state:
        Random seed for reproducible splits.
    stratify:
        Whether to perform stratified splitting on the selected target column.
    categorical_features / numeric_features:
        Explicit feature lists if different from the defaults.
    drop_duplicates:
        If True, remove exact duplicate rows before splitting.
    samples_per_group:
        If set, sample up to this many records per unique (categorical + label)
        combination. This prevents train/test contamination while retaining
        enough samples for robust model training. Recommended values:
        - 1: Most aggressive (smallest dataset, ~600 rows)
        - 10-50: Balanced (good for preventing leakage while keeping patterns)
        - 100+: More data but higher risk of near-duplicate leakage

    Returns
    -------
    DatasetSplits
        Object containing transformed arrays, targets, and the fitted ColumnTransformer.
    """
    import warnings

    if not 0 < test_size < 1:
        raise ValueError("test_size must be in (0, 1)")
    if not 0 <= val_size < 1:
        raise ValueError("val_size must be in [0, 1)")
    if test_size + val_size >= 1:
        raise ValueError("test_size + val_size must be less than 1")

    working_df = clean_kdd_dataframe(df)
    original_len = len(working_df)

    if drop_duplicates:
        working_df = working_df.drop_duplicates()
        removed = original_len - len(working_df)
        if removed > 0:
            warnings.warn(
                f"Removed {removed:,} exact duplicate rows ({removed/original_len*100:.1f}% of data). "
                f"Remaining: {len(working_df):,} rows."
            )

    if samples_per_group is not None and samples_per_group > 0:
        # Sample N records per unique (categorical + label) combination
        # This prevents train/test contamination while keeping enough diversity
        dedup_cols = CATEGORICAL_FEATURES + [LABEL_COLUMN]
        before_sample = len(working_df)
        
        rng = np.random.default_rng(random_state)
        
        def sample_group(group):
            if len(group) <= samples_per_group:
                return group
            indices = rng.choice(len(group), size=samples_per_group, replace=False)
            return group.iloc[indices]
        
        working_df = working_df.groupby(dedup_cols, observed=True).apply(
            sample_group, include_groups=False
        ).reset_index(drop=True)
        
        # Restore the groupby columns that were used as index
        # Actually, with include_groups=False and reset_index, we need to rejoin
        # Let's use a different approach
        working_df = clean_kdd_dataframe(df)
        if drop_duplicates:
            working_df = working_df.drop_duplicates()
        
        sampled_dfs = []
        for _, group in working_df.groupby(dedup_cols, observed=True):
            if len(group) <= samples_per_group:
                sampled_dfs.append(group)
            else:
                indices = rng.choice(len(group), size=samples_per_group, replace=False)
                sampled_dfs.append(group.iloc[indices])
        
        working_df = pd.concat(sampled_dfs, ignore_index=True)
        removed_sample = before_sample - len(working_df)
        
        n_groups = len(sampled_dfs)
        warnings.warn(
            f"Sampled {samples_per_group} records per group: {len(working_df):,} rows "
            f"from {n_groups:,} unique (categorical+label) groups. "
            f"Removed {removed_sample:,} rows ({removed_sample/original_len*100:.1f}% of original)."
        )

    target_column = LABEL_COLUMN
    if binary:
        working_df = add_binary_attack_label(working_df)
        target_column = BINARY_LABEL_COLUMN

    drop_columns = {target_column}
    if LABEL_COLUMN in working_df.columns and LABEL_COLUMN != target_column:
        drop_columns.add(LABEL_COLUMN)
    if ATTACK_TYPE_COLUMN in working_df.columns and ATTACK_TYPE_COLUMN != target_column:
        drop_columns.add(ATTACK_TYPE_COLUMN)

    features = working_df.drop(columns=list(drop_columns), errors="ignore")
    target = working_df[target_column]

    stratify_vec = target if stratify else None

    # Split: train vs (val + test)
    # train_size = 1 - test_size - val_size
    temp_size = test_size + val_size
    X_train, X_temp, y_train, y_temp = train_test_split(
        features,
        target,
        test_size=temp_size,
        random_state=random_state,
        stratify=stratify_vec,
    )

    # Split temp into val and test
    # test gets test_size/(test_size + val_size) of temp
    if val_size > 0:
        test_fraction_of_temp = test_size / temp_size
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp,
            y_temp,
            test_size=test_fraction_of_temp,
            random_state=random_state,
            stratify=y_temp if stratify else None,
        )
    else:
        # No validation set requested, all of temp goes to test
        X_val = np.empty((0, features.shape[1]))
        y_val = pd.Series(dtype=target.dtype)
        X_test, y_test = X_temp, y_temp

    preprocessor = build_preprocessing_pipeline(
        categorical_features=categorical_features,
        numeric_features=numeric_features,
    )
    preprocessor.fit(X_train)

    X_train_transformed = preprocessor.transform(X_train)
    X_val_transformed = preprocessor.transform(X_val)
    X_test_transformed = preprocessor.transform(X_test)

    feature_names = _feature_names_from_preprocessor(preprocessor)

    return DatasetSplits(
        X_train=X_train_transformed,
        X_val=X_val_transformed,
        X_test=X_test_transformed,
        y_train=y_train.reset_index(drop=True),
        y_val=y_val.reset_index(drop=True),
        y_test=y_test.reset_index(drop=True),
        preprocessor=preprocessor,
        feature_names=feature_names,
    )


__all__ = [
    "DatasetSplits",
    "clean_kdd_dataframe",
    "add_binary_attack_label",
    "build_preprocessing_pipeline",
    "prepare_train_val_test",
]

