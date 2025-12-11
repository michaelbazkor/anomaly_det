"""Utilities for loading the KDD Cup 99 dataset."""

from __future__ import annotations

import gzip
import logging
from pathlib import Path
from typing import Optional

import pandas as pd

from .constants import (
    KDD_FULL_FILENAME,
    KDD_COLUMNS,
    RAW_DATA_DIR,
)

LOGGER = logging.getLogger(__name__)


def load_kdd99(
    path: Optional[Path] = None,
    *,
    columns = KDD_COLUMNS,
    na_values = ("?",),
) -> pd.DataFrame:
    """
    Load the full KDD Cup 99 dataset as a ``pandas.DataFrame``.

    Parameters
    ----------
    path:
        Optional path to the dataset. Defaults to ``data/raw/kddcup.data.gz/kddcup.data``.
    columns:
        Column names for the dataset (defaults to the standard 41 features + label).
    na_values:
        Additional strings to interpret as missing values.

    Returns
    -------
    pandas.DataFrame
        DataFrame containing all 41 features and the raw label.
        
    Raises
    ------
    FileNotFoundError:
        If the dataset file is not found at the expected location.
    """

    dataset_path = path if path else RAW_DATA_DIR / KDD_FULL_FILENAME

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"\n{'='*70}\n"
            f"KDD Cup 99 dataset not found!\n\n"
            f"Expected location:\n"
            f"  {dataset_path}\n\n"
            f"DOWNLOAD INSTRUCTIONS:\n"
            f"1. Visit: https://www.kaggle.com/datasets/sampadab17/network-intrusion-detection\n"
            f"2. Download the dataset (you may need a free Kaggle account)\n"
            f"3. Extract 'kddcup.data.gz' to get 'kddcup.data'\n"
            f"4. Place it in the location above\n"
            f"5. Re-run this cell\n"
            f"{'='*70}\n"
        )

    LOGGER.info("Loading dataset from %s", dataset_path)

    # Try to detect if file is gzipped or plain CSV
    try:
        # First, try as gzipped
        df = pd.read_csv(
            dataset_path,
            names=columns,
            header=None,
            compression="gzip",
            na_values=list(na_values),
            low_memory=False,
        )
    except (gzip.BadGzipFile, OSError):
        # If not gzipped, try as plain CSV
        LOGGER.info("File is not gzipped, trying as plain CSV")
        df = pd.read_csv(
            dataset_path,
            names=columns,
            header=None,
            compression=None,
            na_values=list(na_values),
            low_memory=False,
        )
    
    return df


__all__ = ["load_kdd99"]

