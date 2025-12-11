"""Project-wide constants for the KDD Cup 99 anomaly detection workflow."""

from __future__ import annotations

from pathlib import Path
from typing import List

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

# ---------------------------------------------------------------------------
# Dataset metadata
# ---------------------------------------------------------------------------

# Dataset filename
KDD_FULL_FILENAME = "kddcup.data.gz/kddcup.data"
KDD_10_PERCENT_FILENAME = "kddcup.data_10_percent.gz"

LABEL_COLUMN = "label"
BINARY_LABEL_COLUMN = "is_attack"
ATTACK_TYPE_COLUMN = "attack_type"

CATEGORICAL_FEATURES: List[str] = ["protocol_type", "service", "flag"]

KDD_COLUMNS: List[str] = [
    "duration",
    "protocol_type",
    "service",
    "flag",
    "src_bytes",
    "dst_bytes",
    "land",
    "wrong_fragment",
    "urgent",
    "hot",
    "num_failed_logins",
    "logged_in",
    "num_compromised",
    "root_shell",
    "su_attempted",
    "num_root",
    "num_file_creations",
    "num_shells",
    "num_access_files",
    "num_outbound_cmds",
    "is_host_login",
    "is_guest_login",
    "count",
    "srv_count",
    "serror_rate",
    "srv_serror_rate",
    "rerror_rate",
    "srv_rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "srv_diff_host_rate",
    "dst_host_count",
    "dst_host_srv_count",
    "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate",
    "dst_host_srv_serror_rate",
    "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
    LABEL_COLUMN,
]

NUMERIC_FEATURES: List[str] = [
    column
    for column in KDD_COLUMNS
    if column not in CATEGORICAL_FEATURES + [LABEL_COLUMN]
]

__all__ = [
    "PROJECT_ROOT",
    "DATA_DIR",
    "RAW_DATA_DIR",
    "PROCESSED_DATA_DIR",
    "MODELS_DIR",
    "KDD_FULL_FILENAME",
    "KDD_10_PERCENT_FILENAME",
    "KDD_COLUMNS",
    "CATEGORICAL_FEATURES",
    "NUMERIC_FEATURES",
    "LABEL_COLUMN",
    "BINARY_LABEL_COLUMN",
    "ATTACK_TYPE_COLUMN",
]

