"""
Leakage-free data loading, chronological splitting, and causal online preprocessing
for Zero-Touch Network (ZTN) concept drift experiments.

Supported Datasets (all strictly chronological, shuffle=False):
  1. 'cicids2017_0.01km'      : Reference repo 1% k-means subset (28,303 rows x 19 features)
  2. 'oracle_rf_100_0.01'     : Reference repo 1% PLA RF subset (3,789 rows x 200 features)
  3. 'hf_cicids2017_temporal' : HuggingFace lacg030175/CICIDS2017 day-based temporal split
                                (Mon-Thu warm-start -> Friday unseen Bot/DDoS/PortScan,
                                 78 full CICFlowMeter features, configurable chronological stride)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd


@dataclass
class StreamDataset:
    """Container holding a chronologically split streaming dataset."""

    name: str
    X_train: pd.DataFrame
    y_train: np.ndarray
    X_test: pd.DataFrame
    y_test: np.ndarray
    feature_names: List[str]
    drift_points_test: List[int]  # Known or reference drift sample indices inside X_test
    drift_labels_test: List[str] = field(default_factory=list)
    multiclass_test: Optional[np.ndarray] = None  # Named attack labels when available


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_reference_dataset(
    dataset_name: str,
    repo_root: Path = PROJECT_ROOT / "reference_repo" / "Data",
    hf_root: Path = PROJECT_ROOT / "data" / "hf_cicids2017_temporal",
    train_ratio: float = 0.1,
    hf_stride: int = 100,
) -> StreamDataset:
    """
    Load one of the three benchmark datasets without temporal shuffling.

    Parameters
    ----------
    dataset_name : str
        One of {'cicids2017_0.01km', 'oracle_rf_100_0.01', 'hf_cicids2017_temporal'}.
    train_ratio : float
        Used for the two single-CSV reference subsets (default 0.10 = 10% warm-start).
    hf_stride : int
        Uniform chronological thinning stride for the 2.83M-row HuggingFace CICIDS2017
        temporal parquet dataset (e.g., 100 -> 28,280 rows; set to 10 or 1 to scale up).
    """
    if dataset_name == "hf_cicids2017_temporal":
        # Full Mon-Fri chronological stream cut at the midpoint of Tuesday (row 750,000):
        #   - Warm-start (train): Monday + First Half of Tuesday (Benign + FTP/SSH-Patator)
        #   - Online stream (test): Second Half of Tuesday -> Wed -> Thu -> Fri
        #     (unseen DoS, Web Attacks, Infiltration, Bot, DDoS, PortScan)
        df_mon_thu = pd.read_parquet(hf_root / "train.parquet")
        df_fri = pd.read_parquet(hf_root / "test.parquet")
        df_full = pd.concat([df_mon_thu, df_fri], ignore_index=True)

        # Midpoint of Tuesday in the raw 2.83M-row Mon-Fri sequence
        tue_mid_raw = 750_000
        df_tr = df_full.iloc[:tue_mid_raw:hf_stride].reset_index(drop=True)
        df_te = df_full.iloc[tue_mid_raw::hf_stride].reset_index(drop=True)

        feat_cols = [c for c in df_tr.columns if c not in ("Label", "label")]
        X_train = df_tr[feat_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        y_train = df_tr["label"].astype(int).to_numpy()
        X_test = df_te[feat_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        y_test = df_te["label"].astype(int).to_numpy()
        multi_test = df_te["Label"].astype(str).to_numpy()

        # Identify exact first occurrence index of each major unseen attack campaign
        drift_pts: List[int] = []
        drift_names: List[str] = []
        campaign_prefixes = [
            ("DoS slowloris", "DoS-Slow"),
            ("DoS Hulk", "DoS-Hulk"),
            ("DoS GoldenEye", "GoldenEye"),
            ("Web Attack", "WebAtk"),
            ("Bot", "Bot"),
            ("DDoS", "DDoS"),
            ("PortScan", "PortScan"),
        ]
        for prefix, short_lbl in campaign_prefixes:
            hits = np.where(np.char.startswith(multi_test.astype(str), prefix))[0]
            if len(hits) > 0:
                drift_pts.append(int(hits[0]))
                drift_names.append(short_lbl)

        return StreamDataset(
            name=f"{dataset_name}_tue_mid_s{hf_stride}",
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            feature_names=feat_cols,
            drift_points_test=drift_pts,
            drift_labels_test=drift_names,
            multiclass_test=multi_test,
        )

    if dataset_name == "cicids2017_0.01km":
        path = repo_root / "cicids2017_0.01km.csv"
        label_col = "Labelb"
        drift_pts = [9900, 12600, 14200, 15800, 18800, 21600]
        drift_names = [f"Drift {k}" for k in range(1, 7)]
    elif dataset_name == "oracle_rf_100_0.01":
        path = repo_root / "oracle_rf_100_0.01.csv"
        label_col = "Label"
        drift_pts = [840, 1930, 2675]
        drift_names = ["Rogue #6", "Rogue #10", "Rogue #14"]
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    df = pd.read_csv(path)
    y = df[label_col].astype(int).to_numpy()
    X = df.drop(columns=[label_col]).copy()
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # Chronological split: first 10% warm-start, remaining 90% prequential stream
    split_idx = int(train_ratio * len(df))

    return StreamDataset(
        name=dataset_name,
        X_train=X.iloc[:split_idx].reset_index(drop=True),
        y_train=y[:split_idx],
        X_test=X.iloc[split_idx:].reset_index(drop=True),
        y_test=y[split_idx:],
        feature_names=list(X.columns),
        drift_points_test=drift_pts,
        drift_labels_test=drift_names,
    )


class CausalOnlineScaler:
    """
    Leakage-free Welford online feature standardizer.

    Important rule for prequential evaluation:
      1. Call `transform_one(x_t)` BEFORE predicting y_hat_t (uses ONLY stats from 0..t-1).
      2. Call `update_one(x_t)` AFTER predicting y_hat_t so future information never leaks.
    """

    def __init__(self, dim: int, clip_val: float = 10.0, use_signed_log: bool = False):
        self.dim = dim
        self.clip_val = clip_val
        self.use_signed_log = use_signed_log
        self.n = 0
        self.mean = np.zeros(dim, dtype=np.float64)
        self.m2 = np.zeros(dim, dtype=np.float64)

    def _preprocess(self, x: np.ndarray) -> np.ndarray:
        """Apply optional signed log1p to compress heavy-tailed network flow magnitudes."""
        x = np.asarray(x, dtype=np.float64)
        if self.use_signed_log:
            return np.sign(x) * np.log1p(np.abs(x))
        return x

    def fit_batch(self, X: np.ndarray) -> np.ndarray:
        """Initialize running statistics strictly on the warm-start training split."""
        Xp = self._preprocess(X)
        for row in Xp:
            self._update_raw(row)
        return self._scale_raw(Xp)

    def _update_raw(self, row: np.ndarray) -> None:
        """Welford single-pass update for mean and sum-of-squares (M2)."""
        self.n += 1
        delta = row - self.mean
        self.mean += delta / self.n
        delta2 = row - self.mean
        self.m2 += delta * delta2

    def _scale_raw(self, x: np.ndarray) -> np.ndarray:
        """Standardize using current running mean/std and clip extreme outliers."""
        if self.n < 2:
            return np.clip(x - self.mean, -self.clip_val, self.clip_val).astype(np.float32)
        var = self.m2 / max(1, self.n - 1)
        std = np.sqrt(np.maximum(var, 1e-8))
        z = (x - self.mean) / std
        return np.clip(z, -self.clip_val, self.clip_val).astype(np.float32)

    def transform_one(self, x: np.ndarray) -> np.ndarray:
        """Transform a single arriving sample strictly before prediction."""
        return self._scale_raw(self._preprocess(x))

    def update_one(self, x: np.ndarray) -> None:
        """Incorporate sample x into running statistics strictly after prediction."""
        self._update_raw(self._preprocess(x))
