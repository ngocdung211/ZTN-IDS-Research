"""
Prequential evaluation metrics for imbalanced, temporally autocorrelated
non-stationary security data streams.
"""
from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def compute_stream_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    last_train_label: int,
    rolling_window: int = 500,
) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    """
    Compute comprehensive prequential classification metrics including:
      - Accuracy, Attack Precision/Recall/F1, Macro-F1, FPR
      - Cohen's Kappa and Kappa-Temporal (Zliobaite et al., 2015) vs No-Change baseline
      - Rolling-window accuracy and Macro-F1 trajectories
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    n = len(y_true)

    acc = float(accuracy_score(y_true, y_pred))
    prec_pos = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    rec_pos = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    f1_pos = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
    f1_neg = float(f1_score(y_true, y_pred, pos_label=0, zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    kappa = float(cohen_kappa_score(y_true, y_pred))

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    fpr = float(fp / max(1, fp + tn))

    # Kappa-Temporal (kappa_T) against No-Change (Lag-1) predictor
    y_nochange = np.concatenate([[int(last_train_label)], y_true[:-1]])
    acc_nc = float(np.mean(y_nochange == y_true))
    if abs(1.0 - acc_nc) < 1e-12:
        kappa_t = 0.0
    else:
        kappa_t = float((acc - acc_nc) / (1.0 - acc_nc))

    # Cumulative accuracy curve (subsampled every step)
    correct = (y_true == y_pred).astype(np.float64)
    cum_acc = np.cumsum(correct) / np.arange(1, n + 1)

    # Rolling window accuracy & Macro-F1 (evaluated at stride for efficiency)
    stride = max(1, min(50, rolling_window // 10))
    roll_idx = np.arange(rolling_window, n + 1, stride)
    roll_acc = np.empty(len(roll_idx), dtype=np.float64)
    roll_macro_f1 = np.empty(len(roll_idx), dtype=np.float64)
    roll_pos_f1 = np.empty(len(roll_idx), dtype=np.float64)
    for k, end in enumerate(roll_idx):
        start = end - rolling_window
        yt_w = y_true[start:end]
        yp_w = y_pred[start:end]
        roll_acc[k] = float(np.mean(yt_w == yp_w))
        if len(np.unique(yt_w)) < 2:
            # Window contains a single true class; Macro-F1 over present/predicted labels
            roll_macro_f1[k] = float(f1_score(yt_w, yp_w, average="macro", zero_division=0))
            roll_pos_f1[k] = np.nan
        else:
            roll_macro_f1[k] = float(f1_score(yt_w, yp_w, average="macro", zero_division=0))
            roll_pos_f1[k] = float(f1_score(yt_w, yp_w, pos_label=1, zero_division=0))

    summary = {
        "accuracy": acc,
        "precision_attack": prec_pos,
        "recall_attack": rec_pos,
        "f1_attack": f1_pos,
        "f1_benign": f1_neg,
        "macro_f1": macro_f1,
        "fpr": fpr,
        "cohen_kappa": kappa,
        "nochange_accuracy": acc_nc,
        "kappa_temporal": kappa_t,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "mean_rolling_macro_f1": float(np.nanmean(roll_macro_f1)) if len(roll_macro_f1) else macro_f1,
        "mean_rolling_attack_f1": float(np.nanmean(roll_pos_f1)) if np.any(~np.isnan(roll_pos_f1)) else f1_pos,
    }
    curves = {
        "cum_acc": cum_acc,
        "roll_idx": roll_idx,
        "roll_acc": roll_acc,
        "roll_macro_f1": roll_macro_f1,
        "roll_pos_f1": roll_pos_f1,
    }
    return summary, curves
