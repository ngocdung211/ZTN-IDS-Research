"""
Leakage-free baseline models for CP1:
  - Trivial diagnostics: Majority-Class, No-Change (Lag-1)
  - Static baselines: LightGBM, Static PyTorch MLP
  - Reference ZTN online tree/ensemble learners (River): HT, HAT, EFDT, AMF, LB, ARF, SRP, SH-CASH
  - Online neural baseline: Online PyTorch MLP (prequential test-then-train)
"""
from __future__ import annotations

import copy
import resource
import time
from collections import deque
from typing import Any, Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from river import ensemble, feature_selection, forest, metrics as rmetrics, model_selection, stats, tree
from river.drift import ADWIN
from river.drift.binary import DDM, EDDM

from data_utils import CausalOnlineScaler, StreamDataset


def _rss_mb() -> float:
    """Zero-overhead current process RSS in MB on Linux."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0
    except Exception:
        pass
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def set_all_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_trivial_baselines(ds: StreamDataset) -> Dict[str, Tuple[np.ndarray, Dict[str, float]]]:
    n_test = len(ds.y_test)
    results = {}

    # 1. Majority-Class (from X_train only)
    t0 = time.perf_counter()
    maj_cls = int(np.bincount(ds.y_train).argmax())
    y_pred_maj = np.full(n_test, maj_cls, dtype=int)
    dt = time.perf_counter() - t0
    results["Majority-Class"] = (
        y_pred_maj,
        {"train_time_s": 0.0, "stream_time_s": dt, "ms_per_sample": 1000.0 * dt / n_test, "peak_mem_mb": 0.0},
    )

    # 2. No-Change (Lag-1)
    t0 = time.perf_counter()
    y_pred_nc = np.concatenate([[int(ds.y_train[-1])], ds.y_test[:-1]])
    dt = time.perf_counter() - t0
    results["No-Change (Lag-1)"] = (
        y_pred_nc,
        {"train_time_s": 0.0, "stream_time_s": dt, "ms_per_sample": 1000.0 * dt / n_test, "peak_mem_mb": 0.0},
    )
    return results


def run_static_lightgbm(ds: StreamDataset, seed: int = 42) -> Tuple[np.ndarray, Dict[str, float]]:
    rss0 = _rss_mb()
    t0 = time.perf_counter()
    clf = lgb.LGBMClassifier(random_state=seed, verbose=-1, n_jobs=4)
    clf.fit(ds.X_train, ds.y_train)
    train_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    y_pred = clf.predict(ds.X_test).astype(int)
    stream_s = time.perf_counter() - t1
    rss1 = _rss_mb()

    return y_pred, {
        "train_time_s": train_s,
        "stream_time_s": stream_s,
        "ms_per_sample": 1000.0 * stream_s / len(ds.y_test),
        "peak_mem_mb": max(rss0, rss1),
    }


def _df_to_dicts(df: pd.DataFrame) -> List[Dict[str, float]]:
    cols = list(df.columns)
    vals = df.to_numpy(dtype=np.float64)
    return [{c: float(row[j]) for j, c in enumerate(cols)} for row in vals]


def run_river_online_model(
    model: Any,
    ds: StreamDataset,
    use_causal_autofe: bool = False,
    k_features: int = 15,
    recent_window_size: int = 500,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Strict prequential evaluation for River models:
      1. Warm-start on chronological initial split (X_train, y_train).
      2. For each sample (x_t, y_t) in X_test:
           a. Transform x_t using ONLY current selector (no future info).
           b. Predict y_hat_t BEFORE seeing y_t.
           c. Update model on (x_t, y_t) after label arrives.
           d. (Optional) Update ADWIN/EDDM drift detectors; if confirmed,
              refit SelectKBest on the RECENT causal buffer (fixing the reference
              repo bug that retrained on stale X_train).
    """
    rss0 = _rss_mb()
    X_tr_dicts = _df_to_dicts(ds.X_train)
    X_te_dicts = _df_to_dicts(ds.X_test)
    y_tr = ds.y_train
    y_te = ds.y_test

    selector = None
    if use_causal_autofe:
        k = min(k_features, ds.X_train.shape[1])
        selector = feature_selection.SelectKBest(similarity=stats.PearsonCorr(), k=k)
        adwin = ADWIN()
        eddm = EDDM()
        w_drift = min(1000, max(20, int(0.1 * len(X_tr_dicts))))
        drift_window = deque(maxlen=w_drift)
        recent_buf = deque(maxlen=recent_window_size)

    t0 = time.perf_counter()
    if isinstance(model, model_selection.SuccessiveHalvingClassifier):
        # Warm-start each candidate on X_train BEFORE starting online Successive Halving
        # on X_test, so elimination is never prematurely triggered during benign-only warm-start.
        for cand in model.models:
            for xi, yi in zip(X_tr_dicts, y_tr):
                cand.learn_one(xi, int(yi))
    elif use_causal_autofe:
        for xi, yi in zip(X_tr_dicts, y_tr):
            selector.learn_one(xi, int(yi))
            recent_buf.append((xi, int(yi)))
        for xi, yi in zip(X_tr_dicts, y_tr):
            model.learn_one(selector.transform_one(xi), int(yi))
    else:
        for xi, yi in zip(X_tr_dicts, y_tr):
            model.learn_one(xi, int(yi))
    train_s = time.perf_counter() - t0

    y_pred = np.empty(len(y_te), dtype=int)
    drift_events: List[int] = []
    infer_s = 0.0
    update_s = 0.0

    t_stream0 = time.perf_counter()
    for idx, (xi_raw, yi) in enumerate(zip(X_te_dicts, y_te)):
        yi_int = int(yi)
        xi = selector.transform_one(xi_raw) if use_causal_autofe else xi_raw

        ti0 = time.perf_counter()
        pred = model.predict_one(xi)
        infer_s += time.perf_counter() - ti0
        pred_int = int(pred) if pred is not None else 0
        y_pred[idx] = pred_int

        tu0 = time.perf_counter()
        model.learn_one(xi, yi_int)
        if use_causal_autofe:
            recent_buf.append((xi_raw, yi_int))
            err = int(pred_int != yi_int)
            adwin.update(err)
            eddm.update(err)
            drift_window.append((adwin.drift_detected, eddm.drift_detected))
            if any(a for a, _ in drift_window) and any(e for _, e in drift_window):
                drift_events.append(idx)
                selector = feature_selection.SelectKBest(similarity=stats.PearsonCorr(), k=k)
                for xr, yr in recent_buf:
                    selector.learn_one(xr, yr)
                drift_window.clear()
        update_s += time.perf_counter() - tu0

    stream_s = time.perf_counter() - t_stream0
    rss1 = _rss_mb()

    return y_pred, {
        "train_time_s": train_s,
        "stream_time_s": stream_s,
        "infer_ms_per_sample": 1000.0 * infer_s / len(y_te),
        "update_ms_per_sample": 1000.0 * update_s / len(y_te),
        "ms_per_sample": 1000.0 * stream_s / len(y_te),
        "peak_mem_mb": max(rss0, rss1),
        "drift_count": len(drift_events),
        "drift_events": drift_events,
    }


def make_river_model(name: str, seed: int) -> Any:
    if name == "HT":
        return tree.HoeffdingTreeClassifier()
    if name == "HAT":
        return tree.HoeffdingAdaptiveTreeClassifier(seed=seed)
    if name == "HAT-DDM":
        return tree.HoeffdingAdaptiveTreeClassifier(drift_detector=DDM(), seed=seed)
    if name == "EFDT":
        return tree.ExtremelyFastDecisionTreeClassifier(
            grace_period=200, min_samples_reevaluate=200, max_depth=15
        )
    if name == "AMF":
        return forest.AMFClassifier(n_estimators=3, seed=seed)
    if name == "LB":
        return ensemble.LeveragingBaggingClassifier(
            model=tree.HoeffdingTreeClassifier(), n_models=3, seed=seed
        )
    if name == "ARF-3":
        return forest.ARFClassifier(n_models=3, seed=seed)
    if name == "SRP-3":
        return ensemble.SRPClassifier(n_models=3, seed=seed)
    if name == "SH-CASH (Clean)":
        # Fresh uncontaminated candidate models (fixing reference repo model-reuse bug!)
        candidates = [
            tree.HoeffdingTreeClassifier(),
            tree.HoeffdingAdaptiveTreeClassifier(seed=seed),
            forest.ARFClassifier(n_models=3, seed=seed),
            ensemble.SRPClassifier(n_models=3, seed=seed),
            forest.ARFClassifier(n_models=5, seed=seed + 100),
            ensemble.SRPClassifier(n_models=5, seed=seed + 100),
        ]
        return model_selection.SuccessiveHalvingClassifier(
            models=candidates,
            metric=rmetrics.MacroF1(),
            budget=20000,
            eta=2,
            verbose=False,
        )
    raise ValueError(f"Unknown river model: {name}")


class SimpleMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def run_mlp_baseline(
    ds: StreamDataset,
    online_update: bool = True,
    seed: int = 42,
    hidden_dim: int = 64,
    init_epochs: int = 15,
    init_lr: float = 1e-3,
    online_lr: float = 1e-3,
    update_batch_size: int = 1,
    device_str: str = "cpu",
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Leakage-free PyTorch MLP baseline (both Static and Online Prequential).
    Uses CausalOnlineScaler fitted on X_train; during test stream, transforms x_t
    and predicts BEFORE updating scaler and model with (x_t, y_t).
    """
    set_all_seeds(seed)
    device = torch.device(device_str)
    # Apply signed log1p compression for heavy-tailed network traffic datasets (CICIDS2017)
    use_log = "cicids" in ds.name.lower()
    scaler = CausalOnlineScaler(ds.X_train.shape[1], clip_val=10.0, use_signed_log=use_log)

    rss0 = _rss_mb()
    t0 = time.perf_counter()
    X_tr_np = scaler.fit_batch(ds.X_train.to_numpy(dtype=np.float64))
    y_tr_np = ds.y_train

    model = SimpleMLP(ds.X_train.shape[1], hidden_dim=hidden_dim).to(device)
    # Class weight from initial training split only
    counts = np.bincount(y_tr_np, minlength=2).astype(np.float32)
    weights = counts.sum() / (2.0 * np.maximum(counts, 1.0))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=init_lr)

    X_tr_t = torch.tensor(X_tr_np, dtype=torch.float32, device=device)
    y_tr_t = torch.tensor(y_tr_np, dtype=torch.long, device=device)
    batch_sz = 64
    model.train()
    for _ in range(init_epochs):
        perm = torch.randperm(len(X_tr_t), device=device)
        for s in range(0, len(X_tr_t), batch_sz):
            idx = perm[s : s + batch_sz]
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(X_tr_t[idx]), y_tr_t[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
    train_s = time.perf_counter() - t0

    # Online prequential phase
    online_opt = torch.optim.Adam(model.parameters(), lr=online_lr)
    online_crit = nn.CrossEntropyLoss()  # unweighted or adaptive during streaming
    X_te_raw = ds.X_test.to_numpy(dtype=np.float64)
    y_te = ds.y_test
    y_pred = np.empty(len(y_te), dtype=int)

    infer_s = 0.0
    update_s = 0.0
    buf_x: List[np.ndarray] = []
    buf_y: List[int] = []

    t_stream0 = time.perf_counter()
    for idx in range(len(y_te)):
        x_raw = X_te_raw[idx]
        x_scaled = scaler.transform_one(x_raw)

        ti0 = time.perf_counter()
        model.eval()
        with torch.no_grad():
            xt = torch.from_numpy(x_scaled).unsqueeze(0).to(device)
            logits = model(xt)
            pred = int(torch.argmax(logits, dim=-1).item())
        infer_s += time.perf_counter() - ti0
        y_pred[idx] = pred

        tu0 = time.perf_counter()
        if online_update:
            scaler.update_one(x_raw)
            buf_x.append(x_scaled)
            buf_y.append(int(y_te[idx]))
            if len(buf_x) >= update_batch_size:
                model.train()
                bx = torch.tensor(np.stack(buf_x), dtype=torch.float32, device=device)
                by = torch.tensor(buf_y, dtype=torch.long, device=device)
                online_opt.zero_grad(set_to_none=True)
                loss = online_crit(model(bx), by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                online_opt.step()
                buf_x.clear()
                buf_y.clear()
        update_s += time.perf_counter() - tu0

    stream_s = time.perf_counter() - t_stream0
    rss1 = _rss_mb()

    n_params = sum(p.numel() for p in model.parameters())
    return y_pred, {
        "train_time_s": train_s,
        "stream_time_s": stream_s,
        "infer_ms_per_sample": 1000.0 * infer_s / len(y_te),
        "update_ms_per_sample": 1000.0 * update_s / len(y_te),
        "ms_per_sample": 1000.0 * stream_s / len(y_te),
        "peak_mem_mb": max(rss0, rss1),
        "n_params": n_params,
    }
