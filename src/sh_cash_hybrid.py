"""
Checkpoint 3 Extension — Causal Feature Selection (PCA / SelectKBest) &
Drift-Aware Hybrid SH-CASH (Combining River Tree Ensembles + Streaming Neural Candidates).

Key Design Principles (Zero Data Leakage):
  1. All feature transformations (`PCA`, `SelectKBest-F`, `SelectKBest-MI`) are fit
     STRICTLY on the chronological warm-start split (`X_train`, `y_train`) and applied
     causally to `X_test`.
  2. Every candidate inside `DriftAwareSHCASH` (whether a River tree/forest or a PyTorch
     streaming neural model such as `Online-MLP`, `Online-GRU`, `Adaptive-ExpNet`, or
     `Adaptive-FNN`) exposes the exact same prequential interface:
       - `warm_start(X_tr, y_tr)`
       - `predict_one(x_raw_vec) -> int`
       - `learn_one(x_raw_vec, y_int)`
  3. During streaming, `DriftAwareSHCASH` runs a prequential Successive Halving (SH)
     tournament (`eta=2`, metric=`Macro-F1`) to pick the active model, then monitors
     live 0/1 prediction errors with a causal `ADWIN` drift detector.
  4. Whenever ADWIN signals concept drift (outside a short cooldown), SH-CASH logs the
     drift event, re-opens the candidate pool (keeping the incumbent warm + refreshing
     challengers on the causal recent buffer of past samples), and runs a new Successive
     Halving tournament to re-select the best model for the new regime.
"""
from __future__ import annotations

import copy
import time
from collections import Counter, deque
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from river import drift, ensemble, forest, metrics as rmetrics, tree
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.preprocessing import StandardScaler

from adaptive_fractional_nn import (
    AdaptiveFractionalSecurityNet,
    CausalDriftMonitor,
)
from baselines import _rss_mb, set_all_seeds
from data_utils import CausalOnlineScaler, StreamDataset


# ---------------------------------------------------------------------------
# 1. Strictly Causal Feature Selection / Dimensionality Reduction
# ---------------------------------------------------------------------------

def _signed_log1p(X: np.ndarray) -> np.ndarray:
    return np.sign(X) * np.log1p(np.abs(X))


def apply_causal_feature_transform(
    ds: StreamDataset,
    method: str = "none",
    seed: int = 42,
) -> Tuple[StreamDataset, Dict[str, object]]:
    """
    Apply a strictly leakage-free feature transformation fitted ONLY on (X_train, y_train).

    Supported methods:
      - 'none'       : Keep all original features unchanged.
      - 'pca_95'     : Standardize on X_train (+ signed log1p for CICIDS), then PCA retaining
                       95% of training variance (clamped to >= 2 components).
      - 'pca_16'     : Standardize on X_train (+ signed log1p for CICIDS), then compact PCA
                       with `min(16, n_features)` components.
      - 'selectk_f'  : Top 50% features by ANOVA F-statistic (`f_classif`) fit on X_train.
      - 'selectk_mi' : Top 50% features by Mutual Information (`mutual_info_classif`) fit on X_train.
    """
    n_orig = ds.X_train.shape[1]
    method = method.lower()

    if method == "none":
        return ds, {
            "fe_method": "none",
            "n_features_orig": n_orig,
            "n_features_out": n_orig,
            "explained_var_ratio": 1.0,
        }

    X_tr = ds.X_train.to_numpy(dtype=np.float64, copy=True)
    X_te = ds.X_test.to_numpy(dtype=np.float64, copy=True)
    y_tr = ds.y_train.astype(np.int64)

    # Clean any stray inf/nan
    X_tr = np.nan_to_num(X_tr, nan=0.0, posinf=0.0, neginf=0.0)
    X_te = np.nan_to_num(X_te, nan=0.0, posinf=0.0, neginf=0.0)

    use_log = "cicids" in ds.name.lower()
    explained_var = float("nan")

    if method in ("pca_95", "pca_16"):
        X_tr_in = _signed_log1p(X_tr) if use_log else X_tr
        X_te_in = _signed_log1p(X_te) if use_log else X_te

        scaler = StandardScaler()
        X_tr_s = np.clip(scaler.fit_transform(X_tr_in), -10.0, 10.0)
        X_te_s = np.clip(scaler.transform(X_te_in), -10.0, 10.0)

        if method == "pca_95":
            pca = PCA(n_components=0.95, svd_solver="full", random_state=seed)
            X_tr_out = pca.fit_transform(X_tr_s)
            X_te_out = pca.transform(X_te_s)
            # Ensure at least 2 components even if PC1 captures >95% variance
            if X_tr_out.shape[1] < 2 and n_orig >= 2:
                pca = PCA(n_components=2, svd_solver="full", random_state=seed)
                X_tr_out = pca.fit_transform(X_tr_s)
                X_te_out = pca.transform(X_te_s)
        else:
            k_pca = min(16, n_orig, len(X_tr_s) - 1)
            pca = PCA(n_components=k_pca, svd_solver="full", random_state=seed)
            X_tr_out = pca.fit_transform(X_tr_s)
            X_te_out = pca.transform(X_te_s)

        explained_var = float(np.sum(pca.explained_variance_ratio_))
        out_cols = [f"pc_{i}" for i in range(X_tr_out.shape[1])]

    elif method in ("selectk_f", "selectk_mi"):
        k_keep = max(4, min(n_orig, n_orig // 2))
        if method == "selectk_f":
            # Guard against constant features (zero variance on X_train)
            selector = SelectKBest(score_func=f_classif, k=k_keep)
            selector.fit(X_tr, y_tr)
        else:
            # Subsample X_train if > 4000 rows for fast, reproducible MI estimation
            rng = np.random.RandomState(seed)
            if len(X_tr) > 4000:
                idx_sub = rng.choice(len(X_tr), size=4000, replace=False)
                mi_scores = mutual_info_classif(X_tr[idx_sub], y_tr[idx_sub], random_state=seed)
            else:
                mi_scores = mutual_info_classif(X_tr, y_tr, random_state=seed)
            top_idx = np.argsort(mi_scores)[::-1][:k_keep]
            top_idx = np.sort(top_idx)
            X_tr_out = X_tr[:, top_idx]
            X_te_out = X_te[:, top_idx]
            out_cols = [ds.feature_names[i] for i in top_idx]
            selector = None

        if selector is not None:
            scores = np.nan_to_num(selector.scores_, nan=0.0, posinf=0.0, neginf=0.0)
            top_idx = np.argsort(scores)[::-1][:k_keep]
            top_idx = np.sort(top_idx)
            X_tr_out = X_tr[:, top_idx]
            X_te_out = X_te[:, top_idx]
            out_cols = [ds.feature_names[i] for i in top_idx]
    else:
        raise ValueError(f"Unknown feature transform method: {method}")

    new_ds = StreamDataset(
        name=f"{ds.name}__{method}",
        X_train=pd.DataFrame(X_tr_out, columns=out_cols),
        y_train=ds.y_train.copy(),
        X_test=pd.DataFrame(X_te_out, columns=out_cols),
        y_test=ds.y_test.copy(),
        feature_names=out_cols,
        drift_points_test=list(ds.drift_points_test),
        drift_labels_test=list(ds.drift_labels_test),
        multiclass_test=ds.multiclass_test,
    )
    return new_ds, {
        "fe_method": method,
        "n_features_orig": n_orig,
        "n_features_out": len(out_cols),
        "explained_var_ratio": explained_var,
    }


# ---------------------------------------------------------------------------
# 2. Unified Streaming Candidate Wrappers (River Trees + PyTorch Neural Models)
# ---------------------------------------------------------------------------

class BaseStreamingCandidate:
    """Unified prequential interface for any candidate inside DriftAwareSHCASH."""

    name: str

    def warm_start(self, X_tr: np.ndarray, y_tr: np.ndarray) -> None:
        raise NotImplementedError

    def predict_one(self, x_vec: np.ndarray) -> int:
        raise NotImplementedError

    def learn_one(self, x_vec: np.ndarray, y: int) -> None:
        raise NotImplementedError


class StreamingRiverCandidate(BaseStreamingCandidate):
    """Wraps a River classifier to accept numpy feature vectors."""

    def __init__(self, name: str, factory: Callable[[], object], feat_names: List[str]):
        self.name = name
        self._factory = factory
        self._feat_names = feat_names
        self.model = factory()

    def _to_dict(self, x_vec: np.ndarray) -> Dict[str, float]:
        return {k: float(v) for k, v in zip(self._feat_names, x_vec)}

    def warm_start(self, X_tr: np.ndarray, y_tr: np.ndarray) -> None:
        for xi, yi in zip(X_tr, y_tr):
            self.model.learn_one(self._to_dict(xi), int(yi))

    def predict_one(self, x_vec: np.ndarray) -> int:
        p = self.model.predict_one(self._to_dict(x_vec))
        return int(p) if p is not None else 0

    def learn_one(self, x_vec: np.ndarray, y: int) -> None:
        self.model.learn_one(self._to_dict(x_vec), int(y))

    def fresh_copy(self) -> "StreamingRiverCandidate":
        return StreamingRiverCandidate(self.name, self._factory, self._feat_names)


class StreamingNeuralCandidate(BaseStreamingCandidate):
    """
    Wraps `AdaptiveFractionalSecurityNet` (MLP, GRU, LSTM, Adaptive-ExpNet, Adaptive-FNN)
    for strict step-by-step prequential participation inside `DriftAwareSHCASH`.
    """

    def __init__(
        self,
        name: str,
        in_dim: int,
        variant: str = "adaptive_fnn",
        horizon: int = 8,
        dt: float = 0.5,
        controller_mode: str = "heuristic",
        hidden_dim: int = 64,
        init_epochs: int = 8,
        update_batch_size: int = 1,
        use_signed_log: bool = False,
        seed: int = 42,
    ):
        self.name = name
        self.in_dim = in_dim
        self.variant = variant
        self.horizon = horizon
        self.dt = dt
        self.controller_mode = controller_mode
        self.hidden_dim = hidden_dim
        self.init_epochs = init_epochs
        self.update_batch_size = update_batch_size
        self.use_signed_log = use_signed_log
        self.seed = seed

        self.device = torch.device("cpu")
        self._build()

    def _build(self) -> None:
        set_all_seeds(self.seed)
        self.scaler = CausalOnlineScaler(self.in_dim, clip_val=10.0, use_signed_log=self.use_signed_log)
        self.model = AdaptiveFractionalSecurityNet(
            in_dim=self.in_dim,
            hidden_dim=self.hidden_dim,
            variant=self.variant,
            horizon=self.horizon,
            dt=self.dt,
            controller_mode=self.controller_mode,
        ).to(self.device)
        self.online_opt = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        self.online_crit = nn.CrossEntropyLoss()
        self.monitor = CausalDriftMonitor(adwin_delta=0.002)
        self.live_state = self.model.init_state(1, self.device)
        self.state_at_buf_start = self.model.detach_state(self.live_state)
        self.buf_x: List[np.ndarray] = []
        self.buf_z: List[np.ndarray] = []
        self.buf_y: List[int] = []
        self._last_x_scaled: Optional[np.ndarray] = None
        self._last_z: Optional[np.ndarray] = None
        self._last_probs: Optional[np.ndarray] = None
        self._last_pred: int = 0
        self._cached_logits: Optional[torch.Tensor] = None
        self._cached_next_state = None
        self._step_idx: int = 0

    def warm_start(self, X_tr: np.ndarray, y_tr: np.ndarray) -> None:
        if len(X_tr) == 0:
            return
        X_tr_s = self.scaler.fit_batch(X_tr.astype(np.float64))
        y_tr_i = y_tr.astype(np.int64)

        counts = np.bincount(y_tr_i, minlength=2).astype(np.float32)
        weights = np.clip(counts.sum() / (2.0 * np.maximum(counts, 1.0)), 0.5, 5.0)
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=self.device))
        optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)

        X_tr_t = torch.tensor(X_tr_s, dtype=torch.float32, device=self.device)
        y_tr_t = torch.tensor(y_tr_i, dtype=torch.long, device=self.device)
        n_tr = len(X_tr_t)
        seq_len = min(32, max(4, n_tr))
        z_neutral = torch.tensor([0.05, 0.05, 0.0, 0.0, 0.25], dtype=torch.float32, device=self.device)

        n_win = max(1, n_tr // seq_len)
        usable = n_win * seq_len
        if usable >= seq_len:
            X_win = X_tr_t[:usable].view(n_win, seq_len, -1)
            y_win = y_tr_t[:usable].view(n_win, seq_len)
        else:
            X_win = X_tr_t.unsqueeze(0)
            y_win = y_tr_t.unsqueeze(0)
            n_win = 1

        self.model.train()
        for _ in range(self.init_epochs):
            for s in range(0, n_win, 16):
                bx = X_win[s : s + 16]
                by = y_win[s : s + 16]
                bz = z_neutral.view(1, 1, 5).expand(bx.shape[0], bx.shape[1], 5)
                optimizer.zero_grad(set_to_none=True)
                logits, _, _ = self.model.forward_sequence(bx, bz, state=None)
                loss = criterion(logits.reshape(-1, 2), by.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()

        self.model.eval()
        with torch.no_grad():
            tail_len = min(n_tr, max(self.horizon * 2, 64))
            bx_tail = X_tr_t[-tail_len:].unsqueeze(0)
            bz_tail = z_neutral.view(1, 1, 5).expand(1, tail_len, 5)
            _, live_state, _ = self.model.forward_sequence(bx_tail, bz_tail, state=None)
        self.live_state = self.model.detach_state(live_state)
        self.state_at_buf_start = self.model.detach_state(live_state)
        self.online_opt = torch.optim.Adam(self.model.parameters(), lr=1e-3)

    def predict_one(self, x_vec: np.ndarray) -> int:
        x_scaled = self.scaler.transform_one(x_vec)
        z_cur = self.monitor.get_features()
        xt = torch.from_numpy(x_scaled).unsqueeze(0).to(self.device)
        zt = torch.from_numpy(z_cur).unsqueeze(0).to(self.device)

        if self.update_batch_size == 1:
            # Single-pass prequential step (no Dropout/BatchNorm in network -> identical output,
            # avoids redundant second forward pass during bs=1 online update)
            self.online_opt.zero_grad(set_to_none=True)
            logits, next_state, _ = self.model.forward_step(xt, zt, self.live_state)
            probs = F.softmax(logits.detach(), dim=-1).squeeze(0).cpu().numpy()
            pred = int(np.argmax(probs))
            self._cached_logits = logits
            self._cached_next_state = next_state
        else:
            self.model.eval()
            with torch.no_grad():
                logits, self.live_state, _ = self.model.forward_step(xt, zt, self.live_state)
                probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
                pred = int(np.argmax(probs))
            self._cached_logits = None
            self._cached_next_state = None

        self._last_x_scaled = x_scaled
        self._last_z = z_cur
        self._last_probs = probs
        self._last_pred = pred
        return pred

    def learn_one(self, x_vec: np.ndarray, y: int) -> None:
        if self._last_x_scaled is None:
            self.predict_one(x_vec)

        self.monitor.update(self._step_idx, int(y), self._last_pred, self._last_probs)
        self._step_idx += 1
        self.scaler.update_one(x_vec)

        if self.update_batch_size == 1 and self._cached_logits is not None:
            by = torch.tensor([int(y)], dtype=torch.long, device=self.device)
            loss = self.online_crit(self._cached_logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.online_opt.step()
            self.live_state = self.model.detach_state(self._cached_next_state)
            self._cached_logits = None
            self._cached_next_state = None
            self._last_x_scaled = None
            return

        self.buf_x.append(self._last_x_scaled)
        self.buf_z.append(self._last_z)
        self.buf_y.append(int(y))
        self._last_x_scaled = None

        if len(self.buf_x) >= self.update_batch_size:
            self.model.train()
            bx = torch.tensor(np.stack(self.buf_x), dtype=torch.float32, device=self.device).unsqueeze(0)
            bz = torch.tensor(np.stack(self.buf_z), dtype=torch.float32, device=self.device).unsqueeze(0)
            by = torch.tensor(self.buf_y, dtype=torch.long, device=self.device)

            self.online_opt.zero_grad(set_to_none=True)
            logits_seq, updated_state, _ = self.model.forward_sequence(bx, bz, state=self.state_at_buf_start)
            loss = self.online_crit(logits_seq.squeeze(0), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.online_opt.step()

            self.model.eval()
            self.live_state = self.model.detach_state(updated_state)
            self.state_at_buf_start = self.model.detach_state(updated_state)
            self.buf_x.clear()
            self.buf_z.clear()
            self.buf_y.clear()

    def fresh_copy(self, seed_offset: int = 0) -> "StreamingNeuralCandidate":
        return StreamingNeuralCandidate(
            name=self.name,
            in_dim=self.in_dim,
            variant=self.variant,
            horizon=self.horizon,
            dt=self.dt,
            controller_mode=self.controller_mode,
            hidden_dim=self.hidden_dim,
            init_epochs=min(4, self.init_epochs),  # Fast warm-start on recent buffer
            update_batch_size=self.update_batch_size,
            use_signed_log=self.use_signed_log,
            seed=self.seed + seed_offset,
        )


# ---------------------------------------------------------------------------
# 3. Drift-Aware Successive Halving CASH (SH-CASH)
# ---------------------------------------------------------------------------

def build_shcash_candidates(
    pool_mode: str,
    ds: StreamDataset,
    seed: int = 42,
    neural_bs: int = 1,
) -> List[BaseStreamingCandidate]:
    """
    Build the candidate pool for Drift-Aware SH-CASH:
      - 'trees'  : Reference ZTN tree/ensemble pool (HT, HAT, ARF-3, SRP-3, ARF-5, SRP-5)
      - 'hybrid' : Trees + Streaming Neural pool (ARF-3, SRP-3, HAT, Online-MLP,
                   Online-GRU, Adaptive-ExpNet, Adaptive-FNN)
    """
    feat_names = list(ds.feature_names)
    in_dim = ds.X_train.shape[1]
    use_log = ("cicids" in ds.name.lower()) and ("pca" not in ds.name.lower())

    if pool_mode == "trees":
        return [
            StreamingRiverCandidate("HT", lambda: tree.HoeffdingTreeClassifier(), feat_names),
            StreamingRiverCandidate("HAT", lambda s=seed: tree.HoeffdingAdaptiveTreeClassifier(seed=s), feat_names),
            StreamingRiverCandidate("ARF-3", lambda s=seed: forest.ARFClassifier(n_models=3, seed=s), feat_names),
            StreamingRiverCandidate("SRP-3", lambda s=seed: ensemble.SRPClassifier(n_models=3, seed=s), feat_names),
            StreamingRiverCandidate("ARF-5", lambda s=seed: forest.ARFClassifier(n_models=5, seed=s + 100), feat_names),
            StreamingRiverCandidate("SRP-5", lambda s=seed: ensemble.SRPClassifier(n_models=5, seed=s + 100), feat_names),
        ]

    if pool_mode == "hybrid":
        return [
            StreamingRiverCandidate("ARF-3", lambda s=seed: forest.ARFClassifier(n_models=3, seed=s), feat_names),
            StreamingRiverCandidate("SRP-3", lambda s=seed: ensemble.SRPClassifier(n_models=3, seed=s), feat_names),
            StreamingRiverCandidate("HAT", lambda s=seed: tree.HoeffdingAdaptiveTreeClassifier(seed=s), feat_names),
            StreamingNeuralCandidate(
                "Online-MLP", in_dim=in_dim, variant="mlp", hidden_dim=64,
                init_epochs=8, update_batch_size=neural_bs, use_signed_log=use_log, seed=seed,
            ),
            StreamingNeuralCandidate(
                "Online-GRU", in_dim=in_dim, variant="gru", hidden_dim=64,
                init_epochs=8, update_batch_size=neural_bs, use_signed_log=use_log, seed=seed,
            ),
            StreamingNeuralCandidate(
                "Adaptive-ExpNet", in_dim=in_dim, variant="adaptive_exp", horizon=8, dt=0.5,
                controller_mode="heuristic", hidden_dim=64, init_epochs=8,
                update_batch_size=neural_bs, use_signed_log=use_log, seed=seed,
            ),
            StreamingNeuralCandidate(
                "Adaptive-FNN", in_dim=in_dim, variant="adaptive_fnn", horizon=8, dt=0.5,
                controller_mode="heuristic", hidden_dim=64, init_epochs=8,
                update_batch_size=neural_bs, use_signed_log=use_log, seed=seed,
            ),
        ]

    raise ValueError(f"Unknown SH-CASH pool_mode: {pool_mode}")


def run_drift_aware_shcash(
    ds: StreamDataset,
    pool_mode: str = "hybrid",
    seed: int = 42,
    neural_bs: int = 1,
    rung_samples: int = 150,
    reselect_rung_samples: int = 100,
    adwin_delta: float = 0.002,
    drift_cooldown: int = 250,
    recent_buf_size: int = 200,
    enable_drift_reselection: bool = True,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """
    Execute strictly leakage-free Drift-Aware SH-CASH on `ds`.

    Returns
    -------
    y_pred : np.ndarray
    info   : dict containing timing, `drift_reselection_count`, `drift_reselection_indices`,
             `initial_winner`, `selection_history`, and `model_usage_pct`.
    """
    set_all_seeds(seed)
    rss0 = _rss_mb()

    X_tr = ds.X_train.to_numpy(dtype=np.float64)
    y_tr = ds.y_train.astype(np.int64)
    X_te = ds.X_test.to_numpy(dtype=np.float64)
    y_te = ds.y_test.astype(np.int64)
    n_te = len(y_te)

    # 1. Warm-start all candidates on chronological X_train
    t0 = time.perf_counter()
    base_candidates = build_shcash_candidates(pool_mode, ds, seed=seed, neural_bs=neural_bs)
    for cand in base_candidates:
        cand.warm_start(X_tr, y_tr)
    train_s = time.perf_counter() - t0

    # 2. Prequential stream with initial SH tournament + ADWIN drift-triggered re-selection
    active_cands: List[BaseStreamingCandidate] = list(base_candidates)
    cand_metrics: Dict[str, rmetrics.MacroF1] = {c.name: rmetrics.MacroF1() for c in active_cands}
    in_tournament = True
    cur_rung_target = rung_samples
    rung_steps = 0
    winner: Optional[BaseStreamingCandidate] = None
    initial_winner: Optional[str] = None

    adwin = drift.ADWIN(delta=adwin_delta)
    recent_buf: deque = deque(maxlen=recent_buf_size)
    cooldown_left = 0

    drift_reselection_indices: List[int] = []
    selection_history: List[Tuple[int, str, str]] = []  # (sample_idx, reason, selected_model)
    served_counter: Counter = Counter()

    y_pred = np.empty(n_te, dtype=np.int64)
    infer_s = 0.0
    update_s = 0.0
    reselect_epoch = 0

    t_stream0 = time.perf_counter()
    for idx in range(n_te):
        x_vec = X_te[idx]
        y_true = int(y_te[idx])

        # --- PREDICT (strictly before y_true is used) ---
        ti0 = time.perf_counter()
        if in_tournament:
            # Pick current highest-Macro-F1 active candidate to emit the live prediction
            best_c = max(active_cands, key=lambda c: cand_metrics[c.name].get())
            preds_active: Dict[str, int] = {}
            for c in active_cands:
                preds_active[c.name] = c.predict_one(x_vec)
            pred = preds_active[best_c.name]
            served_counter[best_c.name] += 1
        else:
            pred = winner.predict_one(x_vec)
            served_counter[winner.name] += 1
        infer_s += time.perf_counter() - ti0
        y_pred[idx] = pred

        # --- UPDATE (after y_true arrives) ---
        tu0 = time.perf_counter()
        recent_buf.append((x_vec, y_true))
        err = int(pred != y_true)

        if in_tournament:
            for c in active_cands:
                cand_metrics[c.name].update(y_true, preds_active[c.name])
                c.learn_one(x_vec, y_true)
            rung_steps += 1

            if rung_steps >= cur_rung_target:
                # Halve the active pool (eta = 2), keeping the top half by Macro-F1
                ranked = sorted(active_cands, key=lambda c: cand_metrics[c.name].get(), reverse=True)
                n_keep = max(1, len(ranked) // 2)
                active_cands = ranked[:n_keep]
                rung_steps = 0

                if len(active_cands) == 1:
                    winner = active_cands[0]
                    in_tournament = False
                    adwin = drift.ADWIN(delta=adwin_delta)
                    cooldown_left = drift_cooldown
                    if initial_winner is None:
                        initial_winner = winner.name
                        selection_history.append((idx, "initial_sh", winner.name))
                    else:
                        selection_history.append((idx, f"drift_{reselect_epoch}_winner", winner.name))
        else:
            winner.learn_one(x_vec, y_true)
            if enable_drift_reselection:
                if cooldown_left > 0:
                    cooldown_left -= 1
                else:
                    adwin.update(err)
                    if adwin.drift_detected:
                        reselect_epoch += 1
                        drift_reselection_indices.append(idx)

                        # Re-open SH-CASH pool: keep incumbent warm + warm-start fresh challengers
                        # strictly on the causal recent_buf of past samples!
                        buf_X = np.stack([bx for bx, _ in recent_buf])
                        buf_y = np.array([by for _, by in recent_buf], dtype=np.int64)

                        new_pool: List[BaseStreamingCandidate] = [winner]
                        for tmpl in base_candidates:
                            if tmpl.name == winner.name:
                                continue
                            if isinstance(tmpl, StreamingNeuralCandidate):
                                fresh = tmpl.fresh_copy(seed_offset=reselect_epoch * 17)
                            else:
                                fresh = tmpl.fresh_copy()
                            fresh.warm_start(buf_X, buf_y)
                            new_pool.append(fresh)

                        active_cands = new_pool
                        cand_metrics = {c.name: rmetrics.MacroF1() for c in active_cands}
                        in_tournament = True
                        cur_rung_target = reselect_rung_samples
                        rung_steps = 0
        update_s += time.perf_counter() - tu0

    stream_s = time.perf_counter() - t_stream0
    rss1 = _rss_mb()

    # If stream ended while still inside initial tournament, record current leader
    if initial_winner is None and active_cands:
        best_c = max(active_cands, key=lambda c: cand_metrics[c.name].get())
        initial_winner = best_c.name
        selection_history.append((n_te - 1, "initial_sh_end", best_c.name))

    model_usage_pct = {
        k: round(100.0 * v / max(1, n_te), 2)
        for k, v in served_counter.most_common()
    }

    return y_pred, {
        "train_time_s": train_s,
        "stream_time_s": stream_s,
        "infer_ms_per_sample": 1000.0 * infer_s / max(1, n_te),
        "update_ms_per_sample": 1000.0 * update_s / max(1, n_te),
        "ms_per_sample": 1000.0 * stream_s / max(1, n_te),
        "peak_mem_mb": max(rss0, rss1),
        "drift_reselection_count": len(drift_reselection_indices),
        "drift_reselection_indices": drift_reselection_indices,
        "initial_winner": initial_winner,
        "selection_history": selection_history,
        "model_usage_pct": model_usage_pct,
    }


def run_neural_bs1_fast(
    ds: StreamDataset,
    variant: str = "adaptive_fnn",
    horizon: int = 8,
    dt: float = 0.5,
    controller_mode: str = "heuristic",
    hidden_dim: int = 64,
    init_epochs: int = 10,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """
    Fast single-pass `bs=1` prequential evaluator for `AdaptiveFractionalSecurityNet`
    variants (`mlp`, `gru`, `adaptive_exp`, `adaptive_fnn`).
    Mathematically identical to `run_cp3_streaming_model(..., update_batch_size=1)` while
    eliminating the redundant second forward pass per sample.
    """
    use_log = ("cicids" in ds.name.lower()) and ("pcafeat" not in ds.name.lower())
    cand = StreamingNeuralCandidate(
        name=variant,
        in_dim=ds.X_train.shape[1],
        variant=variant,
        horizon=horizon,
        dt=dt,
        controller_mode=controller_mode,
        hidden_dim=hidden_dim,
        init_epochs=init_epochs,
        update_batch_size=1,
        use_signed_log=use_log,
        seed=seed,
    )

    rss0 = _rss_mb()
    t0 = time.perf_counter()
    cand.warm_start(ds.X_train.to_numpy(dtype=np.float64), ds.y_train.astype(np.int64))
    train_s = time.perf_counter() - t0

    X_te = ds.X_test.to_numpy(dtype=np.float64)
    y_te = ds.y_test.astype(np.int64)
    n_te = len(y_te)
    y_pred = np.empty(n_te, dtype=np.int64)

    infer_s = 0.0
    update_s = 0.0
    t_s0 = time.perf_counter()
    for idx in range(n_te):
        x_vec = X_te[idx]
        ti0 = time.perf_counter()
        pred = cand.predict_one(x_vec)
        infer_s += time.perf_counter() - ti0
        y_pred[idx] = pred

        tu0 = time.perf_counter()
        cand.learn_one(x_vec, int(y_te[idx]))
        update_s += time.perf_counter() - tu0

    stream_s = time.perf_counter() - t_s0
    rss1 = _rss_mb()
    return y_pred, {
        "train_time_s": train_s,
        "stream_time_s": stream_s,
        "infer_ms_per_sample": 1000.0 * infer_s / max(1, n_te),
        "update_ms_per_sample": 1000.0 * update_s / max(1, n_te),
        "ms_per_sample": 1000.0 * stream_s / max(1, n_te),
        "peak_mem_mb": max(rss0, rss1),
        "adwin_drift_count": len(cand.monitor.drift_events),
    }
