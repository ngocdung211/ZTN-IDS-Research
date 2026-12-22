"""
Unified strictly causal streaming candidate wrappers, standalone evaluator,
Drift-Aware SH-CASH engine (incremental across Parquet chunks), and causal
rolling-Macro-F1 Weighted Voting ensemble.

Binary Macro-F1 convention (prespecified and used everywhere in this module):
  For each class c in {0, 1}:
      F1_c = 2 * TP_c / (2 * TP_c + FP_c + FN_c)  if (2 * TP_c + FP_c + FN_c) > 0  else 0.0
  Macro-F1 = 0.5 * (F1_0 + F1_1)
This matches `sklearn.metrics.f1_score(..., average='macro', zero_division=0)` when
both labels {0, 1} are considered, and cleanly defines absent classes as 0.0.
"""
from __future__ import annotations

import math
import time
from collections import Counter, deque
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from river import drift, ensemble, forest, tree

from adaptive_fractional_nn import AdaptiveFractionalSecurityNet, CausalDriftMonitor
from baselines import _rss_mb, set_all_seeds
from cp3_system_upgrades import CausalBalancedFocalLoss, FastFNNMirror
from data_utils import CausalOnlineScaler, StreamDataset
from fast_lstm_mirror import FastLSTMMirror, selective_should_update


# ---------------------------------------------------------------------------
# Prespecified Binary Macro-F1 Helpers
# ---------------------------------------------------------------------------

def binary_macro_f1_from_counts(tp: int, fp: int, tn: int, fn: int) -> float:
    """Binary Macro-F1 in [0, 1] from binary confusion counts; absent class -> 0.0."""
    d1 = 2 * tp + fp + fn
    d0 = 2 * tn + fn + fp
    f1_1 = (2.0 * tp / d1) if d1 > 0 else 0.0
    f1_0 = (2.0 * tn / d0) if d0 > 0 else 0.0
    return 0.5 * (f1_1 + f1_0)


class O1BinaryMacroF1:
    """O(1) incremental binary Macro-F1 matching `binary_macro_f1_from_counts`."""

    def __init__(self) -> None:
        self.tp = 0
        self.fp = 0
        self.tn = 0
        self.fn = 0

    def update(self, y_true: int, y_pred: int) -> None:
        if y_true == 1:
            if y_pred == 1:
                self.tp += 1
            else:
                self.fn += 1
        else:
            if y_pred == 1:
                self.fp += 1
            else:
                self.tn += 1

    def get(self) -> float:
        return binary_macro_f1_from_counts(self.tp, self.fp, self.tn, self.fn)


class RollingBinaryMacroF1:
    """Causal rolling-window binary Macro-F1 over the last `window` labeled pairs."""

    def __init__(self, window: int = 256) -> None:
        self.window = int(window)
        self.buf: deque = deque(maxlen=self.window)
        self.tp = 0
        self.fp = 0
        self.tn = 0
        self.fn = 0

    def _inc(self, y: int, p: int, delta: int) -> None:
        if y == 1:
            if p == 1:
                self.tp += delta
            else:
                self.fn += delta
        else:
            if p == 1:
                self.fp += delta
            else:
                self.tn += delta

    def update(self, y_true: int, y_pred: int) -> None:
        if len(self.buf) == self.window:
            yo, po = self.buf[0]
            self._inc(yo, po, -1)
        self.buf.append((int(y_true), int(y_pred)))
        self._inc(int(y_true), int(y_pred), 1)

    def __len__(self) -> int:
        return len(self.buf)

    def get(self) -> float:
        return binary_macro_f1_from_counts(self.tp, self.fp, self.tn, self.fn)


def compute_cumulative_macro_f1_vec(
    y_true: np.ndarray, y_pred: np.ndarray, eval_indices: np.ndarray
) -> np.ndarray:
    """Vectorized cumulative binary Macro-F1 (%) at `eval_indices`."""
    tp = np.cumsum((y_true == 1) & (y_pred == 1))
    fp = np.cumsum((y_true == 0) & (y_pred == 1))
    fn = np.cumsum((y_true == 1) & (y_pred == 0))
    tn = np.cumsum((y_true == 0) & (y_pred == 0))

    d1 = 2.0 * tp[eval_indices] + fp[eval_indices] + fn[eval_indices]
    d0 = 2.0 * tn[eval_indices] + fn[eval_indices] + fp[eval_indices]
    f1_1 = np.where(d1 > 0, 2.0 * tp[eval_indices] / np.maximum(d1, 1.0), 0.0)
    f1_0 = np.where(d0 > 0, 2.0 * tn[eval_indices] / np.maximum(d0, 1.0), 0.0)
    return 50.0 * (f1_1 + f1_0)


def compute_rolling_macro_f1_trace(
    y_true: np.ndarray, y_pred: np.ndarray, window: int = 256, max_points: int = 300
) -> Tuple[np.ndarray, np.ndarray]:
    """Subsampled rolling-window binary Macro-F1 (%) trajectory for plotting."""
    n = len(y_true)
    if n == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float64)
    stride = max(1, n // max_points)
    tracker = RollingBinaryMacroF1(window=window)
    xs: List[int] = []
    ys: List[float] = []
    for i in range(n):
        tracker.update(int(y_true[i]), int(y_pred[i]))
        if (i + 1) % stride == 0 or i == n - 1:
            xs.append(i)
            ys.append(100.0 * tracker.get())
    return np.asarray(xs, dtype=np.int64), np.asarray(ys, dtype=np.float64)


# ---------------------------------------------------------------------------
# Unified Candidate Interface
# ---------------------------------------------------------------------------

class BaseMatchedCandidate:
    name: str
    is_neural: bool

    def __init__(self, name: str, is_neural: bool) -> None:
        self.name = name
        self.is_neural = is_neural
        self.predict_calls = 0
        self.opt_steps = 0
        self.tree_updates = 0
        self.last_updated = False
        self.last_conf = 1.0

    def reset_work_counters(self) -> None:
        self.predict_calls = 0
        self.opt_steps = 0
        self.tree_updates = 0

    def warm_start(self, X_tr: np.ndarray, y_tr: np.ndarray, record_loss: bool = False) -> Optional[np.ndarray]:
        raise NotImplementedError

    def predict_proba_one(self, x_vec: np.ndarray) -> Tuple[int, float]:
        """Return `(pred_class, p_pos)` strictly before observing label `y_t`."""
        raise NotImplementedError

    def learn_one(self, x_vec: np.ndarray, y_int: int) -> bool:
        """Observe `y_t`, update monitor/scaler/model. Returns True if an optimizer/tree update ran."""
        raise NotImplementedError

    def fresh_copy(self, seed_offset: int = 0) -> "BaseMatchedCandidate":
        raise NotImplementedError


class RiverTreeCandidate(BaseMatchedCandidate):
    """Wraps a River tree/ensemble classifier with identical dict conversion."""

    def __init__(self, name: str, factory: Callable[[], object], feat_names: List[str]):
        super().__init__(name=name, is_neural=False)
        self._factory = factory
        self._feat_names = feat_names
        self.model = factory()

    def _to_dict(self, x_vec: np.ndarray) -> Dict[str, float]:
        return {k: float(v) for k, v in zip(self._feat_names, x_vec)}

    def warm_start(self, X_tr: np.ndarray, y_tr: np.ndarray, record_loss: bool = False) -> Optional[np.ndarray]:
        for xi, yi in zip(X_tr, y_tr):
            self.model.learn_one(self._to_dict(xi), int(yi))
        return None

    def predict_proba_one(self, x_vec: np.ndarray) -> Tuple[int, float]:
        self.predict_calls += 1
        xd = self._to_dict(x_vec)
        proba = self.model.predict_proba_one(xd)
        if proba:
            p0 = float(proba.get(0, 0.0))
            p1 = float(proba.get(1, 0.0))
            s = p0 + p1
            if s > 0.0:
                p0 /= s
                p1 /= s
            else:
                p0, p1 = 0.5, 0.5
        else:
            p0, p1 = 0.5, 0.5
        pred = 1 if p1 >= p0 else 0
        self.last_conf = max(p0, p1)
        return pred, p1

    def learn_one(self, x_vec: np.ndarray, y_int: int) -> bool:
        self.model.learn_one(self._to_dict(x_vec), int(y_int))
        self.tree_updates += 1
        self.last_updated = True
        return True

    def fresh_copy(self, seed_offset: int = 0) -> "RiverTreeCandidate":
        return RiverTreeCandidate(self.name, self._factory, self._feat_names)


class MatchedNeuralCandidate(BaseMatchedCandidate):
    """
    Unified PyTorch / NumPy-mirror neural candidate sharing identical preprocessing,
    warm-start, optimizer (Adam lr=1e-3, grad clip 1.0), causal monitor order, and
    optional selective update / CausalBalancedFocalLoss.
    """

    def __init__(
        self,
        name: str,
        in_dim: int,
        variant: str,
        use_signed_log: bool,
        hidden_dim: int = 64,
        horizon: int = 8,
        dt: float = 0.5,
        controller_mode: str = "heuristic",
        init_epochs: int = 10,
        use_mirror: bool = False,
        selective: bool = False,
        conf_threshold: float = 0.80,
        adwin_trace_threshold: float = 0.30,
        use_focal: bool = False,
        seed: int = 42,
    ):
        super().__init__(name=name, is_neural=True)
        self.in_dim = int(in_dim)
        self.variant = variant.lower()
        self.use_signed_log = bool(use_signed_log)
        self.hidden_dim = int(hidden_dim)
        self.horizon = int(horizon)
        self.dt = float(dt)
        self.controller_mode = controller_mode
        self.init_epochs = int(init_epochs)
        self.use_mirror = bool(use_mirror)
        self.selective = bool(selective)
        self.conf_threshold = float(conf_threshold)
        self.adwin_trace_threshold = float(adwin_trace_threshold)
        self.use_focal = bool(use_focal)
        self.seed = int(seed)

        if self.use_mirror and self.variant not in ("lstm", "adaptive_fnn"):
            raise ValueError(f"NumPy mirror only supported for lstm/adaptive_fnn, got {self.variant}")

        set_all_seeds(self.seed)
        self.scaler = CausalOnlineScaler(self.in_dim, clip_val=10.0, use_signed_log=self.use_signed_log)
        self.model = AdaptiveFractionalSecurityNet(
            in_dim=self.in_dim,
            hidden_dim=self.hidden_dim,
            variant=self.variant,
            horizon=self.horizon,
            dt=self.dt,
            controller_mode=self.controller_mode,
        )
        self.online_opt = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        self.plain_crit = nn.CrossEntropyLoss()
        self.focal_crit: Optional[CausalBalancedFocalLoss] = None
        self.monitor = CausalDriftMonitor(adwin_delta=0.002)

        self.mirror_lstm: Optional[FastLSTMMirror] = None
        self.mirror_fnn: Optional[FastFNNMirror] = None

        # State holders
        self.pt_state = self.model.init_state(1, torch.device("cpu"))
        self.h_np: Optional[np.ndarray] = None
        self.c_np: Optional[np.ndarray] = None
        self.h_buf_np: Optional[np.ndarray] = None

        # Saved pre-flow context for strict single-pass / recomputed update
        self._step_idx = 0
        self._last_x_s: Optional[np.ndarray] = None
        self._last_z: Optional[np.ndarray] = None
        self._last_probs: Optional[np.ndarray] = None
        self._last_pred = 0
        self._pre_state_h: Optional[np.ndarray] = None
        self._pre_state_c: Optional[np.ndarray] = None
        self._pre_h_buf: Optional[np.ndarray] = None
        self._next_h: Optional[np.ndarray] = None
        self._next_c: Optional[np.ndarray] = None
        self._next_h_buf: Optional[np.ndarray] = None
        self._cached_logits: Optional[torch.Tensor] = None
        self._cached_next_state = None
        self._z_dummy = torch.zeros(1, 5, dtype=torch.float32)
        self._yt_buf = torch.empty(1, dtype=torch.long)

    def warm_start(self, X_tr: np.ndarray, y_tr: np.ndarray, record_loss: bool = False) -> Optional[np.ndarray]:
        if len(X_tr) == 0:
            self.focal_crit = CausalBalancedFocalLoss(init_pos_rate=0.2, beta=0.995, gamma=1.5)
            return None

        set_all_seeds(self.seed)
        X_tr_s = self.scaler.fit_batch(X_tr.astype(np.float64))
        y_tr_i = y_tr.astype(np.int64)

        counts = np.bincount(y_tr_i, minlength=2).astype(np.float32)
        weights = np.clip(counts.sum() / (2.0 * np.maximum(counts, 1.0)), 0.5, 5.0)
        warm_crit = nn.CrossEntropyLoss(weight=torch.tensor(weights))
        warm_opt = torch.optim.Adam(self.model.parameters(), lr=1e-3)

        X_tr_t = torch.tensor(X_tr_s, dtype=torch.float32)
        y_tr_t = torch.tensor(y_tr_i, dtype=torch.long)
        n_tr = len(X_tr_t)
        seq_len = min(32, max(4, n_tr))
        z_neutral = torch.tensor([0.05, 0.05, 0.0, 0.0, 0.25], dtype=torch.float32)

        n_win = max(1, n_tr // seq_len)
        usable = n_win * seq_len
        if usable >= seq_len:
            X_win = X_tr_t[:usable].view(n_win, seq_len, -1)
            y_win = y_tr_t[:usable].view(n_win, seq_len)
        else:
            X_win = X_tr_t.unsqueeze(0)
            y_win = y_tr_t.unsqueeze(0)
            n_win = 1

        def _eval_loss() -> float:
            self.model.eval()
            tot_l = 0.0
            tot_n = 0
            with torch.no_grad():
                for s in range(0, n_win, 16):
                    bx = X_win[s : s + 16]
                    by = y_win[s : s + 16]
                    bz = z_neutral.view(1, 1, 5).expand(bx.shape[0], bx.shape[1], 5)
                    lg, _, _ = self.model.forward_sequence(bx, bz, state=None)
                    tot_l += float(warm_crit(lg.reshape(-1, 2), by.reshape(-1)).item()) * by.numel()
                    tot_n += by.numel()
            return tot_l / max(1, tot_n)

        losses: Optional[List[float]] = [_eval_loss()] if record_loss else None

        for _ in range(self.init_epochs):
            self.model.train()
            for s in range(0, n_win, 16):
                bx = X_win[s : s + 16]
                by = y_win[s : s + 16]
                bz = z_neutral.view(1, 1, 5).expand(bx.shape[0], bx.shape[1], 5)
                warm_opt.zero_grad(set_to_none=True)
                lg, _, _ = self.model.forward_sequence(bx, bz, state=None)
                loss = warm_crit(lg.reshape(-1, 2), by.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                warm_opt.step()
            if losses is not None:
                losses.append(_eval_loss())

        self.model.eval()
        with torch.no_grad():
            tail_len = min(n_tr, max(self.horizon * 2, 64))
            _, live_st, _ = self.model.forward_sequence(
                X_tr_t[-tail_len:].unsqueeze(0),
                z_neutral.view(1, 1, 5).expand(1, tail_len, 5),
                state=None,
            )
        self.pt_state = self.model.detach_state(live_st)

        if self.use_mirror:
            if self.variant == "lstm":
                self.h_np = self.pt_state[0].squeeze(0).numpy().copy()
                self.c_np = self.pt_state[1].squeeze(0).numpy().copy()
                self.mirror_lstm = FastLSTMMirror(self.model)
            else:
                self.h_buf_np = self.pt_state.squeeze(0).numpy().copy()
                self.mirror_fnn = FastFNNMirror(self.model)

        self.online_opt = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        self.focal_crit = CausalBalancedFocalLoss(
            init_pos_rate=float(np.mean(y_tr_i == 1)), beta=0.995, gamma=1.5
        )
        return np.array(losses, dtype=np.float64) if losses is not None else None

    def predict_proba_one(self, x_vec: np.ndarray) -> Tuple[int, float]:
        self.predict_calls += 1
        x_s = self.scaler.transform_one(x_vec)
        z_cur = self.monitor.get_features()

        if self.use_mirror:
            if self.variant == "lstm":
                self._pre_state_h = self.h_np
                self._pre_state_c = self.c_np
                _, probs, h_next, c_next = self.mirror_lstm.step(x_s, self.h_np, self.c_np)
                self._next_h = h_next
                self._next_c = c_next
            else:
                self._pre_h_buf = self.h_buf_np
                probs, next_buf, _ = self.mirror_fnn.step(x_s, z_cur, self.h_buf_np)
                self._next_h_buf = next_buf
            pred = 1 if probs[1] >= probs[0] else 0
            self._cached_logits = None
            self._cached_next_state = None
        else:
            xt = torch.from_numpy(x_s).unsqueeze(0)
            zt = self._z_dummy if self.variant == "lstm" else torch.from_numpy(z_cur).unsqueeze(0)
            self.online_opt.zero_grad(set_to_none=True)
            lg, next_st, _ = self.model.forward_step(xt, zt, self.pt_state)
            probs = F.softmax(lg.detach(), dim=-1).squeeze(0).numpy()
            pred = 1 if probs[1] >= probs[0] else 0
            self._cached_logits = lg
            self._cached_next_state = next_st

        self._last_x_s = x_s
        self._last_z = z_cur
        self._last_probs = probs
        self._last_pred = pred
        self.last_conf = float(max(probs[0], probs[1]))
        return pred, float(probs[1])

    def learn_one(self, x_vec: np.ndarray, y_int: int) -> bool:
        if self._last_x_s is None:
            self.predict_proba_one(x_vec)

        yi = int(y_int)
        probs = self._last_probs
        pred = self._last_pred

        # Strictly match reference order: monitor -> scaler -> selective check/update -> focal prior
        self.monitor.update(self._step_idx, yi, pred, probs)
        self._step_idx += 1
        self.scaler.update_one(x_vec)

        max_p = float(max(probs[0], probs[1]))
        need_grad = (not self.selective) or selective_should_update(
            pred,
            yi,
            max_p,
            self.monitor.adwin_trace,
            conf_threshold=self.conf_threshold,
            adwin_trace_threshold=self.adwin_trace_threshold,
        )

        updated = False
        if need_grad:
            updated = True
            self.opt_steps += 1
            self._yt_buf[0] = yi

            if self.use_mirror:
                xt = torch.from_numpy(self._last_x_s).unsqueeze(0)
                if self.variant == "lstm":
                    st_in = (
                        torch.from_numpy(self._pre_state_h).unsqueeze(0),
                        torch.from_numpy(self._pre_state_c).unsqueeze(0),
                    )
                    self.online_opt.zero_grad(set_to_none=True)
                    lg, next_st, _ = self.model.forward_step(xt, self._z_dummy, st_in)
                else:
                    zt = torch.from_numpy(self._last_z).unsqueeze(0)
                    st_in = torch.from_numpy(self._pre_h_buf).unsqueeze(0)
                    self.online_opt.zero_grad(set_to_none=True)
                    lg, next_st, _ = self.model.forward_step(xt, zt, st_in)
            else:
                lg = self._cached_logits
                next_st = self._cached_next_state

            loss = (
                self.focal_crit.compute_loss(lg, self._yt_buf)
                if self.use_focal
                else self.plain_crit(lg, self._yt_buf)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.online_opt.step()

            detached = self.model.detach_state(next_st)
            if self.use_mirror:
                if self.variant == "lstm":
                    self.h_np = detached[0].squeeze(0).numpy().copy()
                    self.c_np = detached[1].squeeze(0).numpy().copy()
                    self.mirror_lstm.sync_from_pytorch(self.model)
                else:
                    self.h_buf_np = detached.squeeze(0).numpy().copy()
                    self.mirror_fnn.sync_from_pytorch(self.model)
            else:
                self.pt_state = detached
        else:
            if self.use_mirror:
                if self.variant == "lstm":
                    self.h_np = self._next_h
                    self.c_np = self._next_c
                else:
                    self.h_buf_np = self._next_h_buf
            else:
                self.pt_state = self.model.detach_state(self._cached_next_state)

        if self.use_focal and self.focal_crit is not None:
            self.focal_crit.update_prior(yi)

        self._last_x_s = None
        self._cached_logits = None
        self._cached_next_state = None
        self.last_updated = updated
        return updated

    def fresh_copy(self, seed_offset: int = 0) -> "MatchedNeuralCandidate":
        return MatchedNeuralCandidate(
            name=self.name,
            in_dim=self.in_dim,
            variant=self.variant,
            use_signed_log=self.use_signed_log,
            hidden_dim=self.hidden_dim,
            horizon=self.horizon,
            dt=self.dt,
            controller_mode=self.controller_mode,
            init_epochs=min(4, self.init_epochs),
            use_mirror=self.use_mirror,
            selective=self.selective,
            conf_threshold=self.conf_threshold,
            adwin_trace_threshold=self.adwin_trace_threshold,
            use_focal=self.use_focal,
            seed=self.seed + seed_offset,
        )


# ---------------------------------------------------------------------------
# Candidate Factory Helpers
# ---------------------------------------------------------------------------

def make_single_candidate(
    model_name: str,
    feat_names: List[str],
    in_dim: int,
    use_signed_log: bool,
    seed: int,
    init_epochs: int = 10,
) -> BaseMatchedCandidate:
    if model_name == "ARF-3":
        return RiverTreeCandidate(
            "ARF-3", lambda s=seed: forest.ARFClassifier(n_models=3, seed=s), feat_names
        )
    if model_name == "Online MLP":
        return MatchedNeuralCandidate(
            "Online MLP", in_dim, "mlp", use_signed_log, init_epochs=init_epochs,
            use_mirror=False, selective=False, use_focal=False, seed=seed,
        )
    if model_name == "Online GRU":
        return MatchedNeuralCandidate(
            "Online GRU", in_dim, "gru", use_signed_log, init_epochs=init_epochs,
            use_mirror=False, selective=False, use_focal=False, seed=seed,
        )
    if model_name == "Online LSTM":
        return MatchedNeuralCandidate(
            "Online LSTM", in_dim, "lstm", use_signed_log, init_epochs=init_epochs,
            use_mirror=False, selective=False, use_focal=False, seed=seed,
        )
    if model_name == "Adaptive-ExpNet":
        return MatchedNeuralCandidate(
            "Adaptive-ExpNet", in_dim, "adaptive_exp", use_signed_log, horizon=8, dt=0.5,
            controller_mode="heuristic", init_epochs=init_epochs,
            use_mirror=False, selective=False, use_focal=False, seed=seed,
        )
    if model_name == "Adaptive-FNN":
        return MatchedNeuralCandidate(
            "Adaptive-FNN", in_dim, "adaptive_fnn", use_signed_log, horizon=8, dt=0.5,
            controller_mode="heuristic", init_epochs=init_epochs,
            use_mirror=False, selective=False, use_focal=False, seed=seed,
        )
    if model_name == "Selective-LSTM (PyTorch CE)":
        return MatchedNeuralCandidate(
            "Selective-LSTM (PyTorch CE)", in_dim, "lstm", use_signed_log, init_epochs=init_epochs,
            use_mirror=False, selective=True, conf_threshold=0.80, use_focal=False, seed=seed,
        )
    if model_name == "Selective-FNN (PyTorch CE)":
        return MatchedNeuralCandidate(
            "Selective-FNN (PyTorch CE)", in_dim, "adaptive_fnn", use_signed_log, horizon=8, dt=0.5,
            controller_mode="heuristic", init_epochs=init_epochs,
            use_mirror=False, selective=True, conf_threshold=0.80, use_focal=False, seed=seed,
        )
    if model_name == "Fast-LSTM":
        return MatchedNeuralCandidate(
            "Fast-LSTM", in_dim, "lstm", use_signed_log, init_epochs=init_epochs,
            use_mirror=True, selective=True, conf_threshold=0.80, use_focal=False, seed=seed,
        )
    if model_name == "Fast-LSTM + Focal":
        return MatchedNeuralCandidate(
            "Fast-LSTM + Focal", in_dim, "lstm", use_signed_log, init_epochs=init_epochs,
            use_mirror=True, selective=True, conf_threshold=0.80, use_focal=True, seed=seed,
        )
    if model_name == "Fast-FNN":
        return MatchedNeuralCandidate(
            "Fast-FNN", in_dim, "adaptive_fnn", use_signed_log, horizon=8, dt=0.5,
            controller_mode="heuristic", init_epochs=init_epochs,
            use_mirror=True, selective=True, conf_threshold=0.80, use_focal=False, seed=seed,
        )
    if model_name == "Fast-FNN + Focal":
        return MatchedNeuralCandidate(
            "Fast-FNN + Focal", in_dim, "adaptive_fnn", use_signed_log, horizon=8, dt=0.5,
            controller_mode="heuristic", init_epochs=init_epochs,
            use_mirror=True, selective=True, conf_threshold=0.80, use_focal=True, seed=seed,
        )
    raise ValueError(f"Unknown model name: {model_name}")


def build_matched_pool(
    pool_mode: str,
    feat_names: List[str],
    in_dim: int,
    use_signed_log: bool,
    seed: int,
    neural_epochs: int = 10,
) -> List[BaseMatchedCandidate]:
    if pool_mode == "trees_ref":
        return [
            RiverTreeCandidate("HT", lambda: tree.HoeffdingTreeClassifier(), feat_names),
            RiverTreeCandidate("HAT", lambda s=seed: tree.HoeffdingAdaptiveTreeClassifier(seed=s), feat_names),
            RiverTreeCandidate("ARF-3", lambda s=seed: forest.ARFClassifier(n_models=3, seed=s), feat_names),
            RiverTreeCandidate("SRP-3", lambda s=seed: ensemble.SRPClassifier(n_models=3, seed=s), feat_names),
            RiverTreeCandidate("ARF-5", lambda s=seed: forest.ARFClassifier(n_models=5, seed=s + 100), feat_names),
            RiverTreeCandidate("SRP-5", lambda s=seed: ensemble.SRPClassifier(n_models=5, seed=s + 100), feat_names),
        ]
    if pool_mode == "hybrid_ref":
        # Historical pool from sh_cash_hybrid.py (uses 8 warm-start epochs)
        ep = 8
        return [
            RiverTreeCandidate("ARF-3", lambda s=seed: forest.ARFClassifier(n_models=3, seed=s), feat_names),
            RiverTreeCandidate("SRP-3", lambda s=seed: ensemble.SRPClassifier(n_models=3, seed=s), feat_names),
            RiverTreeCandidate("HAT", lambda s=seed: tree.HoeffdingAdaptiveTreeClassifier(seed=s), feat_names),
            make_single_candidate("Online MLP", feat_names, in_dim, use_signed_log, seed, init_epochs=ep),
            make_single_candidate("Online GRU", feat_names, in_dim, use_signed_log, seed, init_epochs=ep),
            make_single_candidate("Adaptive-ExpNet", feat_names, in_dim, use_signed_log, seed, init_epochs=ep),
            make_single_candidate("Adaptive-FNN", feat_names, in_dim, use_signed_log, seed, init_epochs=ep),
        ]
    if pool_mode == "compact":
        names = ["ARF-3", "Fast-LSTM + Focal", "Fast-FNN + Focal"]
        return [
            make_single_candidate(n, feat_names, in_dim, use_signed_log, seed, init_epochs=neural_epochs)
            for n in names
        ]
    if pool_mode == "expanded":
        names = [
            "ARF-3",
            "Fast-LSTM + Focal",
            "Fast-FNN + Focal",
            "Online MLP",
            "Online LSTM",
            "Adaptive-FNN",
            "Fast-LSTM",
            "Fast-FNN",
        ]
        return [
            make_single_candidate(n, feat_names, in_dim, use_signed_log, seed, init_epochs=neural_epochs)
            for n in names
        ]
    raise ValueError(f"Unknown pool_mode: {pool_mode}")


# ---------------------------------------------------------------------------
# Standalone Runner
# ---------------------------------------------------------------------------

def run_standalone_candidate(
    ds: StreamDataset,
    model_name: str,
    seed: int = 42,
    init_epochs: int = 10,
    record_warm_loss: bool = False,
) -> Tuple[Dict[str, object], Dict[str, np.ndarray], Optional[np.ndarray]]:
    torch.set_num_threads(1)
    set_all_seeds(seed)

    use_log = ("cicids" in ds.name.lower()) and ("pca" not in ds.name.lower())
    feat_names = list(ds.feature_names)
    X_tr = ds.X_train.to_numpy(dtype=np.float64)
    y_tr = ds.y_train.astype(np.int64)
    X_te = ds.X_test.to_numpy(dtype=np.float64)
    y_te = ds.y_test.astype(np.int64)
    n_te = len(y_te)

    rss_base = _rss_mb()
    peak_rss = rss_base

    cand = make_single_candidate(model_name, feat_names, X_tr.shape[1], use_log, seed, init_epochs=init_epochs)
    t_w0 = time.perf_counter()
    warm_losses = cand.warm_start(X_tr, y_tr, record_loss=record_warm_loss)
    warm_time_s = time.perf_counter() - t_w0
    peak_rss = max(peak_rss, _rss_mb())

    y_pred = np.empty(n_te, dtype=np.int64)
    conf_arr = np.empty(n_te, dtype=np.float32)
    updated_arr = np.empty(n_te, dtype=np.uint8)
    lat_ms = np.empty(n_te, dtype=np.float64)

    t_eval0 = time.perf_counter()
    for i in range(n_te):
        x_vec = X_te[i]
        yi = int(y_te[i])
        t0 = time.perf_counter()
        pred, _ = cand.predict_proba_one(x_vec)
        upd = cand.learn_one(x_vec, yi)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        y_pred[i] = pred
        conf_arr[i] = cand.last_conf
        updated_arr[i] = 1 if upd else 0
        lat_ms[i] = dt_ms
    eval_wall_s = time.perf_counter() - t_eval0
    peak_rss = max(peak_rss, _rss_mb())

    cm = O1BinaryMacroF1()
    for yt, yp in zip(y_te, y_pred):
        cm.update(int(yt), int(yp))
    macro_f1 = 100.0 * cm.get()
    recall = 100.0 * cm.tp / max(1, cm.tp + cm.fn)
    fpr = 100.0 * cm.fp / max(1, cm.fp + cm.tn)
    mean_ms = float(np.mean(lat_ms))
    p95_ms = float(np.percentile(lat_ms, 95))

    metrics = {
        "model": model_name,
        "seed": int(seed),
        "n_train": int(len(y_tr)),
        "n_stream": int(n_te),
        "macro_f1": float(macro_f1),
        "recall_attack": float(recall),
        "fpr": float(fpr),
        "tp": int(cm.tp),
        "fp": int(cm.fp),
        "tn": int(cm.tn),
        "fn": int(cm.fn),
        "mean_ms": mean_ms,
        "p95_ms": p95_ms,
        "obs_per_s": float(n_te / max(1e-9, eval_wall_s)),
        "eval_wall_s": float(eval_wall_s),
        "warm_time_s": float(warm_time_s),
        "peak_rss_mb": float(peak_rss),
        "delta_rss_mb": float(max(0.0, peak_rss - rss_base)),
        "opt_steps_per_100": float(100.0 * cand.opt_steps / max(1, n_te)),
        "tree_updates_per_100": float(100.0 * cand.tree_updates / max(1, n_te)),
        "below_0_50ms": bool(mean_ms < 0.50),
    }
    traces = {
        "y_true": y_te,
        "y_pred": y_pred,
        "conf": conf_arr,
        "updated": updated_arr,
    }
    return metrics, traces, warm_losses


# ---------------------------------------------------------------------------
# Incremental Drift-Aware SH-CASH Engine (O(1) memory, works across Parquet chunks)
# ---------------------------------------------------------------------------

class IncrementalSHCASH:
    """
    Causal Drift-Aware Successive Halving CASH engine.
    Deterministic tie-breaking preserves pool order and logs every tie event.
    """

    def __init__(
        self,
        base_candidates: List[BaseMatchedCandidate],
        rung_samples: int = 150,
        reselect_rung_samples: int = 100,
        adwin_delta: float = 0.002,
        drift_cooldown: int = 250,
        recent_buf_size: int = 200,
        enable_drift_reselection: bool = True,
    ) -> None:
        self.base_candidates = base_candidates
        self.pool_order = {c.name: idx for idx, c in enumerate(base_candidates)}
        self.rung_samples = int(rung_samples)
        self.reselect_rung_samples = int(reselect_rung_samples)
        self.adwin_delta = float(adwin_delta)
        self.drift_cooldown = int(drift_cooldown)
        self.enable_drift_reselection = bool(enable_drift_reselection)

        self.active_cands: List[BaseMatchedCandidate] = list(base_candidates)
        self.cand_metrics: Dict[str, O1BinaryMacroF1] = {c.name: O1BinaryMacroF1() for c in base_candidates}
        self.in_tournament = True
        self.cur_rung_target = self.rung_samples
        self.rung_steps = 0
        self.winner: Optional[BaseMatchedCandidate] = None
        self.initial_winner: Optional[str] = None

        self.adwin = drift.ADWIN(delta=self.adwin_delta)
        self.recent_buf: deque = deque(maxlen=int(recent_buf_size))
        self.cooldown_left = 0

        self.step_idx = 0
        self.reselect_epoch = 0
        self.served_counter: Counter = Counter()
        self.drift_alarms: List[int] = []
        self.switch_events: List[Dict[str, object]] = []
        self.eliminations: List[Dict[str, object]] = []
        self.tie_count = 0
        self.challenger_warm_time_s = 0.0
        self.any_neural_update_count = 0
        self.member_work: Dict[str, Dict[str, int]] = {
            c.name: {"predict_calls": 0, "opt_steps": 0, "tree_updates": 0}
            for c in base_candidates
        }

    def warm_start_all(self, X_tr: np.ndarray, y_tr: np.ndarray) -> float:
        t0 = time.perf_counter()
        for c in self.base_candidates:
            c.warm_start(X_tr, y_tr, record_loss=False)
        return time.perf_counter() - t0

    def _record_work(self, c: BaseMatchedCandidate, p0: int, o0: int, t0: int) -> None:
        mw = self.member_work[c.name]
        mw["predict_calls"] += c.predict_calls - p0
        mw["opt_steps"] += c.opt_steps - o0
        mw["tree_updates"] += c.tree_updates - t0

    def step(self, x_vec: np.ndarray, y_true: int) -> Tuple[int, float, bool]:
        """Run one strict prequential step. Returns `(pred, conf, any_neural_updated)`."""
        idx = self.step_idx
        self.step_idx += 1
        yi = int(y_true)
        any_neural_upd = False

        if self.in_tournament:
            # Score active candidates deterministically (tie -> earlier pool order)
            scores = [(self.cand_metrics[c.name].get(), -self.pool_order[c.name], c) for c in self.active_cands]
            max_score = max(s[0] for s in scores)
            if sum(1 for s in scores if abs(s[0] - max_score) <= 1e-12) > 1:
                self.tie_count += 1
            best_c = max(scores, key=lambda t: (t[0], t[1]))[2]

            preds_active: Dict[str, int] = {}
            confs_active: Dict[str, float] = {}
            snap: Dict[str, Tuple[int, int, int]] = {}
            for c in self.active_cands:
                snap[c.name] = (c.predict_calls, c.opt_steps, c.tree_updates)
                p_c, _ = c.predict_proba_one(x_vec)
                preds_active[c.name] = p_c
                confs_active[c.name] = c.last_conf
            pred = preds_active[best_c.name]
            conf = confs_active[best_c.name]
            self.served_counter[best_c.name] += 1

            self.recent_buf.append((x_vec.copy(), yi))
            for c in self.active_cands:
                self.cand_metrics[c.name].update(yi, preds_active[c.name])
                upd = c.learn_one(x_vec, yi)
                if c.is_neural and upd:
                    any_neural_upd = True
                self._record_work(c, *snap[c.name])

            self.rung_steps += 1
            if self.rung_steps >= self.cur_rung_target:
                ranked_tuples = sorted(
                    self.active_cands,
                    key=lambda c: (self.cand_metrics[c.name].get(), -self.pool_order[c.name]),
                    reverse=True,
                )
                n_keep = max(1, len(ranked_tuples) // 2)
                kept = ranked_tuples[:n_keep]
                dropped = ranked_tuples[n_keep:]
                self.eliminations.append({
                    "step": idx,
                    "epoch": self.reselect_epoch,
                    "rung_budget": self.cur_rung_target,
                    "kept": [c.name for c in kept],
                    "dropped": [c.name for c in dropped],
                    "scores": {c.name: round(100.0 * self.cand_metrics[c.name].get(), 4) for c in ranked_tuples},
                })
                self.active_cands = kept
                self.rung_steps = 0

                if len(self.active_cands) == 1:
                    prev_name = self.winner.name if self.winner is not None else None
                    self.winner = self.active_cands[0]
                    self.in_tournament = False
                    self.adwin = drift.ADWIN(delta=self.adwin_delta)
                    self.cooldown_left = self.drift_cooldown
                    if self.initial_winner is None:
                        self.initial_winner = self.winner.name
                        self.switch_events.append({
                            "step": idx,
                            "reason": "initial_sh",
                            "from": None,
                            "to": self.winner.name,
                        })
                    else:
                        self.switch_events.append({
                            "step": idx,
                            "reason": f"drift_{self.reselect_epoch}_winner",
                            "from": prev_name,
                            "to": self.winner.name,
                        })
        else:
            w = self.winner
            snap_w = (w.predict_calls, w.opt_steps, w.tree_updates)
            pred, _ = w.predict_proba_one(x_vec)
            conf = w.last_conf
            self.served_counter[w.name] += 1

            self.recent_buf.append((x_vec.copy(), yi))
            upd = w.learn_one(x_vec, yi)
            if w.is_neural and upd:
                any_neural_upd = True
            self._record_work(w, *snap_w)

            if self.enable_drift_reselection:
                if self.cooldown_left > 0:
                    self.cooldown_left -= 1
                else:
                    self.adwin.update(int(pred != yi))
                    if self.adwin.drift_detected:
                        self.reselect_epoch += 1
                        self.drift_alarms.append(idx)
                        buf_X = np.stack([bx for bx, _ in self.recent_buf])
                        buf_y = np.array([by for _, by in self.recent_buf], dtype=np.int64)

                        t_cw0 = time.perf_counter()
                        new_pool: List[BaseMatchedCandidate] = [w]
                        for tmpl in self.base_candidates:
                            if tmpl.name == w.name:
                                continue
                            fresh = tmpl.fresh_copy(seed_offset=self.reselect_epoch * 17)
                            fresh.warm_start(buf_X, buf_y, record_loss=False)
                            new_pool.append(fresh)
                        self.challenger_warm_time_s += time.perf_counter() - t_cw0

                        self.active_cands = new_pool
                        self.cand_metrics = {c.name: O1BinaryMacroF1() for c in new_pool}
                        self.in_tournament = True
                        self.cur_rung_target = self.reselect_rung_samples
                        self.rung_steps = 0

        if any_neural_upd:
            self.any_neural_update_count += 1
        return pred, conf, any_neural_upd

    def finalize_telemetry(self) -> Dict[str, object]:
        n = max(1, self.step_idx)
        served_pct = {
            k: round(100.0 * v / n, 3) for k, v in self.served_counter.most_common()
        }
        tot_opt = sum(w["opt_steps"] for w in self.member_work.values())
        tot_tree = sum(w["tree_updates"] for w in self.member_work.values())
        return {
            "initial_winner": self.initial_winner,
            "drift_alarm_count": len(self.drift_alarms),
            "drift_alarms": self.drift_alarms,
            "switch_events": self.switch_events,
            "eliminations": self.eliminations,
            "tie_count": self.tie_count,
            "challenger_warm_time_s": round(self.challenger_warm_time_s, 4),
            "served_pct": served_pct,
            "any_neural_update_pct": 100.0 * self.any_neural_update_count / n,
            "total_opt_steps_per_100": 100.0 * tot_opt / n,
            "total_tree_updates_per_100": 100.0 * tot_tree / n,
            "member_work": self.member_work,
            "rung_samples": self.rung_samples,
            "reselect_rung_samples": self.reselect_rung_samples,
        }


def run_matched_shcash(
    ds: StreamDataset,
    strategy_name: str,
    pool_mode: str,
    seed: int = 42,
    neural_epochs: int = 10,
    enable_drift_reselection: bool = True,
) -> Tuple[Dict[str, object], Dict[str, np.ndarray], Dict[str, object]]:
    torch.set_num_threads(1)
    set_all_seeds(seed)

    use_log = ("cicids" in ds.name.lower()) and ("pca" not in ds.name.lower())
    feat_names = list(ds.feature_names)
    X_tr = ds.X_train.to_numpy(dtype=np.float64)
    y_tr = ds.y_train.astype(np.int64)
    X_te = ds.X_test.to_numpy(dtype=np.float64)
    y_te = ds.y_test.astype(np.int64)
    n_te = len(y_te)

    rss_base = _rss_mb()
    peak_rss = rss_base

    pool = build_matched_pool(pool_mode, feat_names, X_tr.shape[1], use_log, seed, neural_epochs=neural_epochs)
    engine = IncrementalSHCASH(pool, enable_drift_reselection=enable_drift_reselection)
    warm_time_s = engine.warm_start_all(X_tr, y_tr)
    peak_rss = max(peak_rss, _rss_mb())

    y_pred = np.empty(n_te, dtype=np.int64)
    conf_arr = np.empty(n_te, dtype=np.float32)
    upd_arr = np.empty(n_te, dtype=np.uint8)
    lat_ms = np.empty(n_te, dtype=np.float64)

    t_eval0 = time.perf_counter()
    for i in range(n_te):
        t0 = time.perf_counter()
        pred, conf, any_nupd = engine.step(X_te[i], int(y_te[i]))
        lat_ms[i] = (time.perf_counter() - t0) * 1000.0
        y_pred[i] = pred
        conf_arr[i] = conf
        upd_arr[i] = 1 if any_nupd else 0
    eval_wall_s = time.perf_counter() - t_eval0
    peak_rss = max(peak_rss, _rss_mb())

    cm = O1BinaryMacroF1()
    for yt, yp in zip(y_te, y_pred):
        cm.update(int(yt), int(yp))
    tel = engine.finalize_telemetry()
    mean_ms = float(np.mean(lat_ms))

    metrics = {
        "strategy": strategy_name,
        "pool_mode": pool_mode,
        "seed": int(seed),
        "n_train": int(len(y_tr)),
        "n_stream": int(n_te),
        "macro_f1": float(100.0 * cm.get()),
        "recall_attack": float(100.0 * cm.tp / max(1, cm.tp + cm.fn)),
        "fpr": float(100.0 * cm.fp / max(1, cm.fp + cm.tn)),
        "mean_ms": mean_ms,
        "p95_ms": float(np.percentile(lat_ms, 95)),
        "obs_per_s": float(n_te / max(1e-9, eval_wall_s)),
        "eval_wall_s": float(eval_wall_s),
        "warm_time_s": float(warm_time_s),
        "peak_rss_mb": float(peak_rss),
        "delta_rss_mb": float(max(0.0, peak_rss - rss_base)),
        "opt_steps_per_100": float(tel["total_opt_steps_per_100"]),
        "tree_updates_per_100": float(tel["total_tree_updates_per_100"]),
        "any_neural_update_pct": float(tel["any_neural_update_pct"]),
        "drift_alarm_count": int(tel["drift_alarm_count"]),
        "challenger_warm_time_s": float(tel["challenger_warm_time_s"]),
        "initial_winner": str(tel["initial_winner"]),
        "below_0_50ms": bool(mean_ms < 0.50),
    }
    traces = {"y_true": y_te, "y_pred": y_pred, "conf": conf_arr, "updated": upd_arr}
    return metrics, traces, tel


# ---------------------------------------------------------------------------
# Causal Weighted Voting Ensemble (Compact Pool: all 3 members always live)
# ---------------------------------------------------------------------------

def run_weighted_voting(
    ds: StreamDataset,
    strategy_name: str = "Weighted Voting (Compact)",
    pool_mode: str = "compact",
    seed: int = 42,
    neural_epochs: int = 10,
    window: int = 256,
    min_labels: int = 32,
) -> Tuple[Dict[str, object], Dict[str, np.ndarray], Dict[str, object]]:
    torch.set_num_threads(1)
    set_all_seeds(seed)

    use_log = ("cicids" in ds.name.lower()) and ("pca" not in ds.name.lower())
    feat_names = list(ds.feature_names)
    X_tr = ds.X_train.to_numpy(dtype=np.float64)
    y_tr = ds.y_train.astype(np.int64)
    X_te = ds.X_test.to_numpy(dtype=np.float64)
    y_te = ds.y_test.astype(np.int64)
    n_te = len(y_te)

    rss_base = _rss_mb()
    peak_rss = rss_base

    members = build_matched_pool(pool_mode, feat_names, X_tr.shape[1], use_log, seed, neural_epochs=neural_epochs)
    t_w0 = time.perf_counter()
    for m in members:
        m.warm_start(X_tr, y_tr, record_loss=False)
    warm_time_s = time.perf_counter() - t_w0
    peak_rss = max(peak_rss, _rss_mb())

    trackers = [RollingBinaryMacroF1(window=window) for _ in members]
    y_pred = np.empty(n_te, dtype=np.int64)
    conf_arr = np.empty(n_te, dtype=np.float32)
    upd_arr = np.empty(n_te, dtype=np.uint8)
    lat_ms = np.empty(n_te, dtype=np.float64)
    any_neural_upd_cnt = 0
    k_m = len(members)
    w_sum = np.zeros(k_m, dtype=np.float64)

    t_eval0 = time.perf_counter()
    for i in range(n_te):
        x_vec = X_te[i]
        yi = int(y_te[i])
        t0 = time.perf_counter()

        # Causal weights from previous <= `window` labeled observations
        if len(trackers[0]) < min_labels:
            ws = np.full(k_m, 1.0 / k_m, dtype=np.float64)
        else:
            raw_w = np.array([tr.get() for tr in trackers], dtype=np.float64)
            s_w = float(raw_w.sum())
            ws = (raw_w / s_w) if s_w > 1e-12 else np.full(k_m, 1.0 / k_m, dtype=np.float64)
        w_sum += ws

        p_pool = 0.0
        member_preds: List[int] = []
        for idx_m, m in enumerate(members):
            pm, p_pos = m.predict_proba_one(x_vec)
            member_preds.append(pm)
            p_pool += ws[idx_m] * p_pos
        pred = 1 if p_pool >= 0.5 else 0
        conf = max(p_pool, 1.0 - p_pool)

        any_nupd = False
        for idx_m, m in enumerate(members):
            trackers[idx_m].update(yi, member_preds[idx_m])
            upd = m.learn_one(x_vec, yi)
            if m.is_neural and upd:
                any_nupd = True

        lat_ms[i] = (time.perf_counter() - t0) * 1000.0
        y_pred[i] = pred
        conf_arr[i] = conf
        upd_arr[i] = 1 if any_nupd else 0
        if any_nupd:
            any_neural_upd_cnt += 1
    eval_wall_s = time.perf_counter() - t_eval0
    peak_rss = max(peak_rss, _rss_mb())

    cm = O1BinaryMacroF1()
    for yt, yp in zip(y_te, y_pred):
        cm.update(int(yt), int(yp))

    member_work = {
        m.name: {
            "predict_calls": int(m.predict_calls),
            "opt_steps": int(m.opt_steps),
            "tree_updates": int(m.tree_updates),
        }
        for m in members
    }
    avg_weights = {
        members[j].name: round(float(w_sum[j] / max(1, n_te)), 4) for j in range(k_m)
    }
    tot_opt = sum(w["opt_steps"] for w in member_work.values())
    tot_tree = sum(w["tree_updates"] for w in member_work.values())
    mean_ms = float(np.mean(lat_ms))

    metrics = {
        "strategy": strategy_name,
        "pool_mode": pool_mode,
        "seed": int(seed),
        "n_train": int(len(y_tr)),
        "n_stream": int(n_te),
        "macro_f1": float(100.0 * cm.get()),
        "recall_attack": float(100.0 * cm.tp / max(1, cm.tp + cm.fn)),
        "fpr": float(100.0 * cm.fp / max(1, cm.fp + cm.tn)),
        "mean_ms": mean_ms,
        "p95_ms": float(np.percentile(lat_ms, 95)),
        "obs_per_s": float(n_te / max(1e-9, eval_wall_s)),
        "eval_wall_s": float(eval_wall_s),
        "warm_time_s": float(warm_time_s),
        "peak_rss_mb": float(peak_rss),
        "delta_rss_mb": float(max(0.0, peak_rss - rss_base)),
        "opt_steps_per_100": float(100.0 * tot_opt / max(1, n_te)),
        "tree_updates_per_100": float(100.0 * tot_tree / max(1, n_te)),
        "any_neural_update_pct": float(100.0 * any_neural_upd_cnt / max(1, n_te)),
        "drift_alarm_count": 0,
        "challenger_warm_time_s": 0.0,
        "initial_winner": "voting",
        "below_0_50ms": bool(mean_ms < 0.50),
    }
    tel = {
        "avg_weights": avg_weights,
        "window": window,
        "min_labels": min_labels,
        "member_work": member_work,
        "any_neural_update_pct": float(100.0 * any_neural_upd_cnt / max(1, n_te)),
    }
    traces = {"y_true": y_te, "y_pred": y_pred, "conf": conf_arr, "updated": upd_arr}
    return metrics, traces, tel


# ---------------------------------------------------------------------------
# Candidate Reproduction Validation
# ---------------------------------------------------------------------------

def validate_candidate_reproduction(ds: StreamDataset, seed: int = 42) -> Dict[str, object]:
    """
    Confirm each candidate in `compact` matches an independent standalone run identically
    when given the exact same stream, seed, and warm-start.
    """
    torch.set_num_threads(1)
    import pandas as pd

    n_tr = min(200, len(ds.X_train))
    n_te = min(150, len(ds.X_test))
    sub = StreamDataset(
        name=ds.name,
        X_train=ds.X_train.iloc[:n_tr].reset_index(drop=True),
        y_train=ds.y_train[:n_tr].copy(),
        X_test=ds.X_test.iloc[:n_te].reset_index(drop=True),
        y_test=ds.y_test[:n_te].copy(),
        feature_names=list(ds.feature_names),
        drift_points_test=[],
    )
    use_log = ("cicids" in sub.name.lower()) and ("pca" not in sub.name.lower())
    checks: Dict[str, object] = {}
    all_ok = True
    for name in ["ARF-3", "Fast-LSTM + Focal", "Fast-FNN + Focal"]:
        _, tr_standalone, _ = run_standalone_candidate(sub, name, seed=seed, init_epochs=4)
        cand = make_single_candidate(name, sub.feature_names, sub.X_train.shape[1], use_log, seed, init_epochs=4)
        cand.warm_start(sub.X_train.to_numpy(dtype=np.float64), sub.y_train.astype(np.int64))
        preds_pool = []
        X_te = sub.X_test.to_numpy(dtype=np.float64)
        y_te = sub.y_test.astype(np.int64)
        for i in range(n_te):
            p, _ = cand.predict_proba_one(X_te[i])
            cand.learn_one(X_te[i], int(y_te[i]))
            preds_pool.append(p)
        agree = float(np.mean(np.array(preds_pool) == tr_standalone["y_pred"])) * 100.0
        ok = agree == 100.0
        if not ok:
            all_ok = False
        checks[name] = {"agreement_pct": agree, "ok": ok}

    # Also verify Fast-LSTM vs Selective-LSTM (PyTorch) match closely on short stream
    _, tr_fast, _ = run_standalone_candidate(sub, "Fast-LSTM", seed=seed, init_epochs=4)
    _, tr_sel, _ = run_standalone_candidate(sub, "Selective-LSTM (PyTorch CE)", seed=seed, init_epochs=4)
    fast_vs_sel_agree = float(np.mean(tr_fast["y_pred"] == tr_sel["y_pred"])) * 100.0
    checks["Fast-LSTM_vs_Selective-LSTM_CE"] = {
        "agreement_pct": fast_vs_sel_agree,
        "ok": fast_vs_sel_agree >= 99.0,
    }
    if fast_vs_sel_agree < 99.0:
        all_ok = False

    return {"all_passed": all_ok, "checks": checks}
