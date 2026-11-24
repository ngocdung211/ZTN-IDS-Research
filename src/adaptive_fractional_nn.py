"""
Checkpoint 3 — Drift-Aware Type-I Variable-Order Fractional Neural Network (Adaptive-FNN)
and Exact Architectural Twin Non-Fractional Baseline (Adaptive-ExpNet).

Mathematical Formulation (Type-I Variable-Order Caputo FDE; Zhao, Sun & Karniadakis 2015):
    ^{C1} D_{0^+}^{alpha(t)} h(t) = f_theta(h(t), e(t)),    alpha(t) = g_phi(z_t) in [alpha_min, 1]

Discrete Type-I Variable-Order L1 Short-Memory Update (horizon L, step dt):
    b_j(alpha_t) = (j + 1)^(1 - alpha_t) - j^(1 - alpha_t),   j = 0..L-1  (with 0^(1-a) := 0)
    w_k(alpha_t) = b_{k-1}(alpha_t) - b_k(alpha_t)            (1 <= k <= L-1),  w_L = b_{L-1}
    h_t = sum_{k=1}^L w_k(alpha_t) * h_{t-k} + Gamma(2 - alpha_t) * (dt^alpha_t) * f_theta(h_{t-1}, e_t)

Key Architectural Improvements Directly Addressing CP2 Failure Analysis:
  1. Normalized Gated Residual Fusion:
       h_norm = LayerNorm(h_t)
       gate   = sigmoid(W_g [e_t, h_norm])
       fused  = LayerNorm(e_t + gate * h_norm)
     Prevents large-norm hidden states from drowning out instantaneous flow features e_t!
  2. Strictly Causal 5-D Drift Monitor z_t (updated ONLY from past observations < t):
       [ema_err_short, ema_err_long, max(0, ema_err_short - ema_err_long), adwin_trace, entropy_prev]
  3. Exact Twin Ablation (`AdaptiveExpCell`):
     Identical encoder, vector field, ring buffer, gate, ADWIN monitor, and controller g_phi(z_t),
     replacing ONLY the Caputo power-law kernel with a normalized exponential-decay kernel!
"""
from __future__ import annotations

import math
import resource
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from river.drift import ADWIN

from data_utils import CausalOnlineScaler, StreamDataset
from fractional_nn import set_all_seeds


def _rss_mb() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0
    except Exception:
        pass
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def type1_vo_caputo_weights(
    alpha_t: torch.Tensor,
    horizon: int,
    dt: float = 0.5,
    j_buf: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Batched Type-I Variable-Order Caputo L1 Short-Memory weights for alpha_t of shape (B,).

    Returns
    -------
    weights    : (B, L) non-negative convex power-law history weights summing to 1 per sample.
    step_scale : (B, 1) fractional step multiplier Gamma(2 - alpha_t) * dt^(alpha_t).
    """
    a = alpha_t.reshape(-1, 1)  # (B, 1)
    one_minus_a = 1.0 - a       # (B, 1)
    if j_buf is not None and j_buf.shape[1] == horizon and j_buf.dtype == a.dtype and j_buf.device == a.device:
        j = j_buf
    else:
        j = torch.arange(horizon, dtype=a.dtype, device=a.device).unsqueeze(0)  # (1, L)

    # Safe 0^(1 - a) == 0 even at exact alpha_t == 1.0
    if horizon == 1:
        b = torch.ones_like(a)
        weights = b
    else:
        # j_pos = [1, 2, ..., L-1] strictly positive => safe pow without torch.where overhead
        j_pos = j[:, 1:]  # (1, L-1)
        p_pos = j_pos.pow(one_minus_a)  # (B, L-1)
        p_next = (j_pos + 1.0).pow(one_minus_a)  # (B, L-1)
        b_rest = p_next - p_pos  # b_1 .. b_{L-1}
        b = torch.cat([torch.ones_like(a), b_rest], dim=1)  # b_0 == 1.0 identically
        weights = torch.cat([b[:, :-1] - b[:, 1:], b[:, -1:]], dim=1)  # (B, L)

    step_scale = torch.exp(torch.lgamma(2.0 - a)) * (dt ** a)  # (B, 1)
    return weights, step_scale


def adaptive_exponential_weights(
    alpha_t: torch.Tensor,
    horizon: int,
    dt: float = 0.5,
    j_buf: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Exact non-fractional twin kernel: normalized exponential decay controlled by the same
    alpha_t in (0, 1].
      - As alpha_t -> 1: decay rate lambda -> large => w_1 -> 1, w_{k>=2} -> 0 (same integer limit).
      - As alpha_t decreases: smoother exponential memory decay exp(-lambda * k) instead of power-law.
    """
    a = alpha_t.reshape(-1, 1)  # (B, 1)
    # Map alpha_t in [0.25, 1.0] to exponential decay rate lambda in [0.15, 25.0]
    lam = 0.15 + 24.85 * ((a - 0.25) / 0.75).clamp(0.0, 1.0).pow(2.0)
    if j_buf is not None and j_buf.shape[1] == horizon and j_buf.dtype == a.dtype and j_buf.device == a.device:
        k = j_buf
    else:
        k = torch.arange(horizon, dtype=a.dtype, device=a.device).unsqueeze(0)  # (1, L)
    weights = F.softmax(-lam * k, dim=1)  # (B, L), non-negative convex sum == 1.0
    step_scale = torch.full_like(a, float(dt))
    return weights, step_scale


class CausalDriftMonitor:
    """
    Strictly causal streaming drift monitor producing a 5-D state vector z_t BEFORE step t:
      z_t = [ema_err_short, ema_err_long, error_surge, adwin_trace, prev_entropy]

    Guarantee: `get_features()` uses ONLY labels & predictions from steps 0 .. t-1.
    """

    def __init__(
        self,
        adwin_delta: float = 0.002,
        short_decay: float = 0.90,
        long_decay: float = 0.99,
        adwin_trace_decay: float = 0.95,
    ):
        self.adwin = ADWIN(delta=adwin_delta)
        self.short_decay = short_decay
        self.long_decay = long_decay
        self.adwin_trace_decay = adwin_trace_decay

        self.ema_short = 0.05
        self.ema_long = 0.05
        self.adwin_trace = 0.0
        self.prev_entropy = 0.25
        self.drift_events: List[int] = []

    def get_features(self) -> np.ndarray:
        """Return causal 5-D drift-indicator vector z_t available BEFORE observing y_t."""
        surge = max(0.0, self.ema_short - self.ema_long)
        return np.array(
            [self.ema_short, self.ema_long, surge, self.adwin_trace, self.prev_entropy],
            dtype=np.float32,
        )

    def update(self, step_idx: int, y_true: int, y_pred: int, pred_probs: np.ndarray) -> bool:
        """Update monitor causally AFTER true label y_t arrives. Returns True if ADWIN fired."""
        err = float(int(y_pred != y_true))
        self.ema_short = self.short_decay * self.ema_short + (1.0 - self.short_decay) * err
        self.ema_long = self.long_decay * self.ema_long + (1.0 - self.long_decay) * err

        # Normalized binary Shannon entropy in [0, 1]
        p = np.clip(pred_probs, 1e-7, 1.0 - 1e-7)
        ent = -float(np.sum(p * np.log(p))) / math.log(2.0)
        self.prev_entropy = float(np.clip(ent, 0.0, 1.0))

        self.adwin.update(err)
        fired = bool(self.adwin.drift_detected)
        if fired:
            self.adwin_trace = 1.0
            self.drift_events.append(step_idx)
        else:
            self.adwin_trace *= self.adwin_trace_decay
        return fired


class AdaptiveOrderController(nn.Module):
    """
    Causal drift-aware fractional-order controller:
        alpha_t = alpha_min + (1 - alpha_min) * sigmoid(g_phi(z_t) + drift_prior(z_t))

    Supports three ablation modes:
      - 'hybrid'   : Learned MLP g_phi(z_t) + monotone drift prior (Proposed)
      - 'heuristic': Pure drift-prior rule (no learned MLP weights)
      - 'learned'  : Pure learned MLP g_phi(z_t) (no ADWIN / explicit drift prior)
    """

    def __init__(
        self,
        z_dim: int = 5,
        hidden_dim: int = 16,
        alpha_min: float = 0.25,
        alpha_max: float = 0.995,
        mode: str = "hybrid",
        init_alpha: float = 0.55,
    ):
        super().__init__()
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)
        self.mode = mode.lower()

        # Compute base logit so initial output near zero-drift sits around `init_alpha`
        p0 = (init_alpha - self.alpha_min) / max(1e-6, self.alpha_max - self.alpha_min)
        p0 = min(max(p0, 0.05), 0.95)
        self.base_logit = math.log(p0 / (1.0 - p0))

        self.mlp = nn.Sequential(
            nn.Linear(z_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        # Initialize final layer small (nonzero!) so initial alpha starts near init_alpha
        # while preserving immediate non-zero gradient flow into the controller hidden layer
        nn.init.normal_(self.mlp[-1].weight, mean=0.0, std=0.05)
        nn.init.constant_(self.mlp[-1].bias, self.base_logit)

    def forward(self, z_t: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        z_t : (B, 5) causal drift indicator tensor
              [ema_err_short, ema_err_long, error_surge, adwin_trace, prev_entropy]
        Returns
        -------
        alpha_t : (B,) bounded fractional order in [alpha_min, alpha_max].
        """
        surge = z_t[:, 2]        # max(0, short_err - long_err)
        adwin_tr = z_t[:, 3]     # ADWIN decaying alarm trace in [0, 1]
        short_err = z_t[:, 0]    # Recent error rate

        # Monotone drift prior: raises alpha_t toward 1.0 during abrupt drift / error spikes
        drift_prior = 5.0 * surge + 2.5 * adwin_tr + 1.5 * (short_err - 0.10).clamp(min=0.0)

        if self.mode == "heuristic":
            logit = self.base_logit + drift_prior
        elif self.mode == "learned":
            # Mask out explicit ADWIN trace when testing pure learned (no-ADWIN) ablation
            z_masked = z_t.clone()
            z_masked[:, 3] = 0.0
            logit = self.mlp(z_masked).squeeze(-1)
        elif self.mode == "hybrid":
            logit = self.mlp(z_t).squeeze(-1) + drift_prior
        else:
            raise ValueError(f"Unknown controller mode: {self.mode}")

        return self.alpha_min + (self.alpha_max - self.alpha_min) * torch.sigmoid(logit)


class VariableOrderMemoryCell(nn.Module):
    """
    Unified Variable-Order Ring-Buffer Memory Cell supporting:
      - kernel_type='caputo'      : Type-I Variable-Order Caputo L1 power-law memory
      - kernel_type='exponential' : Exact Twin Adaptive Non-Fractional Exponential Memory
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        horizon: int = 32,
        dt: float = 0.5,
        kernel_type: str = "caputo",
        fixed_alpha: Optional[float] = None,
        controller_mode: str = "hybrid",
        alpha_min: float = 0.25,
        init_damping: float = 0.5,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.horizon = horizon
        self.dt = float(dt)
        self.kernel_type = kernel_type.lower()
        self.fixed_alpha = fixed_alpha

        self.lin_h = nn.Linear(hidden_dim, hidden_dim)
        self.lin_e = nn.Linear(hidden_dim, hidden_dim, bias=False)
        raw_val = math.log(math.expm1(max(init_damping, 1e-4)))
        self.gamma_raw = nn.Parameter(torch.full((hidden_dim,), raw_val, dtype=torch.float32))
        self.register_buffer("_j_buf", torch.arange(horizon, dtype=torch.float32).unsqueeze(0), persistent=False)

        if fixed_alpha is None:
            self.controller = AdaptiveOrderController(
                z_dim=5,
                hidden_dim=16,
                alpha_min=alpha_min,
                mode=controller_mode,
            )
            self.register_buffer("_fixed_w", None, persistent=False)
            self.register_buffer("_fixed_s", None, persistent=False)
        else:
            self.controller = None
            a_init = torch.tensor([float(fixed_alpha)], dtype=torch.float32)
            w_f, s_f = self._compute_kernel(a_init)
            self.register_buffer("_fixed_w", w_f, persistent=False)
            self.register_buffer("_fixed_s", s_f, persistent=False)

    def init_history(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(batch_size, self.horizon, self.hidden_dim, device=device, dtype=dtype)

    def _compute_kernel(self, alpha_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.kernel_type == "caputo":
            return type1_vo_caputo_weights(alpha_t, self.horizon, self.dt, j_buf=self._j_buf)
        if self.kernel_type == "exponential":
            return adaptive_exponential_weights(alpha_t, self.horizon, self.dt, j_buf=self._j_buf)
        raise ValueError(f"Unknown kernel_type: {self.kernel_type}")

    def step(
        self,
        e_t: torch.Tensor,
        z_t: torch.Tensor,
        h_buf: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance memory cell by one step; returns (h_new, next_buf, alpha_t)."""
        B = e_t.shape[0]
        if self.controller is None:
            alpha_t = torch.full((B,), float(self.fixed_alpha), dtype=e_t.dtype, device=e_t.device)
            if self._fixed_w is not None and self._fixed_w.dtype == e_t.dtype and self._fixed_w.device == e_t.device:
                weights = self._fixed_w.expand(B, -1)
                step_scale = self._fixed_s.expand(B, -1)
            else:
                weights, step_scale = self._compute_kernel(alpha_t)
        else:
            alpha_t = self.controller(z_t.to(dtype=e_t.dtype))
            weights, step_scale = self._compute_kernel(alpha_t)  # (B, L), (B, 1)
        h_prev = h_buf[:, 0, :]
        # Batched history contraction: sum_l weights[b, l] * h_buf[b, l, d]
        h_hist = torch.einsum("bl,bld->bd", weights, h_buf)
        gamma = F.softplus(self.gamma_raw)
        f_val = -gamma * h_prev + torch.tanh(self.lin_h(h_prev) + self.lin_e(e_t))
        h_new = h_hist + step_scale * f_val

        if self.horizon == 1:
            next_buf = h_new.unsqueeze(1)
        else:
            next_buf = torch.cat([h_new.unsqueeze(1), h_buf[:, :-1, :]], dim=1)
        return h_new, next_buf, alpha_t

    def forward_sequence(
        self,
        e_seq: torch.Tensor,
        z_seq: torch.Tensor,
        h_buf: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Unroll across sequence e_seq (B, T, d), z_seq (B, T, 5)."""
        B, T, _ = e_seq.shape
        if h_buf is None:
            h_buf = self.init_history(B, e_seq.device, e_seq.dtype)

        hs = []
        alphas = []
        for t in range(T):
            h_t, h_buf, a_t = self.step(e_seq[:, t, :], z_seq[:, t, :], h_buf)
            hs.append(h_t)
            alphas.append(a_t)
        return torch.stack(hs, dim=1), h_buf, torch.stack(alphas, dim=1)


class AdaptiveFractionalSecurityNet(nn.Module):
    """
    CP3 Gated Streaming Security Network supporting:
      - 'adaptive_fnn'     : Proposed Drift-Aware Type-I VO Caputo FNN
      - 'adaptive_exp'     : Exact Twin Adaptive Non-Fractional Exponential-Decay Network
      - 'fixed_fnn_gated'  : Fixed-Order Caputo FNN with identical normalized gated fusion
      - 'mlp'              : Memoryless Feedforward NN baseline (matched gated residual structure)
      - 'gru'              : Gated Recurrent Unit baseline (matched normalized gated fusion)
      - 'lstm'             : LSTM baseline (matched normalized gated fusion)

    Normalized Gated Fusion (fixes CP2's residual norm-dominance failure mode):
      e_t    = Encoder(x_t)
      h_norm = LayerNorm(h_t)
      g_t    = sigmoid(W_g [e_t, h_norm])
      logits = Head(LayerNorm(e_t + g_t * h_norm))
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 64,
        variant: str = "adaptive_fnn",
        horizon: int = 32,
        dt: float = 0.5,
        fixed_alpha: float = 0.7,
        controller_mode: str = "hybrid",
        alpha_min: float = 0.25,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.variant = variant.lower()

        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        if self.variant == "adaptive_fnn":
            self.core = VariableOrderMemoryCell(
                hidden_dim=hidden_dim,
                horizon=horizon,
                dt=dt,
                kernel_type="caputo",
                fixed_alpha=None,
                controller_mode=controller_mode,
                alpha_min=alpha_min,
            )
        elif self.variant == "adaptive_exp":
            self.core = VariableOrderMemoryCell(
                hidden_dim=hidden_dim,
                horizon=horizon,
                dt=dt,
                kernel_type="exponential",
                fixed_alpha=None,
                controller_mode=controller_mode,
                alpha_min=alpha_min,
            )
        elif self.variant == "fixed_fnn_gated":
            self.core = VariableOrderMemoryCell(
                hidden_dim=hidden_dim,
                horizon=horizon,
                dt=dt,
                kernel_type="caputo",
                fixed_alpha=fixed_alpha,
            )
        elif self.variant == "mlp":
            self.core = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )
        elif self.variant == "gru":
            self.core = nn.GRUCell(hidden_dim, hidden_dim)
        elif self.variant == "lstm":
            self.core = nn.LSTMCell(hidden_dim, hidden_dim)
        else:
            raise ValueError(f"Unknown variant: {variant}")

        # Normalized gated fusion fixes CP2 norm dominance!
        self.state_norm = nn.LayerNorm(hidden_dim)
        self.fusion_gate = nn.Linear(2 * hidden_dim, hidden_dim)
        self.fusion_norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, 2)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32):
        if self.variant == "mlp":
            return None
        if self.variant == "gru":
            return torch.zeros(batch_size, self.hidden_dim, device=device, dtype=dtype)
        if self.variant == "lstm":
            return (
                torch.zeros(batch_size, self.hidden_dim, device=device, dtype=dtype),
                torch.zeros(batch_size, self.hidden_dim, device=device, dtype=dtype),
            )
        return self.core.init_history(batch_size, device, dtype)

    def detach_state(self, state):
        if state is None:
            return None
        if isinstance(state, tuple):
            return tuple(s.detach() for s in state)
        return state.detach()

    def _fuse(self, e_t: torch.Tensor, h_t: torch.Tensor) -> torch.Tensor:
        h_n = self.state_norm(h_t)
        gate = torch.sigmoid(self.fusion_gate(torch.cat([e_t, h_n], dim=-1)))
        return self.head(self.fusion_norm(e_t + gate * h_n))

    def forward_step(self, x_t: torch.Tensor, z_t: torch.Tensor, state):
        e_t = self.encoder(x_t)
        alpha_val = None
        if self.variant == "mlp":
            h_t = self.core(e_t)
            next_state = None
        elif self.variant == "gru":
            h_t = self.core(e_t, state)
            next_state = h_t
        elif self.variant == "lstm":
            h_t, c_t = self.core(e_t, state)
            next_state = (h_t, c_t)
        else:
            h_t, next_state, alpha_val = self.core.step(e_t, z_t, state)

        logits = self._fuse(e_t, h_t)
        return logits, next_state, alpha_val

    def forward_sequence(self, x_seq: torch.Tensor, z_seq: torch.Tensor, state=None):
        B, T, _ = x_seq.shape
        if state is None:
            state = self.init_state(B, x_seq.device, x_seq.dtype)

        e_seq = self.encoder(x_seq)
        alphas = None
        if self.variant == "mlp":
            h_seq = self.core(e_seq)
            next_state = None
        elif self.variant in ("adaptive_fnn", "adaptive_exp", "fixed_fnn_gated"):
            h_seq, next_state, alphas = self.core.forward_sequence(e_seq, z_seq, state)
        else:
            hs = []
            cur = state
            for t in range(T):
                if self.variant == "gru":
                    cur = self.core(e_seq[:, t, :], cur)
                    hs.append(cur)
                else:
                    h_t, c_t = self.core(e_seq[:, t, :], cur)
                    cur = (h_t, c_t)
                    hs.append(h_t)
            h_seq = torch.stack(hs, dim=1)
            next_state = cur

        logits = self._fuse(e_seq, h_seq)
        return logits, next_state, alphas


def run_cp3_streaming_model(
    ds: StreamDataset,
    variant: str = "adaptive_fnn",
    horizon: int = 32,
    dt: float = 0.5,
    fixed_alpha: float = 0.7,
    controller_mode: str = "hybrid",
    alpha_min: float = 0.25,
    hidden_dim: int = 64,
    seed: int = 42,
    init_epochs: int = 12,
    init_seq_len: int = 32,
    init_lr: float = 1e-3,
    online_lr: float = 1e-3,
    update_batch_size: int = 16,
    online_update: bool = True,
    adwin_delta: float = 0.002,
    device_str: str = "cpu",
) -> Tuple[np.ndarray, Dict[str, object]]:
    """
    Strictly leakage-free prequential evaluator for CP3 adaptive and baseline neural models.
    Tracks per-step alpha_t trajectories and ADWIN drift detections for full transparency.
    """
    set_all_seeds(seed)
    device = torch.device(device_str)
    use_log = "cicids" in ds.name.lower()
    scaler = CausalOnlineScaler(ds.X_train.shape[1], clip_val=10.0, use_signed_log=use_log)

    rss0 = _rss_mb()
    t0 = time.perf_counter()

    X_tr_np = scaler.fit_batch(ds.X_train.to_numpy(dtype=np.float64))
    y_tr_np = ds.y_train.astype(np.int64)

    model = AdaptiveFractionalSecurityNet(
        in_dim=ds.X_train.shape[1],
        hidden_dim=hidden_dim,
        variant=variant,
        horizon=horizon,
        dt=dt,
        fixed_alpha=fixed_alpha,
        controller_mode=controller_mode,
        alpha_min=alpha_min,
    ).to(device)

    counts = np.bincount(y_tr_np, minlength=2).astype(np.float32)
    weights = np.clip(counts.sum() / (2.0 * np.maximum(counts, 1.0)), 0.5, 5.0)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=init_lr)

    X_tr_t = torch.tensor(X_tr_np, dtype=torch.float32, device=device)
    y_tr_t = torch.tensor(y_tr_np, dtype=torch.long, device=device)
    n_tr = len(X_tr_t)

    # Neutral stationary drift indicator vector during offline warm-start
    z_neutral_single = torch.tensor([0.05, 0.05, 0.0, 0.0, 0.25], dtype=torch.float32, device=device)

    n_win = max(1, n_tr // init_seq_len)
    usable = n_win * init_seq_len
    if usable >= init_seq_len:
        X_win = X_tr_t[:usable].view(n_win, init_seq_len, -1)
        y_win = y_tr_t[:usable].view(n_win, init_seq_len)
    else:
        X_win = X_tr_t.unsqueeze(0)
        y_win = y_tr_t.unsqueeze(0)
        n_win = 1

    mb_win = 16
    model.train()
    for _ in range(init_epochs):
        for s in range(0, n_win, mb_win):
            bx = X_win[s : s + mb_win]
            by = y_win[s : s + mb_win]
            bz = z_neutral_single.view(1, 1, 5).expand(bx.shape[0], bx.shape[1], 5)
            optimizer.zero_grad(set_to_none=True)
            logits, _, _ = model.forward_sequence(bx, bz, state=None)
            loss = criterion(logits.reshape(-1, 2), by.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    # Warm-roll live state through tail of X_train
    model.eval()
    with torch.no_grad():
        tail_len = min(n_tr, max(horizon * 2, 128))
        bx_tail = X_tr_t[-tail_len:].unsqueeze(0)
        bz_tail = z_neutral_single.view(1, 1, 5).expand(1, tail_len, 5)
        _, live_state, _ = model.forward_sequence(bx_tail, bz_tail, state=None)
    live_state = model.detach_state(live_state)
    train_s = time.perf_counter() - t0

    # Phase 2: Strict causal prequential streaming on X_test
    online_opt = torch.optim.Adam(model.parameters(), lr=online_lr)
    online_crit = nn.CrossEntropyLoss()
    monitor = CausalDriftMonitor(adwin_delta=adwin_delta)

    X_te_raw = ds.X_test.to_numpy(dtype=np.float64)
    y_te = ds.y_test.astype(np.int64)
    n_te = len(y_te)
    y_pred = np.empty(n_te, dtype=np.int64)
    alpha_trace = np.full(n_te, np.nan, dtype=np.float32)

    infer_s = 0.0
    update_s = 0.0
    buf_x: List[np.ndarray] = []
    buf_z: List[np.ndarray] = []
    buf_y: List[int] = []
    state_at_buf_start = model.detach_state(live_state)

    t_stream0 = time.perf_counter()
    for idx in range(n_te):
        x_raw = X_te_raw[idx]
        x_scaled = scaler.transform_one(x_raw)
        z_cur = monitor.get_features()  # Strictly causal (steps 0..idx-1 only!)

        # 1. Predict BEFORE true label y_t is revealed
        ti0 = time.perf_counter()
        with torch.no_grad():
            xt = torch.from_numpy(x_scaled).unsqueeze(0).to(device)
            zt = torch.from_numpy(z_cur).unsqueeze(0).to(device)
            logits, live_state, a_t = model.forward_step(xt, zt, live_state)
            probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
            pred = int(np.argmax(probs))
            if a_t is not None:
                alpha_trace[idx] = float(a_t.item())
        infer_s += time.perf_counter() - ti0
        y_pred[idx] = pred

        # 2. Label y_t arrives -> causal monitor & scaler update + truncated-BPTT
        tu0 = time.perf_counter()
        monitor.update(idx, int(y_te[idx]), pred, probs)

        if online_update:
            scaler.update_one(x_raw)
            buf_x.append(x_scaled)
            buf_z.append(z_cur)
            buf_y.append(int(y_te[idx]))

            if len(buf_x) >= update_batch_size:
                model.train()
                bx = torch.tensor(np.stack(buf_x), dtype=torch.float32, device=device).unsqueeze(0)
                bz = torch.tensor(np.stack(buf_z), dtype=torch.float32, device=device).unsqueeze(0)
                by = torch.tensor(buf_y, dtype=torch.long, device=device)

                online_opt.zero_grad(set_to_none=True)
                logits_seq, updated_state, _ = model.forward_sequence(bx, bz, state=state_at_buf_start)
                loss = online_crit(logits_seq.squeeze(0), by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                online_opt.step()

                model.eval()
                live_state = model.detach_state(updated_state)
                state_at_buf_start = model.detach_state(updated_state)
                buf_x.clear()
                buf_z.clear()
                buf_y.clear()
        update_s += time.perf_counter() - tu0

    stream_s = time.perf_counter() - t_stream0
    rss1 = _rss_mb()

    n_params = sum(p.numel() for p in model.parameters())
    valid_a = alpha_trace[~np.isnan(alpha_trace)]
    return y_pred, {
        "train_time_s": train_s,
        "stream_time_s": stream_s,
        "infer_ms_per_sample": 1000.0 * infer_s / n_te,
        "update_ms_per_sample": 1000.0 * update_s / n_te,
        "ms_per_sample": 1000.0 * stream_s / n_te,
        "peak_mem_mb": max(rss0, rss1),
        "n_params": int(n_params),
        "alpha_mean": float(np.mean(valid_a)) if len(valid_a) else float("nan"),
        "alpha_std": float(np.std(valid_a)) if len(valid_a) else float("nan"),
        "alpha_min_obs": float(np.min(valid_a)) if len(valid_a) else float("nan"),
        "alpha_max_obs": float(np.max(valid_a)) if len(valid_a) else float("nan"),
        "adwin_drift_count": len(monitor.drift_events),
        "adwin_drift_events": monitor.drift_events,
        "alpha_trace": alpha_trace,
    }
