"""
Fixed-Order Fractional Neural Network (Caputo L1 Short-Memory Formulation)
and Capacity-Matched Streaming Neural Baselines (MLP, GRU, LSTM).

Mathematical Formulation (Continuous-Time Caputo FDE):
    ^C D_t^alpha h(t) = f_theta(h(t), e(t)),    h(0) = h_0,    alpha in (0, 1]

Discrete-Time L1 Short-Memory Discretization (horizon L, step size dt):
    h_t = sum_{k=1}^{L} w_k(alpha) * h_{t-k} + Gamma(2 - alpha) * (dt^alpha) * f_theta(h_{t-1}, e_t)

where:
    b_j = (j + 1)^(1 - alpha) - j^(1 - alpha)     for j = 0, 1, ..., L-1
    w_k = b_{k-1} - b_k > 0                       for k = 1, ..., L-1
    w_L = b_{L-1} > 0                             (tail anchor weight)
    sum_{k=1}^{L} w_k = 1                         (exact convex power-law history combination)

As alpha -> 1^-, w_1 -> 1, w_{k>=2} -> 0, and Gamma(2 - alpha) * dt^alpha -> dt,
smoothly recovering standard integer-order Euler dynamics:
    h_t = h_{t-1} + dt * f_theta(h_{t-1}, e_t).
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

from data_utils import CausalOnlineScaler, StreamDataset


def _rss_mb() -> float:
    """Zero-overhead current process resident memory (MB) on Linux."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0
    except Exception:
        pass
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def set_all_seeds(seed: int) -> None:
    """Set deterministic random seeds for NumPy and PyTorch."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def caputo_l1_weights(
    alpha: torch.Tensor,
    horizon: int,
    dt: float = 0.2,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute exact L1 Caputo Short-Memory weights w[0..L-1] and step scale.

    Parameters
    ----------
    alpha : torch.Tensor
        Scalar fractional order in (0, 1]. Differentiable via autograd.
    horizon : int
        Short-memory truncation length L >= 1.
    dt : float
        Discrete integration step size (Delta t > 0).

    Returns
    -------
    weights : torch.Tensor of shape (L,)
        Convex history weights summing to 1.0, ordered from most recent (h_{t-1})
        to oldest retained state (h_{t-L}).
    step_scale : torch.Tensor (scalar)
        Fractional innovation multiplier: Gamma(2 - alpha) * (dt ** alpha).
    """
    j = torch.arange(horizon, dtype=alpha.dtype, device=alpha.device)
    one_minus_a = 1.0 - alpha
    # Safe 0^(1-alpha) = 0 even at the exact integer limit alpha == 1.0 (avoiding 0**0 == 1)
    j_pow = torch.where(j == 0, torch.zeros_like(j), j.pow(one_minus_a))
    # b_j = (j + 1)^(1 - alpha) - j^(1 - alpha); guarantees b_0 == 1.0 for all alpha in (0, 1]
    b = (j + 1.0).pow(one_minus_a) - j_pow

    if horizon == 1:
        weights = b
    else:
        # w_1..w_{L-1} = b_0 - b_1, ..., b_{L-2} - b_{L-1}; w_L = b_{L-1}
        w_body = b[:-1] - b[1:]
        w_tail = b[-1:]
        weights = torch.cat([w_body, w_tail], dim=0)

    # Gamma(2 - alpha) computed via lgamma so gradients flow smoothly wrt alpha
    gamma_term = torch.exp(torch.lgamma(2.0 - alpha))
    step_scale = gamma_term * (dt ** alpha)
    return weights, step_scale


class CaputoL1Cell(nn.Module):
    """
    Discrete-time Fixed-Order Caputo L1 Fractional Neural Dynamical Cell.

    Evolves hidden state h_t in R^d using a ring buffer H_buf of shape (B, L, d)
    storing the past L hidden states [h_{t-1}, h_{t-2}, ..., h_{t-L}].

    Vector field f_theta(h, e):
        f_theta(h, e) = -gamma * h + tanh(W_h h + W_e e + b)
    where gamma = softplus(gamma_raw) >= 0 is a learnable dissipative damping term
    ensuring Bounded-Input Bounded-Output (BIBO) stability over infinite streams.
    """

    def __init__(
        self,
        hidden_dim: int,
        alpha: float = 0.7,
        horizon: int = 32,
        dt: float = 0.2,
        use_damping: bool = True,
        init_damping: float = 0.5,
        learnable_alpha: bool = False,
    ):
        super().__init__()
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        if horizon < 1:
            raise ValueError(f"horizon L must be >= 1, got {horizon}")

        self.hidden_dim = hidden_dim
        self.horizon = horizon
        self.dt = float(dt)
        self.use_damping = use_damping
        self.learnable_alpha = learnable_alpha

        # Keep alpha as buffer (fixed-order CP2) or learnable parameter (for gradient tests)
        if learnable_alpha:
            self.alpha = nn.Parameter(torch.tensor(float(alpha), dtype=torch.float32))
            self.register_buffer("_cached_weights", None, persistent=False)
            self.register_buffer("_cached_scale", None, persistent=False)
        else:
            a_buf = torch.tensor(float(alpha), dtype=torch.float32)
            self.register_buffer("alpha", a_buf)
            w_init, s_init = caputo_l1_weights(a_buf, horizon, self.dt)
            self.register_buffer("_cached_weights", w_init, persistent=False)
            self.register_buffer("_cached_scale", s_init, persistent=False)

        # Vector field linear projections: W_h h + W_e e + b
        self.lin_h = nn.Linear(hidden_dim, hidden_dim)
        self.lin_e = nn.Linear(hidden_dim, hidden_dim, bias=False)

        # Learnable positive damping rate gamma = softplus(gamma_raw)
        if use_damping:
            # Inverse softplus so initial softplus(gamma_raw) == init_damping
            raw_val = math.log(math.expm1(max(init_damping, 1e-4)))
            self.gamma_raw = nn.Parameter(torch.full((hidden_dim,), raw_val, dtype=torch.float32))
        else:
            self.register_parameter("gamma_raw", None)

    def init_history(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Create zero-initialized history buffer H_buf of shape (batch_size, L, hidden_dim)."""
        return torch.zeros(batch_size, self.horizon, self.hidden_dim, device=device, dtype=dtype)

    def vector_field(self, h_prev: torch.Tensor, e_t: torch.Tensor) -> torch.Tensor:
        """Evaluate f_theta(h_{t-1}, e_t) = -gamma * h_{t-1} + tanh(W_h h + W_e e + b)."""
        drive = torch.tanh(self.lin_h(h_prev) + self.lin_e(e_t))
        if self.use_damping and self.gamma_raw is not None:
            gamma = F.softplus(self.gamma_raw)
            return -gamma * h_prev + drive
        return drive

    def _get_weights_and_scale(self, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return cached fixed-order weights (fast path) or recompute differentiably if alpha is learnable."""
        if (not self.learnable_alpha) and (self._cached_weights is not None) and (self._cached_weights.dtype == dtype):
            return self._cached_weights, self._cached_scale
        return caputo_l1_weights(self.alpha.to(dtype=dtype), self.horizon, self.dt)

    def step(
        self,
        e_t: torch.Tensor,
        h_buf: torch.Tensor,
        weights: Optional[torch.Tensor] = None,
        step_scale: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Advance fractional state by one discrete time step.

        Parameters
        ----------
        e_t : torch.Tensor of shape (B, d)
            Encoded observation at current step t.
        h_buf : torch.Tensor of shape (B, L, d)
            Past L hidden states ordered [h_{t-1}, h_{t-2}, ..., h_{t-L}].

        Returns
        -------
        h_new : torch.Tensor of shape (B, d)
        next_buf : torch.Tensor of shape (B, L, d)
        """
        if weights is None or step_scale is None:
            weights, step_scale = self._get_weights_and_scale(e_t.dtype)

        h_prev = h_buf[:, 0, :]  # Most recent state h_{t-1}
        # Non-local power-law history combination: sum_{k=1}^L w_k * h_{t-k}
        h_hist = torch.einsum("l,bld->bd", weights, h_buf)
        # Caputo L1 explicit state update
        f_val = self.vector_field(h_prev, e_t)
        h_new = h_hist + step_scale * f_val

        # Shift history buffer causally: prepend h_new, drop oldest h_{t-L}
        if self.horizon == 1:
            next_buf = h_new.unsqueeze(1)
        else:
            next_buf = torch.cat([h_new.unsqueeze(1), h_buf[:, :-1, :]], dim=1)
        return h_new, next_buf

    def forward_sequence(
        self,
        e_seq: torch.Tensor,
        h_buf: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Roll out fractional dynamics across a contiguous sequence e_seq of shape (B, T, d).
        Precomputes fixed-order L1 weights once per sequence call for efficiency.
        """
        B, T, _ = e_seq.shape
        if h_buf is None:
            h_buf = self.init_history(B, e_seq.device, e_seq.dtype)

        weights, step_scale = self._get_weights_and_scale(e_seq.dtype)
        outputs = []
        for t in range(T):
            h_t, h_buf = self.step(e_seq[:, t, :], h_buf, weights=weights, step_scale=step_scale)
            outputs.append(h_t)
        return torch.stack(outputs, dim=1), h_buf


class StreamingSecurityNet(nn.Module):
    """
    Unified capacity-matched streaming classifier supporting four dynamical backbones:
      - 'mlp'       : Feedforward residual block (no temporal hidden state)
      - 'gru'       : Standard GRUCell (exponential gated memory)
      - 'lstm'      : Standard LSTMCell (gated memory cell)
      - 'fractional': Fixed-Order Caputo L1 Fractional Cell (power-law memory)

    Architecture (identical encoder and classifier head across all 4 backbones):
      Input x_t (in_dim)
        -> Encoder: Linear(in_dim -> d) + LayerNorm(d) + GELU  => e_t
        -> Dynamical Backbone: evolves hidden state h_t from (e_t, state)
        -> Fusion: LayerNorm(e_t + h_t)
        -> Output Head: Linear(d -> 2)                         => class logits
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 64,
        backbone: str = "fractional",
        alpha: float = 0.7,
        horizon: int = 32,
        dt: float = 0.2,
        use_damping: bool = True,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.backbone_type = backbone.lower()

        # Shared feature encoder
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        # Select dynamical core
        if self.backbone_type == "mlp":
            self.core = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )
        elif self.backbone_type == "gru":
            self.core = nn.GRUCell(hidden_dim, hidden_dim)
        elif self.backbone_type == "lstm":
            self.core = nn.LSTMCell(hidden_dim, hidden_dim)
        elif self.backbone_type == "fractional":
            self.core = CaputoL1Cell(
                hidden_dim=hidden_dim,
                alpha=alpha,
                horizon=horizon,
                dt=dt,
                use_damping=use_damping,
            )
        else:
            raise ValueError(f"Unknown backbone: {backbone}")

        # Shared fusion norm and binary classification head
        self.fusion_norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, 2)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32):
        """Return zero-initialized recurrent/fractional state for the selected backbone."""
        if self.backbone_type == "mlp":
            return None
        if self.backbone_type == "gru":
            return torch.zeros(batch_size, self.hidden_dim, device=device, dtype=dtype)
        if self.backbone_type == "lstm":
            h0 = torch.zeros(batch_size, self.hidden_dim, device=device, dtype=dtype)
            c0 = torch.zeros(batch_size, self.hidden_dim, device=device, dtype=dtype)
            return (h0, c0)
        if self.backbone_type == "fractional":
            return self.core.init_history(batch_size, device=device, dtype=dtype)
        raise ValueError(self.backbone_type)

    def detach_state(self, state):
        """Detach hidden state from autograd graph for truncated BPTT."""
        if state is None:
            return None
        if isinstance(state, tuple):
            return tuple(s.detach() for s in state)
        return state.detach()

    def forward_step(self, x_t: torch.Tensor, state):
        """Process a single streaming time step x_t of shape (B, in_dim)."""
        e_t = self.encoder(x_t)
        if self.backbone_type == "mlp":
            h_t = self.core(e_t)
            next_state = None
        elif self.backbone_type == "gru":
            h_t = self.core(e_t, state)
            next_state = h_t
        elif self.backbone_type == "lstm":
            h_t, c_t = self.core(e_t, state)
            next_state = (h_t, c_t)
        elif self.backbone_type == "fractional":
            h_t, next_state = self.core.step(e_t, state)
        else:
            raise ValueError(self.backbone_type)

        fused = self.fusion_norm(e_t + h_t)
        logits = self.head(fused)
        return logits, next_state, h_t

    def forward_sequence(self, x_seq: torch.Tensor, state=None):
        """
        Process a chronological sequence x_seq of shape (B, T, in_dim).
        Returns logits of shape (B, T, 2) and final state.
        """
        B, T, _ = x_seq.shape
        if state is None:
            state = self.init_state(B, x_seq.device, x_seq.dtype)

        e_seq = self.encoder(x_seq)  # Vectorized across (B, T)

        if self.backbone_type == "mlp":
            h_seq = self.core(e_seq)
            next_state = None
        elif self.backbone_type == "fractional":
            h_seq, next_state = self.core.forward_sequence(e_seq, state)
        else:
            hs = []
            cur = state
            for t in range(T):
                if self.backbone_type == "gru":
                    cur = self.core(e_seq[:, t, :], cur)
                    hs.append(cur)
                elif self.backbone_type == "lstm":
                    h_t, c_t = self.core(e_seq[:, t, :], cur)
                    cur = (h_t, c_t)
                    hs.append(h_t)
            h_seq = torch.stack(hs, dim=1)
            next_state = cur

        logits = self.head(self.fusion_norm(e_seq + h_seq))
        return logits, next_state


def run_streaming_neural_model(
    ds: StreamDataset,
    backbone: str = "fractional",
    alpha: float = 0.7,
    horizon: int = 32,
    dt: float = 0.2,
    hidden_dim: int = 64,
    use_damping: bool = True,
    seed: int = 42,
    init_epochs: int = 12,
    init_seq_len: int = 32,
    init_lr: float = 1e-3,
    online_lr: float = 1e-3,
    update_batch_size: int = 16,
    device_str: str = "cpu",
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Leakage-free prequential (test-then-train) runner for StreamingSecurityNet.

    Phase 1 (Chronological Warm-Start on X_train):
      - Fits CausalOnlineScaler strictly on X_train.
      - Trains over chronological chunks of length `init_seq_len` (carrying detached
        hidden states across chunks so stateful models learn real temporal dynamics).

    Phase 2 (Strict Prequential Streaming on X_test):
      - For each arriving sample x_t:
          1. Standardize x_t causally using ONLY past statistics (0..t-1).
          2. Predict y_hat_t BEFORE seeing true label y_t (advancing live hidden state).
          3. Reveal y_t, update scaler with x_t, and append (x_scaled, y_t) to buffer.
          4. Every `update_batch_size` samples, run 1 truncated-BPTT Adam update over
             the buffered causal sequence starting from the saved detached pre-batch state.
    """
    set_all_seeds(seed)
    device = torch.device(device_str)
    use_log = "cicids" in ds.name.lower()
    scaler = CausalOnlineScaler(ds.X_train.shape[1], clip_val=10.0, use_signed_log=use_log)

    rss0 = _rss_mb()
    t0 = time.perf_counter()

    # Phase 1: Warm-start preprocessing & chronological sequence training
    X_tr_np = scaler.fit_batch(ds.X_train.to_numpy(dtype=np.float64))
    y_tr_np = ds.y_train.astype(np.int64)

    model = StreamingSecurityNet(
        in_dim=ds.X_train.shape[1],
        hidden_dim=hidden_dim,
        backbone=backbone,
        alpha=alpha,
        horizon=horizon,
        dt=dt,
        use_damping=use_damping,
    ).to(device)

    # Balanced class weights computed strictly from warm-start split X_train
    counts = np.bincount(y_tr_np, minlength=2).astype(np.float32)
    weights = counts.sum() / (2.0 * np.maximum(counts, 1.0))
    # Cap extreme weights (e.g. 1.45% attack rate in HF Mon+Tue-AM) for gradient stability
    weights = np.clip(weights, 0.5, 5.0)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=init_lr)

    X_tr_t = torch.tensor(X_tr_np, dtype=torch.float32, device=device)
    y_tr_t = torch.tensor(y_tr_np, dtype=torch.long, device=device)
    n_tr = len(X_tr_t)

    # Build contiguous chronological windows for batched warm-start on GPU/CPU
    # Shape: (n_windows, seq_len, in_dim)
    n_win = max(1, n_tr // init_seq_len)
    usable = n_win * init_seq_len
    if usable >= init_seq_len:
        X_win = X_tr_t[:usable].view(n_win, init_seq_len, -1)
        y_win = y_tr_t[:usable].view(n_win, init_seq_len)
    else:
        X_win = X_tr_t.unsqueeze(0)
        y_win = y_tr_t.unsqueeze(0)
        n_win = 1

    mb_windows = 16
    model.train()
    for _ in range(init_epochs):
        for s in range(0, n_win, mb_windows):
            bx = X_win[s : s + mb_windows]
            by = y_win[s : s + mb_windows]
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model.forward_sequence(bx, state=None)
            loss = criterion(logits.reshape(-1, 2), by.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    # Roll hidden state cleanly through the tail of X_train so streaming starts warm
    model.eval()
    with torch.no_grad():
        tail_len = min(n_tr, max(horizon * 2, 128))
        _, live_state = model.forward_sequence(X_tr_t[-tail_len:].unsqueeze(0), state=None)
    live_state = model.detach_state(live_state)
    train_s = time.perf_counter() - t0

    # Phase 2: Strict prequential streaming on X_test
    online_opt = torch.optim.Adam(model.parameters(), lr=online_lr)
    online_crit = nn.CrossEntropyLoss()

    X_te_raw = ds.X_test.to_numpy(dtype=np.float64)
    y_te = ds.y_test.astype(np.int64)
    n_te = len(y_te)
    y_pred = np.empty(n_te, dtype=np.int64)

    infer_s = 0.0
    update_s = 0.0
    grad_norms: List[float] = []
    state_norms: List[float] = []

    buf_x: List[np.ndarray] = []
    buf_y: List[int] = []
    state_at_buf_start = model.detach_state(live_state)

    t_stream0 = time.perf_counter()
    for idx in range(n_te):
        x_raw = X_te_raw[idx]
        x_scaled = scaler.transform_one(x_raw)

        # 1. Predict BEFORE observing label y_t
        ti0 = time.perf_counter()
        model.eval()
        with torch.no_grad():
            xt = torch.from_numpy(x_scaled).unsqueeze(0).to(device)
            logits, live_state, h_t = model.forward_step(xt, live_state)
            pred = int(torch.argmax(logits, dim=-1).item())
        infer_s += time.perf_counter() - ti0
        y_pred[idx] = pred

        if idx % 200 == 0:
            state_norms.append(float(h_t.norm().item()))

        # 2. Label y_t arrives -> causal scaler update + online truncated-BPTT step
        tu0 = time.perf_counter()
        scaler.update_one(x_raw)
        buf_x.append(x_scaled)
        buf_y.append(int(y_te[idx]))

        if len(buf_x) >= update_batch_size:
            model.train()
            bx = torch.tensor(np.stack(buf_x), dtype=torch.float32, device=device).unsqueeze(0)
            by = torch.tensor(buf_y, dtype=torch.long, device=device)

            online_opt.zero_grad(set_to_none=True)
            logits_seq, updated_state = model.forward_sequence(bx, state=state_at_buf_start)
            loss = online_crit(logits_seq.squeeze(0), by)
            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            online_opt.step()

            grad_norms.append(gnorm)
            # Carry freshly updated detached state into the next mini-batch
            live_state = model.detach_state(updated_state)
            state_at_buf_start = model.detach_state(updated_state)
            buf_x.clear()
            buf_y.clear()
        update_s += time.perf_counter() - tu0

    stream_s = time.perf_counter() - t_stream0
    rss1 = _rss_mb()

    n_params = sum(p.numel() for p in model.parameters())
    return y_pred, {
        "train_time_s": train_s,
        "stream_time_s": stream_s,
        "infer_ms_per_sample": 1000.0 * infer_s / n_te,
        "update_ms_per_sample": 1000.0 * update_s / n_te,
        "ms_per_sample": 1000.0 * stream_s / n_te,
        "peak_mem_mb": max(rss0, rss1),
        "n_params": int(n_params),
        "mean_grad_norm": float(np.mean(grad_norms)) if grad_norms else 0.0,
        "max_grad_norm": float(np.max(grad_norms)) if grad_norms else 0.0,
        "max_state_norm": float(np.max(state_norms)) if state_norms else 0.0,
        "has_nan": bool(np.isnan(grad_norms).any() or np.isnan(state_norms).any()),
    }
