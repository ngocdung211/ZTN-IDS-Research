"""
Checkpoint 1 (Task F) — Mathematical & Computational Feasibility Verification.

Verifies on local hardware (PyTorch + CUDA):
  1. Analytical convergence of Caputo L1 and Grunwald-Letnikov (GL) solvers on
     the linear fractional IVP:
         ^C D_t^alpha y(t) = -lambda * y(t),  y(0) = 1
     whose exact analytical solution is the Mittag-Leffler function:
         y(t) = E_alpha(-lambda * t^alpha) = sum_{k=0}^inf (-lambda * t^alpha)^k / Gamma(alpha*k + 1)
  2. Convergence to integer-order limit e^{-lambda t} as alpha -> 1^-.
  3. Differentiability (PyTorch autograd vs central finite differences) wrt both
     fractional order `alpha` and dynamics parameter `lambda`.
  4. Per-step streaming latency & memory scaling for:
       - Truncated Short-Memory GL / L1 (horizons L in {16, 32, 64, 128, 256})
       - Sum-of-Exponentials (SOE) / Multi-Pole Power-Law Approximation (M=12 modes)
     on CPU and CUDA (RTX 3060).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import gamma as scipy_gamma

OUT_DIR = Path(__file__).resolve().parent.parent / "results" / "cp1"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def mittag_leffler(alpha: float, z: np.ndarray, n_terms: int = 120) -> np.ndarray:
    """High-precision series evaluation of E_alpha(z) for moderate |z| <= 5."""
    z = np.asarray(z, dtype=np.float64)
    res = np.zeros_like(z, dtype=np.float64)
    for k in range(n_terms):
        term = (z ** k) / scipy_gamma(alpha * k + 1.0)
        res += term
        if np.max(np.abs(term)) < 1e-15:
            break
    return res


def solve_caputo_l1_linear(alpha: torch.Tensor, lam: torch.Tensor, T: float, N: int) -> torch.Tensor:
    """
    Implicit/Semi-implicit L1 discretization (Lin & Xu, 2007; Sun & Wu, 2006) of:
        ^C D_t^alpha y(t) = -lam * y(t),  y(0) = 1
    Fully differentiable in PyTorch wrt both `alpha` and `lam`!
    At step n >= 1 with uniform step h = T / N:
        (h^{-alpha} / Gamma(2 - alpha)) * [b_0 y_n - sum_{k=1}^{n-1} (b_{n-k-1} - b_{n-k}) y_k - b_{n-1} y_0] = -lam * y_n
    where b_j = (j+1)^{1-alpha} - j^{1-alpha}.
    """
    h = T / N
    coef = (h ** (-alpha)) / torch.exp(torch.lgamma(2.0 - alpha))
    j = torch.arange(N, dtype=alpha.dtype, device=alpha.device)
    b = (j + 1.0).pow(1.0 - alpha) - j.pow(1.0 - alpha)  # b_0 = 1.0

    ys = [torch.ones((), dtype=alpha.dtype, device=alpha.device)]
    denom = coef * b[0] + lam
    for n in range(1, N + 1):
        # History sum: sum_{k=1}^{n-1} (b_{n-1-k} - b_{n-k}) * y_k + b_{n-1} * y_0
        hist = b[n - 1] * ys[0]
        if n > 1:
            # weights for k=1..n-1: w_k = b[n-1-k] - b[n-k]
            w = b[: n - 1].flip(0) - b[1:n].flip(0)
            y_prev = torch.stack(ys[1:n])
            hist = hist + torch.dot(w, y_prev)
        y_n = (coef * hist) / denom
        ys.append(y_n)
    return torch.stack(ys)


def solve_gl_explicit_linear(alpha: float, lam: float, T: float, N: int) -> np.ndarray:
    """
    Grunwald-Letnikov discretization for Caputo-type linear IVP:
        h^{-alpha} sum_{j=0}^n w_j (y_{n-j} - y_0) = -lam * y_n
    with GL binomial weights w_0 = 1, w_j = (1 - (alpha + 1)/j) * w_{j-1}.
    """
    h = T / N
    c = h ** (-alpha)
    w = np.empty(N + 1, dtype=np.float64)
    w[0] = 1.0
    for j in range(1, N + 1):
        w[j] = w[j - 1] * (1.0 - (alpha + 1.0) / j)
    y = np.empty(N + 1, dtype=np.float64)
    y[0] = 1.0
    for n in range(1, N + 1):
        # c * [ y_n - y_0 + sum_{j=1}^n w_j (y_{n-j} - y_0) ] = -lam * y_n
        hist = np.dot(w[1 : n + 1], y[n - 1 :: -1] - y[0])
        y[n] = (c * (y[0] - hist)) / (c + lam)
    return y


def benchmark_streaming_overhead(hidden_dim: int = 64, batch_size: int = 1, n_steps: int = 1000) -> list:
    """Benchmark per-step forward latency of truncated L1/GL fractional state update vs exponential/GRU."""
    results = []
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev_name in devices:
        device = torch.device(dev_name)
        W_h = torch.randn(hidden_dim, hidden_dim, device=device) * (1.0 / math.sqrt(hidden_dim))
        W_x = torch.randn(19, hidden_dim, device=device) * (1.0 / math.sqrt(19))
        x_seq = torch.randn(n_steps, batch_size, 19, device=device)

        # 1. Integer-order leaky state (baseline non-fractional)
        h = torch.zeros(batch_size, hidden_dim, device=device)
        if dev_name == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            for t in range(n_steps):
                f = torch.tanh(h @ W_h + x_seq[t] @ W_x)
                h = 0.8 * h + 0.2 * f
        if dev_name == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        results.append({
            "device": dev_name,
            "method": "Integer Leaky (L=1)",
            "horizon_or_modes": 1,
            "ms_per_step": 1000.0 * dt / n_steps,
            "state_floats": hidden_dim,
        })

        # 2. Truncated Short-Memory Caputo/GL for horizons L
        for L in [16, 32, 64, 128, 256]:
            # Precompute positive L1/GL weights of length L
            alpha = 0.7
            j = torch.arange(L, dtype=torch.float32, device=device)
            b = (j + 1.0).pow(1.0 - alpha) - j.pow(1.0 - alpha)
            w = torch.empty(L, dtype=torch.float32, device=device)
            w[0] = b[0] - b[1] if L > 1 else b[0]
            if L > 2:
                w[1 : L - 1] = b[1 : L - 1] - b[2:L]
            w[L - 1] = b[L - 1]
            # Ring buffer: [L, batch_size, hidden_dim]
            buf = torch.zeros(L, batch_size, hidden_dim, device=device)
            if dev_name == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                for t in range(n_steps):
                    h_cur = buf[0]
                    f = torch.tanh(h_cur @ W_h + x_seq[t] @ W_x)
                    hist = torch.einsum("l,lbh->bh", w, buf)
                    h_new = hist + 0.2 * f
                    # shift ring buffer
                    buf = torch.roll(buf, shifts=1, dims=0)
                    buf[0] = h_new
            if dev_name == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            results.append({
                "device": dev_name,
                "method": f"Short-Memory L1 (L={L})",
                "horizon_or_modes": L,
                "ms_per_step": 1000.0 * dt / n_steps,
                "state_floats": L * hidden_dim,
            })

        # 3. Sum-of-Exponentials (SOE) recursive O(M) memory approximation (M=12 modes)
        M = 12
        decay = torch.exp(-torch.logspace(-3, 1, M, device=device)).view(M, 1, 1)
        weights_m = torch.ones(M, device=device) / M
        z_modes = torch.zeros(M, batch_size, hidden_dim, device=device)
        h = torch.zeros(batch_size, hidden_dim, device=device)
        if dev_name == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            for t in range(n_steps):
                f = torch.tanh(h @ W_h + x_seq[t] @ W_x)
                z_modes = decay * z_modes + f.unsqueeze(0)
                h = torch.einsum("m,mbh->bh", weights_m, z_modes)
        if dev_name == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        results.append({
            "device": dev_name,
            "method": f"SOE Recursive (M={M})",
            "horizon_or_modes": M,
            "ms_per_step": 1000.0 * dt / n_steps,
            "state_floats": M * hidden_dim,
        })
    return results


def main() -> None:
    report = {}
    T = 1.0
    lam_val = 1.0

    # 1. Convergence study for Caputo L1 & GL against exact Mittag-Leffler solution
    conv_table = []
    for alpha_val in [0.5, 0.7, 0.9, 0.999]:
        for N in [20, 40, 80, 160]:
            ts = np.linspace(0.0, T, N + 1)
            y_exact = mittag_leffler(alpha_val, -lam_val * (ts ** alpha_val))
            y_l1 = solve_caputo_l1_linear(
                torch.tensor(alpha_val, dtype=torch.float64),
                torch.tensor(lam_val, dtype=torch.float64),
                T,
                N,
            ).numpy()
            y_gl = solve_gl_explicit_linear(alpha_val, lam_val, T, N)
            err_l1 = float(np.max(np.abs(y_l1 - y_exact)))
            err_gl = float(np.max(np.abs(y_gl - y_exact)))
            conv_table.append({
                "alpha": alpha_val,
                "N": N,
                "h": T / N,
                "max_err_L1": err_l1,
                "max_err_GL": err_gl,
                "y_T_exact": float(y_exact[-1]),
                "y_T_L1": float(y_l1[-1]),
            })
    report["convergence"] = conv_table

    # Estimate empirical convergence order p = log2(err(N)/err(2N)) for L1 (theory: 2 - alpha for smooth, ~1 for nonsmooth t^alpha)
    orders = {}
    for alpha_val in [0.5, 0.7, 0.9]:
        sub = [r for r in conv_table if r["alpha"] == alpha_val]
        e80 = [r["max_err_L1"] for r in sub if r["N"] == 80][0]
        e160 = [r["max_err_L1"] for r in sub if r["N"] == 160][0]
        orders[str(alpha_val)] = round(math.log2(e80 / e160), 3)
    report["empirical_L1_order_80_to_160"] = orders

    # 2. Integer-order limit check: alpha -> 1^- vs e^{-t}
    ts = np.linspace(0.0, T, 161)
    y_exp = np.exp(-lam_val * ts)
    y_999 = solve_caputo_l1_linear(
        torch.tensor(0.999, dtype=torch.float64),
        torch.tensor(lam_val, dtype=torch.float64),
        T,
        160,
    ).numpy()
    report["integer_limit_check"] = {
        "alpha": 0.999,
        "N": 160,
        "max_abs_diff_vs_exp_minus_t": float(np.max(np.abs(y_999 - y_exp))),
        "y_T_exp": float(y_exp[-1]),
        "y_T_alpha_0.999": float(y_999[-1]),
    }

    # 3. PyTorch Autograd vs Central Finite Difference Check wrt alpha and lam
    alpha_t = torch.tensor(0.7, dtype=torch.float64, requires_grad=True)
    lam_t = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    y_pred = solve_caputo_l1_linear(alpha_t, lam_t, T=1.0, N=40)
    loss = torch.sum(y_pred ** 2)
    loss.backward()
    grad_alpha_auto = float(alpha_t.grad.item())
    grad_lam_auto = float(lam_t.grad.item())

    eps = 1e-6
    with torch.no_grad():
        lp = torch.sum(solve_caputo_l1_linear(torch.tensor(0.7 + eps, dtype=torch.float64), torch.tensor(1.0, dtype=torch.float64), 1.0, 40) ** 2).item()
        lm = torch.sum(solve_caputo_l1_linear(torch.tensor(0.7 - eps, dtype=torch.float64), torch.tensor(1.0, dtype=torch.float64), 1.0, 40) ** 2).item()
        grad_alpha_fd = (lp - lm) / (2 * eps)

        lp2 = torch.sum(solve_caputo_l1_linear(torch.tensor(0.7, dtype=torch.float64), torch.tensor(1.0 + eps, dtype=torch.float64), 1.0, 40) ** 2).item()
        lm2 = torch.sum(solve_caputo_l1_linear(torch.tensor(0.7, dtype=torch.float64), torch.tensor(1.0 - eps, dtype=torch.float64), 1.0, 40) ** 2).item()
        grad_lam_fd = (lp2 - lm2) / (2 * eps)

    report["gradient_verification"] = {
        "grad_alpha_autograd": grad_alpha_auto,
        "grad_alpha_finite_diff": grad_alpha_fd,
        "grad_alpha_rel_err": abs(grad_alpha_auto - grad_alpha_fd) / max(1e-12, abs(grad_alpha_fd)),
        "grad_lam_autograd": grad_lam_auto,
        "grad_lam_finite_diff": grad_lam_fd,
        "grad_lam_rel_err": abs(grad_lam_auto - grad_lam_fd) / max(1e-12, abs(grad_lam_fd)),
    }

    # 4. Streaming Latency Benchmark
    report["streaming_latency_benchmark"] = benchmark_streaming_overhead(hidden_dim=64, batch_size=1, n_steps=1000)

    out_json = OUT_DIR / "math_feasibility_results.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
