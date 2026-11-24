"""
Checkpoint 2 (Task C) — Comprehensive 6-Test Numerical & Mathematical Validation Suite
for the Fixed-Order Caputo L1 Fractional Neural Network (src/fractional_nn.py).

Tests executed:
  1. Smooth analytical convergence (y(t) = t^2): verifies theoretical O(h^(2-alpha)) L1 rate.
  2. Non-smooth Mittag-Leffler IVP (^C D^alpha y = -y) + third-party FDEint (PECE) cross-check.
  3. Integer-order limit check (alpha -> 1^-): CaputoL1Cell vs exact Euler residual dynamics.
  4. Autograd vs. Central Finite Difference gradient check (float64) wrt x, weights, and alpha.
  5. 5,000-step long-horizon stability & gradient norm check (damped vs undamped failure mode).
  6. Short-Memory truncation error (L = 4..256) + CPU vs RTX 3060 GPU latency/memory scaling.

Outputs:
  - results/cp2/cp2_numerical_validation.json
  - results/cp2/cp2_numerical_validation.png
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.special import gamma as scipy_gamma

from FDEint import FDEint as fdeint_pece
from fractional_nn import CaputoL1Cell, StreamingSecurityNet, caputo_l1_weights

OUT_DIR = Path(__file__).resolve().parent.parent / "results" / "cp2"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def mittag_leffler(alpha: float, z: np.ndarray, n_terms: int = 120) -> np.ndarray:
    """High-precision series evaluation of E_alpha(z) for moderate |z|."""
    z = np.asarray(z, dtype=np.float64)
    res = np.zeros_like(z, dtype=np.float64)
    for k in range(n_terms):
        term = (z ** k) / scipy_gamma(alpha * k + 1.0)
        res += term
        if np.max(np.abs(term)) < 1e-15:
            break
    return res


def test1_smooth_l1_convergence() -> dict:
    """
    Test 1: Verify exact O(h^(2-alpha)) L1 convergence on smooth solution y(t) = t^2,
    whose exact Caputo derivative is ^C D^alpha (t^2) = 2 / Gamma(3 - alpha) * t^(2 - alpha).
    We solve ^C D^alpha y(t) = f(t) explicitly via our caputo_l1_weights routine!
    """
    rows = []
    orders = {}
    T = 1.0
    for alpha_val in [0.3, 0.5, 0.7, 0.9]:
        a_t = torch.tensor(alpha_val, dtype=torch.float64)
        errs = {}
        for N in [20, 40, 80, 160, 320]:
            h = T / N
            ts = torch.linspace(0.0, T, N + 1, dtype=torch.float64)
            y_exact = ts ** 2
            # Exact RHS at grid points t_n
            rhs = (2.0 / scipy_gamma(3.0 - alpha_val)) * (ts ** (2.0 - alpha_val))

            # Full-history L1 weights from our production function caputo_l1_weights
            # At step n, we use L=n exact L1 weights (no truncation)
            ys = [torch.tensor(0.0, dtype=torch.float64)]
            for n in range(1, N + 1):
                w, scale = caputo_l1_weights(a_t, horizon=n, dt=h)
                # History vector [y_{n-1}, y_{n-2}, ..., y_0]
                h_vec = torch.stack(ys[::-1])
                y_n = torch.dot(w, h_vec) + scale * rhs[n]
                ys.append(y_n)
            y_num = torch.stack(ys)
            max_err = float(torch.max(torch.abs(y_num - y_exact)).item())
            errs[N] = max_err
            rows.append({"alpha": alpha_val, "N": N, "h": h, "max_err": max_err})

        emp_order = math.log2(errs[160] / errs[320])
        orders[str(alpha_val)] = {
            "empirical_order_160_to_320": round(emp_order, 3),
            "theoretical_order_2_minus_alpha": round(2.0 - alpha_val, 3),
            "err_N320": errs[320],
        }
    return {"table": rows, "orders": orders}


def test2_mittag_leffler_and_fdeint_crosscheck() -> dict:
    """
    Test 2: Cross-validate our L1 Caputo scheme against BOTH the exact Mittag-Leffler
    analytical solution E_alpha(-t^alpha) AND third-party FDEint 0.1.3 (PECE solver).
    """
    results = []
    T = 1.0
    N = 100
    h = T / N
    ts_np = np.linspace(0.0, T, N + 1)
    ts_t = torch.linspace(0.0, T, N + 1, dtype=torch.float64)

    for alpha_val in [0.5, 0.7, 0.9]:
        y_exact = mittag_leffler(alpha_val, -(ts_np ** alpha_val))

        # Our explicit/semi-implicit L1 scheme using caputo_l1_weights
        a_t = torch.tensor(alpha_val, dtype=torch.float64)
        ys = [torch.tensor(1.0, dtype=torch.float64)]
        for n in range(1, N + 1):
            w, scale = caputo_l1_weights(a_t, horizon=n, dt=h)
            h_vec = torch.stack(ys[::-1])
            # Implicit step: y_n = sum w_k y_{n-k} - scale * y_n => y_n = hist / (1 + scale)
            y_n = torch.dot(w, h_vec) / (1.0 + scale)
            ys.append(y_n)
        y_l1 = torch.stack(ys).numpy()

        # Third-party FDEint 0.1.3 (PECE predictor-corrector)
        y0 = torch.tensor([1.0], dtype=torch.float64)
        sol_pece = fdeint_pece(
            lambda t, y: -y,
            ts_t,
            y0,
            alpha=alpha_val,
            h=h,
            dtype=torch.float64,
        )[0, :, 0].numpy()

        results.append({
            "alpha": alpha_val,
            "N": N,
            "y_T_exact": float(y_exact[-1]),
            "y_T_L1": float(y_l1[-1]),
            "y_T_FDEint_PECE": float(sol_pece[-1]),
            "max_err_L1_vs_exact": float(np.max(np.abs(y_l1 - y_exact))),
            "max_err_PECE_vs_exact": float(np.max(np.abs(sol_pece - y_exact))),
            "max_diff_L1_vs_PECE": float(np.max(np.abs(y_l1 - sol_pece))),
        })
    return {"crosscheck": results}


def test3_integer_order_limit() -> dict:
    """
    Test 3: Verify that CaputoL1Cell smoothly converges to exact integer-order Euler
    dynamics h_t = h_{t-1} + dt * f_theta(h_{t-1}, e_t) as alpha -> 1^-.
    """
    torch.manual_seed(0)
    d = 16
    T = 40
    dt = 0.2
    e_seq = torch.randn(2, T, d, dtype=torch.float64)

    # Build reference CaputoL1Cell at alpha = 1.0 (exact Euler)
    cell_ref = CaputoL1Cell(hidden_dim=d, alpha=1.0, horizon=32, dt=dt).double()
    with torch.no_grad():
        # Manual exact Euler rollout
        h_euler_list = []
        h_cur = torch.zeros(2, d, dtype=torch.float64)
        for t in range(T):
            f_val = cell_ref.vector_field(h_cur, e_seq[:, t, :])
            h_cur = h_cur + dt * f_val
            h_euler_list.append(h_cur)
        h_euler = torch.stack(h_euler_list, dim=1)

    diffs = []
    ref_weights = {k: v for k, v in cell_ref.state_dict().items() if k != "alpha"}
    for alpha_val in [0.9, 0.99, 0.999, 0.9999, 1.0]:
        cell = CaputoL1Cell(hidden_dim=d, alpha=alpha_val, horizon=32, dt=dt).double()
        cell.load_state_dict(ref_weights, strict=False)
        with torch.no_grad():
            h_frac, _ = cell.forward_sequence(e_seq)
        max_diff = float(torch.max(torch.abs(h_frac - h_euler)).item())
        diffs.append({"alpha": alpha_val, "max_abs_diff_vs_euler": max_diff})
    return {"limit_sweep": diffs}


def test4_gradient_correctness() -> dict:
    """
    Test 4: Verify PyTorch autograd gradients through CaputoL1Cell against central
    finite differences (epsilon = 1e-6) in float64 wrt input e_seq, weights W_h,
    damping gamma_raw, and fractional order alpha.
    """
    torch.manual_seed(7)
    d = 8
    T = 12
    cell = CaputoL1Cell(hidden_dim=d, alpha=0.65, horizon=8, dt=0.2, learnable_alpha=True).double()
    e_seq = torch.randn(1, T, d, dtype=torch.float64, requires_grad=True)

    h_seq, _ = cell.forward_sequence(e_seq)
    loss = torch.sum(h_seq ** 2)
    loss.backward()

    eps = 1e-6
    checks = {}

    def _fd_check(param_tensor: torch.Tensor, auto_grad: torch.Tensor, name: str, idx: tuple):
        orig = param_tensor.data[idx].item()
        with torch.no_grad():
            param_tensor.data[idx] = orig + eps
            lp = torch.sum(cell.forward_sequence(e_seq.detach())[0] ** 2).item()
            param_tensor.data[idx] = orig - eps
            lm = torch.sum(cell.forward_sequence(e_seq.detach())[0] ** 2).item()
            param_tensor.data[idx] = orig
        fd = (lp - lm) / (2.0 * eps)
        ag = auto_grad[idx].item()
        rel = abs(ag - fd) / max(1e-12, abs(fd))
        checks[name] = {"autograd": ag, "finite_diff": fd, "rel_err": rel}

    _fd_check(cell.alpha, cell.alpha.grad, "alpha", ())
    _fd_check(cell.lin_h.weight, cell.lin_h.weight.grad, "lin_h.weight[0,0]", (0, 0))
    _fd_check(cell.gamma_raw, cell.gamma_raw.grad, "gamma_raw[0]", (0,))

    # Check input gradient e_seq[0, 3, 2]
    idx_e = (0, 3, 2)
    orig_e = e_seq.data[idx_e].item()
    with torch.no_grad():
        e_copy = e_seq.detach().clone()
        e_copy[idx_e] = orig_e + eps
        lp = torch.sum(cell.forward_sequence(e_copy)[0] ** 2).item()
        e_copy[idx_e] = orig_e - eps
        lm = torch.sum(cell.forward_sequence(e_copy)[0] ** 2).item()
    fd_e = (lp - lm) / (2.0 * eps)
    ag_e = e_seq.grad[idx_e].item()
    checks["input_e[0,3,2]"] = {
        "autograd": ag_e,
        "finite_diff": fd_e,
        "rel_err": abs(ag_e - fd_e) / max(1e-12, abs(fd_e)),
    }
    return {"grad_checks": checks}


def test5_long_horizon_stability() -> dict:
    """
    Test 5: Run 5,000 sequential steps across alpha in {0.2, 0.4, 0.6, 0.8, 0.95, 1.0}
    comparing DAMPED (use_damping=True) vs UNDAMPED (use_damping=False) cells!
    Quantifies BIBO stability and exposes undamped state drift for Task E Failure Analysis.
    """
    torch.manual_seed(42)
    d = 64
    T = 5000
    # Persistent biased input simulating sustained network attack burst
    e_seq = torch.randn(1, T, d) + 0.35

    rows = []
    for use_damping in [True, False]:
        for alpha_val in [0.2, 0.4, 0.6, 0.8, 0.95, 1.0]:
            torch.manual_seed(42)
            cell = CaputoL1Cell(hidden_dim=d, alpha=alpha_val, horizon=32, dt=0.2, use_damping=use_damping)
            h_buf = cell.init_history(1, torch.device("cpu"), torch.float32)
            weights, scale = caputo_l1_weights(cell.alpha, cell.horizon, cell.dt)
            norms = []
            with torch.no_grad():
                for t in range(T):
                    h_t, h_buf = cell.step(e_seq[:, t, :], h_buf, weights=weights, step_scale=scale)
                    if t % 250 == 0 or t == T - 1:
                        norms.append(float(h_t.norm().item()))

            # Also check 32-step truncated BPTT gradient norm at end of horizon
            e_tail = e_seq[:, -32:, :].clone()
            h_tail, _ = cell.forward_sequence(e_tail, h_buf.detach())
            loss = h_tail.pow(2).mean()
            loss.backward()
            grad_norm = float(math.sqrt(sum(p.grad.pow(2).sum().item() for p in cell.parameters() if p.grad is not None)))

            rows.append({
                "use_damping": use_damping,
                "alpha": alpha_val,
                "max_state_norm": max(norms),
                "final_state_norm": norms[-1],
                "tail_grad_norm": grad_norm,
                "finite": bool(np.isfinite(norms).all() and np.isfinite(grad_norm)),
            })
    return {"stability_5000_steps": rows}


def test6_truncation_and_complexity() -> dict:
    """
    Test 6: Measure Short-Memory truncation error as L varies (4..256 vs exact L=256)
    on a 256-step Mittag-Leffler trajectory, plus CPU vs RTX 3060 GPU forward+backward
    timing for StreamingSecurityNet across horizons L and backbones.
    """
    # 6A. Short-memory truncation error vs exact full-memory (L = N = 256)
    N = 256
    T = 2.0
    h = T / N
    trunc_rows = []
    for alpha_val in [0.4, 0.7, 0.9]:
        a_t = torch.tensor(alpha_val, dtype=torch.float64)
        # Full memory reference
        ys_full = [torch.tensor(1.0, dtype=torch.float64)]
        for n in range(1, N + 1):
            w, scale = caputo_l1_weights(a_t, horizon=n, dt=h)
            y_n = torch.dot(w, torch.stack(ys_full[::-1])) / (1.0 + scale)
            ys_full.append(y_n)
        y_ref = torch.stack(ys_full).numpy()

        for L in [4, 8, 16, 32, 64, 128]:
            ys_tr = [torch.tensor(1.0, dtype=torch.float64)]
            for n in range(1, N + 1):
                L_eff = min(n, L)
                w, scale = caputo_l1_weights(a_t, horizon=L_eff, dt=h)
                hist = ys_tr[-L_eff:][::-1]
                y_n = torch.dot(w, torch.stack(hist)) / (1.0 + scale)
                ys_tr.append(y_n)
            y_tr = torch.stack(ys_tr).numpy()
            trunc_rows.append({
                "alpha": alpha_val,
                "L": L,
                "max_trunc_err_vs_full": float(np.max(np.abs(y_tr - y_ref))),
            })

    # 6B. Forward + Backward Latency & Parameter Count (CPU vs CUDA)
    perf_rows = []
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev_name in devices:
        dev = torch.device(dev_name)
        configs = [
            ("MLP", "mlp", 1.0, 1),
            ("GRU", "gru", 1.0, 1),
            ("LSTM", "lstm", 1.0, 1),
            ("Fixed-FNN (L=16)", "fractional", 0.7, 16),
            ("Fixed-FNN (L=32)", "fractional", 0.7, 32),
            ("Fixed-FNN (L=64)", "fractional", 0.7, 64),
            ("Fixed-FNN (L=128)", "fractional", 0.7, 128),
        ]
        x_single = torch.randn(1, 19, device=dev)
        x_batch = torch.randn(1, 16, 19, device=dev)
        y_batch = torch.randint(0, 2, (16,), device=dev)

        for label, bb, a_val, L_val in configs:
            net = StreamingSecurityNet(in_dim=19, hidden_dim=64, backbone=bb, alpha=a_val, horizon=L_val).to(dev)
            n_params = sum(p.numel() for p in net.parameters())
            st = net.init_state(1, dev)

            # Warmup
            for _ in range(10):
                _, st, _ = net.forward_step(x_single, net.detach_state(st))

            # Single-step inference latency (500 steps)
            if dev_name == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                for _ in range(500):
                    _, st, _ = net.forward_step(x_single, st)
            if dev_name == "cuda":
                torch.cuda.synchronize()
            infer_ms = 1000.0 * (time.perf_counter() - t0) / 500.0

            # Mini-batch (bs=16) forward+backward update latency (50 updates)
            opt = torch.optim.Adam(net.parameters(), lr=1e-3)
            crit = torch.nn.CrossEntropyLoss()
            st_mb = net.init_state(1, dev)
            if dev_name == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            for _ in range(50):
                opt.zero_grad(set_to_none=True)
                logits, st_mb = net.forward_sequence(x_batch, st_mb)
                loss = crit(logits.squeeze(0), y_batch)
                loss.backward()
                opt.step()
                st_mb = net.detach_state(st_mb)
            if dev_name == "cuda":
                torch.cuda.synchronize()
            upd_ms_per_sample = 1000.0 * (time.perf_counter() - t1) / (50.0 * 16.0)

            perf_rows.append({
                "device": dev_name,
                "model": label,
                "n_params": int(n_params),
                "infer_ms_per_sample": infer_ms,
                "update_ms_per_sample_bs16": upd_ms_per_sample,
                "total_ms_per_sample_bs16": infer_ms + upd_ms_per_sample,
            })

    return {"truncation_error": trunc_rows, "latency_and_params": perf_rows}


def plot_validation(res: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9))

    # Panel 1: Smooth O(h^(2-alpha)) convergence log-log
    ax = axes[0, 0]
    for alpha_val in [0.3, 0.5, 0.7, 0.9]:
        sub = [r for r in res["test1_smooth"]["table"] if r["alpha"] == alpha_val]
        hs = [r["h"] for r in sub]
        es = [r["max_err"] for r in sub]
        ord_emp = res["test1_smooth"]["orders"][str(alpha_val)]["empirical_order_160_to_320"]
        ax.loglog(hs, es, marker="o", label=f"α={alpha_val} (emp={ord_emp:.2f}, theory={2-alpha_val:.2f})")
    ax.set_xlabel("Step size h")
    ax.set_ylabel("Max Abs Error vs y(t)=t²")
    ax.set_title("Test 1: Smooth Caputo L1 Convergence O(h^(2-α))")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 2: Integer-order limit alpha -> 1^-
    ax = axes[0, 1]
    lim = res["test3_integer_limit"]["limit_sweep"]
    xs = [1.0 - r["alpha"] for r in lim if r["alpha"] < 1.0]
    ys = [r["max_abs_diff_vs_euler"] for r in lim if r["alpha"] < 1.0]
    ax.loglog(xs, ys, marker="s", color="darkgreen", linewidth=2)
    ax.set_xlabel("1 - α (distance from integer order)")
    ax.set_ylabel("Max |h_frac - h_euler|")
    ax.set_title("Test 3: Convergence to Integer-Order Limit (α → 1⁻)")
    ax.grid(True, which="both", alpha=0.3)

    # Panel 3: Damped vs Undamped 5,000-step state norms
    ax = axes[1, 0]
    stab = res["test5_stability"]["stability_5000_steps"]
    alphas = sorted(set(r["alpha"] for r in stab))
    damped = [r["max_state_norm"] for r in stab if r["use_damping"]]
    undamped = [r["max_state_norm"] for r in stab if not r["use_damping"]]
    x_pos = np.arange(len(alphas))
    ax.bar(x_pos - 0.18, damped, width=0.35, color="steelblue", label="Damped (-γh + tanh)")
    ax.bar(x_pos + 0.18, undamped, width=0.35, color="crimson", label="Undamped (tanh only)")
    ax.set_yscale("log")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([str(a) for a in alphas])
    ax.set_xlabel("Fractional Order α")
    ax.set_ylabel("Max ||h_t||₂ over 5,000 Steps (log scale)")
    ax.set_title("Test 5: Long-Horizon BIBO Stability (Damped vs. Undamped)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 4: Short-memory truncation error vs L
    ax = axes[1, 1]
    for alpha_val in [0.4, 0.7, 0.9]:
        sub = [r for r in res["test6_complexity"]["truncation_error"] if r["alpha"] == alpha_val]
        Ls = [r["L"] for r in sub]
        errs = [r["max_trunc_err_vs_full"] for r in sub]
        ax.loglog(Ls, errs, marker="^", label=f"α={alpha_val}")
    ax.set_xlabel("Short-Memory Horizon L")
    ax.set_ylabel("Max Truncation Error vs Full Memory (L=256)")
    ax.set_title("Test 6: Short-Memory Truncation Decay O(L^-α)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)

    plt.tight_layout()
    out_png = OUT_DIR / "cp2_numerical_validation.png"
    plt.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Saved validation figure -> {out_png}")


def main() -> None:
    print("Running CP2 6-Test Numerical & Mathematical Validation Suite...")
    res = {
        "test1_smooth": test1_smooth_l1_convergence(),
        "test2_mittag_leffler_fdeint": test2_mittag_leffler_and_fdeint_crosscheck(),
        "test3_integer_limit": test3_integer_order_limit(),
        "test4_gradients": test4_gradient_correctness(),
        "test5_stability": test5_long_horizon_stability(),
        "test6_complexity": test6_truncation_and_complexity(),
    }
    out_json = OUT_DIR / "cp2_numerical_validation.json"
    out_json.write_text(json.dumps(res, indent=2))
    plot_validation(res)
    print(json.dumps({
        "test1_orders": res["test1_smooth"]["orders"],
        "test2_crosscheck": res["test2_mittag_leffler_fdeint"]["crosscheck"],
        "test3_integer_limit": res["test3_integer_limit"]["limit_sweep"],
        "test4_gradients": res["test4_gradients"]["grad_checks"],
        "test5_stability": res["test5_stability"]["stability_5000_steps"],
        "test6_latency": res["test6_complexity"]["latency_and_params"],
    }, indent=2))


if __name__ == "__main__":
    main()
