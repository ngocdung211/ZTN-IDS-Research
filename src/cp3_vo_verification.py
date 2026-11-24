"""
Checkpoint 3 (Task A Verification) — Mathematical Validation of the Type-I
Variable-Order Caputo L1 Operator & Autograd Controller Gradients.

Verifies:
  1. Analytical Type-I Variable-Order Caputo convergence on smooth solution y(t) = t^2
     with time-varying order alpha(t) = 0.55 + 0.30 * sin(pi * t) in [0.55, 0.85]:
         ^{C1} D_{0^+}^{alpha(t)} (t^2) = 2 / Gamma(3 - alpha(t)) * t^(2 - alpha(t)).
  2. Convexity & positivity of Type-I VO weights across arbitrary alpha_t trajectories.
  3. Exact parameter count match between Adaptive-FNN (Caputo) and Adaptive-ExpNet (Twin).
  4. Autograd vs. central finite-difference gradient check through the AdaptiveOrderController
     and Type-I VO Caputo weights (float64).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.special import gamma as scipy_gamma

from adaptive_fractional_nn import (
    AdaptiveFractionalSecurityNet,
    adaptive_exponential_weights,
    type1_vo_caputo_weights,
)

OUT_DIR = Path(__file__).resolve().parent.parent / "results" / "cp3"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def verify_type1_vo_convergence() -> dict:
    """
    Solve ^{C1} D^{alpha(t)} y(t) = f(t) where y(t) = t^2, alpha(t) = 0.55 + 0.30 * sin(pi * t),
    using our batched `type1_vo_caputo_weights` function!
    """
    T = 1.0
    rows = []
    errs = {}
    for N in [20, 40, 80, 160, 320]:
        h = T / N
        ts = torch.linspace(0.0, T, N + 1, dtype=torch.float64)
        y_exact = ts ** 2
        ys = [torch.tensor(0.0, dtype=torch.float64)]
        for n in range(1, N + 1):
            t_n = float(ts[n].item())
            a_n = 0.55 + 0.30 * math.sin(math.pi * t_n)
            a_t = torch.tensor([a_n], dtype=torch.float64)
            w, scale = type1_vo_caputo_weights(a_t, horizon=n, dt=h)
            rhs_n = (2.0 / scipy_gamma(3.0 - a_n)) * (t_n ** (2.0 - a_n))
            hist = torch.stack(ys[::-1])
            y_n = torch.dot(w[0], hist) + scale[0, 0] * rhs_n
            ys.append(y_n)
        y_num = torch.stack(ys)
        max_err = float(torch.max(torch.abs(y_num - y_exact)).item())
        errs[N] = max_err
        rows.append({"N": N, "h": h, "max_err": max_err})

    emp_order = math.log2(errs[160] / errs[320])
    # Theoretical lower bound for Type-I VO L1 is O(h^(2 - max_t alpha(t))) = O(h^1.15)
    return {
        "table": rows,
        "empirical_order_160_to_320": round(emp_order, 3),
        "theoretical_min_order_2_minus_alpha_max": 1.15,
    }


def verify_controller_gradients_and_twin_parity() -> dict:
    torch.manual_seed(0)
    net_fnn = AdaptiveFractionalSecurityNet(in_dim=16, hidden_dim=64, variant="adaptive_fnn", horizon=16, dt=0.5).double()
    net_exp = AdaptiveFractionalSecurityNet(in_dim=16, hidden_dim=64, variant="adaptive_exp", horizon=16, dt=0.5).double()

    params_fnn = sum(p.numel() for p in net_fnn.parameters())
    params_exp = sum(p.numel() for p in net_exp.parameters())

    # Check weight convexity for random alpha_t batch
    a_rand = torch.linspace(0.25, 1.0, 20, dtype=torch.float64)
    w_cap, _ = type1_vo_caputo_weights(a_rand, horizon=32, dt=0.5)
    w_exp, _ = adaptive_exponential_weights(a_rand, horizon=32, dt=0.5)

    # Central finite-difference check on controller MLP first-layer weight
    x_seq = torch.randn(1, 10, 16, dtype=torch.float64)
    z_seq = torch.rand(1, 10, 5, dtype=torch.float64) * 0.4
    logits, _, _ = net_fnn.forward_sequence(x_seq, z_seq)
    loss = logits.pow(2).sum()
    loss.backward()

    eps = 1e-6
    p_ctrl = net_fnn.core.controller.mlp[0].weight
    ag = float(p_ctrl.grad[0, 0].item())
    orig = float(p_ctrl.data[0, 0].item())
    with torch.no_grad():
        p_ctrl.data[0, 0] = orig + eps
        lp = net_fnn.forward_sequence(x_seq, z_seq)[0].pow(2).sum().item()
        p_ctrl.data[0, 0] = orig - eps
        lm = net_fnn.forward_sequence(x_seq, z_seq)[0].pow(2).sum().item()
        p_ctrl.data[0, 0] = orig
    fd = (lp - lm) / (2.0 * eps)
    rel_err = abs(ag - fd) / max(1e-12, abs(fd))

    return {
        "params_adaptive_fnn": int(params_fnn),
        "params_adaptive_exp_twin": int(params_exp),
        "exact_param_parity": bool(params_fnn == params_exp),
        "caputo_weights_min": float(w_cap.min().item()),
        "caputo_weights_max_sum_err": float((w_cap.sum(dim=1) - 1.0).abs().max().item()),
        "exp_weights_min": float(w_exp.min().item()),
        "exp_weights_max_sum_err": float((w_exp.sum(dim=1) - 1.0).abs().max().item()),
        "controller_grad_autograd": ag,
        "controller_grad_fd": fd,
        "controller_grad_rel_err": rel_err,
    }


if __name__ == "__main__":
    res = {
        "type1_vo_convergence": verify_type1_vo_convergence(),
        "twin_and_grad_checks": verify_controller_gradients_and_twin_parity(),
    }
    (OUT_DIR / "cp3_vo_verification.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
