"""
Exact float32 NumPy CPU forward mirror for `AdaptiveFractionalSecurityNet(variant='lstm')`
plus validation suite testing numerical parity, selective update rules, causality, and
single state advancement.
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import erf

from adaptive_fractional_nn import AdaptiveFractionalSecurityNet, CausalDriftMonitor, set_all_seeds


def _gelu_exact_np(x: np.ndarray) -> np.ndarray:
    """Exact erf-based GELU matching PyTorch `nn.GELU(approximate='none')`."""
    return (0.5 * x * (1.0 + erf(x * 0.7071067811865475))).astype(np.float32, copy=False)


def _layernorm_np(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Float32 LayerNorm matching PyTorch `nn.LayerNorm`."""
    m = x.mean(dtype=np.float32)
    diff = x - m
    v = (diff * diff).mean(dtype=np.float32)
    inv_std = np.float32(1.0 / math.sqrt(float(v) + eps))
    return (diff * inv_std * w + b).astype(np.float32, copy=False)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    """Numerically stable float32 sigmoid."""
    x_clip = np.clip(x, np.float32(-40.0), np.float32(40.0))
    return (np.float32(1.0) / (np.float32(1.0) + np.exp(-x_clip))).astype(np.float32, copy=False)


def selective_should_update(
    pred: int,
    y_true: int,
    max_prob: float,
    adwin_trace: float,
    conf_threshold: float = 0.80,
    adwin_trace_threshold: float = 0.30,
) -> bool:
    """Shared selective update rule matching `cp3_system_upgrades.run_upgraded_fnn`."""
    return (
        (int(pred) != int(y_true))
        or (float(max_prob) < float(conf_threshold))
        or (float(adwin_trace) > float(adwin_trace_threshold))
    )


class FastLSTMMirror:
    """
    Synchronized float32 NumPy CPU mirror of `AdaptiveFractionalSecurityNet`
    with `variant='lstm'` (encoder -> LSTMCell -> normalized gated residual fusion -> head).
    """

    def __init__(self, model: AdaptiveFractionalSecurityNet):
        if model.variant != "lstm":
            raise ValueError(f"FastLSTMMirror requires variant='lstm', got '{model.variant}'")
        self.hidden_dim = int(model.hidden_dim)
        self.sync_from_pytorch(model)

    def sync_from_pytorch(self, model: AdaptiveFractionalSecurityNet) -> None:
        sd = model.state_dict()
        # Encoder: Linear -> LayerNorm -> GELU
        self.w_enc = sd["encoder.0.weight"].detach().cpu().numpy().astype(np.float32, copy=True)
        self.b_enc = sd["encoder.0.bias"].detach().cpu().numpy().astype(np.float32, copy=True)
        self.ln_enc_w = sd["encoder.1.weight"].detach().cpu().numpy().astype(np.float32, copy=True)
        self.ln_enc_b = sd["encoder.1.bias"].detach().cpu().numpy().astype(np.float32, copy=True)

        # LSTMCell: combined gates [i, f, g, o]
        self.w_ih = sd["core.weight_ih"].detach().cpu().numpy().astype(np.float32, copy=True)
        self.w_hh = sd["core.weight_hh"].detach().cpu().numpy().astype(np.float32, copy=True)
        self.b_lstm = (
            sd["core.bias_ih"].detach().cpu().numpy() + sd["core.bias_hh"].detach().cpu().numpy()
        ).astype(np.float32, copy=True)

        # Normalized gated residual fusion + head
        self.ln_st_w = sd["state_norm.weight"].detach().cpu().numpy().astype(np.float32, copy=True)
        self.ln_st_b = sd["state_norm.bias"].detach().cpu().numpy().astype(np.float32, copy=True)
        self.w_fg = sd["fusion_gate.weight"].detach().cpu().numpy().astype(np.float32, copy=True)
        self.b_fg = sd["fusion_gate.bias"].detach().cpu().numpy().astype(np.float32, copy=True)
        self.ln_fu_w = sd["fusion_norm.weight"].detach().cpu().numpy().astype(np.float32, copy=True)
        self.ln_fu_b = sd["fusion_norm.bias"].detach().cpu().numpy().astype(np.float32, copy=True)
        self.w_hd = sd["head.weight"].detach().cpu().numpy().astype(np.float32, copy=True)
        self.b_hd = sd["head.bias"].detach().cpu().numpy().astype(np.float32, copy=True)

    def step(
        self,
        x_scaled: np.ndarray,
        h_prev: np.ndarray,
        c_prev: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Single-sample forward pass.

        Parameters
        ----------
        x_scaled : (in_dim,) float32
        h_prev   : (hidden_dim,) float32
        c_prev   : (hidden_dim,) float32

        Returns
        -------
        logits, probs, h_new, c_new (all float32 1-D arrays)
        """
        x = np.asarray(x_scaled, dtype=np.float32)
        h_p = np.asarray(h_prev, dtype=np.float32)
        c_p = np.asarray(c_prev, dtype=np.float32)

        # 1. Encoder
        e = self.w_enc @ x + self.b_enc
        e = _layernorm_np(e, self.ln_enc_w, self.ln_enc_b)
        e = _gelu_exact_np(e)

        # 2. LSTMCell (gate order: i, f, g, o)
        H = self.hidden_dim
        gates = self.w_ih @ e + self.w_hh @ h_p + self.b_lstm
        i_gate = _sigmoid_np(gates[:H])
        f_gate = _sigmoid_np(gates[H : 2 * H])
        g_gate = np.tanh(gates[2 * H : 3 * H]).astype(np.float32, copy=False)
        o_gate = _sigmoid_np(gates[3 * H :])
        c_new = (f_gate * c_p + i_gate * g_gate).astype(np.float32, copy=False)
        h_new = (o_gate * np.tanh(c_new)).astype(np.float32, copy=False)

        # 3. Normalized gated residual fusion + classification head
        h_n = _layernorm_np(h_new, self.ln_st_w, self.ln_st_b)
        cat_eh = np.concatenate([e, h_n])
        gate = _sigmoid_np(self.w_fg @ cat_eh + self.b_fg)
        fused = _layernorm_np(e + gate * h_n, self.ln_fu_w, self.ln_fu_b)
        logits = (self.w_hd @ fused + self.b_hd).astype(np.float32, copy=False)

        # 4. Stable 2-class softmax
        m_log = max(float(logits[0]), float(logits[1]))
        e0 = math.exp(float(logits[0]) - m_log)
        e1 = math.exp(float(logits[1]) - m_log)
        inv = 1.0 / (e0 + e1)
        probs = np.array([e0 * inv, e1 * inv], dtype=np.float32)
        return logits, probs, h_new, c_new


def _compare_sequences(
    model: AdaptiveFractionalSecurityNet,
    mirror: FastLSTMMirror,
    xs: np.ndarray,
    h0: np.ndarray,
    c0: np.ndarray,
) -> Dict[str, float]:
    model.eval()
    h_np = h0.copy().astype(np.float32)
    c_np = c0.copy().astype(np.float32)
    st_pt = (
        torch.from_numpy(h0.copy()).unsqueeze(0),
        torch.from_numpy(c0.copy()).unsqueeze(0),
    )
    z_dummy = torch.zeros(1, 5, dtype=torch.float32)

    max_logit = 0.0
    max_prob = 0.0
    max_h = 0.0
    max_c = 0.0
    agree = 0

    with torch.no_grad():
        for t in range(len(xs)):
            x_np = xs[t]
            lg_np, p_np, h_np, c_np = mirror.step(x_np, h_np, c_np)
            lg_pt, st_pt, _ = model.forward_step(
                torch.from_numpy(x_np).unsqueeze(0), z_dummy, st_pt
            )
            p_pt = F.softmax(lg_pt, dim=-1).squeeze(0).numpy()
            lg_pt_np = lg_pt.squeeze(0).numpy()
            h_pt_np = st_pt[0].squeeze(0).numpy()
            c_pt_np = st_pt[1].squeeze(0).numpy()

            max_logit = max(max_logit, float(np.max(np.abs(lg_np - lg_pt_np))))
            max_prob = max(max_prob, float(np.max(np.abs(p_np - p_pt))))
            max_h = max(max_h, float(np.max(np.abs(h_np - h_pt_np))))
            max_c = max(max_c, float(np.max(np.abs(c_np - c_pt_np))))
            if int(np.argmax(p_np)) == int(np.argmax(p_pt)):
                agree += 1

    return {
        "n_steps": int(len(xs)),
        "max_abs_diff_logits": max_logit,
        "max_abs_diff_probs": max_prob,
        "max_abs_diff_h": max_h,
        "max_abs_diff_c": max_c,
        "pred_agreement_pct": 100.0 * agree / max(1, len(xs)),
    }


def validate_fast_lstm_mirror(seed: int = 42, in_dim: int = 78, tol: float = 1e-4) -> Dict[str, object]:
    """
    Validate FastLSTMMirror against PyTorch LSTM before and after optimizer updates,
    plus selective rule skips/triggers, causality, and no double state advancement.
    """
    torch.set_num_threads(1)
    set_all_seeds(seed)
    rng = np.random.default_rng(seed)

    model = AdaptiveFractionalSecurityNet(in_dim=in_dim, hidden_dim=64, variant="lstm")
    mirror = FastLSTMMirror(model)

    xs_seq = rng.normal(0.0, 1.0, size=(50, in_dim)).astype(np.float32)
    h0 = np.zeros(64, dtype=np.float32)
    c0 = np.zeros(64, dtype=np.float32)

    # 1. Single step & 50-step sequence BEFORE updates
    single_before = _compare_sequences(model, mirror, xs_seq[:1], h0, c0)
    seq_before = _compare_sequences(model, mirror, xs_seq, h0, c0)

    # 2. Run 20 PyTorch Adam steps, sync mirror, and re-verify 50-step sequence
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss()
    st_pt = (torch.zeros(1, 64), torch.zeros(1, 64))
    z_dummy = torch.zeros(1, 5, dtype=torch.float32)
    model.train()
    for t in range(20):
        opt.zero_grad(set_to_none=True)
        lg, st_pt, _ = model.forward_step(torch.from_numpy(xs_seq[t]).unsqueeze(0), z_dummy, st_pt)
        loss = crit(lg, torch.tensor([int(t % 2)], dtype=torch.long))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        st_pt = model.detach_state(st_pt)
    mirror.sync_from_pytorch(model)

    h_rand = rng.normal(0.0, 0.3, size=64).astype(np.float32)
    c_rand = rng.normal(0.0, 0.3, size=64).astype(np.float32)
    seq_after = _compare_sequences(model, mirror, xs_seq, h_rand, c_rand)

    # 3. Selective rule skip & trigger checks
    skip_case = not selective_should_update(pred=1, y_true=1, max_prob=0.85, adwin_trace=0.10)
    trig_err = selective_should_update(pred=0, y_true=1, max_prob=0.95, adwin_trace=0.05)
    trig_conf = selective_should_update(pred=1, y_true=1, max_prob=0.79, adwin_trace=0.05)
    trig_adwin = selective_should_update(pred=1, y_true=1, max_prob=0.95, adwin_trace=0.31)
    selective_ok = bool(skip_case and trig_err and trig_conf and trig_adwin)

    # 4. Causality check: modifying future x[t+1:] or y[t+1:] must not alter prediction at t
    def _run_short(xs_in: np.ndarray, ys_in: np.ndarray) -> Tuple[List[int], List[float]]:
        set_all_seeds(seed)
        m = AdaptiveFractionalSecurityNet(in_dim=in_dim, hidden_dim=64, variant="lstm")
        mir = FastLSTMMirror(m)
        o = torch.optim.Adam(m.parameters(), lr=1e-3)
        mon = CausalDriftMonitor(adwin_delta=0.002)
        h_s = np.zeros(64, dtype=np.float32)
        c_s = np.zeros(64, dtype=np.float32)
        preds_out: List[int] = []
        probs_out: List[float] = []
        for idx in range(len(xs_in)):
            h_prev, c_prev = h_s, c_s
            _, p, h_next, c_next = mir.step(xs_in[idx], h_prev, c_prev)
            pr = 1 if p[1] >= p[0] else 0
            preds_out.append(pr)
            probs_out.append(float(p[1]))
            mon.update(idx, int(ys_in[idx]), pr, p)
            if selective_should_update(pr, int(ys_in[idx]), float(max(p[0], p[1])), mon.adwin_trace):
                o.zero_grad(set_to_none=True)
                lg, nst, _ = m.forward_step(
                    torch.from_numpy(xs_in[idx]).unsqueeze(0),
                    z_dummy,
                    (torch.from_numpy(h_prev).unsqueeze(0), torch.from_numpy(c_prev).unsqueeze(0)),
                )
                l = crit(lg, torch.tensor([int(ys_in[idx])], dtype=torch.long))
                l.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                o.step()
                h_s = nst[0].squeeze(0).detach().numpy().copy()
                c_s = nst[1].squeeze(0).detach().numpy().copy()
                mir.sync_from_pytorch(m)
            else:
                h_s, c_s = h_next, c_next
        return preds_out, probs_out

    ys_base = rng.integers(0, 2, size=25).astype(np.int64)
    xs_pert = xs_seq[:25].copy()
    ys_pert = ys_base.copy()
    cut = 12
    xs_pert[cut + 1 :] += 50.0
    ys_pert[cut + 1 :] = 1 - ys_pert[cut + 1 :]
    p_base, pr_base = _run_short(xs_seq[:25], ys_base)
    p_pert, pr_pert = _run_short(xs_pert, ys_pert)
    causality_ok = (p_base[: cut + 1] == p_pert[: cut + 1]) and (
        max(abs(a - b) for a, b in zip(pr_base[: cut + 1], pr_pert[: cut + 1])) == 0.0
    )

    # 5. No double state advancement check (update path recomputes from saved pre-flow state)
    h_pre = h_rand.copy()
    c_pre = c_rand.copy()
    x_one = xs_seq[0]
    _, p_mir, h_skip, c_skip = mirror.step(x_one, h_pre, c_pre)
    with torch.no_grad():
        _, st_ref_pre, _ = model.forward_step(
            torch.from_numpy(x_one).unsqueeze(0),
            z_dummy,
            (torch.from_numpy(h_pre).unsqueeze(0), torch.from_numpy(c_pre).unsqueeze(0)),
        )
    skip_state_diff = max(
        float(np.max(np.abs(h_skip - st_ref_pre[0].squeeze(0).numpy()))),
        float(np.max(np.abs(c_skip - st_ref_pre[1].squeeze(0).numpy()))),
    )
    # Run one update recomputed from saved (h_pre, c_pre), compare returned (h_upd, c_upd)
    # against a single forward pass from (h_pre, c_pre) with pre-update weights (NOT double-stepped).
    opt.zero_grad(set_to_none=True)
    lg_u, st_u, _ = model.forward_step(
        torch.from_numpy(x_one).unsqueeze(0),
        z_dummy,
        (torch.from_numpy(h_pre).unsqueeze(0), torch.from_numpy(c_pre).unsqueeze(0)),
    )
    loss_u = crit(lg_u, torch.tensor([1], dtype=torch.long))
    loss_u.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    h_upd = st_u[0].squeeze(0).detach().numpy()
    c_upd = st_u[1].squeeze(0).detach().numpy()
    upd_state_diff = max(
        float(np.max(np.abs(h_upd - st_ref_pre[0].squeeze(0).numpy()))),
        float(np.max(np.abs(c_upd - st_ref_pre[1].squeeze(0).numpy()))),
    )
    no_double_advance_ok = (skip_state_diff < tol) and (upd_state_diff < tol)

    parity_ok = all(
        chk[k] < tol
        for chk in (single_before, seq_before, seq_after)
        for k in ("max_abs_diff_logits", "max_abs_diff_probs", "max_abs_diff_h", "max_abs_diff_c")
    ) and all(chk["pred_agreement_pct"] == 100.0 for chk in (single_before, seq_before, seq_after))

    return {
        "tol": tol,
        "all_passed": bool(parity_ok and selective_ok and causality_ok and no_double_advance_ok),
        "parity_ok": bool(parity_ok),
        "selective_rule_ok": selective_ok,
        "selective_checks": {
            "skip_confident_correct_no_drift": skip_case,
            "trigger_on_error": trig_err,
            "trigger_on_low_conf_0.79": trig_conf,
            "trigger_on_adwin_trace_0.31": trig_adwin,
        },
        "causality_ok": bool(causality_ok),
        "no_double_advance_ok": bool(no_double_advance_ok),
        "skip_state_max_diff": skip_state_diff,
        "update_pre_flow_state_max_diff": upd_state_diff,
        "single_step_before_updates": single_before,
        "seq50_before_updates": seq_before,
        "seq50_after_20_adam_steps": seq_after,
    }


if __name__ == "__main__":
    import json

    report = validate_fast_lstm_mirror()
    print(json.dumps(report, indent=2))
    if not report["all_passed"]:
        raise SystemExit(1)
