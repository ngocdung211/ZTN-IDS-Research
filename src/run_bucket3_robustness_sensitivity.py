"""
Bucket 3 (Part 1) — ZTN Operational Robustness (#9) & Hyperparameter Sensitivity (#8).

Evaluates across both ZTN security layers (`s5b_hf_cicids2017` L3-L7 Network IDS and
`s5c_oracle_rf` L1 Wireless RF Physical-Layer Authentication, 3 seeds `42-44`):

  1. Criterion #9A — Verification Label Delay (`D in {0, 50, 200, 500}` flows):
     Compares `Fast-FNN + Focal (Ours)` vs. `Online MLP (bs=1)` vs. `ARF-3 (bs=1)` when
     SOC/authenticator labels arrive `D` flows late.
  2. Criterion #9B — Limited Label Budget (`p in {100%, 50%, 20%, 10%}`):
     Compares random uniform labeling across all 3 models + `Fast-FNN (Active Query)`
     which spends the exact `p%` label budget on the highest-uncertainty flows!
  3. Criterion #9C — Channel / Feature Noise & Missingness (`sigma in {0, 0.10, 0.25, 0.40}`):
     Adds zero-mean Gaussian perturbation scaled by `X_train` feature standard deviation
     (plus 5% random feature dropout for `sigma >= 0.25`) to test wireless SNR / exporter noise.
  4. Criterion #8 — Hyperparameter Sensitivity Sweeps (`Fast-FNN + Focal`):
     - Confidence threshold `tau in {0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 1.00}`
     - Focal exponent `gamma in {0.0, 0.5, 1.0, 1.5, 2.0, 3.0}`
     - Fractional memory horizon `L in {4, 8, 16, 32}`

Outputs CSVs to `results/cp4_deep/` and IEEE Figures 7 & 8 to `paper/figures/` & `results/cp4/`.
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import gc
import json
import multiprocessing as mp
import pickle
import shutil
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
torch.set_num_threads(1)

from adaptive_fractional_nn import AdaptiveFractionalSecurityNet, CausalDriftMonitor
from baselines import make_river_model, set_all_seeds
from cp3_system_upgrades import CausalBalancedFocalLoss, FastFNNMirror
from data_utils import CausalOnlineScaler, StreamDataset, load_reference_dataset
from metrics_eval import compute_stream_metrics

ROOT = Path(__file__).resolve().parent.parent
DEEP_DIR = ROOT / "results" / "cp4_deep"
FIG_DIR = ROOT / "paper" / "figures"
CP4_RES = ROOT / "results" / "cp4"
for d in (DEEP_DIR, FIG_DIR, CP4_RES):
    d.mkdir(parents=True, exist_ok=True)

CKPT_PATH = DEEP_DIR / "ckpt_rob_sens.jsonl"
CACHE_DIR = Path("/tmp/ztn_cp4_rob_cache")
SEEDS = [42, 43, 44]
MAX_WORKERS = min(8, max(2, (os.cpu_count() or 4) - 2))

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
    "font.size": 9,
    "axes.titlesize": 9.2,
    "axes.labelsize": 8.8,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.1,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def _prepare_cache() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    mapping = {
        "s5b_hf_cicids2017": "hf_cicids2017_temporal",
        "s5c_oracle_rf": "oracle_rf_100_0.01",
    }
    for k, rname in mapping.items():
        p = CACHE_DIR / f"{k}.pkl"
        if not p.exists():
            ds = load_reference_dataset(rname)
            with open(p, "wb") as f:
                pickle.dump(ds, f, protocol=pickle.HIGHEST_PROTOCOL)
            del ds
            gc.collect()


def _corrupt_test_features(X_te_raw: np.ndarray, X_tr_raw: np.ndarray, noise_std: float, seed: int) -> np.ndarray:
    if noise_std <= 0.0:
        return X_te_raw
    rng = np.random.RandomState(seed + 777)
    # Estimate robust per-feature scale strictly from X_train
    f_std = np.std(X_tr_raw, axis=0, keepdims=True)
    noisy = X_te_raw + rng.normal(0.0, noise_std, size=X_te_raw.shape) * f_std
    if noise_std >= 0.25:
        # Simulate 5% packet-header / sub-carrier dropout (replaced by X_train feature median)
        f_med = np.median(X_tr_raw, axis=0, keepdims=True)
        drop_mask = rng.rand(*X_te_raw.shape) < 0.05
        noisy = np.where(drop_mask, f_med, noisy)
    return noisy


def run_arf_under_stress(
    ds: StreamDataset,
    label_delay: int = 0,
    label_budget: float = 1.0,
    noise_std: float = 0.0,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, float]]:
    set_all_seeds(seed)
    rng = np.random.RandomState(seed + 101)
    feat_names = list(ds.feature_names)
    X_tr = ds.X_train.to_numpy(dtype=np.float64)
    y_tr = ds.y_train.astype(np.int64)
    X_te = _corrupt_test_features(ds.X_test.to_numpy(dtype=np.float64), X_tr, noise_std, seed)
    y_te = ds.y_test.astype(np.int64)
    n_te = len(y_te)

    clf = make_river_model("ARF-3", seed=seed)
    for xi, yi in zip(X_tr, y_tr):
        clf.learn_one({k: float(v) for k, v in zip(feat_names, xi)}, int(yi))

    delay_q: deque = deque()
    y_pred = np.empty(n_te, dtype=np.int64)
    labeled_used = 0

    t0 = time.perf_counter()
    for idx in range(n_te):
        xd = {k: float(v) for k, v in zip(feat_names, X_te[idx])}
        p = clf.predict_one(xd)
        y_pred[idx] = int(p) if p is not None else 0

        delay_q.append((xd, int(y_te[idx])))
        if len(delay_q) > label_delay:
            old_xd, old_y = delay_q.popleft()
            if label_budget >= 1.0 or rng.rand() < label_budget:
                clf.learn_one(old_xd, old_y)
                labeled_used += 1

    ms = 1000.0 * (time.perf_counter() - t0) / max(1, n_te)
    return y_pred, {"ms_per_sample": ms, "update_rate_pct": 100.0 * labeled_used / max(1, n_te)}


def run_neural_under_stress(
    ds: StreamDataset,
    variant: str = "fast_fnn",   # 'fast_fnn' | 'fast_fnn_active' | 'mlp_bs1'
    conf_threshold: float = 0.85,
    focal_gamma: float = 1.5,
    horizon: int = 8,
    label_delay: int = 0,
    label_budget: float = 1.0,
    noise_std: float = 0.0,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, float]]:
    set_all_seeds(seed)
    rng = np.random.RandomState(seed + 101)
    use_log = "cicids" in ds.name.lower()

    X_tr_raw = ds.X_train.to_numpy(dtype=np.float64)
    y_tr = ds.y_train.astype(np.int64)
    X_te_raw = _corrupt_test_features(ds.X_test.to_numpy(dtype=np.float64), X_tr_raw, noise_std, seed)
    y_te = ds.y_test.astype(np.int64)
    n_te = len(y_te)

    scaler = CausalOnlineScaler(X_tr_raw.shape[1], clip_val=10.0, use_signed_log=use_log)
    X_tr_s = scaler.fit_batch(X_tr_raw)

    net_variant = "mlp" if variant == "mlp_bs1" else "adaptive_fnn"
    model = AdaptiveFractionalSecurityNet(
        in_dim=X_tr_raw.shape[1],
        hidden_dim=64,
        variant=net_variant,
        horizon=horizon,
        dt=0.5,
        controller_mode="heuristic",
    )

    counts = np.bincount(y_tr, minlength=2).astype(np.float32)
    weights = np.clip(counts.sum() / (2.0 * np.maximum(counts, 1.0)), 0.5, 5.0)
    warm_crit = nn.CrossEntropyLoss(weight=torch.tensor(weights))
    warm_opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    X_tr_t = torch.tensor(X_tr_s, dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr, dtype=torch.long)
    seq_len = min(32, max(4, len(X_tr_t)))
    z_neutral = torch.tensor([0.05, 0.05, 0.0, 0.0, 0.25], dtype=torch.float32)
    n_win = max(1, len(X_tr_t) // seq_len)
    usable = n_win * seq_len
    X_win = X_tr_t[:usable].view(n_win, seq_len, -1)
    y_win = y_tr_t[:usable].view(n_win, seq_len)

    model.train()
    for _ in range(10):
        for s in range(0, n_win, 16):
            bx = X_win[s : s + 16]
            by = y_win[s : s + 16]
            bz = z_neutral.view(1, 1, 5).expand(bx.shape[0], bx.shape[1], 5)
            warm_opt.zero_grad(set_to_none=True)
            logits, _, _ = model.forward_sequence(bx, bz, state=None)
            loss = warm_crit(logits.reshape(-1, 2), by.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            warm_opt.step()

    model.eval()
    if net_variant == "adaptive_fnn":
        with torch.no_grad():
            tail_len = min(len(X_tr_t), max(horizon * 2, 64))
            _, live_st, _ = model.forward_sequence(
                X_tr_t[-tail_len:].unsqueeze(0),
                z_neutral.view(1, 1, 5).expand(1, tail_len, 5),
                state=None,
            )
        h_buf_np = live_st.squeeze(0).detach().numpy().copy()
        mirror = FastFNNMirror(model)
    else:
        h_buf_np = None
        mirror = None

    online_opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    plain_crit = nn.CrossEntropyLoss()
    focal_crit = CausalBalancedFocalLoss(init_pos_rate=float(np.mean(y_tr == 1)), beta=0.995, gamma=focal_gamma)
    monitor = CausalDriftMonitor(adwin_delta=0.002)

    # Queue for delayed label arrival: stores (step_idx, x_s, z_cur, h_prev_snap, pred, probs, y_true)
    delay_q: deque = deque()
    # Rolling confidence history for strict causal quantile active querying
    conf_hist: deque = deque(maxlen=500)
    queries_spent = 0

    y_pred = np.empty(n_te, dtype=np.int64)
    updates_exec = 0

    t0 = time.perf_counter()
    for idx in range(n_te):
        x_raw = X_te_raw[idx]
        x_s = scaler.transform_one(x_raw)
        scaler.update_one(x_raw)  # Unlabeled feature statistics are observable immediately!
        z_cur = monitor.get_features()

        if mirror is not None:
            h_prev_snap = h_buf_np.copy()
            probs, h_buf_np, _ = mirror.step(x_s, z_cur, h_buf_np)
            pred = 1 if probs[1] >= probs[0] else 0
        else:
            h_prev_snap = None
            with torch.no_grad():
                logits_m, _, _ = model.forward_step(torch.from_numpy(x_s).unsqueeze(0), torch.from_numpy(z_cur).unsqueeze(0), None)
                probs = F.softmax(logits_m, dim=-1).squeeze(0).numpy()
                pred = int(np.argmax(probs))

        y_pred[idx] = pred
        max_p = float(max(probs[0], probs[1]))
        conf_hist.append(max_p)

        delay_q.append((idx, x_s, z_cur, h_prev_snap, pred, probs, int(y_te[idx]), max_p))
        if len(delay_q) > label_delay:
            d_idx, d_xs, d_z, d_hprev, d_pred, d_probs, d_y, d_maxp = delay_q.popleft()

            # Decide whether true label is observed under `label_budget`
            observe_label = False
            if label_budget >= 1.0:
                observe_label = True
            elif variant == "fast_fnn_active":
                # Causal uncertainty-guided active querying adhering strictly to cumulative budget!
                allow_rate = (queries_spent / max(1, d_idx + 1)) < label_budget
                q_thresh = float(np.quantile(conf_hist, label_budget)) if len(conf_hist) >= 30 else 0.95
                if allow_rate and (d_maxp <= q_thresh or monitor.adwin_trace > 0.30):
                    observe_label = True
                    queries_spent += 1
            else:
                if rng.rand() < label_budget:
                    observe_label = True
                    queries_spent += 1

            if observe_label:
                monitor.update(d_idx, d_y, d_pred, d_probs)
                if variant == "mlp_bs1":
                    updates_exec += 1
                    online_opt.zero_grad(set_to_none=True)
                    lg, _, _ = model.forward_step(torch.from_numpy(d_xs).unsqueeze(0), torch.from_numpy(d_z).unsqueeze(0), None)
                    loss = plain_crit(lg, torch.tensor([d_y], dtype=torch.long))
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    online_opt.step()
                else:
                    need_grad = (d_pred != d_y) or (d_maxp < conf_threshold) or (monitor.adwin_trace > 0.30)
                    if need_grad:
                        updates_exec += 1
                        online_opt.zero_grad(set_to_none=True)
                        lg, next_st, _ = model.forward_step(
                            torch.from_numpy(d_xs).unsqueeze(0),
                            torch.from_numpy(d_z).unsqueeze(0),
                            torch.from_numpy(d_hprev).unsqueeze(0),
                        )
                        by = torch.tensor([d_y], dtype=torch.long)
                        loss = plain_crit(lg, by) if focal_gamma <= 0.0 else focal_crit.compute_loss(lg, by)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        online_opt.step()
                        # Only overwrite live ring buffer when labels are immediate (D == 0);
                        # when D > 0, live h_buf_np already reflects steps idx-L..idx!
                        if label_delay == 0:
                            h_buf_np = next_st.squeeze(0).detach().numpy().copy()
                        mirror.sync_from_pytorch(model)
                    focal_crit.update_prior(d_y)

    ms = 1000.0 * (time.perf_counter() - t0) / max(1, n_te)
    return y_pred, {
        "ms_per_sample": ms,
        "update_rate_pct": 100.0 * updates_exec / max(1, n_te),
    }


def _job_id(j: Dict) -> str:
    return f"{j['study']}|{j['ds_key']}|{j['model']}|{j['param_val']}|{j['seed']}"


def _worker(job: Dict) -> Dict:
    torch.set_num_threads(1)
    study = job["study"]
    ds_key = job["ds_key"]
    m_name = job["model"]
    pval = job["param_val"]
    seed = job["seed"]

    with open(CACHE_DIR / f"{ds_key}.pkl", "rb") as f:
        ds: StreamDataset = pickle.load(f)

    t0 = time.perf_counter()
    if study == "R1_delay":
        D = int(pval)
        if m_name == "ARF-3":
            yp, info = run_arf_under_stress(ds, label_delay=D, seed=seed)
        elif m_name == "Online MLP":
            yp, info = run_neural_under_stress(ds, variant="mlp_bs1", label_delay=D, seed=seed)
        else:
            yp, info = run_neural_under_stress(ds, variant="fast_fnn", conf_threshold=0.85, label_delay=D, seed=seed)
    elif study == "R2_budget":
        B = float(pval)
        if m_name == "ARF-3":
            yp, info = run_arf_under_stress(ds, label_budget=B, seed=seed)
        elif m_name == "Online MLP":
            yp, info = run_neural_under_stress(ds, variant="mlp_bs1", label_budget=B, seed=seed)
        elif m_name == "Fast-FNN (Active)":
            yp, info = run_neural_under_stress(ds, variant="fast_fnn_active", conf_threshold=0.85, label_budget=B, seed=seed)
        else:
            yp, info = run_neural_under_stress(ds, variant="fast_fnn", conf_threshold=0.85, label_budget=B, seed=seed)
    elif study == "R3_noise":
        sig = float(pval)
        if m_name == "ARF-3":
            yp, info = run_arf_under_stress(ds, noise_std=sig, seed=seed)
        elif m_name == "Online MLP":
            yp, info = run_neural_under_stress(ds, variant="mlp_bs1", noise_std=sig, seed=seed)
        else:
            yp, info = run_neural_under_stress(ds, variant="fast_fnn", conf_threshold=0.85, noise_std=sig, seed=seed)
    elif study == "S1_tau":
        yp, info = run_neural_under_stress(ds, variant="fast_fnn", conf_threshold=float(pval), seed=seed)
    elif study == "S2_gamma":
        yp, info = run_neural_under_stress(ds, variant="fast_fnn", conf_threshold=0.85, focal_gamma=float(pval), seed=seed)
    elif study == "S3_horizon":
        yp, info = run_neural_under_stress(ds, variant="fast_fnn", conf_threshold=0.85, horizon=int(pval), seed=seed)
    else:
        raise ValueError(f"Unknown study: {study}")

    m, _ = compute_stream_metrics(ds.y_test, yp, int(ds.y_train[-1]))
    return {
        "job_id": _job_id(job),
        "study": study,
        "dataset": ds_key,
        "model": m_name,
        "param_val": float(pval),
        "seed": int(seed),
        "macro_f1": float(m["macro_f1"]) * 100.0,
        "attack_f1": float(m["f1_attack"]) * 100.0,
        "fpr": float(m["fpr"]) * 100.0,
        "ms_per_sample": float(info["ms_per_sample"]),
        "update_rate_pct": float(info["update_rate_pct"]),
        "wall_s": float(time.perf_counter() - t0),
    }


def build_jobs() -> List[Dict]:
    jobs: List[Dict] = []
    datasets = ["s5b_hf_cicids2017", "s5c_oracle_rf"]
    base_models = ["ARF-3", "Online MLP", "Fast-FNN + Focal"]

    for ds in datasets:
        for s in SEEDS:
            # R1: Label delay
            for D in [0, 50, 200, 500]:
                for m in base_models:
                    jobs.append({"study": "R1_delay", "ds_key": ds, "model": m, "param_val": D, "seed": s})
            # R2: Label budget (+ Active Querying on Fast-FNN!)
            for B in [1.0, 0.50, 0.20, 0.10]:
                for m in base_models + ["Fast-FNN (Active)"]:
                    jobs.append({"study": "R2_budget", "ds_key": ds, "model": m, "param_val": B, "seed": s})
            # R3: Feature / SNR noise
            for sig in [0.0, 0.10, 0.25, 0.40]:
                for m in base_models:
                    jobs.append({"study": "R3_noise", "ds_key": ds, "model": m, "param_val": sig, "seed": s})
            # S1: Selective threshold tau
            for tau in [0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 1.00]:
                jobs.append({"study": "S1_tau", "ds_key": ds, "model": "Fast-FNN + Focal", "param_val": tau, "seed": s})
            # S2: Focal gamma
            for gam in [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]:
                jobs.append({"study": "S2_gamma", "ds_key": ds, "model": "Fast-FNN + Focal", "param_val": gam, "seed": s})
            # S3: Horizon L
            for L in [4, 8, 16, 32]:
                jobs.append({"study": "S3_horizon", "ds_key": ds, "model": "Fast-FNN + Focal", "param_val": L, "seed": s})
    return jobs


def make_plots(sum_df: pd.DataFrame) -> None:
    # --- Figure 7: Criterion #9 ZTN Operational Robustness (2 rows x 3 cols: HF-CICIDS & ORACLE RF) ---
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.1))
    m_styles = [
        ("ARF-3", "ARF-3", "#3b82f6", "s", "--"),
        ("Online MLP", "Online MLP", "#10b981", "^", "-."),
        ("Fast-FNN + Focal", "Fast-FNN (Uniform)", "#f59e0b", "o", "-"),
        ("Fast-FNN (Active)", "Fast-FNN (Active Query)", "#dc2626", "*", "-"),
    ]

    for r_idx, (dk, d_lbl) in enumerate([("s5b_hf_cicids2017", "HF-CICIDS"), ("s5c_oracle_rf", "ORACLE RF")]):
        # Col 0: Delay D
        ax = axes[r_idx, 0]
        for mk, ml, col, mrk, ls in m_styles[:3]:
            sub = sum_df[(sum_df["study"] == "R1_delay") & (sum_df["dataset"] == dk) & (sum_df["model"] == mk)].sort_values("param_val")
            ax.errorbar(sub["param_val"], sub["f1_mean"], yerr=sub["f1_std"], color=col, marker=mrk, linestyle=ls, lw=1.2, markersize=4.5, capsize=2, label=ml)
        ax.set_title(f"{d_lbl}: Label Delay $D$", fontweight="bold", fontsize=8.4)
        ax.set_xlabel("Verification Delay $D$ (flows)")
        ax.set_ylabel("Macro-F1 (%)")
        ax.grid(True, linestyle=":", alpha=0.5)

        # Col 1: Label Budget (%)
        ax = axes[r_idx, 1]
        for mk, ml, col, mrk, ls in m_styles:
            sub = sum_df[(sum_df["study"] == "R2_budget") & (sum_df["dataset"] == dk) & (sum_df["model"] == mk)].sort_values("param_val")
            ax.errorbar(sub["param_val"] * 100.0, sub["f1_mean"], yerr=sub["f1_std"], color=col, marker=mrk, linestyle=ls, lw=1.2, markersize=4.8, capsize=2, label=ml)
        ax.invert_xaxis()
        ax.set_title(f"{d_lbl}: Label Budget (%)", fontweight="bold", fontsize=8.4)
        ax.set_xlabel("Labeled Stream Fraction (%)")
        ax.grid(True, linestyle=":", alpha=0.5)

        # Col 2: Feature / SNR Noise sigma
        ax = axes[r_idx, 2]
        for mk, ml, col, mrk, ls in m_styles[:3]:
            sub = sum_df[(sum_df["study"] == "R3_noise") & (sum_df["dataset"] == dk) & (sum_df["model"] == mk)].sort_values("param_val")
            ax.errorbar(sub["param_val"], sub["f1_mean"], yerr=sub["f1_std"], color=col, marker=mrk, linestyle=ls, lw=1.2, markersize=4.5, capsize=2, label=ml)
        ax.set_title(f"{d_lbl}: Channel/Feature Noise $\\sigma$", fontweight="bold", fontsize=8.4)
        ax.set_xlabel("Noise Scale $\\sigma$ (+5% drop $\\geq 0.25$)")
        ax.grid(True, linestyle=":", alpha=0.5)

    axes[1, 1].legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.34), fontsize=7.1, frameon=True)
    plt.tight_layout(pad=0.55)
    for dst in (FIG_DIR / "fig7_ztn_robustness.pdf", FIG_DIR / "fig7_ztn_robustness.png", CP4_RES / "fig7_ztn_robustness.png"):
        fig.savefig(dst, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 8: Criterion #8 Hyperparameter Sensitivity (tau, gamma, horizon L) ---
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.4, 2.35))

    # Panel (a): Selective threshold tau -> dual axis Macro-F1 & Latency on HF-CICIDS & ORACLE RF
    for dk, lbl, col in [("s5b_hf_cicids2017", "HF-CICIDS F1", "#1d4ed8"), ("s5c_oracle_rf", "ORACLE RF F1", "#dc2626")]:
        sub = sum_df[(sum_df["study"] == "S1_tau") & (sum_df["dataset"] == dk)].sort_values("param_val")
        ax1.plot(sub["param_val"], sub["f1_mean"], "o-", color=col, lw=1.3, markersize=4.2, label=lbl)
    ax1_r = ax1.twinx()
    sub_hf = sum_df[(sum_df["study"] == "S1_tau") & (sum_df["dataset"] == "s5b_hf_cicids2017")].sort_values("param_val")
    ax1_r.plot(sub_hf["param_val"], sub_hf["ms_mean"], "s--", color="#15803d", lw=1.1, markersize=3.8, label="Latency (ms)")
    ax1_r.axhline(0.50, color="#15803d", linestyle=":", lw=0.9)
    ax1_r.set_ylabel("Latency (ms/s)", color="#15803d", fontsize=8)
    ax1_r.tick_params(axis="y", labelcolor="#15803d", labelsize=7.2)
    ax1.set_xlabel("Confidence Threshold $\\tau$")
    ax1.set_ylabel("Macro-F1 (%)")
    ax1.set_title("(a) Threshold $\\tau$ Sensitivity", fontweight="bold", fontsize=8.5)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="center left", fontsize=6.2, framealpha=0.9)

    # Panel (b): Focal exponent gamma
    for dk, lbl, col in [("s5b_hf_cicids2017", "HF-CICIDS", "#1d4ed8"), ("s5c_oracle_rf", "ORACLE RF", "#dc2626")]:
        sub = sum_df[(sum_df["study"] == "S2_gamma") & (sum_df["dataset"] == dk)].sort_values("param_val")
        ax2.errorbar(sub["param_val"], sub["f1_mean"], yerr=sub["f1_std"], color=col, marker="o", lw=1.3, markersize=4.2, capsize=2, label=lbl)
    ax2.set_xlabel("Focal Exponent $\\gamma$")
    ax2.set_ylabel("Macro-F1 (%)")
    ax2.set_title("(b) Focal $\\gamma$ Sensitivity", fontweight="bold", fontsize=8.5)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="lower right", fontsize=6.8)

    # Panel (c): Memory Horizon L
    for dk, lbl, col in [("s5b_hf_cicids2017", "HF-CICIDS", "#1d4ed8"), ("s5c_oracle_rf", "ORACLE RF", "#dc2626")]:
        sub = sum_df[(sum_df["study"] == "S3_horizon") & (sum_df["dataset"] == dk)].sort_values("param_val")
        ax3.errorbar(sub["param_val"], sub["f1_mean"], yerr=sub["f1_std"], color=col, marker="D", lw=1.3, markersize=4.2, capsize=2, label=lbl)
    ax3.set_xticks([4, 8, 16, 32])
    ax3.set_xlabel("Memory Horizon $L$ (steps)")
    ax3.set_ylabel("Macro-F1 (%)")
    ax3.set_title("(c) Horizon $L$ Sensitivity", fontweight="bold", fontsize=8.5)
    ax3.grid(True, linestyle=":", alpha=0.5)
    ax3.legend(loc="lower right", fontsize=6.8)

    plt.tight_layout(pad=0.55)
    for dst in (FIG_DIR / "fig8_sensitivity_analysis.pdf", FIG_DIR / "fig8_sensitivity_analysis.png", CP4_RES / "fig8_sensitivity_analysis.png"):
        fig.savefig(dst, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("[OK] Saved fig7_ztn_robustness & fig8_sensitivity_analysis (.pdf & .png)")


def main() -> None:
    t_start = time.perf_counter()
    all_jobs = build_jobs()
    rows: List[Dict] = []
    done_ids = set()
    if CKPT_PATH.exists():
        with open(CKPT_PATH, "r") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    done_ids.add(rec["job_id"])
                    rows.append(rec)
        print(f"[Resume] Loaded {len(done_ids)} completed jobs.", flush=True)

    pending = [j for j in all_jobs if _job_id(j) not in done_ids]
    print(f"[Run] Executing {len(pending)} pending jobs (of {len(all_jobs)} total) across {MAX_WORKERS} spawn workers ...", flush=True)

    if pending:
        _prepare_cache()
        ctx = mp.get_context("spawn")
        ex = ProcessPoolExecutor(max_workers=MAX_WORKERS, mp_context=ctx)
        t0 = time.perf_counter()
        done_now = 0
        try:
            with open(CKPT_PATH, "a") as ckpt_f:
                fut_map = {ex.submit(_worker, j): j for j in pending}
                for fut in as_completed(fut_map):
                    res = fut.result()
                    ckpt_f.write(json.dumps(res) + "\n")
                    ckpt_f.flush()
                    rows.append(res)
                    done_now += 1
                    if done_now == 1 or done_now % 35 == 0 or done_now == len(pending):
                        print(
                            f"  [{len(done_ids)+done_now:3d}/{len(all_jobs)}] elapsed={time.perf_counter()-t0:5.1f}s | "
                            f"{res['study']} {res['dataset']} {res['model']} ({res['param_val']}) -> "
                            f"F1={res['macro_f1']:.2f}%, {res['ms_per_sample']:.2f}ms",
                            flush=True,
                        )
        except Exception:
            ex.shutdown(wait=False, cancel_futures=True)
            raise
        else:
            ex.shutdown(wait=True)

    shutil.rmtree(CACHE_DIR, ignore_errors=True)
    df = pd.DataFrame(rows)
    df.to_csv(DEEP_DIR / "bucket3_robustness_sensitivity_raw.csv", index=False)

    sum_df = (
        df.groupby(["study", "dataset", "model", "param_val"], as_index=False)
        .agg(
            f1_mean=("macro_f1", "mean"),
            f1_std=("macro_f1", "std"),
            fpr_mean=("fpr", "mean"),
            ms_mean=("ms_per_sample", "mean"),
            upd_mean=("update_rate_pct", "mean"),
        )
    )
    sum_df.to_csv(DEEP_DIR / "bucket3_robustness_sensitivity_summary.csv", index=False)
    make_plots(sum_df)
    print(f"\nBucket 3 Robustness & Sensitivity completed in {(time.perf_counter()-t_start)/60.0:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
