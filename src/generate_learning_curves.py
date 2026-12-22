"""
Generate unified 3-seed Warm-Start Training Convergence & Online Prequential Learning Curves
(`paper/figures/fig10_learning_and_online_curves.{pdf,png}`) and summary CSV
(`results/cp4_deep/learning_curves_summary.csv`).
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import multiprocessing as mp
import pickle
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from adaptive_fractional_nn import AdaptiveFractionalSecurityNet, CausalDriftMonitor, set_all_seeds
from baselines import make_river_model
from cp3_system_upgrades import run_upgraded_fnn
from data_utils import CausalOnlineScaler, PROJECT_ROOT, StreamDataset, load_reference_dataset


SEEDS = [42, 43, 44]
CACHE_PATH = Path("/tmp/ztn_lc_datasets.pkl")
CKPT_PATH = PROJECT_ROOT / "results" / "cp4_deep" / "ckpt_learning_curves.pkl"


def compute_cumulative_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, eval_indices: np.ndarray) -> np.ndarray:
    """Vectorized cumulative prequential Macro-F1 (%) at specified sample indices."""
    tp1 = np.cumsum((y_true == 1) & (y_pred == 1))
    fp1 = np.cumsum((y_true == 0) & (y_pred == 1))
    fn1 = np.cumsum((y_true == 1) & (y_pred == 0))

    tp0 = np.cumsum((y_true == 0) & (y_pred == 0))
    fp0 = np.cumsum((y_true == 1) & (y_pred == 0))
    fn0 = np.cumsum((y_true == 0) & (y_pred == 1))

    idx = eval_indices
    d1 = 2.0 * tp1[idx] + fp1[idx] + fn1[idx]
    d0 = 2.0 * tp0[idx] + fp0[idx] + fn0[idx]
    f1_1 = np.where(d1 > 0, 2.0 * tp1[idx] / np.maximum(d1, 1.0), 0.0)
    f1_0 = np.where(d0 > 0, 2.0 * tp0[idx] / np.maximum(d0, 1.0), 0.0)
    return 50.0 * (f1_1 + f1_0)


def _warmstart_model(
    X_tr_np: np.ndarray,
    y_tr_np: np.ndarray,
    variant: str,
    horizon: int,
    epochs: int,
    seed: int,
) -> Tuple[AdaptiveFractionalSecurityNet, np.ndarray]:
    set_all_seeds(seed)
    torch.set_num_threads(1)
    model = AdaptiveFractionalSecurityNet(
        in_dim=X_tr_np.shape[1],
        hidden_dim=64,
        variant=variant,
        horizon=horizon,
        dt=0.5,
        controller_mode="heuristic",
    )
    counts = np.bincount(y_tr_np, minlength=2).astype(np.float32)
    weights = np.clip(counts.sum() / (2.0 * np.maximum(counts, 1.0)), 0.5, 5.0)
    crit = nn.CrossEntropyLoss(weight=torch.tensor(weights))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    X_tr_t = torch.tensor(X_tr_np, dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr_np, dtype=torch.long)
    seq_len = min(32, max(4, len(X_tr_t)))
    z_neutral = torch.tensor([0.05, 0.05, 0.0, 0.0, 0.25], dtype=torch.float32)

    n_win = max(1, len(X_tr_t) // seq_len)
    usable = n_win * seq_len
    X_win = X_tr_t[:usable].view(n_win, seq_len, -1)
    y_win = y_tr_t[:usable].view(n_win, seq_len)

    def _eval_full_loss() -> float:
        model.eval()
        tot_l, tot_n = 0.0, 0
        with torch.no_grad():
            for s in range(0, n_win, 16):
                bx, by = X_win[s : s + 16], y_win[s : s + 16]
                bz = z_neutral.view(1, 1, 5).expand(bx.shape[0], bx.shape[1], 5)
                logits, _, _ = model.forward_sequence(bx, bz, state=None)
                tot_l += float(crit(logits.reshape(-1, 2), by.reshape(-1)).item()) * by.numel()
                tot_n += by.numel()
        return tot_l / max(1, tot_n)

    losses = [_eval_full_loss()]
    for _ in range(epochs):
        model.train()
        for s in range(0, n_win, 16):
            bx, by = X_win[s : s + 16], y_win[s : s + 16]
            bz = z_neutral.view(1, 1, 5).expand(bx.shape[0], bx.shape[1], 5)
            opt.zero_grad(set_to_none=True)
            logits, _, _ = model.forward_sequence(bx, bz, state=None)
            loss = crit(logits.reshape(-1, 2), by.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        losses.append(_eval_full_loss())

    return model, np.array(losses, dtype=np.float64)


def run_fast_single_step_neural(
    ds: StreamDataset,
    variant: str,
    online_update: bool,
    seed: int,
) -> np.ndarray:
    """Fast B=1 single-step causal prequential runner (avoids redundant double forward pass)."""
    use_log = "cicids" in ds.name.lower()
    scaler = CausalOnlineScaler(ds.X_train.shape[1], clip_val=10.0, use_signed_log=use_log)
    X_tr_np = scaler.fit_batch(ds.X_train.to_numpy(dtype=np.float64))
    y_tr_np = ds.y_train.astype(np.int64)

    model, _ = _warmstart_model(X_tr_np, y_tr_np, variant=variant, horizon=8, epochs=10, seed=seed)
    X_te_raw = ds.X_test.to_numpy(dtype=np.float64)
    y_te = ds.y_test.astype(np.int64)
    n_te = len(y_te)

    if not online_update and variant == "mlp":
        # Frozen Static MLP: scale using fixed warm-start statistics (zero online adaptation)
        X_te_s = np.stack([scaler.transform_one(row) for row in X_te_raw], axis=0)
        model.eval()
        with torch.no_grad():
            xt = torch.tensor(X_te_s, dtype=torch.float32).unsqueeze(0)
            zt = torch.zeros((1, n_te, 5), dtype=torch.float32)
            logits, _, _ = model.forward_sequence(xt, zt, state=None)
            return torch.argmax(logits.squeeze(0), dim=-1).numpy()

    # Roll warm-start tail state
    model.eval()
    z_neutral = torch.tensor([0.05, 0.05, 0.0, 0.0, 0.25], dtype=torch.float32)
    with torch.no_grad():
        tail_len = min(len(X_tr_np), 64)
        xt_tail = torch.tensor(X_tr_np[-tail_len:], dtype=torch.float32).unsqueeze(0)
        zt_tail = z_neutral.view(1, 1, 5).expand(1, tail_len, 5)
        _, state, _ = model.forward_sequence(xt_tail, zt_tail, state=None)
    state = model.detach_state(state)

    online_opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    online_crit = nn.CrossEntropyLoss()
    monitor = CausalDriftMonitor(adwin_delta=0.002)
    y_pred = np.empty(n_te, dtype=np.int64)

    for idx in range(n_te):
        x_raw = X_te_raw[idx]
        x_s = scaler.transform_one(x_raw)
        z_cur = monitor.get_features()

        xt = torch.from_numpy(x_s).unsqueeze(0)
        zt = torch.from_numpy(z_cur).unsqueeze(0)
        online_opt.zero_grad(set_to_none=True)
        logits, next_state, _ = model.forward_step(xt, zt, state)
        probs = F.softmax(logits.detach(), dim=-1).squeeze(0).numpy()
        pred = int(np.argmax(probs))
        y_pred[idx] = pred

        yi = int(y_te[idx])
        monitor.update(idx, yi, pred, probs)
        scaler.update_one(x_raw)

        loss = online_crit(logits, torch.tensor([yi], dtype=torch.long))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        online_opt.step()
        state = model.detach_state(next_state)

    return y_pred


def run_river_arf(ds: StreamDataset, seed: int) -> np.ndarray:
    feat_names = list(ds.feature_names)
    X_tr = ds.X_train.to_numpy(dtype=np.float64)
    y_tr = ds.y_train.astype(np.int64)
    X_te = ds.X_test.to_numpy(dtype=np.float64)
    y_te = ds.y_test.astype(np.int64)

    arf = make_river_model("ARF-3", seed=seed)
    for xi, yi in zip(X_tr, y_tr):
        arf.learn_one({k: float(v) for k, v in zip(feat_names, xi)}, int(yi))

    preds = np.empty(len(y_te), dtype=np.int64)
    for idx, (xi, yi) in enumerate(zip(X_te, y_te)):
        xd = {k: float(v) for k, v in zip(feat_names, xi)}
        p = arf.predict_one(xd)
        preds[idx] = int(p) if p is not None else 0
        arf.learn_one(xd, int(yi))
    return preds


def _worker_task(task: Tuple[str, str, int]) -> Tuple[str, str, int, np.ndarray]:
    ds_name, model_key, seed = task
    torch.set_num_threads(1)
    with open(CACHE_PATH, "rb") as f:
        datasets = pickle.load(f)
    ds: StreamDataset = datasets[ds_name]

    if model_key.startswith("warm_"):
        variant = model_key.replace("warm_", "")
        use_log = "cicids" in ds.name.lower()
        scaler = CausalOnlineScaler(ds.X_train.shape[1], clip_val=10.0, use_signed_log=use_log)
        X_tr_np = scaler.fit_batch(ds.X_train.to_numpy(dtype=np.float64))
        _, arr = _warmstart_model(X_tr_np, ds.y_train.astype(np.int64), variant=variant, horizon=8, epochs=10, seed=seed)
        return ds_name, model_key, seed, arr

    if model_key == "Static MLP":
        y_pred = run_fast_single_step_neural(ds, variant="mlp", online_update=False, seed=seed)
    elif model_key == "ARF-3":
        y_pred = run_river_arf(ds, seed=seed)
    elif model_key == "Online MLP":
        y_pred = run_fast_single_step_neural(ds, variant="mlp", online_update=True, seed=seed)
    elif model_key == "Online LSTM":
        y_pred = run_fast_single_step_neural(ds, variant="lstm", online_update=True, seed=seed)
    elif model_key == "Adaptive-ExpNet":
        y_pred = run_fast_single_step_neural(ds, variant="adaptive_exp", online_update=True, seed=seed)
    elif model_key == "Adaptive-FNN":
        y_pred = run_fast_single_step_neural(ds, variant="adaptive_fnn", online_update=True, seed=seed)
    elif model_key == "Fast-FNN + Focal":
        y_pred, _ = run_upgraded_fnn(
            ds=ds,
            enable_fast_selective=True,
            conf_threshold=0.90,
            enable_regime_bank=True,
            fe_mode="none",
            enable_focal_balance=True,
            update_batch_size=1,
            horizon=8,
            init_epochs=10,
            seed=seed,
        )
    else:
        raise ValueError(f"Unknown model_key: {model_key}")

    return ds_name, model_key, seed, y_pred


def prepare_cache() -> Dict[str, StreamDataset]:
    if not CACHE_PATH.exists():
        ds_hf = load_reference_dataset("hf_cicids2017_temporal", hf_stride=100)
        ds_rf = load_reference_dataset("oracle_rf_100_0.01")
        with open(CACHE_PATH, "wb") as f:
            pickle.dump({"hf_cicids2017_temporal": ds_hf, "oracle_rf_100_0.01": ds_rf}, f)
    with open(CACHE_PATH, "rb") as f:
        return pickle.load(f)


def main() -> None:
    datasets = prepare_cache()
    ds_hf = datasets["hf_cicids2017_temporal"]
    ds_rf = datasets["oracle_rf_100_0.01"]

    CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    done: Dict[Tuple[str, str, int], np.ndarray] = {}
    if CKPT_PATH.exists():
        with open(CKPT_PATH, "rb") as f:
            done = pickle.load(f)

    all_tasks: List[Tuple[str, str, int]] = []
    for ds_name in ["hf_cicids2017_temporal", "oracle_rf_100_0.01"]:
        for v in ["warm_mlp", "warm_gru", "warm_lstm", "warm_adaptive_exp", "warm_adaptive_fnn"]:
            for s in SEEDS:
                all_tasks.append((ds_name, v, s))

    for m in ["Static MLP", "ARF-3", "Online MLP", "Online LSTM", "Adaptive-FNN", "Fast-FNN + Focal"]:
        for s in SEEDS:
            all_tasks.append(("hf_cicids2017_temporal", m, s))

    for m in ["Static MLP", "Online MLP", "Online LSTM", "ARF-3", "Adaptive-ExpNet", "Adaptive-FNN", "Fast-FNN + Focal"]:
        for s in SEEDS:
            all_tasks.append(("oracle_rf_100_0.01", m, s))

    todo = [t for t in all_tasks if t not in done]
    print(f"Total tasks={len(all_tasks)}, cached={len(done)}, remaining={len(todo)}", flush=True)

    if todo:
        ctx = mp.get_context("spawn")
        n_workers = min(10, max(2, (os.cpu_count() or 4) - 2))
        with ctx.Pool(processes=n_workers) as pool:
            for i, (ds_name, model_key, seed, arr) in enumerate(pool.imap_unordered(_worker_task, todo), 1):
                done[(ds_name, model_key, seed)] = arr
                if i % 5 == 0 or i == len(todo):
                    with open(CKPT_PATH, "wb") as f:
                        pickle.dump(done, f)
                    print(f"  [{i}/{len(todo)}] completed {ds_name} | {model_key} (seed={seed})", flush=True)

    results: Dict[Tuple[str, str], List[Tuple[int, np.ndarray]]] = {}
    for (ds_name, model_key, seed), arr in done.items():
        results.setdefault((ds_name, model_key), []).append((seed, arr))
    for k in results:
        results[k].sort(key=lambda x: x[0])

    first_atk_hf = int(np.where(ds_hf.y_test == 1)[0][0]) + 25
    eval_hf = np.linspace(max(300, first_atk_hf), len(ds_hf.y_test) - 1, 260, dtype=int)
    first_atk_rf = int(np.where(ds_rf.y_test == 1)[0][0]) + 15
    eval_rf = np.linspace(max(120, first_atk_rf), len(ds_rf.y_test) - 1, 240, dtype=int)

    rows = []
    traj_rows = []
    for (ds_name, model_key), items in sorted(results.items()):
        if model_key.startswith("warm_"):
            mat = np.stack([a for _, a in items], axis=0)
            seed_map = {s: a for s, a in items}
            for ep in range(mat.shape[1]):
                mean_v = float(mat[:, ep].mean())
                std_v = float(mat[:, ep].std(ddof=1))
                rows.append({
                    "dataset": ds_name,
                    "curve_type": "warmstart_loss",
                    "model": model_key.replace("warm_", ""),
                    "step": ep,
                    "mean": mean_v,
                    "std": std_v,
                })
                traj_rows.append({
                    "dataset": ds_name,
                    "curve_type": "warmstart_loss",
                    "model": model_key.replace("warm_", ""),
                    "step": ep,
                    **{f"seed_{s}": float(seed_map[s][ep]) for s in SEEDS},
                    "mean": mean_v,
                    "std": std_v,
                })
        else:
            is_hf = "hf_cicids" in ds_name
            y_true = ds_hf.y_test if is_hf else ds_rf.y_test
            eval_idx = eval_hf if is_hf else eval_rf
            end_idx = np.array([len(y_true) - 1])
            finals = [float(compute_cumulative_macro_f1(y_true, a, end_idx)[0]) for _, a in items]
            rows.append({
                "dataset": ds_name,
                "curve_type": "online_final_macro_f1",
                "model": model_key,
                "step": len(y_true),
                "mean": float(np.mean(finals)),
                "std": float(np.std(finals, ddof=1)),
            })
            seed_curves = {s: compute_cumulative_macro_f1(y_true, a, eval_idx) for s, a in items}
            mat_c = np.stack([seed_curves[s] for s in SEEDS], axis=0)
            for j, step_idx in enumerate(eval_idx):
                traj_rows.append({
                    "dataset": ds_name,
                    "curve_type": "online_cumulative_macro_f1",
                    "model": model_key,
                    "step": int(step_idx),
                    **{f"seed_{s}": float(seed_curves[s][j]) for s in SEEDS},
                    "mean": float(mat_c[:, j].mean()),
                    "std": float(mat_c[:, j].std(ddof=1)),
                })

    out_csv = PROJECT_ROOT / "results" / "cp4_deep" / "learning_curves_summary.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Saved {out_csv}", flush=True)

    out_traj_csv = PROJECT_ROOT / "results" / "cp4_deep" / "learning_curves_trajectories.csv"
    pd.DataFrame(traj_rows).to_csv(out_traj_csv, index=False)
    print(f"Saved {out_traj_csv}", flush=True)

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8.5,
        "axes.titlesize": 9.2,
        "axes.labelsize": 8.5,
        "legend.fontsize": 6.8,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
    })

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.6))
    ax_a, ax_b, ax_c = axes

    # Panel (a): Warm-Start Epoch Loss Convergence
    warm_styles = [
        ("warm_mlp", "Online MLP", "#6c757d", ":"),
        ("warm_gru", "Online GRU", "#2ca02c", "--"),
        ("warm_lstm", "Online LSTM", "#17becf", (0, (3, 1, 1, 1))),
        ("warm_adaptive_exp", "Adaptive-ExpNet (Twin)", "#ff7f0e", "-."),
        ("warm_adaptive_fnn", "Adaptive-FNN (Ours)", "#d62728", "-"),
    ]
    epochs_x = np.arange(0, 11)
    for key, label, color, ls in warm_styles:
        mat_hf = np.stack([a for _, a in results[("hf_cicids2017_temporal", key)]], axis=0)
        m_hf, s_hf = mat_hf.mean(0), mat_hf.std(0, ddof=1)
        ax_a.plot(epochs_x, m_hf, label=f"{label} (CICIDS)", color=color, linestyle=ls, linewidth=1.6)
        ax_a.fill_between(epochs_x, m_hf - s_hf, m_hf + s_hf, color=color, alpha=0.12)

    mat_rf_fnn = np.stack([a for _, a in results[("oracle_rf_100_0.01", "warm_adaptive_fnn")]], axis=0)
    mat_rf_mlp = np.stack([a for _, a in results[("oracle_rf_100_0.01", "warm_mlp")]], axis=0)
    mat_rf_lstm = np.stack([a for _, a in results[("oracle_rf_100_0.01", "warm_lstm")]], axis=0)
    ax_a.plot(epochs_x, mat_rf_mlp.mean(0), label="Online MLP (ORACLE RF)", color="#495057", linestyle=":", marker="o", markersize=2.8, linewidth=1.2)
    ax_a.plot(epochs_x, mat_rf_lstm.mean(0), label="Online LSTM (ORACLE RF)", color="#0b7285", linestyle="--", marker="^", markersize=2.8, linewidth=1.3)
    ax_a.plot(epochs_x, mat_rf_fnn.mean(0), label="Adaptive-FNN (ORACLE RF)", color="#8c1d40", linestyle="-", marker="s", markersize=2.8, linewidth=1.4)
    ax_a.set_title("(a) Warm-Start Loss Convergence", fontweight="bold")
    ax_a.set_xlabel("Warm-Start Epoch")
    ax_a.set_ylabel("Weighted Cross-Entropy Loss")
    ax_a.set_xticks([0, 2, 4, 6, 8, 10])
    ax_a.grid(True, alpha=0.28, linestyle="--")
    ax_a.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.4)

    # Panel (b): HF-CICIDS2017 Online Prequential Learning Curve
    hf_styles = [
        ("Static MLP", "Static MLP (Frozen)", "#7f7f7f", "--", 1.3),
        ("ARF-3", "ARF-3 (Tree, B=1)", "#1f77b4", "-.", 1.5),
        ("Online MLP", "Online MLP (B=1)", "#2ca02c", ":", 1.5),
        ("Online LSTM", "Online LSTM (B=1)", "#17becf", "-.", 1.6),
        ("Fast-FNN + Focal", "Fast-FNN + Focal (0.46 ms)", "#9467bd", "--", 1.7),
        ("Adaptive-FNN", "Adaptive-FNN (B=1)", "#d62728", "-", 1.8),
    ]
    for dp in ds_hf.drift_points_test:
        ax_b.axvline(dp, color="#adb5bd", linestyle="--", linewidth=0.75, zorder=1)
    for key, label, color, ls, lw in hf_styles:
        curves = np.stack(
            [compute_cumulative_macro_f1(ds_hf.y_test, a, eval_hf) for _, a in results[("hf_cicids2017_temporal", key)]],
            axis=0,
        )
        mc, sc = curves.mean(0), curves.std(0, ddof=1)
        ax_b.plot(eval_hf, mc, label=label, color=color, linestyle=ls, linewidth=lw, zorder=3)
        ax_b.fill_between(eval_hf, mc - sc, mc + sc, color=color, alpha=0.13, zorder=2)

    ax_b.set_title("(b) HF-CICIDS2017 Online Trajectory (7 Drifts)", fontweight="bold")
    ax_b.set_xlabel("Chronological Test Flow Index t")
    ax_b.set_ylabel("Cumulative Prequential Macro-F1 (%)")
    ax_b.set_ylim(40.0, 100.5)
    ax_b.grid(True, alpha=0.28, linestyle="--")
    ax_b.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.5)

    # Panel (c): ORACLE RF Online Prequential Learning Curve
    rf_styles = [
        ("Static MLP", "Static MLP (Frozen)", "#7f7f7f", "--", 1.3),
        ("Online MLP", "Online MLP (B=1)", "#2ca02c", ":", 1.5),
        ("Online LSTM", "Online LSTM (B=1)", "#17becf", "-.", 1.6),
        ("ARF-3", "ARF-3 (Tree, B=1)", "#1f77b4", "-.", 1.5),
        ("Adaptive-ExpNet", "Adaptive-ExpNet (Twin)", "#ff7f0e", "--", 1.4),
        ("Fast-FNN + Focal", "Fast-FNN + Focal (0.59 ms)", "#9467bd", "-.", 1.7),
        ("Adaptive-FNN", "Adaptive-FNN (B=1)", "#d62728", "-", 1.8),
    ]
    for dp, dlbl in zip(ds_rf.drift_points_test, ds_rf.drift_labels_test):
        ax_c.axvline(dp, color="#adb5bd", linestyle="--", linewidth=0.85, zorder=1)
        ax_c.text(dp + 32, 68.5, dlbl, rotation=90, fontsize=6.6, color="#495057", va="bottom")
    for key, label, color, ls, lw in rf_styles:
        curves = np.stack(
            [compute_cumulative_macro_f1(ds_rf.y_test, a, eval_rf) for _, a in results[("oracle_rf_100_0.01", key)]],
            axis=0,
        )
        mc, sc = curves.mean(0), curves.std(0, ddof=1)
        ax_c.plot(eval_rf, mc, label=label, color=color, linestyle=ls, linewidth=lw, zorder=3)
        ax_c.fill_between(eval_rf, mc - sc, mc + sc, color=color, alpha=0.13, zorder=2)

    ax_c.set_title("(c) ORACLE RF Online Trajectory (3 Rogue Drifts)", fontweight="bold")
    ax_c.set_xlabel("Chronological Test Frame Index t")
    ax_c.set_ylabel("Cumulative Prequential Macro-F1 (%)")
    ax_c.set_ylim(42.0, 98.0)
    ax_c.grid(True, alpha=0.28, linestyle="--")
    ax_c.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.4)

    fig.tight_layout(pad=0.9)
    fig_dir = PROJECT_ROOT / "paper" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_pdf = fig_dir / "fig10_learning_and_online_curves.pdf"
    out_png = fig_dir / "fig10_learning_and_online_curves.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_pdf} and {out_png}", flush=True)


if __name__ == "__main__":
    main()
