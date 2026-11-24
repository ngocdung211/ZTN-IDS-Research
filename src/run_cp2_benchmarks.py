"""
Checkpoint 2 (Tasks D & E) — Reproducible Fixed-Order Fractional Neural Network
Benchmarking & Failure Analysis Suite.

Evaluates capacity-matched neural architectures + River online baselines across 3 seeds:
  - Controlled Synthetic Drift Suite [SYNTHETIC]:
      1. synth_gradual   (A -> gradual A->B -> B)
      2. synth_recurring (A -> B -> A -> B; measures recurring-drift retention)
      3. synth_abrupt    (A -> B -> C; measures post-drift adaptation lag)
  - Real-World Chronological ZTN Security Datasets (All 3 CP1 Datasets):
      4. cicids2017_0.01km       (19 features, 10%/90% chronological split)
      5. hf_cicids2017_temporal  (78 features, Mon+Tue-AM -> Tue-PM..Fri)
      6. oracle_rf_100_0.01      (200 features, 10%/90% chronological split)
  - Task E Failure Analysis Probes:
      - Undamped vs Damped Fixed-FNN on real traffic
      - Step-size (dt) numerical instability sweep
      - Memory horizon (L in {8, 32, 64, 128}) latency & accuracy trade-off

Saves raw per-seed CSVs, aggregated summary CSVs, failure analysis JSON, and plots
under results/cp2/.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

# Single-threaded CPU avoids OpenMP spin-wait overhead on small (1 x 64) streaming steps
torch.set_num_threads(1)

from baselines import make_river_model, run_river_online_model
from data_utils import StreamDataset, load_reference_dataset
from fractional_nn import run_streaming_neural_model
from metrics_eval import compute_stream_metrics
from synthetic_drift import make_synthetic_drift_dataset

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results" / "cp2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 43, 44]


def compute_adaptation_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    drift_points: List[int],
    post_window: int = 500,
) -> Dict[str, float]:
    """
    Measure post-drift adaptation speed & retention around known drift timestamps:
      - post_drift_macro_f1: average Macro-F1 in [t*, t* + post_window) across drifts.
      - recovery_steps: mean steps after t* until 200-sample rolling Macro-F1 >= 0.80
        (capped at 2,000 steps if never reached).
      - first_drift_f1 / second_drift_f1: per-drift post-window Macro-F1 (useful for
        recurring drift where drift 2 returns to Concept A!).
    """
    post_f1s = []
    rec_steps = []
    n = len(y_true)
    for dp in drift_points:
        end = min(n, dp + post_window)
        if end - dp >= 50:
            f1_w = float(f1_score(y_true[dp:end], y_pred[dp:end], average="macro", zero_division=0))
            post_f1s.append(f1_w)

        # Compute recovery steps after dp using 200-sample rolling window (stride 25)
        found = 2000.0
        max_end = min(n, dp + 2000)
        for cur in range(dp + 200, max_end + 1, 25):
            f1_r = float(f1_score(y_true[cur - 200 : cur], y_pred[cur - 200 : cur], average="macro", zero_division=0))
            if f1_r >= 0.80:
                found = float(cur - dp)
                break
        rec_steps.append(found)

    out = {
        "post_drift_macro_f1": float(np.mean(post_f1s)) if post_f1s else float("nan"),
        "mean_recovery_steps": float(np.mean(rec_steps)) if rec_steps else float("nan"),
    }
    for k, val in enumerate(post_f1s):
        out[f"drift{k+1}_post_f1"] = val
    return out


def run_benchmark_suite(
    ds: StreamDataset,
    rolling_window: int = 400,
    update_batch_size: int = 16,
    include_river: bool = True,
    device_str: str = "cpu",
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, np.ndarray]]]:
    """Run all CP2 candidate models across 3 seeds on one dataset."""
    print(f"\n{'='*84}\nCP2 Benchmark: {ds.name} (train={len(ds.y_train)}, test={len(ds.y_test)}, d={ds.X_train.shape[1]}, bs={update_batch_size})\n{'='*84}")
    last_tr = int(ds.y_train[-1])
    raw_rows: List[Dict] = []
    curves_seed0: Dict[str, Dict[str, np.ndarray]] = {}

    # 1. Optional River baselines (for synthetic benchmarks; real datasets already in CP1)
    if include_river:
        for rname in ["ARF-3", "SRP-3"]:
            for seed in SEEDS:
                mdl = make_river_model(rname, seed=seed)
                yp, timing = run_river_online_model(mdl, ds, use_causal_autofe=False)
                t_clean = {k: v for k, v in timing.items() if k != "drift_events"}
                m, c = compute_stream_metrics(ds.y_test, yp, last_tr, rolling_window)
                ad = compute_adaptation_metrics(ds.y_test, yp, ds.drift_points_test)
                raw_rows.append({"dataset": ds.name, "model": rname, "seed": seed, **m, **ad, **t_clean})
                if seed == SEEDS[0]:
                    curves_seed0[rname] = c
            _log_summary(raw_rows, rname)

    # 2. Capacity-matched Neural Baselines + Fixed-Order Fractional Sweep
    neural_specs = [
        ("Online MLP", "mlp", 1.0, 1),
        ("Online GRU", "gru", 1.0, 1),
        ("Online LSTM", "lstm", 1.0, 1),
        ("Fixed-FNN (a=0.3)", "fractional", 0.3, 32),
        ("Fixed-FNN (a=0.5)", "fractional", 0.5, 32),
        ("Fixed-FNN (a=0.7)", "fractional", 0.7, 32),
        ("Fixed-FNN (a=0.9)", "fractional", 0.9, 32),
        ("Fixed-FNN (a=1.0)", "fractional", 1.0, 32),
    ]

    for label, bb, alpha_val, L_val in neural_specs:
        for seed in SEEDS:
            yp, timing = run_streaming_neural_model(
                ds,
                backbone=bb,
                alpha=alpha_val,
                horizon=L_val,
                dt=0.2,
                hidden_dim=64,
                use_damping=True,
                seed=seed,
                init_epochs=12,
                init_seq_len=32,
                init_lr=1e-3,
                online_lr=1e-3,
                update_batch_size=update_batch_size,
                device_str=device_str,
            )
            m, c = compute_stream_metrics(ds.y_test, yp, last_tr, rolling_window)
            ad = compute_adaptation_metrics(ds.y_test, yp, ds.drift_points_test)
            raw_rows.append({"dataset": ds.name, "model": label, "seed": seed, **m, **ad, **timing})
            if seed == SEEDS[0]:
                curves_seed0[label] = c
        _log_summary(raw_rows, label)

    df_raw = pd.DataFrame(raw_rows)
    safe_name = ds.name.replace(" ", "_").replace("[", "").replace("]", "").lower()
    df_raw.to_csv(OUT_DIR / f"raw_{safe_name}.csv", index=False)

    # Aggregate mean/std
    agg_cols = [
        "accuracy", "f1_attack", "macro_f1", "fpr", "kappa_temporal",
        "mean_rolling_macro_f1", "post_drift_macro_f1", "mean_recovery_steps",
        "drift1_post_f1", "drift2_post_f1", "drift3_post_f1",
        "train_time_s", "stream_time_s", "ms_per_sample", "n_params",
        "mean_grad_norm", "max_grad_norm", "max_state_norm",
    ]
    agg_rows = []
    for mname, grp in df_raw.groupby("model", sort=False):
        row = {"dataset": ds.name, "model": mname, "n_seeds": len(grp), "update_bs": update_batch_size}
        for col in agg_cols:
            if col in grp.columns:
                row[f"{col}_mean"] = float(grp[col].mean())
                row[f"{col}_std"] = float(grp[col].std(ddof=0))
        agg_rows.append(row)
    return pd.DataFrame(agg_rows), curves_seed0


def _log_summary(rows: List[Dict], label: str) -> None:
    sub = [r for r in rows if r["model"] == label]
    mf1 = np.mean([r["macro_f1"] for r in sub]) * 100
    mf1_s = np.std([r["macro_f1"] for r in sub]) * 100
    pdf1 = np.nanmean([r["post_drift_macro_f1"] for r in sub]) * 100
    kt = np.mean([r["kappa_temporal"] for r in sub])
    ms = np.mean([r["ms_per_sample"] for r in sub])
    npar = sub[0].get("n_params", 0)
    print(f"  [{label:20s}] MacroF1={mf1:6.2f}±{mf1_s:4.2f}% | PostDriftF1={pdf1:6.2f}% | KappaT={kt:+.3f} | {ms:.3f} ms/s | params={npar}")


def run_failure_analysis_probes() -> Dict:
    """
    Task E — Targeted Failure Analysis:
      1. Undamped vs Damped Fixed-FNN (a=0.5) on cicids2017_0.01km
      2. Step-size instability sweep (dt in {0.2, 0.5, 1.0, 2.0}) on synth_abrupt
      3. Memory horizon sweep (L in {8, 32, 64, 128}) on synth_recurring & cicids2017_0.01km
      4. Cadence sensitivity (bs=4 vs bs=16) on oracle_rf_100_0.01
    """
    print(f"\n{'='*84}\nCP2 Task E: Targeted Failure Analysis Probes\n{'='*84}")
    out = {"undamped_vs_damped": [], "dt_instability": [], "horizon_sweep": [], "oracle_cadence": []}

    ds_cic = load_reference_dataset("cicids2017_0.01km")
    ds_abr = make_synthetic_drift_dataset("synth_abrupt")
    ds_rec = make_synthetic_drift_dataset("synth_recurring")
    ds_ora = load_reference_dataset("oracle_rf_100_0.01")

    # 1. Damped vs Undamped on real traffic (CICIDS2017)
    for use_d in [True, False]:
        yp, t = run_streaming_neural_model(ds_cic, backbone="fractional", alpha=0.5, horizon=32, dt=0.2, use_damping=use_d, seed=42, update_batch_size=16)
        m, _ = compute_stream_metrics(ds_cic.y_test, yp, int(ds_cic.y_train[-1]), 500)
        rec = {"use_damping": use_d, "macro_f1": m["macro_f1"], "f1_attack": m["f1_attack"], "max_state_norm": t["max_state_norm"], "max_grad_norm": t["max_grad_norm"], "has_nan": t["has_nan"]}
        out["undamped_vs_damped"].append(rec)
        print(f"  [Damping={str(use_d):5s}] CICIDS MacroF1={100*m['macro_f1']:.2f}% | max||h||={t['max_state_norm']:.2f} | max||g||={t['max_grad_norm']:.2f}")

    # 2. Step-size (dt) sweep on synth_abrupt
    for dt_val in [0.1, 0.2, 0.5, 1.0, 2.0]:
        yp, t = run_streaming_neural_model(ds_abr, backbone="fractional", alpha=0.5, horizon=32, dt=dt_val, use_damping=True, seed=42, update_batch_size=16)
        m, _ = compute_stream_metrics(ds_abr.y_test, yp, int(ds_abr.y_train[-1]), 400)
        ad = compute_adaptation_metrics(ds_abr.y_test, yp, ds_abr.drift_points_test)
        rec = {"dt": dt_val, "macro_f1": m["macro_f1"], "post_drift_f1": ad["post_drift_macro_f1"], "max_state_norm": t["max_state_norm"], "max_grad_norm": t["max_grad_norm"], "has_nan": t["has_nan"]}
        out["dt_instability"].append(rec)
        print(f"  [dt={dt_val:4.1f}] Abrupt MacroF1={100*m['macro_f1']:.2f}% | PostDriftF1={100*ad['post_drift_macro_f1']:.2f}% | max||h||={t['max_state_norm']:.2f}")

    # 3. Memory horizon L sweep on synth_recurring & cicids2017_0.01km
    for dlabel, dset in [("synth_recurring", ds_rec), ("cicids2017_0.01km", ds_cic)]:
        for L_val in [8, 32, 64, 128]:
            yp, t = run_streaming_neural_model(dset, backbone="fractional", alpha=0.5, horizon=L_val, dt=0.2, use_damping=True, seed=42, update_batch_size=16)
            m, _ = compute_stream_metrics(dset.y_test, yp, int(dset.y_train[-1]), 400)
            rec = {"dataset": dlabel, "L": L_val, "macro_f1": m["macro_f1"], "ms_per_sample": t["ms_per_sample"], "infer_ms": t["infer_ms_per_sample"]}
            out["horizon_sweep"].append(rec)
            print(f"  [Horizon {dlabel:17s} L={L_val:3d}] MacroF1={100*m['macro_f1']:.2f}% | {t['ms_per_sample']:.3f} ms/s")

    # 4. ORACLE RF cadence comparison (bs=4 vs bs=16) for MLP, GRU, Fixed-FNN(0.5), Fixed-FNN(0.9)
    for bs in [4, 16]:
        for lbl, bb, a_val in [("MLP", "mlp", 1.0), ("GRU", "gru", 1.0), ("Fixed-FNN (a=0.5)", "fractional", 0.5), ("Fixed-FNN (a=0.9)", "fractional", 0.9)]:
            yp, t = run_streaming_neural_model(ds_ora, backbone=bb, alpha=a_val, horizon=32, dt=0.2, seed=42, update_batch_size=bs)
            m, _ = compute_stream_metrics(ds_ora.y_test, yp, int(ds_ora.y_train[-1]), 200)
            rec = {"bs": bs, "model": lbl, "macro_f1": m["macro_f1"], "f1_attack": m["f1_attack"], "ms_per_sample": t["ms_per_sample"]}
            out["oracle_cadence"].append(rec)
            print(f"  [ORACLE bs={bs:2d} {lbl:17s}] MacroF1={100*m['macro_f1']:.2f}% | RogueF1={100*m['f1_attack']:.2f}% | {t['ms_per_sample']:.3f} ms/s")

    (OUT_DIR / "cp2_failure_analysis.json").write_text(json.dumps(out, indent=2))
    return out


def plot_cp2_summary(df_all: pd.DataFrame, synth_curves: Dict[str, Dict[str, Dict[str, np.ndarray]]]) -> None:
    """Create 2 summary figures: (1) Synthetic rolling Macro-F1 trajectories, (2) Alpha sensitivity across datasets."""
    # Figure 1: Synthetic Drift Rolling Macro-F1 Trajectories
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=False)
    plot_models = [
        ("ARF-3", "#ff7f0e", "--"),
        ("Online MLP", "#7f7f7f", ":"),
        ("Online GRU", "#2ca02c", "-"),
        ("Fixed-FNN (a=0.3)", "#1f77b4", "-."),
        ("Fixed-FNN (a=0.7)", "#d62728", "-"),
        ("Fixed-FNN (a=1.0)", "#9467bd", "--"),
    ]
    drift_map = {
        "synth_gradual [SYNTHETIC]": [2000, 5000],
        "synth_recurring [SYNTHETIC]": [2000, 4500, 7000],
        "synth_abrupt [SYNTHETIC]": [2500, 5500],
    }
    for ax, (dname, cdict) in zip(axes, synth_curves.items()):
        for mname, col, ls in plot_models:
            if mname in cdict:
                ax.plot(cdict[mname]["roll_idx"], cdict[mname]["roll_macro_f1"] * 100, label=mname, color=col, linestyle=ls, linewidth=1.6)
        for dp in drift_map.get(dname, []):
            ax.axvline(dp, color="black", linestyle="--", alpha=0.45, linewidth=1.1)
        ax.set_title(f"Rolling Macro-F1 (W=400) — {dname}")
        ax.set_ylabel("Macro-F1 (%)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right", fontsize=8, ncol=3)
    axes[-1].set_xlabel("Test Stream Sample Index")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "cp2_synthetic_drift_curves.png", dpi=150)
    plt.close(fig)

    # Figure 2: Alpha Sweep vs Baselines across Synthetic & Real Datasets
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    alphas = [0.3, 0.5, 0.7, 0.9, 1.0]
    alpha_labels = [f"Fixed-FNN (a={a})" for a in alphas]

    for ax, (title, dlist) in zip(
        axes,
        [
            ("Controlled Synthetic Drift [SYNTHETIC]", ["synth_gradual [SYNTHETIC]", "synth_recurring [SYNTHETIC]", "synth_abrupt [SYNTHETIC]"]),
            ("Real Chronological ZTN Datasets (bs=16)", ["cicids2017_0.01km", "hf_cicids2017_temporal_tue_mid_s100", "oracle_rf_100_0.01"]),
        ],
    ):
        for dname in dlist:
            sub = df_all[df_all["dataset"] == dname]
            if sub.empty:
                continue
            ys = [float(sub[sub["model"] == lbl]["macro_f1_mean"].values[0]) * 100 for lbl in alpha_labels]
            yerr = [float(sub[sub["model"] == lbl]["macro_f1_std"].values[0]) * 100 for lbl in alpha_labels]
            short = dname.replace(" [SYNTHETIC]", "").replace("_tue_mid_s100", "")
            line = ax.errorbar(alphas, ys, yerr=yerr, marker="o", capsize=3, linewidth=1.8, label=f"{short} (FNN)")
            # Horizontal dashed reference for GRU on same dataset
            gru_val = float(sub[sub["model"] == "Online GRU"]["macro_f1_mean"].values[0]) * 100
            ax.axhline(gru_val, color=line[0].get_color(), linestyle=":", alpha=0.65, linewidth=1.2, label=f"{short} (GRU={gru_val:.1f}%)")
        ax.set_title(title)
        ax.set_xlabel("Fixed Fractional Order α")
        ax.set_ylabel("Overall Prequential Macro-F1 (%)")
        ax.set_xticks(alphas)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.5, loc="best")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "cp2_alpha_sensitivity.png", dpi=150)
    plt.close(fig)
    print(f"Saved CP2 summary figures in {OUT_DIR}")


def main() -> None:
    all_dfs: List[pd.DataFrame] = []
    synth_curves: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}

    # A. Controlled Synthetic Benchmarks (explicitly labeled synthetic)
    for scen in ["synth_gradual", "synth_recurring", "synth_abrupt"]:
        ds = make_synthetic_drift_dataset(scen)
        df_s, curves = run_benchmark_suite(ds, rolling_window=400, update_batch_size=16, include_river=True, device_str="cpu")
        all_dfs.append(df_s)
        synth_curves[ds.name] = curves

    # B. Real-World Chronological ZTN Datasets (All 3 CP1 Datasets)
    real_specs = [
        ("cicids2017_0.01km", 500, 16),
        ("hf_cicids2017_temporal", 500, 16),
        ("oracle_rf_100_0.01", 200, 16),
    ]
    for dname, win, bs in real_specs:
        ds = load_reference_dataset(dname)
        df_r, _ = run_benchmark_suite(ds, rolling_window=win, update_batch_size=bs, include_river=False, device_str="cpu")
        all_dfs.append(df_r)

    df_all = pd.concat(all_dfs, ignore_index=True)
    df_all.to_csv(OUT_DIR / "cp2_benchmark_summary_all.csv", index=False)

    # C. Task E Failure Analysis Probes
    run_failure_analysis_probes()

    # D. Plots
    plot_cp2_summary(df_all, synth_curves)
    print("\nAll CP2 benchmarks and failure-analysis experiments completed successfully.")


if __name__ == "__main__":
    main()
