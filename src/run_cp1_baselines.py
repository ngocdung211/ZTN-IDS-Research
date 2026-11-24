"""
Checkpoint 1 — Reproducible Baseline Reproduction Runner.
Executes leakage-free prequential evaluations across 3 seeds on:
  1. cicids2017_0.01km (Cross-Layer IDS, primary 1% subset)
  2. oracle_rf_100_0.01 (Physical-Layer Authentication, secondary 1% subset)

Saves raw JSON results, summary CSV tables, and prequential figures to results/cp1/.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from baselines import (
    make_river_model,
    run_mlp_baseline,
    run_river_online_model,
    run_static_lightgbm,
    run_trivial_baselines,
)
from data_utils import load_reference_dataset
from metrics_eval import compute_stream_metrics

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results" / "cp1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 43, 44]


def evaluate_dataset(dataset_name: str, rolling_window: int) -> pd.DataFrame:
    ds = load_reference_dataset(dataset_name)
    last_train_label = int(ds.y_train[-1])
    print(f"\n{'='*80}\nRunning CP1 Baselines on {dataset_name} (train={len(ds.y_train)}, test={len(ds.y_test)})\n{'='*80}")

    raw_records: List[Dict] = []
    # Store seed-0 rolling curves for plotting
    curves_for_plot: Dict[str, Dict[str, np.ndarray]] = {}

    # 1. Trivial baselines (deterministic)
    for mname, (yp, timing) in run_trivial_baselines(ds).items():
        m, c = compute_stream_metrics(ds.y_test, yp, last_train_label, rolling_window)
        rec = {"dataset": dataset_name, "model": mname, "seed": 42, **m, **timing}
        raw_records.append(rec)
        curves_for_plot[mname] = c
        print(f"  [{mname:22s}] Acc={100*m['accuracy']:6.2f}% | MacroF1={100*m['macro_f1']:6.2f}% | AtkF1={100*m['f1_attack']:6.2f}% | KappaT={m['kappa_temporal']:+.3f}")

    # 2. Static LightGBM (3 seeds)
    for seed in SEEDS:
        yp, timing = run_static_lightgbm(ds, seed=seed)
        m, c = compute_stream_metrics(ds.y_test, yp, last_train_label, rolling_window)
        raw_records.append({"dataset": dataset_name, "model": "Static LightGBM", "seed": seed, **m, **timing})
        if seed == SEEDS[0]:
            curves_for_plot["Static LightGBM"] = c
    _print_agg(raw_records, "Static LightGBM")

    # 3. Reference River models (1 run for deterministic HT/EFDT, 3 seeds for stochastic models)
    river_models = [
        ("HT", False, [42]),
        ("HAT", False, SEEDS),
        ("HAT-DDM", False, SEEDS),
        ("EFDT", False, [42]),
        ("AMF", False, SEEDS),
        ("LB", False, SEEDS),
        ("ARF-3", False, SEEDS),
        ("ARF-3 + CausalAutoFE", True, SEEDS),
        ("SRP-3", False, SEEDS),
        ("SH-CASH (Clean)", False, SEEDS),
    ]
    for label, use_fe, seeds_to_run in river_models:
        base_name = "ARF-3" if label == "ARF-3 + CausalAutoFE" else label
        for seed in seeds_to_run:
            model = make_river_model(base_name, seed=seed)
            yp, timing = run_river_online_model(model, ds, use_causal_autofe=use_fe)
            timing_clean = {k: v for k, v in timing.items() if k != "drift_events"}
            m, c = compute_stream_metrics(ds.y_test, yp, last_train_label, rolling_window)
            raw_records.append({"dataset": dataset_name, "model": label, "seed": seed, **m, **timing_clean})
            if seed == seeds_to_run[0]:
                curves_for_plot[label] = c
        _print_agg(raw_records, label)

    # 4. PyTorch MLP baselines (Static MLP, Online MLP bs=1, Online MLP bs=16)
    for label, online_upd, bs in [
        ("Static MLP (PyTorch)", False, 1),
        ("Online MLP (bs=1)", True, 1),
        ("Online MLP (bs=16)", True, 16),
    ]:
        for seed in SEEDS:
            yp, timing = run_mlp_baseline(
                ds,
                online_update=online_upd,
                seed=seed,
                hidden_dim=64,
                init_epochs=15,
                init_lr=1e-3,
                online_lr=1e-3,
                update_batch_size=bs,
                device_str="cpu",  # single-sample streaming has lower launch overhead on CPU; benchmark GPU in CP2
            )
            m, c = compute_stream_metrics(ds.y_test, yp, last_train_label, rolling_window)
            raw_records.append({"dataset": dataset_name, "model": label, "seed": seed, **m, **timing})
            if seed == SEEDS[0]:
                curves_for_plot[label] = c
        _print_agg(raw_records, label)

    df_raw = pd.DataFrame(raw_records)
    df_raw.to_csv(OUT_DIR / f"raw_runs_{dataset_name}.csv", index=False)

    # Aggregate mean +/- std across seeds
    metric_cols = [
        "accuracy", "precision_attack", "recall_attack", "f1_attack", "macro_f1",
        "fpr", "cohen_kappa", "kappa_temporal", "mean_rolling_macro_f1",
        "train_time_s", "stream_time_s", "ms_per_sample", "peak_mem_mb",
    ]
    agg_rows = []
    for mname, grp in df_raw.groupby("model", sort=False):
        row = {"dataset": dataset_name, "model": mname, "n_seeds": len(grp)}
        for col in metric_cols:
            if col in grp.columns:
                row[f"{col}_mean"] = float(grp[col].mean())
                row[f"{col}_std"] = float(grp[col].std(ddof=0))
        agg_rows.append(row)
    df_agg = pd.DataFrame(agg_rows)
    df_agg.to_csv(OUT_DIR / f"summary_{dataset_name}.csv", index=False)

    # Plot prequential curves (Cumulative Acc + Rolling Macro-F1 + Label Rate)
    _plot_curves(ds, curves_for_plot, rolling_window, OUT_DIR / f"cp1_{dataset_name}_prequential.png")
    return df_agg


def _print_agg(records: List[Dict], mname: str) -> None:
    sub = [r for r in records if r["model"] == mname]
    acc = np.mean([r["accuracy"] for r in sub]) * 100
    mf1 = np.mean([r["macro_f1"] for r in sub]) * 100
    af1 = np.mean([r["f1_attack"] for r in sub]) * 100
    kt = np.mean([r["kappa_temporal"] for r in sub])
    ms = np.mean([r["ms_per_sample"] for r in sub])
    print(f"  [{mname:22s}] Acc={acc:6.2f}% | MacroF1={mf1:6.2f}% | AtkF1={af1:6.2f}% | KappaT={kt:+.3f} | {ms:.3f} ms/sample")


def _plot_curves(ds, curves_dict: Dict[str, Dict[str, np.ndarray]], rolling_window: int, out_path: Path) -> None:
    selected = [
        ("Static LightGBM", "#7f7f7f", "--"),
        ("HT", "#1f77b4", ":"),
        ("ARF-3", "#ff7f0e", "-"),
        ("SRP-3", "#2ca02c", "-"),
        ("SH-CASH (Clean)", "#d62728", "-"),
        ("Online MLP (bs=1)", "#9467bd", "-"),
        ("Online MLP (bs=16)", "#8c564b", "-."),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True, gridspec_kw={"height_ratios": [2, 2, 1]})

    # Panel 1: Cumulative Accuracy
    ax = axes[0]
    for name, color, ls in selected:
        if name in curves_dict:
            ca = curves_dict[name]["cum_acc"] * 100
            step = max(1, len(ca) // 1000)
            xs = np.arange(0, len(ca), step)
            ax.plot(xs, ca[::step], label=f"{name} ({ca[-1]:.2f}%)", color=color, linestyle=ls, linewidth=1.6)
    for idx_d, dp in enumerate(ds.drift_points_test):
        if dp < len(ds.y_test):
            ax.axvline(dp, color="red", alpha=0.4, linestyle="--", linewidth=1.1)
            if idx_d < len(ds.drift_labels_test):
                ax.text(dp + 40, ax.get_ylim()[0] + 2, ds.drift_labels_test[idx_d], color="red", fontsize=8, rotation=90, va="bottom")
    ax.set_ylabel("Cumulative Acc (%)")
    ax.set_title(f"CP1 Leakage-Free Prequential Baseline Comparison — {ds.name}")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", fontsize=8, ncol=2)

    # Panel 2: Rolling Macro-F1
    ax = axes[1]
    for name, color, ls in selected:
        if name in curves_dict:
            rx = curves_dict[name]["roll_idx"]
            rf1 = curves_dict[name]["roll_macro_f1"] * 100
            ax.plot(rx, rf1, label=name, color=color, linestyle=ls, linewidth=1.5)
    for dp in ds.drift_points_test:
        if dp < len(ds.y_test):
            ax.axvline(dp, color="red", alpha=0.35, linestyle="--", linewidth=1.0)
    ax.set_ylabel(f"Rolling Macro-F1 (W={rolling_window}) %")
    ax.grid(True, alpha=0.3)

    # Panel 3: True Attack Class Prevalence in Rolling Window
    ax = axes[2]
    kernel = np.ones(rolling_window) / rolling_window
    pos_rate = np.convolve(ds.y_test.astype(float), kernel, mode="valid") * 100
    xs_pos = np.arange(rolling_window, len(ds.y_test) + 1)
    ax.fill_between(xs_pos, pos_rate, color="crimson", alpha=0.25)
    ax.plot(xs_pos, pos_rate, color="crimson", linewidth=1.2, label="Rolling Attack Rate (%)")
    for dp in ds.drift_points_test:
        if dp < len(ds.y_test):
            ax.axvline(dp, color="red", alpha=0.35, linestyle="--", linewidth=1.0)
    ax.set_ylabel("Attack Rate (%)")
    ax.set_xlabel("Test Stream Sample Index")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved figure -> {out_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run CP1 leakage-free prequential baselines.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["cicids2017_0.01km", "oracle_rf_100_0.01", "hf_cicids2017_temporal"],
        help="Subset of datasets to run.",
    )
    args = parser.parse_args()

    win_map = {
        "cicids2017_0.01km": 500,
        "oracle_rf_100_0.01": 200,
        "hf_cicids2017_temporal": 500,
    }
    for dname in args.datasets:
        evaluate_dataset(dname, rolling_window=win_map[dname])

    # Merge all available summary CSVs into combined master table
    all_summaries = []
    for dname in ["cicids2017_0.01km", "oracle_rf_100_0.01", "hf_cicids2017_temporal"]:
        p = OUT_DIR / f"summary_{dname}.csv"
        if p.exists():
            all_summaries.append(pd.read_csv(p))
    if all_summaries:
        combined = pd.concat(all_summaries, ignore_index=True)
        combined.to_csv(OUT_DIR / "cp1_baseline_summary_all.csv", index=False)
    print("\nAll requested CP1 baseline experiments completed successfully.")
