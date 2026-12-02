"""
Checkpoint 3 Extension Runner — Addressing Researcher Review Feedback:
  1. Experiment A: Apples-to-Apples `bs=1` Comparison vs. `ARF-3` & Drift-Aware `SH-CASH`
     - Compares `ARF-3`, `SRP-3`, `SH-CASH (Trees Only)`, `SH-CASH (Hybrid: Trees+Neural)`,
       `Online MLP`, `Online GRU`, `Adaptive-ExpNet`, and `Adaptive-FNN (Heur, L=8)` at
       matched `bs=1` update cadence across ALL 7 CP3 datasets (4 controlled `[SYNTHETIC]`
       drift scenarios + 3 real chronological ZTN datasets).
     - Logs exact drift-triggered model re-selection counts, initial winners, selection
       timelines, and per-candidate usage shares for both SH-CASH variants.
  2. Experiment B: Strictly Causal Feature Selection / Reduction Study
     - Compares `None (All Features)` vs. `PCA (95% var)` vs. `PCA (16 comp)` vs.
       `SelectKBest (ANOVA-F, 50%)` vs. `SelectKBest (Mutual Info, 50%)` across all 3 real
       ZTN datasets (`cicids2017_0.01km`, `hf_cicids2017_temporal`, `oracle_rf_100_0.01`)
       for `ARF-3`, `Online MLP (bs=1)`, `Adaptive-FNN (bs=1)`, and `SH-CASH (Hybrid)`.

Memory & Speed Architecture:
  - Precomputes all thinned datasets & causal feature transforms ONCE in the main process into
    compact (<5 MB) per-split `.pkl` files under `/tmp/ztn_cp3_ext_cache/`, then uses clean
    `spawn` workers (avoiding OpenBLAS/PyTorch `fork` deadlocks and avoiding multi-GB Parquet
    reloads in workers).
  - Saves incremental per-job results to `results/cp3_ext/checkpoint_jobs.jsonl` so runs are
    100% crash/restart-resumable.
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
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
torch.set_num_threads(1)

from baselines import make_river_model, run_river_online_model
from data_utils import StreamDataset, load_reference_dataset
from metrics_eval import compute_stream_metrics
from sh_cash_hybrid import (
    apply_causal_feature_transform,
    run_drift_aware_shcash,
    run_neural_bs1_fast,
)
from synthetic_drift import make_synthetic_drift_dataset

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results" / "cp3_ext"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_PATH = OUT_DIR / "checkpoint_jobs.jsonl"
CACHE_DIR = Path("/tmp/ztn_cp3_ext_cache")

SEEDS = [42, 43, 44]
MAX_WORKERS = min(8, max(2, (os.cpu_count() or 4) - 2))


def _cache_file(ds_key: str, fe_method: str, seed: int) -> Path:
    eff_seed = SEEDS[0] if (ds_key.startswith("s5") and fe_method in ("none", "pca_95", "pca_16", "selectk_f")) else seed
    return CACHE_DIR / f"{ds_key}__{fe_method}__{eff_seed}.pkl"


def _prepare_disk_cache() -> None:
    """Precompute compact (<5 MB) thinned & FE-transformed datasets once on disk."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    synth_map = {
        "s1_stable": "synth_stable",
        "s2_abrupt": "synth_abrupt",
        "s3_gradual": "synth_gradual",
        "s4_recurring": "synth_recurring",
    }

    # Check if all required files already exist
    needed: List[Path] = []
    for ds_key in synth_map:
        for seed in SEEDS:
            needed.append(_cache_file(ds_key, "none", seed))
    for ds_key in ("s5a_cicids1pct", "s5b_hf_cicids2017", "s5c_oracle_rf"):
        for fe_m in ("none", "pca_95", "pca_16", "selectk_f", "selectk_mi"):
            for seed in SEEDS:
                needed.append(_cache_file(ds_key, fe_m, seed))

    if all(p.exists() for p in set(needed)):
        print(f"[Cache] All {len(set(needed))} precomputed dataset splits already in {CACHE_DIR}.", flush=True)
        return

    print("[Cache] Loading 3 real ZTN datasets once & writing compact FE splits ...", flush=True)
    real_cache: Dict[str, StreamDataset] = {
        "s5a_cicids1pct": load_reference_dataset("cicids2017_0.01km"),
        "s5b_hf_cicids2017": load_reference_dataset("hf_cicids2017_temporal"),
        "s5c_oracle_rf": load_reference_dataset("oracle_rf_100_0.01"),
    }
    gc.collect()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for ds_key, syn_name in synth_map.items():
            for seed in SEEDS:
                cf = _cache_file(ds_key, "none", seed)
                if not cf.exists():
                    ds_syn = make_synthetic_drift_dataset(syn_name, seed=seed)
                    pair = apply_causal_feature_transform(ds_syn, "none", seed=seed)
                    with open(cf, "wb") as f:
                        pickle.dump(pair, f, protocol=pickle.HIGHEST_PROTOCOL)

        for ds_key, ds_real in real_cache.items():
            for fe_m in ("none", "pca_95", "pca_16", "selectk_f", "selectk_mi"):
                for seed in SEEDS:
                    cf = _cache_file(ds_key, fe_m, seed)
                    if cf.exists():
                        continue
                    ds_t, info_t = apply_causal_feature_transform(ds_real, method=fe_m, seed=seed)
                    if fe_m.startswith("pca"):
                        ds_t.name = f"pcafeat_{ds_key}_{fe_m}"
                    with open(cf, "wb") as f:
                        pickle.dump((ds_t, info_t), f, protocol=pickle.HIGHEST_PROTOCOL)

    del real_cache
    gc.collect()
    print(f"[Cache] Ready in {CACHE_DIR}.", flush=True)


def _job_id(j: Dict) -> str:
    return f"{j['exp']}|{j['ds_key']}|{j['fe_method']}|{j['model_name']}|{j['seed']}"


def _run_single_job(job: Dict) -> Dict:
    """Worker function executed in a clean `spawn` single-threaded process."""
    torch.set_num_threads(1)

    exp = job["exp"]
    ds_key = job["ds_key"]
    model_name = job["model_name"]
    fe_method = job["fe_method"]
    seed = job["seed"]

    with open(_cache_file(ds_key, fe_method, seed), "rb") as f:
        ds, fe_info = pickle.load(f)

    t0 = time.perf_counter()
    extra_telemetry: Dict[str, object] = {}

    if model_name == "ARF-3 (bs=1)":
        clf = make_river_model("ARF-3", seed=seed)
        y_pred, info = run_river_online_model(clf, ds)
    elif model_name == "SRP-3 (bs=1)":
        clf = make_river_model("SRP-3", seed=seed)
        y_pred, info = run_river_online_model(clf, ds)
    elif model_name == "SH-CASH (Trees)":
        y_pred, info = run_drift_aware_shcash(
            ds, pool_mode="trees", seed=seed, neural_bs=1, enable_drift_reselection=True
        )
        extra_telemetry = {
            "drift_reselection_count": info["drift_reselection_count"],
            "drift_reselection_indices": info["drift_reselection_indices"],
            "initial_winner": info["initial_winner"],
            "selection_history": info["selection_history"],
            "model_usage_pct": info["model_usage_pct"],
        }
    elif model_name == "SH-CASH (Hybrid)":
        y_pred, info = run_drift_aware_shcash(
            ds, pool_mode="hybrid", seed=seed, neural_bs=1, enable_drift_reselection=True
        )
        extra_telemetry = {
            "drift_reselection_count": info["drift_reselection_count"],
            "drift_reselection_indices": info["drift_reselection_indices"],
            "initial_winner": info["initial_winner"],
            "selection_history": info["selection_history"],
            "model_usage_pct": info["model_usage_pct"],
        }
    elif model_name == "Online MLP (bs=1)":
        y_pred, info = run_neural_bs1_fast(
            ds, variant="mlp", hidden_dim=64, init_epochs=10, seed=seed
        )
    elif model_name == "Online GRU (bs=1)":
        y_pred, info = run_neural_bs1_fast(
            ds, variant="gru", hidden_dim=64, init_epochs=10, seed=seed
        )
    elif model_name == "Adaptive-ExpNet (bs=1)":
        y_pred, info = run_neural_bs1_fast(
            ds, variant="adaptive_exp", horizon=8, dt=0.5,
            controller_mode="heuristic", hidden_dim=64, init_epochs=10, seed=seed
        )
    elif model_name == "Adaptive-FNN (bs=1)":
        y_pred, info = run_neural_bs1_fast(
            ds, variant="adaptive_fnn", horizon=8, dt=0.5,
            controller_mode="heuristic", hidden_dim=64, init_epochs=10, seed=seed
        )
    else:
        raise ValueError(f"Unknown model_name: {model_name}")

    wall_s = time.perf_counter() - t0
    metrics_dict, _ = compute_stream_metrics(ds.y_test, y_pred, int(ds.y_train[-1]))

    row = {
        "job_id": _job_id(job),
        "exp": exp,
        "dataset": ds_key,
        "fe_method": fe_method,
        "n_features_orig": int(fe_info["n_features_orig"]),
        "n_features_out": int(fe_info["n_features_out"]),
        "explained_var_ratio": float(fe_info["explained_var_ratio"]),
        "model": model_name,
        "seed": int(seed),
        "n_test": int(len(ds.y_test)),
        "n_ref_drifts": int(len(ds.drift_points_test)),
        "macro_f1": float(metrics_dict["macro_f1"]) * 100.0,
        "attack_f1": float(metrics_dict["f1_attack"]) * 100.0,
        "accuracy": float(metrics_dict["accuracy"]) * 100.0,
        "fpr": float(metrics_dict["fpr"]) * 100.0,
        "kappa_temporal": float(metrics_dict["kappa_temporal"]),
        "ms_per_sample": float(info["ms_per_sample"]),
        "train_time_s": float(info["train_time_s"]),
        "wall_time_s": float(wall_s),
        "drift_reselection_count": float(extra_telemetry.get("drift_reselection_count", float("nan"))),
        "initial_winner": str(extra_telemetry.get("initial_winner", "")),
        "adwin_drift_count": float(info.get("adwin_drift_count", float("nan"))),
    }
    return {"row": row, "telemetry": extra_telemetry}


def run_all_experiments() -> Tuple[pd.DataFrame, pd.DataFrame, List[Dict]]:
    exp_a_datasets = [
        "s1_stable",
        "s2_abrupt",
        "s3_gradual",
        "s4_recurring",
        "s5a_cicids1pct",
        "s5b_hf_cicids2017",
        "s5c_oracle_rf",
    ]
    exp_a_models = [
        "ARF-3 (bs=1)",
        "SRP-3 (bs=1)",
        "SH-CASH (Trees)",
        "SH-CASH (Hybrid)",
        "Online MLP (bs=1)",
        "Online GRU (bs=1)",
        "Adaptive-ExpNet (bs=1)",
        "Adaptive-FNN (bs=1)",
    ]
    exp_b_datasets = ["s5a_cicids1pct", "s5b_hf_cicids2017", "s5c_oracle_rf"]
    exp_b_fe_methods = ["pca_95", "pca_16", "selectk_f", "selectk_mi"]
    exp_b_models = [
        "ARF-3 (bs=1)",
        "Online MLP (bs=1)",
        "Adaptive-FNN (bs=1)",
        "SH-CASH (Hybrid)",
    ]

    all_jobs: List[Dict] = []
    for ds_key in exp_a_datasets:
        for model_name in exp_a_models:
            for seed in SEEDS:
                all_jobs.append({
                    "exp": "expA",
                    "ds_key": ds_key,
                    "model_name": model_name,
                    "fe_method": "none",
                    "seed": seed,
                })

    for ds_key in exp_b_datasets:
        for fe_method in exp_b_fe_methods:
            for model_name in exp_b_models:
                for seed in SEEDS:
                    all_jobs.append({
                        "exp": "expB",
                        "ds_key": ds_key,
                        "model_name": model_name,
                        "fe_method": fe_method,
                        "seed": seed,
                    })

    rows: List[Dict] = []
    telemetry_log: List[Dict] = []
    done_ids = set()
    if CKPT_PATH.exists():
        with open(CKPT_PATH, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                r = rec["row"]
                done_ids.add(r["job_id"])
                rows.append(r)
                if rec["telemetry"]:
                    telemetry_log.append({
                        "exp": r["exp"],
                        "dataset": r["dataset"],
                        "fe_method": r["fe_method"],
                        "model": r["model"],
                        "seed": r["seed"],
                        "macro_f1": round(r["macro_f1"], 2),
                        **rec["telemetry"],
                    })
        print(f"[Resume] Loaded {len(done_ids)} completed jobs from {CKPT_PATH.name}.", flush=True)

    pending_jobs = [j for j in all_jobs if _job_id(j) not in done_ids]
    print(
        f"[Run] Executing {len(pending_jobs)} pending jobs (of {len(all_jobs)} total) "
        f"across {MAX_WORKERS} spawn workers ...",
        flush=True,
    )

    if pending_jobs:
        _prepare_disk_cache()
        t_all0 = time.perf_counter()
        done_now = 0
        ctx = mp.get_context("spawn")

        ex = ProcessPoolExecutor(max_workers=MAX_WORKERS, mp_context=ctx)
        try:
            with open(CKPT_PATH, "a") as ckpt_f:
                fut_map = {ex.submit(_run_single_job, j): j for j in pending_jobs}
                for fut in as_completed(fut_map):
                    res = fut.result()
                    ckpt_f.write(json.dumps(res) + "\n")
                    ckpt_f.flush()

                    r = res["row"]
                    rows.append(r)
                    if res["telemetry"]:
                        telemetry_log.append({
                            "exp": r["exp"],
                            "dataset": r["dataset"],
                            "fe_method": r["fe_method"],
                            "model": r["model"],
                            "seed": r["seed"],
                            "macro_f1": round(r["macro_f1"], 2),
                            **dict(res["telemetry"]),
                        })
                    done_now += 1
                    if done_now == 1 or done_now % 12 == 0 or done_now == len(pending_jobs):
                        elapsed = time.perf_counter() - t_all0
                        print(
                            f"  [{len(done_ids)+done_now:3d}/{len(all_jobs)}] elapsed={elapsed:5.1f}s | "
                            f"{r['exp']} {r['dataset']} ({r['fe_method']}) {r['model']} s{r['seed']} "
                            f"-> F1={r['macro_f1']:.2f}% ({r['wall_time_s']:.1f}s)",
                            flush=True,
                        )
        except Exception:
            ex.shutdown(wait=False, cancel_futures=True)
            raise
        else:
            ex.shutdown(wait=True)

    df_all = pd.DataFrame(rows)
    df_a = df_all[df_all["exp"] == "expA"].copy()
    mask_none_b = (
        (df_all["exp"] == "expA")
        & (df_all["dataset"].isin(exp_b_datasets))
        & (df_all["model"].isin(exp_b_models))
    )
    df_b = pd.concat([df_all[mask_none_b], df_all[df_all["exp"] == "expB"]], ignore_index=True)
    return df_a, df_b, telemetry_log


def save_summaries_and_plots(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    telemetry_log: List[Dict],
) -> None:
    df_a.to_csv(OUT_DIR / "expA_bs1_shcash_raw.csv", index=False)
    df_b.to_csv(OUT_DIR / "expB_feature_selection_raw.csv", index=False)
    with open(OUT_DIR / "expA_shcash_drift_telemetry.json", "w") as f:
        json.dump(telemetry_log, f, indent=2)

    sum_a = (
        df_a.groupby(["dataset", "model"], as_index=False)
        .agg(
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            attack_f1_mean=("attack_f1", "mean"),
            fpr_mean=("fpr", "mean"),
            kappa_t_mean=("kappa_temporal", "mean"),
            ms_per_sample_mean=("ms_per_sample", "mean"),
            drift_reselect_mean=("drift_reselection_count", "mean"),
            drift_reselect_std=("drift_reselection_count", "std"),
            n_ref_drifts=("n_ref_drifts", "first"),
        )
    )
    sum_a.to_csv(OUT_DIR / "expA_bs1_shcash_summary.csv", index=False)

    sum_b = (
        df_b.groupby(["dataset", "fe_method", "model"], as_index=False)
        .agg(
            n_features_orig=("n_features_orig", "first"),
            n_features_out=("n_features_out", "mean"),
            explained_var=("explained_var_ratio", "mean"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            fpr_mean=("fpr", "mean"),
            ms_per_sample_mean=("ms_per_sample", "mean"),
            drift_reselect_mean=("drift_reselection_count", "mean"),
        )
    )
    sum_b.to_csv(OUT_DIR / "expB_feature_selection_summary.csv", index=False)

    # Plot 1: Apples-to-Apples bs=1 Comparison across All 7 Benchmarks
    ds_order = [
        "s1_stable", "s2_abrupt", "s3_gradual", "s4_recurring",
        "s5a_cicids1pct", "s5b_hf_cicids2017", "s5c_oracle_rf",
    ]
    ds_labels = [
        "S1 Stable\n[SYNTH]", "S2 Abrupt\n[SYNTH]", "S3 Gradual\n[SYNTH]",
        "S4 Recurring\n[SYNTH]", "CICIDS-1%\n(19f)", "HF-CICIDS\n(78f)", "ORACLE RF\n(200f)",
    ]
    models_plot = [
        "ARF-3 (bs=1)",
        "SH-CASH (Trees)",
        "SH-CASH (Hybrid)",
        "Online MLP (bs=1)",
        "Adaptive-ExpNet (bs=1)",
        "Adaptive-FNN (bs=1)",
    ]
    colors = ["#4c72b0", "#8172b3", "#dd8452", "#55a868", "#64b5cd", "#c44e52"]

    fig, ax = plt.subplots(figsize=(14.5, 5.6), dpi=180)
    x = np.arange(len(ds_order))
    w = 0.13
    for i, (m, col) in enumerate(zip(models_plot, colors)):
        means, stds = [], []
        for d in ds_order:
            sub = sum_a[(sum_a["dataset"] == d) & (sum_a["model"] == m)]
            means.append(float(sub["macro_f1_mean"].iloc[0]) if len(sub) else 0.0)
            stds.append(float(sub["macro_f1_std"].iloc[0]) if len(sub) else 0.0)
        offset = (i - (len(models_plot) - 1) / 2.0) * w
        bars = ax.bar(x + offset, means, width=w, yerr=stds, capsize=2.2, label=m, color=col, alpha=0.92)
        for b, val in zip(bars, means):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.7, f"{val:.1f}", ha="center", va="bottom", fontsize=6.2, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(ds_labels, fontsize=9.5)
    ax.set_ylabel("Prequential Macro-F1 (%)", fontsize=11)
    ax.set_ylim(50, 106)
    ax.set_title("Apples-to-Apples (bs=1): ARF-3 vs. Drift-Aware SH-CASH (Trees & Hybrid) vs. Adaptive-FNN", fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.23), frameon=True, fontsize=9)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "cp3_ext_arf_vs_fnn_shcash.png", bbox_inches="tight")
    plt.close()

    # Plot 2: Feature Selection / PCA Impact on Real ZTN Datasets
    fe_order = ["none", "pca_95", "pca_16", "selectk_f", "selectk_mi"]
    fe_labels = ["All Feats\n(None)", "PCA\n(95% Var)", "PCA\n(16 Comp)", "SelectK\n(ANOVA-F)", "SelectK\n(Mut. Info)"]
    real_ds = ["s5a_cicids1pct", "s5b_hf_cicids2017", "s5c_oracle_rf"]
    real_titles = ["CICIDS2017-1% (19f)", "HF-CICIDS2017 (78f)", "ORACLE RF (200f)"]
    fe_models = ["ARF-3 (bs=1)", "Online MLP (bs=1)", "Adaptive-FNN (bs=1)", "SH-CASH (Hybrid)"]
    fe_colors = ["#4c72b0", "#55a868", "#c44e52", "#dd8452"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=180, sharey=False)
    for ax, d, title in zip(axes, real_ds, real_titles):
        x = np.arange(len(fe_order))
        w = 0.19
        for i, (m, col) in enumerate(zip(fe_models, fe_colors)):
            means, stds = [], []
            for fe in fe_order:
                sub = sum_b[(sum_b["dataset"] == d) & (sum_b["fe_method"] == fe) & (sum_b["model"] == m)]
                means.append(float(sub["macro_f1_mean"].iloc[0]) if len(sub) else 0.0)
                stds.append(float(sub["macro_f1_std"].iloc[0]) if len(sub) else 0.0)
            offset = (i - 1.5) * w
            ax.bar(x + offset, means, width=w, yerr=stds, capsize=2, label=m, color=col, alpha=0.92)
        ax.set_xticks(x)
        ax.set_xticklabels(fe_labels, fontsize=8.5)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel("Macro-F1 (%)", fontsize=10)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ymin = max(60.0, float(sum_b[sum_b["dataset"] == d]["macro_f1_mean"].min()) - 4.0)
        ax.set_ylim(ymin, 100.5)
    axes[1].legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.26), frameon=True, fontsize=9)
    fig.suptitle("Causal Feature Selection & PCA Impact Across Real ZTN Datasets (bs=1)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "cp3_ext_feature_selection_pca.png", bbox_inches="tight")
    plt.close()

    # Plot 3: SH-CASH Drift Re-Selection Counts per Dataset
    fig, ax = plt.subplots(figsize=(11.5, 4.6), dpi=180)
    x = np.arange(len(ds_order))
    w = 0.28
    for i, (m, col) in enumerate([("SH-CASH (Trees)", "#8172b3"), ("SH-CASH (Hybrid)", "#dd8452")]):
        means, stds = [], []
        for d in ds_order:
            sub = sum_a[(sum_a["dataset"] == d) & (sum_a["model"] == m)]
            means.append(float(sub["drift_reselect_mean"].iloc[0]) if len(sub) else 0.0)
            stds.append(float(sub["drift_reselect_std"].iloc[0]) if len(sub) else 0.0)
        offset = (i - 0.5) * w
        bars = ax.bar(x + offset, means, width=w, yerr=stds, capsize=3, label=m, color=col, alpha=0.92)
        for b, val in zip(bars, means):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.3, f"{val:.1f}", ha="center", va="bottom", fontsize=8.5)
    ref_drifts = [float(sum_a[sum_a["dataset"] == d]["n_ref_drifts"].iloc[0]) for d in ds_order]
    ax.plot(x, ref_drifts, "ko--", markersize=7, linewidth=1.5, label="Reference / Ground-Truth Drifts")

    ax.set_xticks(x)
    ax.set_xticklabels(ds_labels, fontsize=9.2)
    ax.set_ylabel("Number of Drift-Triggered Model Re-Selections", fontsize=10)
    ax.set_title("Drift-Aware SH-CASH: Model Re-Selection Frequency per Dataset (Mean ± SD, 3 Seeds)", fontsize=11.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper left", fontsize=9)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "cp3_ext_shcash_drift_selections.png", bbox_inches="tight")
    plt.close()

    # Clean up temporary /tmp pickle cache
    shutil.rmtree(CACHE_DIR, ignore_errors=True)

    print("\n=== Experiment A Summary (bs=1 Matched Cadence) ===", flush=True)
    print(sum_a[["dataset", "model", "macro_f1_mean", "macro_f1_std", "ms_per_sample_mean", "drift_reselect_mean"]].to_string(index=False), flush=True)
    print("\n=== Experiment B Summary (Feature Selection / PCA) ===", flush=True)
    print(sum_b[["dataset", "fe_method", "n_features_out", "model", "macro_f1_mean", "macro_f1_std"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    t_start = time.perf_counter()
    df_a, df_b, telemetry = run_all_experiments()
    save_summaries_and_plots(df_a, df_b, telemetry)
    print(f"\nAll CP3 Extension experiments finished in {(time.perf_counter() - t_start)/60.0:.2f} min.", flush=True)
