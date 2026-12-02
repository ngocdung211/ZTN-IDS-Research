"""
Checkpoint 3 System Upgrades Benchmark Runner — Evaluating All 4 Weak-Point Fixes:
  - Weak Point A (Speed Bottleneck -> <0.50 ms/sample):
      `ARF-3` vs `Adaptive-FNN v1 (bs=1, Full Backprop)` vs `Fast Event-Triggered FNN`
      (`tau=0.90` & `tau=0.80`) vs `2-Tier Cascade (ARF-3 -> Fast-FNN)`.
  - Weak Point B (Recurring Drift Blind-Flush Fix):
      `No Regime Bank` vs `+Regime Memory Bank` on `s4_recurring` & `s2_abrupt`
      (both `bs=16` and `bs=1`).
  - Weak Point C (Dynamic Drift Feature Engineering vs Frozen X_train FE):
      `Static PCA-16` vs `Subspace-Aligned Drift-PCA-16`, and
      `Static Top-K Gate` vs `Dynamic Drift Top-K Gate` across all 3 real ZTN datasets.
  - Weak Point D + Full System v2 (Online Class-Imbalance + Combined A+B+C+D):
      `Plain CrossEntropy` vs `+Causal Balanced Focal Loss` vs `FULL Adaptive-FNN v2`.

Saves all CSVs, JSON checkpoints, and 2 publication figures to `results/cp3_upgrades/`.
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
from cp3_system_upgrades import run_two_tier_cascade, run_upgraded_fnn
from data_utils import StreamDataset, load_reference_dataset
from metrics_eval import compute_stream_metrics
from sh_cash_hybrid import run_neural_bs1_fast
from synthetic_drift import make_synthetic_drift_dataset

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results" / "cp3_upgrades"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_PATH = OUT_DIR / "checkpoint_upgrades.jsonl"
CACHE_DIR = Path("/tmp/ztn_cp3_upg_cache")

SEEDS = [42, 43, 44]
MAX_WORKERS = min(8, max(2, (os.cpu_count() or 4) - 2))


def _cache_file(ds_key: str, seed: int) -> Path:
    eff_seed = SEEDS[0] if ds_key.startswith("s5") else seed
    return CACHE_DIR / f"{ds_key}__{eff_seed}.pkl"


def _prepare_cache() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    needed = []
    for ds_key in ("s2_abrupt", "s4_recurring"):
        for s in SEEDS:
            needed.append(_cache_file(ds_key, s))
    for ds_key in ("s5a_cicids1pct", "s5b_hf_cicids2017", "s5c_oracle_rf"):
        needed.append(_cache_file(ds_key, SEEDS[0]))

    if all(p.exists() for p in set(needed)):
        print(f"[Cache] Ready in {CACHE_DIR}.", flush=True)
        return

    print("[Cache] Preparing compact dataset splits ...", flush=True)
    for ds_key, syn_name in [("s2_abrupt", "synth_abrupt"), ("s4_recurring", "synth_recurring")]:
        for s in SEEDS:
            cf = _cache_file(ds_key, s)
            if not cf.exists():
                with open(cf, "wb") as f:
                    pickle.dump(make_synthetic_drift_dataset(syn_name, seed=s), f, protocol=pickle.HIGHEST_PROTOCOL)

    real_map = {
        "s5a_cicids1pct": "cicids2017_0.01km",
        "s5b_hf_cicids2017": "hf_cicids2017_temporal",
        "s5c_oracle_rf": "oracle_rf_100_0.01",
    }
    for ds_key, rname in real_map.items():
        cf = _cache_file(ds_key, SEEDS[0])
        if not cf.exists():
            ds_r = load_reference_dataset(rname)
            with open(cf, "wb") as f:
                pickle.dump(ds_r, f, protocol=pickle.HIGHEST_PROTOCOL)
            del ds_r
            gc.collect()
    print(f"[Cache] Ready in {CACHE_DIR}.", flush=True)


def _job_id(j: Dict) -> str:
    return f"{j['study']}|{j['ds_key']}|{j['cfg_name']}|{j['seed']}"


def _run_job(job: Dict) -> Dict:
    torch.set_num_threads(1)
    study = job["study"]
    ds_key = job["ds_key"]
    cfg_name = job["cfg_name"]
    seed = job["seed"]

    with open(_cache_file(ds_key, seed), "rb") as f:
        ds: StreamDataset = pickle.load(f)

    t0 = time.perf_counter()

    if cfg_name == "ARF-3 (bs=1)":
        clf = make_river_model("ARF-3", seed=seed)
        y_pred, info = run_river_online_model(clf, ds)
    elif cfg_name == "FNN v1 (bs=1, Full Backprop)":
        y_pred, info = run_neural_bs1_fast(
            ds, variant="adaptive_fnn", horizon=8, dt=0.5, controller_mode="heuristic", init_epochs=10, seed=seed
        )
    elif cfg_name == "A1: Fast Event-Triggered (tau=0.90)":
        y_pred, info = run_upgraded_fnn(
            ds, enable_fast_selective=True, conf_threshold=0.90,
            enable_regime_bank=False, fe_mode="none", enable_focal_balance=False, seed=seed,
        )
    elif cfg_name == "A2: Fast Event-Triggered (tau=0.80)":
        y_pred, info = run_upgraded_fnn(
            ds, enable_fast_selective=True, conf_threshold=0.80,
            enable_regime_bank=False, fe_mode="none", enable_focal_balance=False, seed=seed,
        )
    elif cfg_name == "A3: 2-Tier Cascade (ARF->FNN)":
        y_pred, info = run_two_tier_cascade(ds, arf_conf_threshold=0.92, seed=seed)
    elif cfg_name == "B0: No Regime Bank (bs=16)":
        y_pred, info = run_upgraded_fnn(
            ds, enable_fast_selective=True, enable_regime_bank=False,
            fe_mode="none", enable_focal_balance=False, update_batch_size=16, seed=seed,
        )
    elif cfg_name == "B1: +Regime Memory Bank (bs=16)":
        y_pred, info = run_upgraded_fnn(
            ds, enable_fast_selective=True, enable_regime_bank=True,
            fe_mode="none", enable_focal_balance=False, update_batch_size=16, seed=seed,
        )
    elif cfg_name == "B2: +Regime Memory Bank (bs=1)":
        y_pred, info = run_upgraded_fnn(
            ds, enable_fast_selective=True, conf_threshold=0.90, enable_regime_bank=True,
            fe_mode="none", enable_focal_balance=False, update_batch_size=1, seed=seed,
        )
    elif cfg_name == "C0a: Static PCA-16":
        y_pred, info = run_upgraded_fnn(
            ds, enable_fast_selective=True, conf_threshold=0.90, enable_regime_bank=False,
            fe_mode="static_pca16", enable_focal_balance=False, seed=seed,
        )
    elif cfg_name == "C1: Subspace-Aligned Drift-PCA-16":
        y_pred, info = run_upgraded_fnn(
            ds, enable_fast_selective=True, conf_threshold=0.90, enable_regime_bank=False,
            fe_mode="drift_pca16", enable_focal_balance=False, seed=seed,
        )
    elif cfg_name == "C0b: Static Top-K Gate":
        y_pred, info = run_upgraded_fnn(
            ds, enable_fast_selective=True, conf_threshold=0.90, enable_regime_bank=False,
            fe_mode="static_topk", enable_focal_balance=False, seed=seed,
        )
    elif cfg_name == "C2: Dynamic Drift Top-K Gate":
        y_pred, info = run_upgraded_fnn(
            ds, enable_fast_selective=True, conf_threshold=0.90, enable_regime_bank=False,
            fe_mode="dynamic_topk", enable_focal_balance=False, seed=seed,
        )
    elif cfg_name == "D1: +Causal Balanced Focal Loss":
        y_pred, info = run_upgraded_fnn(
            ds, enable_fast_selective=True, conf_threshold=0.90, enable_regime_bank=False,
            fe_mode="none", enable_focal_balance=True, seed=seed,
        )
    elif cfg_name == "FULL v2 (A+B+C+D)":
        # Domain-matched dynamic FE: Drift-PCA-16 for CICIDS network flows, Dynamic Top-K for RF / synthetic
        fe_best = "drift_pca16" if "cicids" in ds_key else ("dynamic_topk" if "oracle" in ds_key else "none")
        y_pred, info = run_upgraded_fnn(
            ds, enable_fast_selective=True, conf_threshold=0.90, enable_regime_bank=True,
            fe_mode=fe_best, enable_focal_balance=True, seed=seed,
        )
    else:
        raise ValueError(f"Unknown cfg_name: {cfg_name}")

    wall_s = time.perf_counter() - t0
    m, _ = compute_stream_metrics(ds.y_test, y_pred, int(ds.y_train[-1]))

    return {
        "job_id": _job_id(job),
        "study": study,
        "dataset": ds_key,
        "config": cfg_name,
        "seed": int(seed),
        "macro_f1": float(m["macro_f1"]) * 100.0,
        "attack_f1": float(m["f1_attack"]) * 100.0,
        "recall_attack": float(m["recall_attack"]) * 100.0,
        "fpr": float(m["fpr"]) * 100.0,
        "kappa_temporal": float(m["kappa_temporal"]),
        "ms_per_sample": float(info["ms_per_sample"]),
        "update_rate_pct": float(info.get("update_rate_pct", 100.0)),
        "regime_recalls": int(info.get("regime_recalls", 0)),
        "fe_reselect_count": int(info.get("fe_reselect_count", 0)),
        "wall_time_s": float(wall_s),
    }


def build_jobs() -> List[Dict]:
    jobs: List[Dict] = []

    # Core datasets for Speed (A), Imbalance (D), and Full System (A+B+C+D)
    core_ds = ["s4_recurring", "s5a_cicids1pct", "s5b_hf_cicids2017", "s5c_oracle_rf"]
    core_cfgs = [
        "ARF-3 (bs=1)",
        "FNN v1 (bs=1, Full Backprop)",
        "A1: Fast Event-Triggered (tau=0.90)",
        "A2: Fast Event-Triggered (tau=0.80)",
        "A3: 2-Tier Cascade (ARF->FNN)",
        "D1: +Causal Balanced Focal Loss",
        "FULL v2 (A+B+C+D)",
    ]
    for d in core_ds:
        for c in core_cfgs:
            for s in SEEDS:
                jobs.append({"study": "core", "ds_key": d, "cfg_name": c, "seed": s})

    # Study B: Recurring vs Abrupt Drift Regime Memory Bank (both bs=16 and bs=1)
    for d in ["s2_abrupt", "s4_recurring"]:
        for c in [
            "B0: No Regime Bank (bs=16)",
            "B1: +Regime Memory Bank (bs=16)",
            "A1: Fast Event-Triggered (tau=0.90)",
            "B2: +Regime Memory Bank (bs=1)",
        ]:
            for s in SEEDS:
                jobs.append({"study": "studyB", "ds_key": d, "cfg_name": c, "seed": s})

    # Study C: Dynamic Drift FE vs Static Frozen FE on Real ZTN Datasets
    for d in ["s5a_cicids1pct", "s5b_hf_cicids2017", "s5c_oracle_rf"]:
        for c in [
            "C0a: Static PCA-16",
            "C1: Subspace-Aligned Drift-PCA-16",
            "C0b: Static Top-K Gate",
            "C2: Dynamic Drift Top-K Gate",
        ]:
            for s in SEEDS:
                jobs.append({"study": "studyC", "ds_key": d, "cfg_name": c, "seed": s})

    # Deduplicate identical (ds_key, cfg_name, seed) pairs
    seen = set()
    unique_jobs = []
    for j in jobs:
        key = (j["ds_key"], j["cfg_name"], j["seed"])
        if key not in seen:
            seen.add(key)
            unique_jobs.append(j)
    return unique_jobs


def main() -> None:
    t_start = time.perf_counter()
    all_jobs = build_jobs()

    rows: List[Dict] = []
    done_keys = set()
    if CKPT_PATH.exists():
        with open(CKPT_PATH, "r") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    done_keys.add((rec["dataset"], rec["config"], rec["seed"]))
                    rows.append(rec)
        print(f"[Resume] Loaded {len(done_keys)} completed jobs.", flush=True)

    pending = [j for j in all_jobs if (j["ds_key"], j["cfg_name"], j["seed"]) not in done_keys]
    print(f"[Run] Executing {len(pending)} pending jobs (of {len(all_jobs)} unique) across {MAX_WORKERS} spawn workers ...", flush=True)

    if pending:
        _prepare_cache()
        ctx = mp.get_context("spawn")
        ex = ProcessPoolExecutor(max_workers=MAX_WORKERS, mp_context=ctx)
        t0 = time.perf_counter()
        done_now = 0
        try:
            with open(CKPT_PATH, "a") as ckpt_f:
                fut_map = {ex.submit(_run_job, j): j for j in pending}
                for fut in as_completed(fut_map):
                    res = fut.result()
                    ckpt_f.write(json.dumps(res) + "\n")
                    ckpt_f.flush()
                    rows.append(res)
                    done_now += 1
                    if done_now == 1 or done_now % 15 == 0 or done_now == len(pending):
                        print(
                            f"  [{len(done_keys)+done_now:3d}/{len(all_jobs)}] elapsed={time.perf_counter()-t0:5.1f}s | "
                            f"{res['dataset']} | {res['config']} s{res['seed']} -> "
                            f"F1={res['macro_f1']:.2f}%, {res['ms_per_sample']:.3f} ms/s ({res['wall_time_s']:.1f}s)",
                            flush=True,
                        )
        except Exception:
            ex.shutdown(wait=False, cancel_futures=True)
            raise
        else:
            ex.shutdown(wait=True)

    shutil.rmtree(CACHE_DIR, ignore_errors=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "cp3_upgrades_raw.csv", index=False)

    summary = (
        df.groupby(["dataset", "config"], as_index=False)
        .agg(
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            attack_f1_mean=("attack_f1", "mean"),
            recall_atk_mean=("recall_attack", "mean"),
            fpr_mean=("fpr", "mean"),
            ms_mean=("ms_per_sample", "mean"),
            upd_pct_mean=("update_rate_pct", "mean"),
            recalls_mean=("regime_recalls", "mean"),
            fe_reselect_mean=("fe_reselect_count", "mean"),
        )
    )
    summary.to_csv(OUT_DIR / "cp3_upgrades_summary.csv", index=False)

    # --- Plot 1: Speed vs Accuracy Pareto (Weak Point A + Full v2) ---
    real_ds = ["s5a_cicids1pct", "s5b_hf_cicids2017", "s5c_oracle_rf"]
    titles = ["CICIDS2017-1% (19f)", "HF-CICIDS2017 (78f)", "ORACLE RF (200f)"]
    plot_cfgs = [
        ("ARF-3 (bs=1)", "#4c72b0", "s"),
        ("FNN v1 (bs=1, Full Backprop)", "#8c564b", "^"),
        ("A1: Fast Event-Triggered (tau=0.90)", "#55a868", "o"),
        ("A2: Fast Event-Triggered (tau=0.80)", "#64b5cd", "D"),
        ("A3: 2-Tier Cascade (ARF->FNN)", "#dd8452", "P"),
        ("FULL v2 (A+B+C+D)", "#c44e52", "*"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=180)
    for ax, d, title in zip(axes, real_ds, titles):
        ax.axvline(0.50, color="crimson", linestyle="--", linewidth=1.3, alpha=0.75, label="0.50 ms ZTN Real-Time Target")
        for cfg, col, mk in plot_cfgs:
            sub = summary[(summary["dataset"] == d) & (summary["config"] == cfg)]
            if len(sub) == 0:
                continue
            x_ms = float(sub["ms_mean"].iloc[0])
            y_f1 = float(sub["macro_f1_mean"].iloc[0])
            sz = 160 if mk == "*" else 90
            ax.scatter(x_ms, y_f1, color=col, marker=mk, s=sz, zorder=4, label=cfg)
        ax.set_xscale("log")
        ax.set_xlabel("Streaming Latency (ms/sample, log scale)", fontsize=9.5)
        ax.set_ylabel("Macro-F1 (%)", fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(True, which="both", linestyle="--", alpha=0.35)
    axes[1].legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.32), frameon=True, fontsize=8.5)
    fig.suptitle("Solving the Speed Bottleneck (Upgrade A & Full v2): Sub-0.50 ms Real-Time Accuracy-Latency Frontier", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "cp3_upg_speed_pareto.png", bbox_inches="tight")
    plt.close()

    # --- Plot 2: Before vs After Across All 4 Datasets (v1 vs v2 vs ARF-3) ---
    comp_ds = ["s4_recurring", "s5a_cicids1pct", "s5b_hf_cicids2017", "s5c_oracle_rf"]
    comp_lbls = ["S4 Recurring\n[SYNTH]", "CICIDS-1%\n(19f)", "HF-CICIDS\n(78f)", "ORACLE RF\n(200f)"]
    comp_cfgs = [
        ("ARF-3 (bs=1)", "#4c72b0"),
        ("FNN v1 (bs=1, Full Backprop)", "#8c564b"),
        ("A1: Fast Event-Triggered (tau=0.90)", "#55a868"),
        ("FULL v2 (A+B+C+D)", "#c44e52"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.6), dpi=180)
    x = np.arange(len(comp_ds))
    w = 0.19
    for i, (cfg, col) in enumerate(comp_cfgs):
        f1s, stds, mss = [], [], []
        for d in comp_ds:
            sub = summary[(summary["dataset"] == d) & (summary["config"] == cfg)]
            f1s.append(float(sub["macro_f1_mean"].iloc[0]))
            stds.append(float(sub["macro_f1_std"].iloc[0]))
            mss.append(float(sub["ms_mean"].iloc[0]))
        off = (i - 1.5) * w
        ax1.bar(x + off, f1s, width=w, yerr=stds, capsize=2.5, color=col, label=cfg, alpha=0.92)
        bars2 = ax2.bar(x + off, mss, width=w, color=col, label=cfg, alpha=0.92)
        for b, v in zip(bars2, mss):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.06, f"{v:.2f}", ha="center", va="bottom", fontsize=7, rotation=90)

    ax1.set_xticks(x)
    ax1.set_xticklabels(comp_lbls, fontsize=9.5)
    ax1.set_ylim(55, 102)
    ax1.set_ylabel("Macro-F1 (%)", fontsize=10.5)
    ax1.set_title("Detection Macro-F1 (%)", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    ax2.axhline(0.50, color="crimson", linestyle="--", linewidth=1.3, label="0.50 ms Target")
    ax2.set_xticks(x)
    ax2.set_xticklabels(comp_lbls, fontsize=9.5)
    ax2.set_ylabel("Latency (ms/sample)", fontsize=10.5)
    ax2.set_title("CPU Streaming Latency (ms/sample)", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    ax1.legend(ncol=2, loc="lower center", bbox_to_anchor=(1.05, -0.28), frameon=True, fontsize=8.8)
    fig.suptitle("Adaptive-FNN v1 -> Full System v2 (Upgrades A + B + C + D)", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "cp3_upg_abcd_gains.png", bbox_inches="tight")
    plt.close()

    print("\n=== FULL UPGRADES SUMMARY ===", flush=True)
    print(summary.to_string(index=False), flush=True)
    print(f"\nFinished all system upgrade experiments in {(time.perf_counter()-t_start)/60.0:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
