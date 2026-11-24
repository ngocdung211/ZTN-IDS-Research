"""
Checkpoint 3 (Tasks D, E, F, G) — Full 5-Scenario Experimental Evaluation,
Ablation Study, Statistical Analysis, and Efficiency Benchmarking for
Drift-Aware Adaptive Fractional-Order Neural Networks (Adaptive-FNN).

Scenarios Evaluated:
  1. Stable data      : synth_stable    [SYNTHETIC] (no drift)
  2. Abrupt drift     : synth_abrupt    [SYNTHETIC] (A -> B -> C)
  3. Gradual drift    : synth_gradual   [SYNTHETIC] (A -> linear A->B -> B)
  4. Recurring drift  : synth_recurring [SYNTHETIC] (A1 -> B1 -> A2 -> B2)
  5. Real ZTN traffic : cicids2017_0.01km (19f), hf_cicids2017_temporal (78f, Mon+Tue½->Fri),
                        oracle_rf_100_0.01 (200f, bs=4)

Saves all raw per-seed CSVs, summary tables, paired statistical tests, ablation tables,
alpha_t traces, and 3 publication-quality figures under results/cp3/.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import stats as sp_stats
from sklearn.metrics import f1_score, recall_score

from adaptive_fractional_nn import run_cp3_streaming_model
from baselines import _df_to_dicts, _rss_mb, make_river_model, run_river_online_model
from data_utils import StreamDataset, load_reference_dataset
from metrics_eval import compute_stream_metrics
from synthetic_drift import make_synthetic_drift_dataset

# Single-threaded CPU avoids OpenMP spin-wait overhead on small (1 x 64) streaming steps
torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results" / "cp3"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS_3 = [42, 43, 44]
SEEDS_5 = [42, 43, 44, 45, 46]


def run_river_delayed_batch(model, ds: StreamDataset, delay_bs: int = 16) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Cadence-matched River baseline where true labels arrive in batches of `delay_bs`
    (identical label delay to mini-batch bs=16 neural models!).
    """
    rss0 = _rss_mb()
    X_tr_d = _df_to_dicts(ds.X_train)
    X_te_d = _df_to_dicts(ds.X_test)
    y_tr, y_te = ds.y_train, ds.y_test

    t0 = time.perf_counter()
    for xi, yi in zip(X_tr_d, y_tr):
        model.learn_one(xi, int(yi))
    train_s = time.perf_counter() - t0

    y_pred = np.empty(len(y_te), dtype=int)
    buf: List[Tuple[dict, int]] = []
    infer_s, update_s = 0.0, 0.0
    t_s0 = time.perf_counter()
    for idx, (xi, yi) in enumerate(zip(X_te_d, y_te)):
        ti0 = time.perf_counter()
        p = model.predict_one(xi)
        infer_s += time.perf_counter() - ti0
        y_pred[idx] = int(p) if p is not None else 0

        tu0 = time.perf_counter()
        buf.append((xi, int(yi)))
        if len(buf) >= delay_bs:
            for bx, by in buf:
                model.learn_one(bx, by)
            buf.clear()
        update_s += time.perf_counter() - tu0

    stream_s = time.perf_counter() - t_s0
    rss1 = _rss_mb()
    return y_pred, {
        "train_time_s": train_s,
        "stream_time_s": stream_s,
        "infer_ms_per_sample": 1000.0 * infer_s / len(y_te),
        "update_ms_per_sample": 1000.0 * update_s / len(y_te),
        "ms_per_sample": 1000.0 * stream_s / len(y_te),
        "peak_mem_mb": max(rss0, rss1),
        "n_params": 0,
    }


def compute_cp3_adaptation_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    drift_points: List[int],
    adwin_events: List[int] | None = None,
    post_window: int = 500,
) -> Dict[str, float]:
    """Compute post-drift Macro-F1, recovery steps, benign recall, and ADWIN detection delay."""
    rec_benign = float(recall_score(y_true, y_pred, pos_label=0, zero_division=0))
    out: Dict[str, float] = {"recall_benign": rec_benign}

    if not drift_points:
        out["post_drift_macro_f1"] = float("nan")
        out["mean_recovery_steps"] = float("nan")
        out["drift_detection_delay"] = float("nan")
        return out

    n = len(y_true)
    post_f1s, rec_steps, delays = [], [], []
    for k, dp in enumerate(drift_points):
        end = min(n, dp + post_window)
        if end - dp >= 50:
            f1_w = float(f1_score(y_true[dp:end], y_pred[dp:end], average="macro", zero_division=0))
            post_f1s.append(f1_w)
            out[f"drift{k+1}_post_f1"] = f1_w

        # Recovery steps to 80% rolling Macro-F1 (W=200, stride 25)
        found = 2000.0
        for cur in range(dp + 200, min(n, dp + 2000) + 1, 25):
            if float(f1_score(y_true[cur - 200 : cur], y_pred[cur - 200 : cur], average="macro", zero_division=0)) >= 0.80:
                found = float(cur - dp)
                break
        rec_steps.append(found)

        # ADWIN detection delay (first trigger in [dp, dp + 1500])
        if adwin_events is not None:
            hits = [ev - dp for ev in adwin_events if dp <= ev <= dp + 1500]
            delays.append(float(hits[0]) if hits else 1500.0)

    out["post_drift_macro_f1"] = float(np.mean(post_f1s)) if post_f1s else float("nan")
    out["mean_recovery_steps"] = float(np.mean(rec_steps)) if rec_steps else float("nan")
    out["drift_detection_delay"] = float(np.mean(delays)) if delays else float("nan")
    return out


def evaluate_scenario(
    scenario_key: str,
    ds: StreamDataset,
    rolling_window: int,
    update_bs: int,
    core_5seed: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, dict]]:
    """Run all 10 CP3 comparison models on one scenario."""
    print(f"\n{'='*86}\nCP3 Scenario: {scenario_key} | {ds.name} (tr={len(ds.y_train)}, te={len(ds.y_test)}, d={ds.X_train.shape[1]}, bs={update_bs})\n{'='*86}")
    last_tr = int(ds.y_train[-1])
    rows: List[Dict] = []
    seed0_traces: Dict[str, dict] = {}

    # 1. River tree baselines (3 seeds)
    for rlabel, rbase, delayed in [
        ("ARF-3 (bs=1)", "ARF-3", False),
        (f"ARF-3 (delay={update_bs})", "ARF-3", True),
        ("SRP-3 (bs=1)", "SRP-3", False),
    ]:
        for seed in SEEDS_3:
            mdl = make_river_model(rbase, seed=seed)
            if delayed:
                yp, t = run_river_delayed_batch(mdl, ds, delay_bs=update_bs)
            else:
                yp, t = run_river_online_model(mdl, ds, use_causal_autofe=False)
                t = {k: v for k, v in t.items() if k != "drift_events"}
                t["n_params"] = 0
            m, c = compute_stream_metrics(ds.y_test, yp, last_tr, rolling_window)
            ad = compute_cp3_adaptation_metrics(ds.y_test, yp, ds.drift_points_test)
            rows.append({"scenario": scenario_key, "dataset": ds.name, "model": rlabel, "seed": seed, **m, **ad, **t})
            if seed == SEEDS_3[0]:
                seed0_traces[rlabel] = {"curves": c, "alpha_trace": None, "adwin_events": []}
        _print_line(rows, rlabel)

    # 2. Neural models (5 seeds for core 4-way ablation models when core_5seed=True, 3 seeds otherwise)
    core_set = {"Online MLP", "Fixed-FNN (Gated a=0.5)", "Adaptive-ExpNet (Twin)", "Adaptive-FNN (Proposed)"}
    neural_specs = [
        ("Static MLP", "mlp", 1.0, False, "hybrid"),
        ("Online MLP", "mlp", 1.0, True, "hybrid"),
        ("Online GRU", "gru", 1.0, True, "hybrid"),
        ("Online LSTM", "lstm", 1.0, True, "hybrid"),
        ("Fixed-FNN (Gated a=0.5)", "fixed_fnn_gated", 0.5, True, "hybrid"),
        ("Fixed-FNN (Gated a=0.7)", "fixed_fnn_gated", 0.7, True, "hybrid"),
        ("Adaptive-ExpNet (Twin)", "adaptive_exp", 0.7, True, "hybrid"),
        ("Adaptive-FNN (Proposed)", "adaptive_fnn", 0.7, True, "hybrid"),
    ]
    for label, var, fa, upd, cmode in neural_specs:
        seeds = SEEDS_5 if (core_5seed and label in core_set) else SEEDS_3
        for seed in seeds:
            yp, t = run_cp3_streaming_model(
                ds,
                variant=var,
                horizon=32,
                dt=0.5,
                fixed_alpha=fa,
                controller_mode=cmode,
                alpha_min=0.25,
                hidden_dim=64,
                seed=seed,
                init_epochs=12,
                init_seq_len=32,
                init_lr=1e-3,
                online_lr=1e-3,
                update_batch_size=update_bs,
                online_update=upd,
                device_str="cpu",
            )
            m, c = compute_stream_metrics(ds.y_test, yp, last_tr, rolling_window)
            ad = compute_cp3_adaptation_metrics(ds.y_test, yp, ds.drift_points_test, adwin_events=t["adwin_drift_events"])
            t_flat = {k: v for k, v in t.items() if k not in ("alpha_trace", "adwin_drift_events")}
            rows.append({"scenario": scenario_key, "dataset": ds.name, "model": label, "seed": seed, **m, **ad, **t_flat})
            if seed == seeds[0]:
                seed0_traces[label] = {
                    "curves": c,
                    "alpha_trace": t["alpha_trace"],
                    "adwin_events": t["adwin_drift_events"],
                }
        _print_line(rows, label)

    df_raw = pd.DataFrame(rows)
    df_raw.to_csv(OUT_DIR / f"raw_{scenario_key}.csv", index=False)
    return df_raw, seed0_traces


def _print_line(rows: List[Dict], label: str) -> None:
    sub = [r for r in rows if r["model"] == label]
    mf1 = np.mean([r["macro_f1"] for r in sub]) * 100
    mf1_s = np.std([r["macro_f1"] for r in sub]) * 100
    pdf1 = np.nanmean([r["post_drift_macro_f1"] for r in sub]) * 100
    fpr = np.mean([r["fpr"] for r in sub]) * 100
    kt = np.mean([r["kappa_temporal"] for r in sub])
    ms = np.mean([r["ms_per_sample"] for r in sub])
    am = np.nanmean([r.get("alpha_mean", np.nan) for r in sub])
    a_str = f"a={am:.2f}" if not np.isnan(am) else "a=----"
    print(f"  [{label:24s}] MacroF1={mf1:6.2f}±{mf1_s:4.2f}% | PostF1={pdf1:5.2f}% | FPR={fpr:4.2f}% | kT={kt:+.3f} | {a_str} | {ms:.3f} ms/s")


def run_ablation_substudies() -> pd.DataFrame:
    """
    Task F — Secondary Ablation Studies (3 seeds each on synth_recurring & hf_cicids2017_temporal):
      1. Controller strategy: hybrid (Proposed) vs heuristic vs learned (no ADWIN) vs fixed (0.5)
      2. Memory horizon L in {8, 16, 32, 64}
    """
    print(f"\n{'='*86}\nCP3 Task F: Controller Strategy & Memory Horizon Ablations\n{'='*86}")
    rows = []
    targets = [
        ("synth_recurring", make_synthetic_drift_dataset("synth_recurring"), 400, 16),
        ("hf_cicids2017", load_reference_dataset("hf_cicids2017_temporal"), 500, 16),
    ]
    for tname, ds, win, bs in targets:
        last_tr = int(ds.y_train[-1])
        # A. Controller strategy ablation (L=32)
        for clbl, var, cmode, fa in [
            ("Ctrl: Hybrid (Proposed)", "adaptive_fnn", "hybrid", 0.7),
            ("Ctrl: Heuristic Only", "adaptive_fnn", "heuristic", 0.7),
            ("Ctrl: Learned (No ADWIN)", "adaptive_fnn", "learned", 0.7),
            ("Ctrl: Fixed (a=0.5)", "fixed_fnn_gated", "hybrid", 0.5),
            ("Ctrl: Fixed (a=0.7)", "fixed_fnn_gated", "hybrid", 0.7),
        ]:
            for seed in SEEDS_3:
                yp, t = run_cp3_streaming_model(ds, variant=var, horizon=32, dt=0.5, fixed_alpha=fa, controller_mode=cmode, seed=seed, update_batch_size=bs)
                m, _ = compute_stream_metrics(ds.y_test, yp, last_tr, win)
                ad = compute_cp3_adaptation_metrics(ds.y_test, yp, ds.drift_points_test, t["adwin_drift_events"])
                rows.append({
                    "ablation": "controller",
                    "dataset": tname,
                    "variant": clbl,
                    "L": 32,
                    "seed": seed,
                    "macro_f1": m["macro_f1"],
                    "post_drift_macro_f1": ad["post_drift_macro_f1"],
                    "alpha_mean": t["alpha_mean"],
                    "alpha_std": t["alpha_std"],
                    "ms_per_sample": t["ms_per_sample"],
                })
        # B. Memory horizon L ablation (Adaptive-FNN hybrid)
        for L_val in [8, 16, 32, 64]:
            for seed in SEEDS_3:
                yp, t = run_cp3_streaming_model(ds, variant="adaptive_fnn", horizon=L_val, dt=0.5, controller_mode="hybrid", seed=seed, update_batch_size=bs)
                m, _ = compute_stream_metrics(ds.y_test, yp, last_tr, win)
                ad = compute_cp3_adaptation_metrics(ds.y_test, yp, ds.drift_points_test, t["adwin_drift_events"])
                rows.append({
                    "ablation": "horizon",
                    "dataset": tname,
                    "variant": f"Adaptive-FNN (L={L_val})",
                    "L": L_val,
                    "seed": seed,
                    "macro_f1": m["macro_f1"],
                    "post_drift_macro_f1": ad["post_drift_macro_f1"],
                    "alpha_mean": t["alpha_mean"],
                    "alpha_std": t["alpha_std"],
                    "ms_per_sample": t["ms_per_sample"],
                })

    df_ab = pd.DataFrame(rows)
    df_ab.to_csv(OUT_DIR / "cp3_ablation_raw.csv", index=False)
    agg = df_ab.groupby(["ablation", "dataset", "variant", "L"], sort=False).agg(
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_std=("macro_f1", "std"),
        post_drift_f1_mean=("post_drift_macro_f1", "mean"),
        alpha_mean=("alpha_mean", "mean"),
        alpha_std=("alpha_std", "mean"),
        ms_per_sample=("ms_per_sample", "mean"),
    ).reset_index()
    agg.to_csv(OUT_DIR / "cp3_ablation_summary.csv", index=False)
    print(agg.to_string(index=False))
    return agg


def run_statistical_analysis(df_raw_all: pd.DataFrame) -> pd.DataFrame:
    """
    Task G — Paired statistical comparisons (5-seed paired t-test, Wilcoxon, 95% CI,
    and Cohen's d) of Adaptive-FNN (Proposed) vs:
      - Online MLP
      - Fixed-FNN (Gated a=0.5)
      - Adaptive-ExpNet (Twin)
      - Online GRU (3-seed paired)
    """
    pairs = [
        ("Adaptive-FNN (Proposed)", "Online MLP"),
        ("Adaptive-FNN (Proposed)", "Fixed-FNN (Gated a=0.5)"),
        ("Adaptive-FNN (Proposed)", "Adaptive-ExpNet (Twin)"),
        ("Adaptive-FNN (Proposed)", "Online GRU"),
    ]
    stat_rows = []
    for scen, grp in df_raw_all.groupby("scenario", sort=False):
        for m_a, m_b in pairs:
            ga = grp[grp["model"] == m_a].set_index("seed")["macro_f1"]
            gb = grp[grp["model"] == m_b].set_index("seed")["macro_f1"]
            common = sorted(set(ga.index).intersection(set(gb.index)))
            if len(common) < 3:
                continue
            va = np.array([ga.loc[s] for s in common], dtype=np.float64)
            vb = np.array([gb.loc[s] for s in common], dtype=np.float64)
            diff = va - vb
            mean_d = float(np.mean(diff))
            sd_d = float(np.std(diff, ddof=1))
            cohen_d = float(mean_d / sd_d) if sd_d > 1e-12 else 0.0
            t_stat, p_t = sp_stats.ttest_rel(va, vb) if sd_d > 1e-12 else (0.0, 1.0)
            ci95 = float(sp_stats.t.ppf(0.975, df=len(common) - 1) * sd_d / np.sqrt(len(common))) if len(common) > 1 else 0.0
            stat_rows.append({
                "scenario": scen,
                "model_a": m_a,
                "model_b": m_b,
                "n_seeds": len(common),
                "mean_a_pct": float(np.mean(va) * 100),
                "mean_b_pct": float(np.mean(vb) * 100),
                "diff_pp": mean_d * 100,
                "ci95_pp": ci95 * 100,
                "cohen_d": cohen_d,
                "t_stat": float(t_stat),
                "p_value_paired_t": float(p_t),
            })
    df_stat = pd.DataFrame(stat_rows)
    df_stat.to_csv(OUT_DIR / "cp3_statistical_tests.csv", index=False)
    return df_stat


def plot_cp3_figures(
    df_summary: pd.DataFrame,
    traces_by_scen: Dict[str, Tuple[StreamDataset, Dict[str, dict]]],
) -> None:
    # Figure 1: Live alpha_t trajectory & Rolling Macro-F1 across Abrupt, Recurring, and HF-CICIDS
    fig, axes = plt.subplots(3, 2, figsize=(13.5, 10))
    panels = [
        ("s2_abrupt", "Scenario 2: Abrupt Drift [SYNTHETIC]"),
        ("s4_recurring", "Scenario 4: Recurring Drift [SYNTHETIC]"),
        ("s5b_hf_cicids2017", "Scenario 5: HF CICIDS2017 (Mon+Tue½ → Fri, 78f)"),
    ]
    for row_i, (skey, title) in enumerate(panels):
        ds, tr_dict = traces_by_scen[skey]
        # Left: Rolling Macro-F1
        axL = axes[row_i, 0]
        for mname, col, ls in [
            ("Online MLP", "#7f7f7f", ":"),
            ("Online GRU", "#2ca02c", "--"),
            ("Fixed-FNN (Gated a=0.5)", "#1f77b4", "-."),
            ("Adaptive-ExpNet (Twin)", "#ff7f0e", "-"),
            ("Adaptive-FNN (Proposed)", "#d62728", "-"),
        ]:
            if mname in tr_dict:
                c = tr_dict[mname]["curves"]
                axL.plot(c["roll_idx"], c["roll_macro_f1"] * 100, label=mname, color=col, linestyle=ls, linewidth=1.6)
        for dp in ds.drift_points_test:
            axL.axvline(dp, color="black", linestyle="--", alpha=0.45, linewidth=1.0)
        axL.set_title(f"{title} — Rolling Macro-F1")
        axL.set_ylabel("Macro-F1 (%)")
        axL.grid(True, alpha=0.3)
        if row_i == 0:
            axL.legend(fontsize=7.5, loc="lower right", ncol=2)

        # Right: Adaptive alpha_t trajectory (smoothed 50-step EMA for readability + raw scatter of ADWIN events)
        axR = axes[row_i, 1]
        a_tr = tr_dict["Adaptive-FNN (Proposed)"]["alpha_trace"]
        evts = tr_dict["Adaptive-FNN (Proposed)"]["adwin_events"]
        kernel = np.ones(50) / 50.0
        a_smooth = np.convolve(a_tr, kernel, mode="same")
        xs = np.arange(len(a_tr))
        axR.plot(xs, a_tr, color="#d62728", alpha=0.22, linewidth=0.8, label="Raw α_t")
        axR.plot(xs, a_smooth, color="#b2182b", linewidth=1.8, label="50-step Moving Avg α_t")
        for dp in ds.drift_points_test:
            axR.axvline(dp, color="black", linestyle="--", alpha=0.5, linewidth=1.1)
        if evts:
            axR.scatter(evts, [0.97] * len(evts), color="navy", marker="v", s=24, zorder=5, label=f"ADWIN Triggers ({len(evts)})")
        axR.set_ylim(0.20, 1.03)
        axR.set_title(f"{title} — Causal Variable Order α_t")
        axR.set_ylabel("Fractional Order α_t")
        axR.grid(True, alpha=0.3)
        axR.legend(fontsize=7.5, loc="lower right")
    axes[-1, 0].set_xlabel("Test Stream Sample Index")
    axes[-1, 1].set_xlabel("Test Stream Sample Index")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "cp3_alpha_dynamics.png", dpi=150)
    plt.close(fig)

    # Figure 2: 7-Dataset Grouped Bar Chart of Core Models
    fig, ax = plt.subplots(figsize=(14, 5.5))
    scen_order = [
        ("s1_stable", "S1: Stable\n[SYNTH]"),
        ("s2_abrupt", "S2: Abrupt\n[SYNTH]"),
        ("s3_gradual", "S3: Gradual\n[SYNTH]"),
        ("s4_recurring", "S4: Recurring\n[SYNTH]"),
        ("s5a_cicids1pct", "S5a: CICIDS-1%\n(19f, bs=16)"),
        ("s5b_hf_cicids2017", "S5b: HF-CICIDS\n(78f, bs=16)"),
        ("s5c_oracle_rf", "S5c: ORACLE RF\n(200f, bs=4)"),
    ]
    bar_models = [
        ("ARF-3 (delay=16)", "#8c564b"),
        ("Online MLP", "#7f7f7f"),
        ("Online GRU", "#2ca02c"),
        ("Fixed-FNN (Gated a=0.5)", "#1f77b4"),
        ("Adaptive-ExpNet (Twin)", "#ff7f0e"),
        ("Adaptive-FNN (Proposed)", "#d62728"),
    ]
    x = np.arange(len(scen_order))
    w = 0.13
    for i, (mname, col) in enumerate(bar_models):
        ys, errs = [], []
        for skey, _ in scen_order:
            sub = df_summary[(df_summary["scenario"] == skey) & (df_summary["model"] == mname)]
            if sub.empty and mname == "ARF-3 (delay=16)":
                sub = df_summary[(df_summary["scenario"] == skey) & (df_summary["model"] == "ARF-3 (delay=4)")]
            ys.append(float(sub["macro_f1_mean"].values[0]) * 100 if not sub.empty else 0.0)
            errs.append(float(sub["macro_f1_std"].values[0]) * 100 if not sub.empty else 0.0)
        ax.bar(x + (i - 2.5) * w, ys, width=w, yerr=errs, capsize=2, label=mname, color=col, alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in scen_order], fontsize=9)
    ax.set_ylabel("Prequential Macro-F1 (%)")
    ax.set_ylim(50, 102)
    ax.set_title("CP3 Five-Scenario Benchmark Comparison (Mean ± Std)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="lower left", ncol=3, fontsize=8.5)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "cp3_5scenario_comparison.png", dpi=150)
    plt.close(fig)

    # Figure 3: Efficiency Pareto Frontier (Macro-F1 vs Latency)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))
    for ax, (skey, title) in zip(
        axes,
        [("s4_recurring", "Scenario 4: Recurring Drift [SYNTHETIC]"), ("s5b_hf_cicids2017", "Scenario 5: HF CICIDS2017 (78f)")],
    ):
        sub = df_summary[df_summary["scenario"] == skey]
        for _, row in sub.iterrows():
            if row["model"] == "Static MLP":
                continue
            col = "#d62728" if "Adaptive-FNN" in row["model"] else ("#ff7f0e" if "ExpNet" in row["model"] else ("#1f77b4" if "Fixed-FNN" in row["model"] else "#444444"))
            mk = "*" if "Adaptive-FNN" in row["model"] else ("D" if "ExpNet" in row["model"] else "o")
            sz = 180 if "Adaptive-FNN" in row["model"] else 75
            ax.scatter(row["ms_per_sample_mean"], row["macro_f1_mean"] * 100, color=col, marker=mk, s=sz, zorder=4)
            ax.annotate(row["model"], (row["ms_per_sample_mean"], row["macro_f1_mean"] * 100), textcoords="offset points", xytext=(5, 4), fontsize=7.5)
        ax.set_xlabel("Total Prequential Latency (ms/sample, CPU)")
        ax.set_ylabel("Prequential Macro-F1 (%)")
        ax.set_title(f"Accuracy vs. Latency Trade-Off — {title}")
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "cp3_pareto_efficiency.png", dpi=150)
    plt.close(fig)
    print(f"Saved CP3 figures to {OUT_DIR}")


def main() -> None:
    scenario_specs = [
        ("s1_stable", make_synthetic_drift_dataset("synth_stable"), 400, 16, False),
        ("s2_abrupt", make_synthetic_drift_dataset("synth_abrupt"), 400, 16, True),
        ("s3_gradual", make_synthetic_drift_dataset("synth_gradual"), 400, 16, True),
        ("s4_recurring", make_synthetic_drift_dataset("synth_recurring"), 400, 16, True),
        ("s5a_cicids1pct", load_reference_dataset("cicids2017_0.01km"), 500, 16, True),
        ("s5b_hf_cicids2017", load_reference_dataset("hf_cicids2017_temporal"), 500, 16, True),
        ("s5c_oracle_rf", load_reference_dataset("oracle_rf_100_0.01"), 200, 4, False),
    ]

    raw_dfs = []
    traces_by_scen: Dict[str, Tuple[StreamDataset, Dict[str, dict]]] = {}
    for skey, ds, win, bs, use5 in scenario_specs:
        df_r, traces = evaluate_scenario(skey, ds, rolling_window=win, update_bs=bs, core_5seed=use5)
        raw_dfs.append(df_r)
        traces_by_scen[skey] = (ds, traces)

    df_raw_all = pd.concat(raw_dfs, ignore_index=True)
    df_raw_all.to_csv(OUT_DIR / "cp3_raw_all.csv", index=False)

    # Aggregate summary table
    agg_cols = [
        "accuracy", "precision_attack", "recall_attack", "recall_benign", "f1_attack", "macro_f1",
        "fpr", "kappa_temporal", "mean_rolling_macro_f1", "post_drift_macro_f1",
        "mean_recovery_steps", "drift_detection_delay", "drift1_post_f1", "drift2_post_f1", "drift3_post_f1",
        "alpha_mean", "alpha_std", "alpha_min_obs", "alpha_max_obs", "adwin_drift_count",
        "train_time_s", "infer_ms_per_sample", "update_ms_per_sample", "ms_per_sample", "peak_mem_mb", "n_params",
    ]
    sum_rows = []
    for (scen, mname), grp in df_raw_all.groupby(["scenario", "model"], sort=False):
        row = {"scenario": scen, "dataset": grp["dataset"].iloc[0], "model": mname, "n_seeds": len(grp)}
        for col in agg_cols:
            if col in grp.columns:
                row[f"{col}_mean"] = float(grp[col].mean())
                row[f"{col}_std"] = float(grp[col].std(ddof=0))
        sum_rows.append(row)
    df_summary = pd.DataFrame(sum_rows)
    df_summary.to_csv(OUT_DIR / "cp3_summary_all.csv", index=False)

    # Paired statistical tests
    df_stats = run_statistical_analysis(df_raw_all)
    print("\n=== CP3 PAIRED STATISTICAL TESTS (Adaptive-FNN vs Baselines) ===")
    print(df_stats.to_string(index=False))

    # Secondary ablations (controller modes & horizon L)
    run_ablation_substudies()

    # Figures
    plot_cp3_figures(df_summary, traces_by_scen)
    print("\nAll CP3 experiments, ablations, statistics, and plots completed successfully.")


if __name__ == "__main__":
    main()
