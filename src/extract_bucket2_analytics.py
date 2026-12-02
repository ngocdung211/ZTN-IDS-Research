"""
Bucket 2 Analytics Extractor (Zero New Training Required) — Mining Rich Reviewer
Evidence Already Recorded in `results/cp1..cp3_upgrades/`:

  - Criterion #3 (Operational Security Metrics): False Alarms per 10,000 flows,
    Attack Precision/Recall, Benign Recall, and Temporal Kappa (kappa_T vs Lag-1).
  - Criterion #4 (Adaptation & Per-Drift Recovery): Per-campaign zero-day F1 across
    all 7 unseen attacks in `HF-CICIDS2017` and all 3 Rogue RF devices in `ORACLE RF`,
    plus `mean_recovery_steps` and `drift_detection_delay`.
  - Criterion #6 (Statistical Rigor on `bs=1` & Real-Time Upgrades): Exact paired
    t-tests, 95% Student-t CIs, and paired Cohen's d_z on `expA_bs1_shcash_raw.csv`
    and `cp3_upgrades_raw.csv`.
  - Criteria #12-#14 (Efficiency Split & Behavioral Mechanism): Separate inference vs.
    update latency, % backpropagated flows, CP2 vs CP3 state-norm fix, and `SH-CASH
    (Hybrid)` model-switching timeline.

Outputs CSVs to `results/cp4_deep/` and IEEE Figure 6 to `paper/figures/` & `results/cp4/`.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
DEEP_DIR = ROOT / "results" / "cp4_deep"
FIG_DIR = ROOT / "paper" / "figures"
CP4_RES = ROOT / "results" / "cp4"
for d in (DEEP_DIR, FIG_DIR, CP4_RES):
    d.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
    "font.size": 9,
    "axes.titlesize": 9.2,
    "axes.labelsize": 8.8,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def compute_bs1_and_upgrade_stats() -> pd.DataFrame:
    """Criterion #6: Paired t-tests, 95% CIs, and Cohen's d_z on bs=1 & Fast-FNN runs."""
    raw_a = pd.read_csv(ROOT / "results" / "cp3_ext" / "expA_bs1_shcash_raw.csv")
    raw_u = pd.read_csv(ROOT / "results" / "cp3_upgrades" / "cp3_upgrades_raw.csv")
    out_rows: List[Dict] = []

    def _pair_test(suite: str, ds: str, m_a: str, arr_a: np.ndarray, m_b: str, arr_b: np.ndarray) -> None:
        n = len(arr_a)
        diffs = arr_a - arr_b
        mean_d = float(np.mean(diffs))
        sd_d = float(np.std(diffs, ddof=1)) if n > 1 else 0.0
        se_d = sd_d / np.sqrt(n) if n > 0 else 0.0
        t_crit = float(stats.t.ppf(0.975, df=max(1, n - 1)))
        ci95 = t_crit * se_d
        dz = mean_d / sd_d if sd_d > 1e-12 else float("inf")
        t_stat, p_val = stats.ttest_rel(arr_a, arr_b) if sd_d > 1e-12 else (float("inf"), 0.0)
        out_rows.append({
            "suite": suite,
            "dataset": ds,
            "model_a": m_a,
            "model_b": m_b,
            "n_seeds": n,
            "mean_a": round(float(np.mean(arr_a)), 3),
            "mean_b": round(float(np.mean(arr_b)), 3),
            "delta_pp": round(mean_d, 3),
            "ci95_pp": round(ci95, 3),
            "cohens_dz": round(dz, 3),
            "t_stat": round(float(t_stat), 3),
            "p_value": float(p_val),
        })

    # 1. Matched bs=1 suite: Adaptive-FNN (bs=1) vs key baselines
    for ds in ["s1_stable", "s2_abrupt", "s3_gradual", "s4_recurring", "s5a_cicids1pct", "s5b_hf_cicids2017", "s5c_oracle_rf"]:
        sub = raw_a[raw_a["dataset"] == ds]
        fnn = sub[sub["model"] == "Adaptive-FNN (bs=1)"].sort_values("seed")["macro_f1"].to_numpy()
        for b_name in ["ARF-3 (bs=1)", "SH-CASH (Trees)", "SH-CASH (Hybrid)", "Online MLP (bs=1)", "Adaptive-ExpNet (bs=1)"]:
            oth = sub[sub["model"] == b_name].sort_values("seed")["macro_f1"].to_numpy()
            if len(fnn) == len(oth) and len(fnn) > 1:
                _pair_test("bs1_matched", ds, "Adaptive-FNN (bs=1)", fnn, b_name, oth)

    # 2. Real-time upgrades suite: Fast-FNN + Focal (D1) vs ARF-3 & Plain Fast-FNN (A1)
    for ds in ["s4_recurring", "s5a_cicids1pct", "s5b_hf_cicids2017", "s5c_oracle_rf"]:
        sub = raw_u[raw_u["dataset"] == ds]
        d1 = sub[sub["config"] == "D1: +Causal Balanced Focal Loss"].sort_values("seed")["macro_f1"].to_numpy()
        for b_cfg in ["ARF-3 (bs=1)", "A1: Fast Event-Triggered (tau=0.90)", "FNN v1 (bs=1, Full Backprop)"]:
            oth = sub[sub["config"] == b_cfg].sort_values("seed")["macro_f1"].to_numpy()
            if len(d1) == len(oth) and len(d1) > 1:
                _pair_test("realtime_upgrades", ds, "Fast-FNN + Focal (D1)", d1, b_cfg, oth)

    df_stats = pd.DataFrame(out_rows)
    df_stats.to_csv(DEEP_DIR / "bucket2_bs1_statistical_tests.csv", index=False)
    return df_stats


def extract_per_drift_and_operational_tables() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Criteria #3, #4, #12, #13: Per-campaign zero-day recovery & operational FP/latency split."""
    # 1. Per-drift recovery on HF-CICIDS2017 (7 campaigns) & ORACLE RF (3 Rogue devices)
    hf = pd.read_csv(ROOT / "results" / "cp3" / "raw_s5b_hf_cicids2017.csv")
    rf = pd.read_csv(ROOT / "results" / "cp3" / "raw_s5c_oracle_rf.csv")

    target_models = [
        "ARF-3 (bs=1)",
        "Online MLP",
        "Online GRU",
        "Adaptive-ExpNet (Twin)",
        "Adaptive-FNN (Proposed)",
    ]

    hf_cols = [f"drift{k}_post_f1" for k in range(1, 8)] + ["post_drift_macro_f1", "mean_recovery_steps", "drift_detection_delay"]
    hf_sum = hf[hf["model"].isin(target_models)].groupby("model", as_index=False)[hf_cols].mean()
    hf_sum["dataset"] = "s5b_hf_cicids2017"

    rf_cols = [f"drift{k}_post_f1" for k in range(1, 4)] + ["post_drift_macro_f1", "mean_recovery_steps", "drift_detection_delay"]
    rf_sum = rf[rf["model"].isin(target_models)].groupby("model", as_index=False)[rf_cols].mean()
    rf_sum["dataset"] = "s5c_oracle_rf"

    df_drift = pd.concat([hf_sum, rf_sum], ignore_index=True)
    df_drift.to_csv(DEEP_DIR / "bucket2_per_drift_recovery.csv", index=False)

    # 2. Operational security metrics (False Alarms per 10k flows, kappa_T, infer vs update split)
    cp1_raw = pd.concat([
        pd.read_csv(ROOT / "results" / "cp1" / "raw_runs_cicids2017_0.01km.csv"),
        pd.read_csv(ROOT / "results" / "cp1" / "raw_runs_hf_cicids2017_temporal.csv"),
        pd.read_csv(ROOT / "results" / "cp1" / "raw_runs_oracle_rf_100_0.01.csv"),
    ], ignore_index=True)
    cp1_raw["fp_per_10k_flows"] = 10000.0 * cp1_raw["fp"] / (cp1_raw["tn"] + cp1_raw["fp"] + cp1_raw["fn"] + cp1_raw["tp"])
    op_sum = (
        cp1_raw.groupby(["dataset", "model"], as_index=False)
        .agg(
            macro_f1_pct=("macro_f1", lambda x: 100.0 * np.mean(x)),
            fpr_pct=("fpr", lambda x: 100.0 * np.mean(x)),
            fp_per_10k=("fp_per_10k_flows", "mean"),
            kappa_t=("kappa_temporal", "mean"),
            infer_ms=("infer_ms_per_sample", "mean"),
            update_ms=("update_ms_per_sample", "mean"),
            total_ms=("ms_per_sample", "mean"),
            peak_mem_mb=("peak_mem_mb", "mean"),
            n_params=("n_params", "mean"),
        )
    )
    op_sum.to_csv(DEEP_DIR / "bucket2_operational_efficiency.csv", index=False)
    return df_drift, op_sum


def make_fig6_behavioral_and_per_drift() -> None:
    """
    Criterion #4 & #14 IEEE 3-Panel Behavioral & Adaptation Figure:
      (a) Per-Campaign Post-Drift F1 across the 7 zero-day attacks in HF-CICIDS2017
      (b) Per-Rogue-Transmitter Post-Drift F1 (#6, #10, #14) on 200-f ORACLE RF
      (c) SH-CASH (Hybrid) Candidate Usage Breakdown across Domains (Why Hybrid Wins!)
    """
    hf = pd.read_csv(ROOT / "results" / "cp3" / "raw_s5b_hf_cicids2017.csv")
    rf = pd.read_csv(ROOT / "results" / "cp3" / "raw_s5c_oracle_rf.csv")
    with open(ROOT / "results" / "cp3_ext" / "expA_shcash_drift_telemetry.json") as f:
        tel = json.load(f)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.4, 2.45), gridspec_kw={"width_ratios": [1.35, 0.95, 1.1]})

    # Panel (a): 7 unseen attack campaigns on HF-CICIDS2017 (neural head-to-head)
    camps = ["DoS-Slow", "DoS-Hulk", "GoldenEye", "WebAtk", "Bot", "DDoS", "PortScan"]
    c_cols = [f"drift{k}_post_f1" for k in range(1, 8)]
    m_list = [
        ("Online MLP", "Online MLP", "#10b981"),
        ("Online GRU", "Online GRU", "#6366f1"),
        ("Adaptive-ExpNet (Twin)", "ExpNet Twin", "#f59e0b"),
        ("Adaptive-FNN (Proposed)", "Adaptive-FNN", "#dc2626"),
    ]
    x1 = np.arange(len(camps))
    w1 = 0.19
    for i, (mk, ml, col) in enumerate(m_list):
        sub = hf[hf["model"] == mk]
        vals = [100.0 * float(sub[c].mean()) for c in c_cols]
        ax1.bar(x1 + (i - 1.5) * w1, vals, width=w1, color=col, label=ml, edgecolor="black", linewidth=0.25)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(camps, fontsize=6.8, rotation=26, ha="right")
    ax1.set_ylabel("Post-Drift Window F1 (%)")
    ax1.set_ylim(0, 105)
    ax1.set_title("(a) 7 Zero-Day Campaigns (HF-CICIDS)", fontweight="bold", fontsize=8.4)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.95, -0.34), fontsize=6.6, frameon=True)

    # Panel (b): 3 Rogue RF Devices (#6, #10, #14) on ORACLE RF
    rogues = ["Rogue #6", "Rogue #10", "Rogue #14", "Mean"]
    r_cols = ["drift1_post_f1", "drift2_post_f1", "drift3_post_f1", "post_drift_macro_f1"]
    x2 = np.arange(len(rogues))
    for i, (mk, ml, col) in enumerate(m_list):
        sub = rf[rf["model"] == mk]
        vals = [100.0 * float(sub[c].mean()) for c in r_cols]
        ax2.bar(x2 + (i - 1.5) * w1, vals, width=w1, color=col, label=ml, edgecolor="black", linewidth=0.25)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(rogues, fontsize=7.0, rotation=24, ha="right")
    ax2.set_ylim(30, 90)
    ax2.set_title("(b) Rogue RF Post-Drift F1", fontweight="bold", fontsize=8.4)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    # Panel (c): SH-CASH (Hybrid) Behavioral Model Usage Share (%) by Dataset
    ds_keys = ["s2_abrupt", "s4_recurring", "s5a_cicids1pct", "s5b_hf_cicids2017", "s5c_oracle_rf"]
    ds_short = ["S2 Abrupt", "S4 Recur.", "CICIDS-1%", "HF-CICIDS", "ORACLE RF"]
    fam_groups = [
        ("Trees (ARF/SRP/HAT)", ["ARF-3", "SRP-3", "HAT"], "#3b82f6"),
        ("Stateless/Gated NN (MLP/GRU)", ["Online-MLP", "Online-GRU"], "#10b981"),
        ("Fractional/VO Memory (FNN/Exp)", ["Adaptive-FNN", "Adaptive-ExpNet"], "#dc2626"),
    ]
    y_pos = np.arange(len(ds_keys))
    lefts = np.zeros(len(ds_keys))
    for grp_lbl, cands, col in fam_groups:
        shares = []
        for dk in ds_keys:
            recs = [t for t in tel if t["exp"] == "expA" and t["dataset"] == dk and t["model"] == "SH-CASH (Hybrid)"]
            avg_sh = np.mean([sum(r["model_usage_pct"].get(c, 0.0) for c in cands) for r in recs])
            shares.append(float(avg_sh))
        ax3.barh(y_pos, shares, left=lefts, height=0.58, color=col, label=grp_lbl, edgecolor="black", linewidth=0.3)
        lefts += np.array(shares)

    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(ds_short, fontsize=7.2)
    ax3.set_xlim(0, 100)
    ax3.set_xlabel("Stream Share Served (%)")
    ax3.set_title("(c) SH-CASH Hybrid Routing", fontweight="bold", fontsize=8.4)
    ax3.legend(loc="upper center", bbox_to_anchor=(0.48, -0.34), ncol=1, fontsize=6.4, frameon=True)
    ax3.grid(axis="x", linestyle=":", alpha=0.5)

    plt.tight_layout(pad=0.5)
    pdf_p = FIG_DIR / "fig6_behavioral_and_per_drift.pdf"
    png_p = FIG_DIR / "fig6_behavioral_and_per_drift.png"
    fig.savefig(pdf_p, bbox_inches="tight")
    fig.savefig(png_p, dpi=300, bbox_inches="tight")
    shutil.copy2(png_p, CP4_RES / "fig6_behavioral_and_per_drift.png")
    plt.close(fig)
    print("[OK] Saved fig6_behavioral_and_per_drift.pdf & .png")


if __name__ == "__main__":
    df_stats = compute_bs1_and_upgrade_stats()
    df_drift, df_op = extract_per_drift_and_operational_tables()
    make_fig6_behavioral_and_per_drift()

    print("\n=== Key bs=1 & Real-Time Upgrade Statistical Tests ===")
    real_st = df_stats[df_stats["dataset"].str.startswith("s5")]
    print(real_st[["suite", "dataset", "model_a", "model_b", "delta_pp", "ci95_pp", "cohens_dz", "p_value"]].to_string(index=False))

    print("\n=== Per-Drift Zero-Day Recovery Summary ===")
    print(df_drift[["dataset", "model", "post_drift_macro_f1", "mean_recovery_steps", "drift_detection_delay"]].to_string(index=False))
