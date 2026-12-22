"""
Aggregation, paired-gap analysis, manifest generation, reproducible plots, and concise
Markdown findings report for `results/matched_fast_lstm_shcash/`.
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow
import river
import sklearn
import torch

ROOT = Path(__file__).resolve().parent.parent

POOL_MEMBERS = {
    "SH-CASH (Trees Ref)": ["HT", "HAT", "ARF-3", "SRP-3", "ARF-5", "SRP-5"],
    "SH-CASH (Hybrid Ref, 8ep)": ["ARF-3", "SRP-3", "HAT", "Online MLP", "Online GRU", "Adaptive-ExpNet", "Adaptive-FNN"],
    "Compact SH-CASH": ["ARF-3", "Fast-LSTM + Focal", "Fast-FNN + Focal"],
    "Weighted Voting (Compact)": ["ARF-3", "Fast-LSTM + Focal", "Fast-FNN + Focal"],
    "Expanded SH-CASH": [
        "ARF-3", "Fast-LSTM + Focal", "Fast-FNN + Focal",
        "Online MLP", "Online LSTM", "Adaptive-FNN", "Fast-LSTM", "Fast-FNN",
    ],
    "Expanded SH-CASH (No Reselect)": [
        "ARF-3", "Fast-LSTM + Focal", "Fast-FNN + Focal",
        "Online MLP", "Online LSTM", "Adaptive-FNN", "Fast-LSTM", "Fast-FNN",
    ],
}


def _cmd_out(cmd: List[str]) -> str:
    try:
        return subprocess.check_output(cmd, cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unavailable"


def _write_manifest(out_dir: Path, exact_cmd: str, total_wall_s: float, smoke: bool) -> None:
    cpu_model = "unknown"
    for line in _cmd_out(["lscpu"]).splitlines():
        if "Model name:" in line:
            cpu_model = line.split(":", 1)[1].strip()
            break
    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "smoke": bool(smoke),
        "exact_command": exact_cmd,
        "total_wall_s": round(float(total_wall_s), 3),
        "git_commit": _cmd_out(["git", "rev-parse", "HEAD"]),
        "git_status_short": _cmd_out(["git", "status", "-s"]),
        "git_diff_stat": _cmd_out(["git", "diff", "--stat"]),
        "platform": platform.platform(),
        "cpu_model": cpu_model,
        "cpu_count_logical": os.cpu_count(),
        "torch_num_threads": torch.get_num_threads(),
        "device_used": "cpu",
        "versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "river": getattr(river, "__version__", "unknown"),
            "pyarrow": pyarrow.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "binary_macro_f1_convention": (
            "For c in {0, 1}: F1_c = 2*TP_c/(2*TP_c+FP_c+FN_c) if denom > 0 else 0.0; "
            "Macro-F1 = 0.5 * (F1_0 + F1_1). Absent classes contribute 0.0."
        ),
        "configs": {
            "hidden_dim": 64,
            "optimizer": "Adam(lr=1e-3)",
            "grad_clip": 1.0,
            "selective_rule": "pred != y_true OR max_prob < 0.80 OR adwin_trace > 0.30",
            "focal_loss": "CausalBalancedFocalLoss(gamma=1.5, beta=0.995, weights clipped [0.5, 4.0], prior from past labels only)",
            "fnn_controller": "heuristic, horizon=8, dt=0.5, regime_bank=False, extra_fe=none",
            "expA_warm_epochs": 10,
            "expB_warm_epochs": 8,
            "expB_strides": [100, 25, 10, 1],
            "expB_seed": 42,
            "expC_seeds": [42, 43, 44],
            "shcash": "rung_samples=150, reselect_rung_samples=100, eta=2, adwin_delta=0.002, drift_cooldown=250, recent_buf_size=200",
            "weighted_voting": "compact pool, window=256 causal Macro-F1, equal weights until 32 labels or zero sum, threshold=0.5",
        },
        "output_dir": str(out_dir),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def _summarize_df(df: pd.DataFrame, group_cols: List[str]) -> pd.DataFrame:
    cols = [
        "macro_f1", "recall_attack", "fpr", "mean_ms", "p95_ms", "obs_per_s",
        "eval_wall_s", "warm_time_s", "peak_rss_mb", "opt_steps_per_100", "tree_updates_per_100",
    ]
    if "any_neural_update_pct" in df.columns:
        cols.append("any_neural_update_pct")
    if "drift_alarm_count" in df.columns:
        cols.append("drift_alarm_count")
    agg = {f"{c}_mean": (c, "mean") for c in cols if c in df.columns}
    agg.update({f"{c}_std": (c, "std") for c in cols if c in df.columns})
    agg["n_seeds"] = ("seed", "count")
    res = df.groupby(group_cols, as_index=False).agg(**agg)
    res["below_0_50ms"] = res["mean_ms_mean"] < 0.50
    return res


def _compute_exp_a_paired(df_a: pd.DataFrame) -> pd.DataFrame:
    pairs = [
        ("Fast-FNN + Focal", "Fast-LSTM + Focal"),
        ("Fast-FNN", "Fast-LSTM"),
        ("Fast-LSTM", "Selective-LSTM (PyTorch CE)"),
        ("Fast-FNN", "Selective-FNN (PyTorch CE)"),
        ("Fast-LSTM + Focal", "Online LSTM"),
        ("Fast-FNN + Focal", "Adaptive-FNN"),
    ]
    out: List[Dict] = []
    for ds, g in df_a.groupby("dataset"):
        for m1, m2 in pairs:
            s1 = g[g["model"] == m1].set_index("seed")
            s2 = g[g["model"] == m2].set_index("seed")
            common = sorted(set(s1.index) & set(s2.index))
            for seed in common:
                out.append({
                    "dataset": ds,
                    "comparison": f"{m1} - {m2}",
                    "seed": int(seed),
                    "delta_macro_f1_pp": float(s1.loc[seed, "macro_f1"] - s2.loc[seed, "macro_f1"]),
                    "delta_recall_pp": float(s1.loc[seed, "recall_attack"] - s2.loc[seed, "recall_attack"]),
                    "delta_fpr_pp": float(s1.loc[seed, "fpr"] - s2.loc[seed, "fpr"]),
                    "delta_mean_ms": float(s1.loc[seed, "mean_ms"] - s2.loc[seed, "mean_ms"]),
                    "speedup_ratio": float(s2.loc[seed, "mean_ms"] / max(1e-9, s1.loc[seed, "mean_ms"])),
                })
    return pd.DataFrame(out)


def _compute_exp_c_gaps(df_strat: pd.DataFrame, df_stand: pd.DataFrame) -> pd.DataFrame:
    out: List[Dict] = []
    for _, row in df_strat.iterrows():
        ds = row["dataset"]
        seed = int(row["seed"])
        strat = row["strategy"]
        sub = df_stand[(df_stand["dataset"] == ds) & (df_stand["seed"] == seed)]
        if sub.empty:
            continue

        all_best_idx = sub["macro_f1"].idxmax()
        all_best_m = str(sub.loc[all_best_idx, "model"])
        all_best_f1 = float(sub.loc[all_best_idx, "macro_f1"])

        fast_sub = sub[sub["mean_ms"] < 0.50]
        if not fast_sub.empty:
            fb_idx = fast_sub["macro_f1"].idxmax()
            fb_m = str(fast_sub.loc[fb_idx, "model"])
            fb_f1 = float(fast_sub.loc[fb_idx, "macro_f1"])
        else:
            fb_m, fb_f1 = "none", float("nan")

        pool_names = POOL_MEMBERS.get(strat, [])
        p_sub = sub[sub["model"].isin(pool_names)]
        if not p_sub.empty:
            pb_idx = p_sub["macro_f1"].idxmax()
            pb_m = str(p_sub.loc[pb_idx, "model"])
            pb_f1 = float(p_sub.loc[pb_idx, "macro_f1"])
            pool_coverage = f"{len(p_sub)}/{len(pool_names)}"
        else:
            pb_m, pb_f1, pool_coverage = "unavailable", float("nan"), f"0/{len(pool_names)}"

        out.append({
            "dataset": ds,
            "strategy": strat,
            "seed": seed,
            "strategy_f1": float(row["macro_f1"]),
            "strategy_mean_ms": float(row["mean_ms"]),
            "pool_coverage": pool_coverage,
            "best_in_pool_model": pb_m,
            "best_in_pool_f1": pb_f1,
            "gap_vs_pool_best_pp": float(row["macro_f1"] - pb_f1) if not np.isnan(pb_f1) else float("nan"),
            "best_all_standalone_model": all_best_m,
            "best_all_standalone_f1": all_best_f1,
            "gap_vs_all_best_pp": float(row["macro_f1"] - all_best_f1),
            "best_fast_standalone_model": fb_m,
            "best_fast_standalone_f1": fb_f1,
            "gap_vs_fast_best_pp": float(row["macro_f1"] - fb_f1) if not np.isnan(fb_f1) else float("nan"),
        })
    return pd.DataFrame(out)


def _make_plots(out_dir: Path, df_a: pd.DataFrame, df_b: pd.DataFrame, df_c_strat: pd.DataFrame, df_c_stand: pd.DataFrame) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "axes.titlesize": 9.0, "pdf.fonttype": 42})

    # 1. Exp A: Macro-F1 vs Latency Pareto
    if not df_a.empty:
        ds_list = sorted(df_a["dataset"].unique())
        fig, axes = plt.subplots(1, len(ds_list), figsize=(4.3 * len(ds_list), 3.4), squeeze=False)
        for ax, ds in zip(axes[0], ds_list):
            sub = _summarize_df(df_a[df_a["dataset"] == ds], ["model"])
            ax.axvline(0.50, color="#15803d", linestyle="--", lw=1.0, label="0.50 ms budget")
            for _, r in sub.iterrows():
                m = r["model"]
                col = "#d62728" if "FNN" in m else ("#17becf" if "LSTM" in m else "#1f77b4")
                mrk = "o" if "Focal" in m else ("s" if "Fast-" in m else ("^" if "Selective" in m else "D"))
                ax.scatter(r["mean_ms_mean"], r["macro_f1_mean"], s=42, color=col, marker=mrk, zorder=4)
                ax.annotate(m, (r["mean_ms_mean"], r["macro_f1_mean"]), xytext=(4, 2), textcoords="offset points", fontsize=5.8)
            ax.set_xscale("log")
            ax.set_xlabel("Mean End-to-End Latency (ms/obs, log)")
            ax.set_ylabel("Macro-F1 (%)")
            ax.set_title(ds, fontweight="bold")
            ax.grid(True, which="both", linestyle=":", alpha=0.45)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(fig_dir / f"fig_expA_pareto_f1_vs_latency.{ext}", dpi=250, bbox_inches="tight")
        plt.close(fig)

    # 2. Exp B: Scalability
    if not df_b.empty:
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.2, 3.2))
        for m, g in df_b.groupby("model"):
            g = g.sort_values("n_total_flows")
            ax1.semilogx(g["n_total_flows"], g["macro_f1"], marker="o", lw=1.4, label=m)
            ax2.semilogx(g["n_total_flows"], g["obs_per_s"], marker="o", lw=1.4, label=m)
            ax3.semilogx(g["n_total_flows"], g["peak_rss_mb"], marker="o", lw=1.4, label=m)
        ax1.set_title("(a) Macro-F1 vs Stream Size", fontweight="bold")
        ax1.set_xlabel("Total Flows N (log)"); ax1.set_ylabel("Macro-F1 (%)"); ax1.grid(True, which="both", ls=":", alpha=0.45)
        ax2.axhline(2000, color="#15803d", ls=":", lw=1.0, label="2k obs/s (0.5 ms)")
        ax2.set_yscale("log")
        ax2.set_title("(b) Single-Thread Throughput", fontweight="bold")
        ax2.set_xlabel("Total Flows N (log)"); ax2.set_ylabel("Observations / sec"); ax2.grid(True, which="both", ls=":", alpha=0.45)
        ax3.set_title("(c) Peak RSS (O(1) Streaming)", fontweight="bold")
        ax3.set_xlabel("Total Flows N (log)"); ax3.set_ylabel("Peak RSS (MB)"); ax3.grid(True, which="both", ls=":", alpha=0.45)
        ax2.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.25), fontsize=6.5, frameon=True)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(fig_dir / f"fig_expB_scalability.{ext}", dpi=250, bbox_inches="tight")
        plt.close(fig)

    # 3. Exp C: Rolling Macro-F1 with drift/switch markers + model usage
    tel_path = out_dir / "expC" / "telemetry.jsonl"
    trace_dir = out_dir / "expC" / "traces"
    if tel_path.exists() and trace_dir.exists():
        tels = [json.loads(line) for line in open(tel_path, encoding="utf-8") if line.strip()]
        target_ds = [d for d in ["s4_recurring", "s5b_hf_cicids2017", "s5c_oracle_rf"] if any(t["dataset"] == d for t in tels)]
        if target_ds:
            fig, axes = plt.subplots(1, len(target_ds), figsize=(4.4 * len(target_ds), 3.3), squeeze=False)
            for ax, ds in zip(axes[0], target_ds):
                for p in sorted(trace_dir.glob(f"strat__{ds}__*__s42.npz")):
                    slug = p.stem.split("__")[2]
                    if slug not in ("compact_sh_cash", "weighted_voting_compact", "expanded_sh_cash"):
                        continue
                    arr = np.load(p)
                    ax.plot(arr["roll_idx"], arr["roll_macro_f1"], lw=1.3, label=slug.replace("_", " "))
                for t in tels:
                    if t["dataset"] == ds and t["seed"] == 42 and t["strategy"] == "Compact SH-CASH":
                        for d_idx in t.get("drift_alarms", [])[:15]:
                            ax.axvline(d_idx, color="#adb5bd", ls="--", lw=0.6, alpha=0.7)
                        for sw in t.get("switch_events", [])[:15]:
                            ax.axvline(sw["step"], color="#d62728", ls=":", lw=0.8, alpha=0.8)
                ax.set_title(f"{ds} (seed=42)", fontweight="bold")
                ax.set_xlabel("Stream index t"); ax.set_ylabel("Rolling Macro-F1 (%, w=256)")
                ax.grid(True, ls=":", alpha=0.45); ax.legend(fontsize=6.0)
            fig.tight_layout()
            for ext in ("pdf", "png"):
                fig.savefig(fig_dir / f"fig_expC_rolling_switching.{ext}", dpi=250, bbox_inches="tight")
            plt.close(fig)

        # Model usage stacked bars for Compact SH-CASH (seed=42)
        compact_tels = [t for t in tels if t["strategy"] == "Compact SH-CASH" and t["seed"] == 42]
        if compact_tels:
            compact_tels.sort(key=lambda t: t["dataset"])
            ds_names = [t["dataset"] for t in compact_tels]
            members = ["ARF-3", "Fast-LSTM + Focal", "Fast-FNN + Focal"]
            fig, ax = plt.subplots(figsize=(max(5.0, 0.9 * len(ds_names)), 3.2))
            bottom = np.zeros(len(ds_names))
            colors = {"ARF-3": "#1f77b4", "Fast-LSTM + Focal": "#17becf", "Fast-FNN + Focal": "#d62728"}
            for m in members:
                vals = np.array([float(t.get("served_pct", {}).get(m, 0.0)) for t in compact_tels])
                ax.bar(ds_names, vals, bottom=bottom, label=m, color=colors[m], width=0.65)
                bottom += vals
            ax.set_ylabel("Served Flow Fraction (%)")
            ax.set_title("Compact SH-CASH Model Usage (seed=42)", fontweight="bold")
            ax.set_ylim(0, 102)
            ax.tick_params(axis="x", rotation=25)
            ax.legend(fontsize=7.0, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=3)
            fig.tight_layout()
            for ext in ("pdf", "png"):
                fig.savefig(fig_dir / f"fig_expC_compact_usage.{ext}", dpi=250, bbox_inches="tight")
            plt.close(fig)

    # 4. Exp C: Macro-F1 vs Latency (all strategies + best fast standalone reference)
    if not df_c_strat.empty:
        s_sum = _summarize_df(df_c_strat, ["strategy"])
        fig, ax = plt.subplots(figsize=(6.4, 3.3))
        ax.axvline(0.50, color="#15803d", ls="--", lw=1.0, label="0.50 ms budget")
        for _, r in s_sum.iterrows():
            ax.scatter(r["mean_ms_mean"], r["macro_f1_mean"], s=55, zorder=4)
            ax.annotate(r["strategy"], (r["mean_ms_mean"], r["macro_f1_mean"]), xytext=(4, 2), textcoords="offset points", fontsize=6.5)
        ax.set_xscale("log")
        ax.set_xlabel("Mean End-to-End Latency Across Datasets (ms/obs, log)")
        ax.set_ylabel("Mean Macro-F1 Across Datasets (%)")
        ax.set_title("Experiment C: Selection vs Prediction Pooling Cost-Accuracy", fontweight="bold")
        ax.grid(True, which="both", ls=":", alpha=0.45)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(fig_dir / f"fig_expC_selector_vs_voting_cost.{ext}", dpi=250, bbox_inches="tight")
        plt.close(fig)


def _write_findings(
    out_dir: Path,
    df_a_sum: pd.DataFrame,
    df_b: pd.DataFrame,
    df_c_gaps: pd.DataFrame,
) -> None:
    lines: List[str] = [
        "# Matched Fast-LSTM and SH-CASH Experiment Findings",
        "",
        "*(Auto-generated summary from saved run CSVs; no claims of statistical significance from 3 seeds.)*",
        "",
        "## Q1. Does Fast-FNN retain its advantage when LSTM receives identical optimization, selective rule, and loss?",
        "",
    ]
    if not df_a_sum.empty:
        for ds in sorted(df_a_sum["dataset"].unique()):
            sub = df_a_sum[df_a_sum["dataset"] == ds]
            fnn = sub[sub["model"] == "Fast-FNN + Focal"]
            lstm = sub[sub["model"] == "Fast-LSTM + Focal"]
            if not fnn.empty and not lstm.empty:
                f_r, l_r = fnn.iloc[0], lstm.iloc[0]
                lines.append(
                    f"- **{ds}**: `Fast-FNN + Focal` Macro-F1 `{f_r['macro_f1_mean']:.2f}%` "
                    f"(`{f_r['mean_ms_mean']:.3f} ms/obs`, upd `{f_r['opt_steps_per_100_mean']:.2f}/100`) vs "
                    f"`Fast-LSTM + Focal` `{l_r['macro_f1_mean']:.2f}%` "
                    f"(`{l_r['mean_ms_mean']:.3f} ms/obs`, upd `{l_r['opt_steps_per_100_mean']:.2f}/100`)."
                )
    if not df_b.empty:
        s1 = df_b[df_b["stride"] == 1]
        if not s1.empty:
            lines.append("")
            lines.append("### Full-Week Stride-1 Scalability (single seed=42, reported separately)")
            for _, r in s1.sort_values("macro_f1", ascending=False).iterrows():
                lines.append(
                    f"- `{r['model']}`: Macro-F1 `{r['macro_f1']:.2f}%`, Recall `{r['recall_attack']:.2f}%`, "
                    f"FPR `{r['fpr']:.2f}%`, `{r['mean_ms']:.3f} ms/obs` (`{r['obs_per_s']:,.0f} obs/s`), "
                    f"RSS `{r['peak_rss_mb']:.0f} MB`, `<0.50ms={bool(r['below_0_50ms'])}`."
                )

    lines.extend([
        "",
        "## Q2. Does candidate switching improve Macro-F1 beyond the best standalone? Does prediction pooling help more?",
        "",
    ])
    if not df_c_gaps.empty:
        for strat, g in df_c_gaps.groupby("strategy"):
            valid_p = g["gap_vs_pool_best_pp"].dropna()
            w = int((valid_p > 1e-6).sum())
            t = int((valid_p.abs() <= 1e-6).sum())
            l = int((valid_p < -1e-6).sum())
            mean_all = g["gap_vs_all_best_pp"].mean()
            mean_fast = g["gap_vs_fast_best_pp"].mean()
            lines.append(
                f"- **{strat}**: vs pool hindsight-best `{valid_p.mean():+.2f} pp` "
                f"(W/T/L={w}/{t}/{l}), vs all-standalone best `{mean_all:+.2f} pp`, "
                f"vs best `<0.50ms` standalone `{mean_fast:+.2f} pp`, "
                f"mean cost `{g['strategy_mean_ms'].mean():.3f} ms/obs`."
            )
    else:
        lines.append("- No Exp C gap rows available.")

    lines.extend([
        "",
        "## Output Files",
        "- `manifest.json` — commit, diff stat, environment, hardware, configs, Binary Macro-F1 convention",
        "- `validation_report.json` — FastLSTMMirror parity, skip/trigger, causality, and reproduction checks",
        "- `expA/raw.csv`, `expA/summary.csv`, `expA/paired_diffs.csv`, `expA/lstm_warmstart_loss.csv`, `expA/traces/*.npz`",
        "- `expB/scalability_raw.csv`, `expB/telemetry.jsonl`",
        "- `expC/strategies_raw.csv`, `expC/standalone_synth_raw.csv`, `expC/summary.csv`, `expC/paired_gaps.csv`, `expC/telemetry.jsonl`, `expC/traces/*.npz`",
        "- `figures/*.{pdf,png}`",
        "",
    ])
    (out_dir / "FINDINGS.md").write_text("\n".join(lines), encoding="utf-8")


def run_analysis(out_dir: Path, exact_cmd: str = "", total_wall_s: float = 0.0, smoke: bool = False) -> None:
    _write_manifest(out_dir, exact_cmd or "analyze_matched_experiments.py", total_wall_s, smoke)

    p_a = out_dir / "expA" / "raw.csv"
    df_a = pd.read_csv(p_a) if p_a.exists() else pd.DataFrame()
    df_a_sum = pd.DataFrame()
    if not df_a.empty:
        df_a_sum = _summarize_df(df_a, ["dataset", "model"])
        df_a_sum.to_csv(out_dir / "expA" / "summary.csv", index=False)
        _compute_exp_a_paired(df_a).to_csv(out_dir / "expA" / "paired_diffs.csv", index=False)

    p_b = out_dir / "expB" / "scalability_raw.csv"
    df_b = pd.read_csv(p_b) if p_b.exists() else pd.DataFrame()
    if not df_b.empty:
        df_b.sort_values(["model", "stride"], ascending=[True, False]).to_csv(
            out_dir / "expB" / "scalability_summary.csv", index=False
        )

    p_cs = out_dir / "expC" / "strategies_raw.csv"
    p_cst = out_dir / "expC" / "standalone_synth_raw.csv"
    df_c_strat = pd.read_csv(p_cs) if p_cs.exists() else pd.DataFrame()
    df_c_syn = pd.read_csv(p_cst) if p_cst.exists() else pd.DataFrame()
    df_c_stand = pd.concat([df_c_syn, df_a], ignore_index=True) if (not df_c_syn.empty or not df_a.empty) else pd.DataFrame()

    df_c_gaps = pd.DataFrame()
    if not df_c_strat.empty:
        _summarize_df(df_c_strat, ["dataset", "strategy"]).to_csv(out_dir / "expC" / "summary.csv", index=False)
        if not df_c_stand.empty:
            df_c_gaps = _compute_exp_c_gaps(df_c_strat, df_c_stand)
            df_c_gaps.to_csv(out_dir / "expC" / "paired_gaps.csv", index=False)

    _make_plots(out_dir, df_a, df_b, df_c_strat, df_c_stand)
    _write_findings(out_dir, df_a_sum, df_b, df_c_gaps)
    print(f"[Analysis] Reports, CSVs, manifest, and figures written to {out_dir}", flush=True)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "matched_fast_lstm_shcash")
    args = ap.parse_args()
    run_analysis(args.out_dir)
