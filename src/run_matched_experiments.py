"""
Resumable, single-threaded CPU experiment runner for matched Fast-LSTM vs Fast-FNN
and Drift-Aware SH-CASH vs Weighted Voting benchmarks.

Output namespace (default): `results/matched_fast_lstm_shcash/`
Never modifies existing scripts, existing results, or paper files.
"""
from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import gc
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch

torch.set_num_threads(1)

SRC_DIR = Path(__file__).resolve().parent
ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from adaptive_fractional_nn import _rss_mb
from baselines import set_all_seeds
from data_utils import StreamDataset, load_reference_dataset
from fast_lstm_mirror import validate_fast_lstm_mirror
from matched_candidates import (
    IncrementalSHCASH,
    O1BinaryMacroF1,
    build_matched_pool,
    compute_cumulative_macro_f1_vec,
    compute_rolling_macro_f1_trace,
    make_single_candidate,
    run_matched_shcash,
    run_standalone_candidate,
    run_weighted_voting,
    validate_candidate_reproduction,
)
from run_bucket3_scalability import _iter_parquet_chunks
from synthetic_drift import make_synthetic_drift_dataset

DEFAULT_OUT_DIR = ROOT / "results" / "matched_fast_lstm_shcash"

EXP_A_DATASETS = [
    ("s5a_cicids1pct", "cicids2017_0.01km"),
    ("s5b_hf_cicids2017", "hf_cicids2017_temporal"),
    ("s5c_oracle_rf", "oracle_rf_100_0.01"),
]
EXP_A_SEEDS = [42, 43, 44]
EXP_A_MODELS = [
    "ARF-3",
    "Online MLP",
    "Online LSTM",
    "Adaptive-FNN",
    "Selective-LSTM (PyTorch CE)",
    "Selective-FNN (PyTorch CE)",
    "Fast-LSTM",
    "Fast-LSTM + Focal",
    "Fast-FNN",
    "Fast-FNN + Focal",
]

SYNTH_DATASETS = [
    ("s1_stable", "synth_stable"),
    ("s2_abrupt", "synth_abrupt"),
    ("s3_gradual", "synth_gradual"),
    ("s4_recurring", "synth_recurring"),
]
EXP_C_DATASETS = SYNTH_DATASETS + EXP_A_DATASETS
EXP_C_SEEDS = [42, 43, 44]
EXP_C_STANDALONE_MODELS = [
    "ARF-3",
    "Online MLP",
    "Online LSTM",
    "Adaptive-FNN",
    "Fast-LSTM",
    "Fast-LSTM + Focal",
    "Fast-FNN",
    "Fast-FNN + Focal",
]
EXP_C_STRATEGIES = [
    ("SH-CASH (Trees Ref)", "trees_ref", 10, True, "shcash"),
    ("SH-CASH (Hybrid Ref, 8ep)", "hybrid_ref", 8, True, "shcash"),
    ("Compact SH-CASH", "compact", 10, True, "shcash"),
    ("Expanded SH-CASH", "expanded", 10, True, "shcash"),
    ("Expanded SH-CASH (No Reselect)", "expanded", 10, False, "shcash"),
    ("Weighted Voting (Compact)", "compact", 10, False, "voting"),
]

EXP_B_STRIDES = [100, 25, 10, 1]
EXP_B_SEED = 42
EXP_B_MODELS = [
    "ARF-3",
    "Fast-LSTM",
    "Fast-LSTM + Focal",
    "Fast-FNN",
    "Fast-FNN + Focal",
    "Compact SH-CASH",
    "Online LSTM",
]


def _safe_slug(name: str) -> str:
    return (
        name.lower()
        .replace(" ", "_")
        .replace("+", "plus")
        .replace("(", "")
        .replace(")", "")
        .replace(",", "")
        .replace("-", "_")
        .replace("/", "_")
    )


def _load_jsonl(path: Path) -> List[Dict]:
    if not path.exists():
        return []
    out: List[Dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _append_jsonl(path: Path, row: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()


def _load_dataset(ds_key: str, source_name: str, seed: int) -> StreamDataset:
    if ds_key.startswith("s5"):
        if source_name == "hf_cicids2017_temporal":
            return load_reference_dataset(source_name, hf_stride=100)
        return load_reference_dataset(source_name)
    return make_synthetic_drift_dataset(source_name, seed=seed)


# ---------------------------------------------------------------------------
# Phase 0: Mirror & Candidate Reproduction Validation
# ---------------------------------------------------------------------------

def run_validations(out_dir: Path) -> Dict[str, object]:
    print("\n=== Phase 0: Validation ===", flush=True)
    mirror_rep = validate_fast_lstm_mirror(seed=42, in_dim=78, tol=1e-4)
    print(
        f"  [Mirror] passed={mirror_rep['all_passed']} | "
        f"after20_max_logit={mirror_rep['seq50_after_20_adam_steps']['max_abs_diff_logits']:.2e}, "
        f"prob={mirror_rep['seq50_after_20_adam_steps']['max_abs_diff_probs']:.2e}, "
        f"h={mirror_rep['seq50_after_20_adam_steps']['max_abs_diff_h']:.2e}, "
        f"c={mirror_rep['seq50_after_20_adam_steps']['max_abs_diff_c']:.2e}, "
        f"agree={mirror_rep['seq50_after_20_adam_steps']['pred_agreement_pct']:.1f}%",
        flush=True,
    )
    ds_rf = load_reference_dataset("oracle_rf_100_0.01")
    repro_rep = validate_candidate_reproduction(ds_rf, seed=42)
    print(f"  [Repro] passed={repro_rep['all_passed']} | {repro_rep['checks']}", flush=True)
    rep = {
        "fast_lstm_mirror": mirror_rep,
        "candidate_reproduction": repro_rep,
        "all_passed": bool(mirror_rep["all_passed"] and repro_rep["all_passed"]),
    }
    (out_dir / "validation_report.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    if not rep["all_passed"]:
        raise RuntimeError(f"Validation failed! See {out_dir / 'validation_report.json'}")
    return rep


# ---------------------------------------------------------------------------
# Phase A: Matched Real-Time Comparison (with full traces & LSTM warm loss)
# ---------------------------------------------------------------------------

def run_exp_a(out_dir: Path, datasets_cfg, seeds: List[int], models: List[str]) -> None:
    exp_dir = out_dir / "expA"
    trace_dir = exp_dir / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    ckpt = exp_dir / "checkpoint.jsonl"
    warm_csv = exp_dir / "lstm_warmstart_loss.csv"

    rows = _load_jsonl(ckpt)
    done = {(r["dataset"], r["model"], int(r["seed"])) for r in rows}
    warm_rows: List[Dict] = []
    if warm_csv.exists():
        warm_rows = pd.read_csv(warm_csv).to_dict(orient="records")
    warm_done = {(r["dataset"], r["model"], int(r["seed"])) for r in warm_rows}

    total = len(datasets_cfg) * len(seeds) * len(models)
    print(f"\n=== Experiment A: {len(done)}/{total} done ===", flush=True)

    for ds_key, src_name in datasets_cfg:
        pending = [(m, s) for s in seeds for m in models if (ds_key, m, s) not in done]
        if not pending:
            continue
        ds = _load_dataset(ds_key, src_name, seeds[0])
        for model_name, seed in pending:
            rec_warm = ("LSTM" in model_name) and ((ds_key, model_name, seed) not in warm_done)
            metrics, traces, warm_losses = run_standalone_candidate(
                ds, model_name, seed=seed, init_epochs=10, record_warm_loss=rec_warm
            )
            row = {"dataset": ds_key, **metrics}
            _append_jsonl(ckpt, row)
            rows.append(row)
            done.add((ds_key, model_name, seed))

            # Serialize traces AFTER timing completes
            y_true = traces["y_true"]
            y_pred = traces["y_pred"]
            n_te = len(y_true)
            first_atk = np.where(y_true == 1)[0]
            start_i = min(n_te - 1, max(120, int(first_atk[0]) + 15)) if len(first_atk) else 0
            eval_idx = np.linspace(start_i, n_te - 1, min(300, max(1, n_te - start_i)), dtype=np.int64)
            cum_f1 = compute_cumulative_macro_f1_vec(y_true, y_pred, eval_idx)
            np.savez_compressed(
                trace_dir / f"{ds_key}__{_safe_slug(model_name)}__s{seed}.npz",
                y_true=y_true,
                y_pred=y_pred,
                conf=traces["conf"],
                updated=traces["updated"],
                eval_indices=eval_idx,
                cum_macro_f1=cum_f1,
            )

            if warm_losses is not None:
                for ep, lv in enumerate(warm_losses):
                    warm_rows.append({
                        "dataset": ds_key,
                        "model": model_name,
                        "seed": int(seed),
                        "epoch": int(ep),
                        "weighted_ce_loss": float(lv),
                    })
                warm_done.add((ds_key, model_name, seed))
                pd.DataFrame(warm_rows).to_csv(warm_csv, index=False)

            print(
                f"  [ExpA {len(done)}/{total}] {ds_key:17s} | {model_name:28s} | s={seed} -> "
                f"F1={row['macro_f1']:.2f}%, Rec={row['recall_attack']:.2f}%, FPR={row['fpr']:.2f}%, "
                f"mean={row['mean_ms']:.3f}ms, p95={row['p95_ms']:.3f}ms, opt/100={row['opt_steps_per_100']:.1f}",
                flush=True,
            )
        del ds
        gc.collect()

    if rows:
        pd.DataFrame(rows).sort_values(["dataset", "model", "seed"]).to_csv(exp_dir / "raw.csv", index=False)


# ---------------------------------------------------------------------------
# Phase C: Selection vs Prediction Pooling (S1-S4 + S5a-S5c)
# ---------------------------------------------------------------------------

def run_exp_c(
    out_dir: Path,
    datasets_cfg,
    seeds: List[int],
    standalone_models: List[str],
    strategies,
) -> None:
    exp_dir = out_dir / "expC"
    trace_dir = exp_dir / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    ckpt_strat = exp_dir / "checkpoint.jsonl"
    ckpt_stand = exp_dir / "standalone_synth_checkpoint.jsonl"
    tel_path = exp_dir / "telemetry.jsonl"

    strat_rows = _load_jsonl(ckpt_strat)
    strat_done = {(r["dataset"], r["strategy"], int(r["seed"])) for r in strat_rows}
    stand_rows = _load_jsonl(ckpt_stand)
    stand_done = {(r["dataset"], r["model"], int(r["seed"])) for r in stand_rows}

    total_stand = sum(len(seeds) * len(standalone_models) for dk, _ in datasets_cfg if not dk.startswith("s5"))
    total_strat = len(datasets_cfg) * len(seeds) * len(strategies)
    print(
        f"\n=== Experiment C: synth standalone {len(stand_done)}/{total_stand} | "
        f"strategies {len(strat_done)}/{total_strat} done ===",
        flush=True,
    )

    for ds_key, src_name in datasets_cfg:
        for seed in seeds:
            pend_stand = (
                []
                if ds_key.startswith("s5")
                else [m for m in standalone_models if (ds_key, m, seed) not in stand_done]
            )
            pend_strat = [st for st in strategies if (ds_key, st[0], seed) not in strat_done]
            if not pend_stand and not pend_strat:
                continue

            ds = _load_dataset(ds_key, src_name, seed)

            for m_name in pend_stand:
                metrics, traces, _ = run_standalone_candidate(ds, m_name, seed=seed, init_epochs=10)
                row = {"dataset": ds_key, **metrics}
                _append_jsonl(ckpt_stand, row)
                stand_rows.append(row)
                stand_done.add((ds_key, m_name, seed))
                if seed == seeds[0]:
                    rx, ry = compute_rolling_macro_f1_trace(traces["y_true"], traces["y_pred"], window=256)
                    np.savez_compressed(
                        trace_dir / f"stand__{ds_key}__{_safe_slug(m_name)}__s{seed}.npz",
                        roll_idx=rx,
                        roll_macro_f1=ry,
                    )
                print(
                    f"  [ExpC Stand {len(stand_done)}/{total_stand}] {ds_key:17s} | {m_name:18s} | s={seed} -> "
                    f"F1={row['macro_f1']:.2f}%, mean={row['mean_ms']:.3f}ms, opt/100={row['opt_steps_per_100']:.1f}",
                    flush=True,
                )

            for strat_name, pool_mode, n_ep, reselect, kind in pend_strat:
                if kind == "shcash":
                    metrics, traces, tel = run_matched_shcash(
                        ds,
                        strategy_name=strat_name,
                        pool_mode=pool_mode,
                        seed=seed,
                        neural_epochs=n_ep,
                        enable_drift_reselection=reselect,
                    )
                else:
                    metrics, traces, tel = run_weighted_voting(
                        ds,
                        strategy_name=strat_name,
                        pool_mode=pool_mode,
                        seed=seed,
                        neural_epochs=n_ep,
                        window=256,
                        min_labels=32,
                    )
                row = {"dataset": ds_key, **metrics}
                _append_jsonl(ckpt_strat, row)
                _append_jsonl(tel_path, {"dataset": ds_key, "strategy": strat_name, "seed": int(seed), **tel})
                strat_rows.append(row)
                strat_done.add((ds_key, strat_name, seed))

                if seed == seeds[0]:
                    rx, ry = compute_rolling_macro_f1_trace(traces["y_true"], traces["y_pred"], window=256)
                    np.savez_compressed(
                        trace_dir / f"strat__{ds_key}__{_safe_slug(strat_name)}__s{seed}.npz",
                        roll_idx=rx,
                        roll_macro_f1=ry,
                    )
                print(
                    f"  [ExpC Strat {len(strat_done)}/{total_strat}] {ds_key:17s} | {strat_name:30s} | s={seed} -> "
                    f"F1={row['macro_f1']:.2f}%, mean={row['mean_ms']:.3f}ms, anyN={row['any_neural_update_pct']:.1f}%, "
                    f"drifts={row['drift_alarm_count']}",
                    flush=True,
                )
            del ds
            gc.collect()

    if stand_rows:
        pd.DataFrame(stand_rows).sort_values(["dataset", "model", "seed"]).to_csv(
            exp_dir / "standalone_synth_raw.csv", index=False
        )
    if strat_rows:
        pd.DataFrame(strat_rows).sort_values(["dataset", "strategy", "seed"]).to_csv(
            exp_dir / "strategies_raw.csv", index=False
        )


# ---------------------------------------------------------------------------
# Phase B: Full-Week Out-of-Core Parquet Scalability (O(1) Memory, Subprocess Isolated)
# ---------------------------------------------------------------------------

def _run_exp_b_single(job: Dict) -> Dict:
    torch.set_num_threads(1)
    stride = int(job["stride"])
    model_name = job["model"]
    seed = int(job["seed"])
    set_all_seeds(seed)

    gc.collect()
    rss_base = _rss_mb()
    peak_rss = rss_base

    feat_cols, chunk_iter = _iter_parquet_chunks(stride=stride, batch_size=32768)
    n_feats = len(feat_cols)

    warm_X_chunks: List[np.ndarray] = []
    warm_y_chunks: List[np.ndarray] = []
    n_warm_seen = 0
    n_stream = 0
    cm = O1BinaryMacroF1()
    any_neural_upd_cnt = 0
    next_log_at = 250_000

    # For stride=1 (2.08M rows), float32 latency array is ~8.3 MB -> exact p95
    lat_cap = 2_200_000 if stride == 1 else max(1, 2_200_000 // stride)
    lat_ms = np.empty(lat_cap, dtype=np.float32)

    engine_sh: Optional[IncrementalSHCASH] = None
    cand_single = None
    warm_time_s = 0.0
    eval_wall_s = 0.0
    warm_done = False

    def _finish_warm() -> None:
        nonlocal engine_sh, cand_single, warm_time_s, peak_rss, warm_done
        tw0 = time.perf_counter()
        X_w = np.vstack(warm_X_chunks)
        y_w = np.concatenate(warm_y_chunks)
        warm_X_chunks.clear()
        warm_y_chunks.clear()

        # Match run_lstm_supplement.py warm-start budget cap (<= 25,000 rows)
        if len(y_w) > 25_000:
            idx_sub = np.linspace(0, len(y_w) - 1, 25_000, dtype=np.int64)
            X_w = X_w[idx_sub]
            y_w = y_w[idx_sub]

        if model_name == "Compact SH-CASH":
            pool = build_matched_pool("compact", feat_cols, n_feats, use_signed_log=True, seed=seed, neural_epochs=8)
            engine_sh = IncrementalSHCASH(pool, enable_drift_reselection=True)
            engine_sh.warm_start_all(X_w, y_w)
        else:
            cand_single = make_single_candidate(
                model_name, feat_cols, n_feats, use_signed_log=True, seed=seed, init_epochs=8
            )
            cand_single.warm_start(X_w, y_w, record_loss=False)

        del X_w, y_w
        gc.collect()
        warm_time_s = time.perf_counter() - tw0
        peak_rss = max(peak_rss, _rss_mb())
        warm_done = True

    for phase, X_c, y_c in chunk_iter:
        if phase == "warm":
            n_warm_seen += len(y_c)
            warm_X_chunks.append(X_c)
            warm_y_chunks.append(y_c)
            continue

        if not warm_done:
            _finish_warm()

        ts0 = time.perf_counter()
        for row, yi_np in zip(X_c, y_c):
            yi = int(yi_np)
            t0 = time.perf_counter()
            if engine_sh is not None:
                pred, _, any_nupd = engine_sh.step(row, yi)
            else:
                pred, _ = cand_single.predict_proba_one(row)
                upd = cand_single.learn_one(row, yi)
                any_nupd = bool(cand_single.is_neural and upd)
            dt_ms = (time.perf_counter() - t0) * 1000.0

            if n_stream < len(lat_ms):
                lat_ms[n_stream] = dt_ms
            cm.update(yi, pred)
            if any_nupd:
                any_neural_upd_cnt += 1
            n_stream += 1

            if stride == 1 and n_stream >= next_log_at:
                cur_s = eval_wall_s + (time.perf_counter() - ts0)
                print(
                    f"    [ExpB stride=1 {model_name}] {n_stream:,} flows | elapsed={cur_s:.1f}s | "
                    f"{1000.0 * cur_s / n_stream:.3f} ms/s | {n_stream / max(1e-6, cur_s):,.0f} obs/s | "
                    f"peak_rss={max(peak_rss, _rss_mb()):.1f} MB",
                    flush=True,
                )
                next_log_at += 250_000

        eval_wall_s += time.perf_counter() - ts0
        peak_rss = max(peak_rss, _rss_mb())

    if stride == 1 and (n_warm_seen != 750_000 or n_stream != 2_077_876):
        raise RuntimeError(
            f"Unexpected stride=1 split counts: warm={n_warm_seen} (expected 750000), "
            f"stream={n_stream} (expected 2077876)"
        )

    lat_valid = lat_ms[: min(n_stream, len(lat_ms))]
    mean_ms = float(np.mean(lat_valid))
    p95_ms = float(np.percentile(lat_valid, 95))
    macro_f1 = 100.0 * cm.get()
    recall = 100.0 * cm.tp / max(1, cm.tp + cm.fn)
    fpr = 100.0 * cm.fp / max(1, cm.fp + cm.tn)

    res = {
        "stride": stride,
        "model": model_name,
        "seed": seed,
        "n_warm_flows": int(n_warm_seen),
        "n_stream_flows": int(n_stream),
        "n_total_flows": int(n_warm_seen + n_stream),
        "macro_f1": float(macro_f1),
        "recall_attack": float(recall),
        "fpr": float(fpr),
        "mean_ms": mean_ms,
        "p95_ms": p95_ms,
        "obs_per_s": float(n_stream / max(1e-9, eval_wall_s)),
        "eval_wall_s": float(eval_wall_s),
        "warm_time_s": float(warm_time_s),
        "peak_rss_mb": float(peak_rss),
        "delta_rss_mb": float(max(0.0, peak_rss - rss_base)),
        "any_neural_update_pct": float(100.0 * any_neural_upd_cnt / max(1, n_stream)),
        "below_0_50ms": bool(mean_ms < 0.50),
    }
    if engine_sh is not None:
        tel = engine_sh.finalize_telemetry()
        res["opt_steps_per_100"] = float(tel["total_opt_steps_per_100"])
        res["tree_updates_per_100"] = float(tel["total_tree_updates_per_100"])
        res["drift_alarm_count"] = int(tel["drift_alarm_count"])
        res["challenger_warm_time_s"] = float(tel["challenger_warm_time_s"])
        res["telemetry"] = tel
    else:
        res["opt_steps_per_100"] = float(100.0 * cand_single.opt_steps / max(1, n_stream))
        res["tree_updates_per_100"] = float(100.0 * cand_single.tree_updates / max(1, n_stream))
        res["drift_alarm_count"] = 0
        res["challenger_warm_time_s"] = 0.0
    return res


def _exp_b_worker(job: Dict, out_q: mp.Queue) -> None:
    try:
        out_q.put(("ok", _run_exp_b_single(job)))
    except Exception as exc:
        import traceback

        out_q.put(("err", traceback.format_exc() + f"\n{exc}"))


def _run_exp_b_isolated(job: Dict) -> Dict:
    ctx = mp.get_context("spawn")
    q: mp.Queue = ctx.Queue()
    p = ctx.Process(target=_exp_b_worker, args=(job, q))
    p.start()
    status, payload = q.get()
    p.join()
    if p.exitcode != 0 or status != "ok":
        raise RuntimeError(f"Exp B failed for {job}:\n{payload}")
    return payload


def run_exp_b(out_dir: Path, jobs: List[Dict]) -> None:
    exp_dir = out_dir / "expB"
    exp_dir.mkdir(parents=True, exist_ok=True)
    ckpt = exp_dir / "checkpoint.jsonl"
    tel_path = exp_dir / "telemetry.jsonl"

    rows = _load_jsonl(ckpt)
    done = {(int(r["stride"]), r["model"], int(r["seed"])) for r in rows}
    print(f"\n=== Experiment B: {len(done)}/{len(jobs)} done ===", flush=True)

    for job in jobs:
        key = (int(job["stride"]), job["model"], int(job["seed"]))
        if key in done:
            continue
        print(f"[ExpB Start] stride={job['stride']} | {job['model']} | seed={job['seed']}", flush=True)
        res = _run_exp_b_isolated(job)
        tel = res.pop("telemetry", None)
        _append_jsonl(ckpt, res)
        if tel is not None:
            _append_jsonl(tel_path, {"stride": res["stride"], "model": res["model"], "seed": res["seed"], **tel})
        rows.append(res)
        done.add(key)
        pd.DataFrame(rows).sort_values(["model", "stride"], ascending=[True, False]).to_csv(
            exp_dir / "scalability_raw.csv", index=False
        )
        print(
            f"  [ExpB {len(done)}/{len(jobs)}] stride={res['stride']:3d} (N={res['n_total_flows']:9,d}) | "
            f"{res['model']:18s} -> F1={res['macro_f1']:.2f}%, Rec={res['recall_attack']:.2f}%, "
            f"FPR={res['fpr']:.2f}%, mean={res['mean_ms']:.3f}ms, p95={res['p95_ms']:.3f}ms, "
            f"{res['obs_per_s']:,.0f} obs/s, rss={res['peak_rss_mb']:.0f}MB",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run matched Fast-LSTM & SH-CASH experiments.")
    parser.add_argument("--smoke", action="store_true", help="Run fast validation + smoke test matrix.")
    parser.add_argument("--phase", choices=["all", "validate", "A", "C", "B", "analyze"], default="all")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    exact_cmd = " ".join(sys.argv)
    t_start = time.perf_counter()

    if args.smoke:
        run_validations(out_dir)
        run_exp_a(
            out_dir,
            [("s5c_oracle_rf", "oracle_rf_100_0.01")],
            [42],
            ["Online LSTM", "Selective-LSTM (PyTorch CE)", "Fast-LSTM + Focal", "Fast-FNN + Focal"],
        )
        run_exp_c(
            out_dir,
            [("s5c_oracle_rf", "oracle_rf_100_0.01")],
            [42],
            ["ARF-3", "Fast-LSTM + Focal", "Fast-FNN + Focal"],
            [
                ("Compact SH-CASH", "compact", 10, True, "shcash"),
                ("Weighted Voting (Compact)", "compact", 10, False, "voting"),
            ],
        )
        run_exp_b(
            out_dir,
            [
                {"stride": 100, "model": "Fast-LSTM + Focal", "seed": 42},
                {"stride": 100, "model": "Compact SH-CASH", "seed": 42},
            ],
        )
        from analyze_matched_experiments import run_analysis

        run_analysis(out_dir, exact_cmd=exact_cmd, total_wall_s=time.perf_counter() - t_start, smoke=True)
        print(f"\n[SMOKE COMPLETE] elapsed={time.perf_counter() - t_start:.1f}s -> {out_dir}", flush=True)
        return

    if args.phase in ("all", "validate"):
        run_validations(out_dir)
    if args.phase in ("all", "A"):
        run_exp_a(out_dir, EXP_A_DATASETS, EXP_A_SEEDS, EXP_A_MODELS)
    if args.phase in ("all", "C"):
        run_exp_c(out_dir, EXP_C_DATASETS, EXP_C_SEEDS, EXP_C_STANDALONE_MODELS, EXP_C_STRATEGIES)
    if args.phase in ("all", "B"):
        exp_b_jobs = (
            [{"stride": st, "model": m, "seed": EXP_B_SEED} for st in [100, 25, 10] for m in EXP_B_MODELS]
            + [{"stride": 1, "model": m, "seed": EXP_B_SEED} for m in ["ARF-3", "Fast-FNN + Focal", "Fast-FNN", "Fast-LSTM + Focal", "Fast-LSTM", "Compact SH-CASH", "Online LSTM"]]
        )
        run_exp_b(out_dir, exp_b_jobs)
    if args.phase in ("all", "analyze"):
        from analyze_matched_experiments import run_analysis

        run_analysis(out_dir, exact_cmd=exact_cmd, total_wall_s=time.perf_counter() - t_start, smoke=False)

    print(f"\n[COMPLETE] phase={args.phase} elapsed={time.perf_counter() - t_start:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
