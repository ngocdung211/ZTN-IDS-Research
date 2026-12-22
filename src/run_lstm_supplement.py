"""
Standalone, resumable runner for Option 2:
  - Experiment A (bs=1 real-time comparison, 3 datasets x 3 seeds x 4 models = 36 runs):
      Online LSTM (bs=1), ARF-3 (bs=1), FNN v1 (bs=1, Full Backprop), Fast-FNN + Focal (tau=0.80)
  - Experiment B (out-of-core Parquet scalability on HF-CICIDS2017, seed=42,
      strides [100, 25, 10, 1] x 3 models = 12 runs):
      ARF-3, Fast-FNN + Focal, Online LSTM

Runs sequentially (1 worker, single-threaded CPU) and isolates each Exp B job in a
fresh spawned subprocess so latency, throughput, and peak RSS measurements are clean
and hardware-matched without modifying any existing scripts, results, or paper files.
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
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

torch.set_num_threads(1)

SRC_DIR = Path(__file__).resolve().parent
ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from adaptive_fractional_nn import AdaptiveFractionalSecurityNet, _rss_mb
from baselines import make_river_model, run_river_online_model, set_all_seeds
from cp3_system_upgrades import run_upgraded_fnn
from data_utils import CausalOnlineScaler, StreamDataset, load_reference_dataset
from metrics_eval import compute_stream_metrics
from run_bucket3_scalability import (
    _finalize_o1_metrics,
    _iter_parquet_chunks,
    _run_scalability_job,
)
from sh_cash_hybrid import run_neural_bs1_fast

DEFAULT_OUT_DIR = ROOT / "results" / "lstm_supplement"

EXP_A_DATASETS = [
    ("s5a_cicids1pct", "cicids2017_0.01km"),
    ("s5b_hf_cicids2017", "hf_cicids2017_temporal"),
    ("s5c_oracle_rf", "oracle_rf_100_0.01"),
]
EXP_A_SEEDS = [42, 43, 44]
EXP_A_MODELS = [
    "Online LSTM (bs=1)",
    "ARF-3 (bs=1)",
    "FNN v1 (bs=1, Full Backprop)",
    "Fast-FNN + Focal (tau=0.80)",
]

EXP_B_STRIDES = [100, 25, 10, 1]
EXP_B_SEED = 42
EXP_B_MODELS = [
    "ARF-3",
    "Fast-FNN + Focal",
    "Online LSTM",
]


def _get_cpu_model() -> str:
    try:
        out = subprocess.check_output(["lscpu"], text=True, stderr=subprocess.DEVNULL)
        for line in out.splitlines():
            if "Model name:" in line:
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def _get_ram_gb() -> float:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    kb = float(line.split()[1])
                    return round(kb / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    return -1.0


def _write_hardware_snapshot(out_dir: Path) -> None:
    import pyarrow
    import river
    import sklearn

    snap = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "cpu_model": _get_cpu_model(),
        "cpu_count_logical": os.cpu_count(),
        "ram_total_gb": _get_ram_gb(),
        "torch_num_threads": torch.get_num_threads(),
        "device_used": "cpu",
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "river": getattr(river, "__version__", "unknown"),
        "pyarrow": pyarrow.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
    }
    (out_dir / "hardware_snapshot.json").write_text(
        json.dumps(snap, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[Env] Hardware snapshot saved -> {out_dir / 'hardware_snapshot.json'}", flush=True)


def _load_jsonl(path: Path) -> List[Dict]:
    if not path.exists():
        return []
    rows: List[Dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _append_jsonl(path: Path, row: Dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()


def _save_exp_a_tables(out_dir: Path, rows: List[Dict]) -> None:
    if not rows:
        return
    df_raw = pd.DataFrame(rows).sort_values(["dataset", "model", "seed"]).reset_index(drop=True)
    df_raw.to_csv(out_dir / "expA_realtime_raw.csv", index=False)

    agg_spec = {
        "n_seeds": ("seed", "count"),
        "macro_f1_mean": ("macro_f1", "mean"),
        "macro_f1_std": ("macro_f1", "std"),
        "attack_f1_mean": ("attack_f1", "mean"),
        "attack_f1_std": ("attack_f1", "std"),
        "recall_attack_mean": ("recall_attack", "mean"),
        "recall_attack_std": ("recall_attack", "std"),
        "fpr_mean": ("fpr", "mean"),
        "fpr_std": ("fpr", "std"),
        "kappa_temporal_mean": ("kappa_temporal", "mean"),
        "kappa_temporal_std": ("kappa_temporal", "std"),
        "ms_per_sample_mean": ("ms_per_sample", "mean"),
        "ms_per_sample_std": ("ms_per_sample", "std"),
        "infer_ms_mean": ("infer_ms_per_sample", "mean"),
        "update_ms_mean": ("update_ms_per_sample", "mean"),
        "throughput_flows_per_s_mean": ("throughput_flows_per_s", "mean"),
        "update_rate_pct_mean": ("update_rate_pct", "mean"),
        "peak_rss_mb_mean": ("peak_rss_mb", "mean"),
    }
    df_sum = df_raw.groupby(["dataset", "model"], as_index=False).agg(**agg_spec)
    df_sum.to_csv(out_dir / "expA_realtime_summary.csv", index=False)


def _run_exp_a_job(ds_key: str, ds: StreamDataset, model_name: str, seed: int) -> Dict:
    torch.set_num_threads(1)
    set_all_seeds(seed)

    t0 = time.perf_counter()
    if model_name == "Online LSTM (bs=1)":
        y_pred, info = run_neural_bs1_fast(
            ds, variant="lstm", hidden_dim=64, init_epochs=10, seed=seed
        )
        update_rate_pct = 100.0
    elif model_name == "ARF-3 (bs=1)":
        clf = make_river_model("ARF-3", seed=seed)
        y_pred, info = run_river_online_model(clf, ds)
        update_rate_pct = 100.0
    elif model_name == "FNN v1 (bs=1, Full Backprop)":
        y_pred, info = run_neural_bs1_fast(
            ds,
            variant="adaptive_fnn",
            horizon=8,
            dt=0.5,
            controller_mode="heuristic",
            hidden_dim=64,
            init_epochs=10,
            seed=seed,
        )
        update_rate_pct = 100.0
    elif model_name == "Fast-FNN + Focal (tau=0.80)":
        y_pred, info = run_upgraded_fnn(
            ds,
            enable_fast_selective=True,
            conf_threshold=0.80,
            enable_regime_bank=False,
            fe_mode="none",
            enable_focal_balance=True,
            seed=seed,
        )
        update_rate_pct = float(info["update_rate_pct"])
    else:
        raise ValueError(f"Unknown Exp A model: {model_name}")

    wall_s = time.perf_counter() - t0
    last_train_label = int(ds.y_train[-1])
    summary, _ = compute_stream_metrics(ds.y_test, y_pred, last_train_label=last_train_label)

    n_stream = len(ds.y_test)
    stream_time_s = float(info["stream_time_s"])
    ms_per_sample = float(info["ms_per_sample"])
    throughput = float(n_stream / max(1e-6, stream_time_s))

    return {
        "dataset": ds_key,
        "model": model_name,
        "seed": int(seed),
        "n_train": int(len(ds.y_train)),
        "n_stream": int(n_stream),
        "macro_f1": 100.0 * float(summary["macro_f1"]),
        "attack_f1": 100.0 * float(summary["f1_attack"]),
        "recall_attack": 100.0 * float(summary["recall_attack"]),
        "precision_attack": 100.0 * float(summary["precision_attack"]),
        "fpr": 100.0 * float(summary["fpr"]),
        "accuracy": 100.0 * float(summary["accuracy"]),
        "kappa_temporal": float(summary["kappa_temporal"]),
        "ms_per_sample": ms_per_sample,
        "infer_ms_per_sample": float(info["infer_ms_per_sample"]),
        "update_ms_per_sample": float(info["update_ms_per_sample"]),
        "throughput_flows_per_s": throughput,
        "update_rate_pct": update_rate_pct,
        "train_time_s": float(info["train_time_s"]),
        "stream_time_s": stream_time_s,
        "wall_time_s": float(wall_s),
        "peak_rss_mb": float(info["peak_mem_mb"]),
    }


def _run_lstm_scalability_job(job: Dict) -> Dict:
    """
    Out-of-core PyArrow streaming scalability runner for Online LSTM (bs=1,
    hidden_dim=64, 8 warm-start epochs, Adam lr=1e-3, update every labeled sample).
    Matches `_run_scalability_job` warm-start budget and O(1) metric accounting.
    """
    torch.set_num_threads(1)
    stride = int(job["stride"])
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
    last_y = 0

    tp = fp = tn = fn = lag1_ok = 0
    n_stream = 0
    updates_exec = 0
    next_log_at = 200_000
    t_warm_s = 0.0
    t_stream_s = 0.0
    warm_initialized = False

    scaler = CausalOnlineScaler(n_feats, clip_val=10.0, use_signed_log=True)
    lstm_model = None
    online_opt = None
    online_crit = nn.CrossEntropyLoss()
    live_state = None
    z_dummy = torch.zeros(1, 5, dtype=torch.float32)

    def _finish_warm_start() -> None:
        nonlocal warm_initialized, t_warm_s, lstm_model, online_opt, live_state, peak_rss
        tw0 = time.perf_counter()
        X_w = np.vstack(warm_X_chunks)
        y_w = np.concatenate(warm_y_chunks)
        warm_X_chunks.clear()
        warm_y_chunks.clear()

        # Match Fast-FNN + Focal warm-start cap (<= 25,000 rows) for O(1) startup RAM
        if len(y_w) > 25_000:
            idx_sub = np.linspace(0, len(y_w) - 1, 25_000, dtype=np.int64)
            X_w = X_w[idx_sub]
            y_w = y_w[idx_sub]

        X_ws = scaler.fit_batch(X_w)
        lstm_model = AdaptiveFractionalSecurityNet(
            in_dim=n_feats, hidden_dim=64, variant="lstm"
        )
        counts = np.bincount(y_w, minlength=2).astype(np.float32)
        weights = np.clip(counts.sum() / (2.0 * np.maximum(counts, 1.0)), 0.5, 5.0)
        w_crit = nn.CrossEntropyLoss(weight=torch.tensor(weights))
        w_opt = torch.optim.Adam(lstm_model.parameters(), lr=1e-3)

        X_wt = torch.tensor(X_ws, dtype=torch.float32)
        y_wt = torch.tensor(y_w, dtype=torch.long)
        seq_len = min(32, max(4, len(X_wt)))
        n_win = max(1, len(X_wt) // seq_len)
        usable = n_win * seq_len
        Xw_win = X_wt[:usable].view(n_win, seq_len, -1)
        yw_win = y_wt[:usable].view(n_win, seq_len)
        z_neu = torch.tensor([0.05, 0.05, 0.0, 0.0, 0.25], dtype=torch.float32)

        lstm_model.train()
        for _ in range(8):
            for s in range(0, n_win, 16):
                bx = Xw_win[s : s + 16]
                by = yw_win[s : s + 16]
                bz = z_neu.view(1, 1, 5).expand(bx.shape[0], bx.shape[1], 5)
                w_opt.zero_grad(set_to_none=True)
                lg, _, _ = lstm_model.forward_sequence(bx, bz, state=None)
                loss = w_crit(lg.reshape(-1, 2), by.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(lstm_model.parameters(), 1.0)
                w_opt.step()

        lstm_model.eval()
        with torch.no_grad():
            tail_len = min(len(X_wt), 64)
            _, st_t, _ = lstm_model.forward_sequence(
                X_wt[-tail_len:].unsqueeze(0),
                z_neu.view(1, 1, 5).expand(1, tail_len, 5),
                state=None,
            )
        live_state = lstm_model.detach_state(st_t)
        online_opt = torch.optim.Adam(lstm_model.parameters(), lr=1e-3)

        del X_w, y_w, X_ws, X_wt, y_wt, Xw_win, yw_win
        gc.collect()
        t_warm_s = time.perf_counter() - tw0
        peak_rss = max(peak_rss, _rss_mb())
        warm_initialized = True

    yt_buf = torch.empty(1, dtype=torch.long)

    for phase, X_c, y_c in chunk_iter:
        if phase == "warm":
            n_warm_seen += len(y_c)
            last_y = int(y_c[-1])
            warm_X_chunks.append(X_c)
            warm_y_chunks.append(y_c)
            continue

        if not warm_initialized:
            _finish_warm_start()

        ts0 = time.perf_counter()
        for row, yi_np in zip(X_c, y_c):
            yi = int(yi_np)
            x_s = scaler.transform_one(row)
            xt = torch.from_numpy(x_s).unsqueeze(0)

            online_opt.zero_grad(set_to_none=True)
            lg, next_st, _ = lstm_model.forward_step(xt, z_dummy, live_state)
            pred = 1 if float(lg[0, 1].item()) >= float(lg[0, 0].item()) else 0

            yt_buf[0] = yi
            loss = online_crit(lg, yt_buf)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lstm_model.parameters(), 1.0)
            online_opt.step()
            live_state = lstm_model.detach_state(next_st)
            scaler.update_one(row)
            updates_exec += 1

            if yi == last_y:
                lag1_ok += 1
            last_y = yi
            if yi == 1:
                if pred == 1:
                    tp += 1
                else:
                    fn += 1
            else:
                if pred == 1:
                    fp += 1
                else:
                    tn += 1
            n_stream += 1

            if n_stream >= next_log_at:
                cur_s = t_stream_s + (time.perf_counter() - ts0)
                cur_ms = 1000.0 * cur_s / max(1, n_stream)
                cur_fps = n_stream / max(1e-6, cur_s)
                cur_rss = max(peak_rss, _rss_mb())
                print(
                    f"    [ExpB LSTM stride={stride}] {n_stream:,} flows | "
                    f"elapsed={cur_s:.1f}s | {cur_ms:.3f} ms/s | "
                    f"{cur_fps:,.0f} flows/s | peak_rss={cur_rss:.1f} MB",
                    flush=True,
                )
                next_log_at += 200_000

        t_stream_s += time.perf_counter() - ts0
        peak_rss = max(peak_rss, _rss_mb())

    mets = _finalize_o1_metrics(tp, fp, tn, fn, lag1_ok)
    ms_per_s = 1000.0 * t_stream_s / max(1, n_stream)
    flows_per_sec = n_stream / max(1e-6, t_stream_s)

    return {
        "stride": stride,
        "model": "Online LSTM",
        "seed": seed,
        "n_total_flows": int(n_warm_seen + n_stream),
        "n_stream_flows": int(n_stream),
        **mets,
        "ms_per_sample": float(ms_per_s),
        "throughput_flows_per_s": float(flows_per_sec),
        "update_rate_pct": 100.0 * updates_exec / max(1, n_stream),
        "warm_time_s": float(t_warm_s),
        "stream_time_s": float(t_stream_s),
        "peak_rss_mb": float(peak_rss),
        "delta_rss_mb": float(max(0.0, peak_rss - rss_base)),
    }


def _exp_b_worker(job: Dict, out_q: mp.Queue) -> None:
    try:
        if job["model"] == "Online LSTM":
            res = _run_lstm_scalability_job(job)
        else:
            res = _run_scalability_job(job)
        out_q.put(("ok", res))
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
        raise RuntimeError(f"Exp B job failed ({job}):\n{payload}")
    return payload


def _save_exp_b_tables(out_dir: Path, rows: List[Dict]) -> None:
    if not rows:
        return
    df = pd.DataFrame(rows).sort_values(["model", "stride"], ascending=[True, False]).reset_index(drop=True)
    df.to_csv(out_dir / "expB_scalability_summary.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LSTM supplement (Exp A + Exp B) and hardware-matched baselines.")
    parser.add_argument("--smoke", action="store_true", help="Run a quick smoke test only.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory.")
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_hardware_snapshot(out_dir)

    exp_a_ckpt = out_dir / "expA_checkpoint.jsonl"
    exp_b_ckpt = out_dir / "expB_checkpoint.jsonl"

    if args.smoke:
        exp_a_datasets = [("s5c_oracle_rf", "oracle_rf_100_0.01")]
        exp_a_seeds = [42]
        exp_a_models = ["Online LSTM (bs=1)", "Fast-FNN + Focal (tau=0.80)"]
        exp_b_jobs = [{"stride": 100, "model": "Online LSTM", "seed": 42}]
        print("[Mode] SMOKE TEST", flush=True)
    else:
        exp_a_datasets = EXP_A_DATASETS
        exp_a_seeds = EXP_A_SEEDS
        exp_a_models = EXP_A_MODELS
        # Fast strides first, then stride=1 ARF-3 -> Fast-FNN -> LSTM last
        exp_b_jobs = [
            {"stride": st, "model": m, "seed": EXP_B_SEED}
            for st in [100, 25, 10]
            for m in EXP_B_MODELS
        ] + [
            {"stride": 1, "model": "ARF-3", "seed": EXP_B_SEED},
            {"stride": 1, "model": "Fast-FNN + Focal", "seed": EXP_B_SEED},
            {"stride": 1, "model": "Online LSTM", "seed": EXP_B_SEED},
        ]
        print("[Mode] FULL OPTION 2 (36 Exp A runs + 12 Exp B runs = 48 runs)", flush=True)

    # ---- Experiment A (sequential, zero CPU contention) ----
    exp_a_rows = _load_jsonl(exp_a_ckpt)
    exp_a_done = {(r["dataset"], r["model"], int(r["seed"])) for r in exp_a_rows}

    total_a = len(exp_a_datasets) * len(exp_a_seeds) * len(exp_a_models)
    print(f"\n=== Experiment A: {len(exp_a_done)}/{total_a} already done ===", flush=True)

    for ds_key, rname in exp_a_datasets:
        pending_for_ds = [
            (m, s)
            for s in exp_a_seeds
            for m in exp_a_models
            if (ds_key, m, s) not in exp_a_done
        ]
        if not pending_for_ds:
            continue

        print(f"[ExpA] Loading dataset {ds_key} ({rname}) ...", flush=True)
        ds = load_reference_dataset(rname)
        for model_name, seed in pending_for_ds:
            res = _run_exp_a_job(ds_key, ds, model_name, seed)
            _append_jsonl(exp_a_ckpt, res)
            exp_a_rows.append(res)
            exp_a_done.add((ds_key, model_name, seed))
            _save_exp_a_tables(out_dir, exp_a_rows)
            print(
                f"  [ExpA Done {len(exp_a_done)}/{total_a}] {ds_key} | {model_name:28s} | s={seed} -> "
                f"F1={res['macro_f1']:.2f}%, Rec={res['recall_attack']:.2f}%, FPR={res['fpr']:.2f}%, "
                f"{res['ms_per_sample']:.3f} ms/s, upd={res['update_rate_pct']:.1f}%, wall={res['wall_time_s']:.1f}s",
                flush=True,
            )
        del ds
        gc.collect()

    _save_exp_a_tables(out_dir, exp_a_rows)

    # ---- Experiment B (each job in fresh spawned subprocess for clean RSS) ----
    exp_b_rows = _load_jsonl(exp_b_ckpt)
    exp_b_done = {(int(r["stride"]), r["model"], int(r["seed"])) for r in exp_b_rows}

    total_b = len(exp_b_jobs)
    print(f"\n=== Experiment B: {len(exp_b_done)}/{total_b} already done ===", flush=True)

    for job in exp_b_jobs:
        key = (int(job["stride"]), job["model"], int(job["seed"]))
        if key in exp_b_done:
            continue
        print(
            f"[ExpB Start] stride={job['stride']} | {job['model']} | seed={job['seed']}",
            flush=True,
        )
        res = _run_exp_b_isolated(job)
        _append_jsonl(exp_b_ckpt, res)
        exp_b_rows.append(res)
        exp_b_done.add(key)
        _save_exp_b_tables(out_dir, exp_b_rows)
        print(
            f"  [ExpB Done {len(exp_b_done)}/{total_b}] stride={res['stride']:3d} (N={res['n_total_flows']:9,d}) | "
            f"{res['model']:16s} -> F1={res['macro_f1']:.2f}%, Rec={res['recall_attack']:.2f}%, FPR={res['fpr']:.2f}%, "
            f"{res['ms_per_sample']:.3f} ms/s ({res['throughput_flows_per_s']:,.0f} flows/s), "
            f"upd={res['update_rate_pct']:.2f}%, peak_rss={res['peak_rss_mb']:.1f} MB",
            flush=True,
        )

    _save_exp_b_tables(out_dir, exp_b_rows)
    print(f"\n[COMPLETE] All results saved in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
