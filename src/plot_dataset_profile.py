"""Generate 3-dataset non-stationarity & concept drift profile figure for CP1."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from data_utils import load_reference_dataset

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "cp1" / "cp1_dataset_drift_profile.png"
OUT.parent.mkdir(parents=True, exist_ok=True)

fig, axes = plt.subplots(3, 2, figsize=(13, 10.5))

specs = [
    ("cicids2017_0.01km", "CICIDS2017 Ref. Subset (1% km, N=28,303, d=19)", 500),
    ("oracle_rf_100_0.01", "ORACLE RF Ref. Subset (1%, N=3,789, d=200)", 150),
    ("hf_cicids2017_temporal", "HF CICIDS2017 Mon+Tue½ -> Fri (s=100, N=28,279, d=78)", 500),
]

for row_idx, (dname, title, win) in enumerate(specs):
    ds = load_reference_dataset(dname)
    X_all = pd.concat([ds.X_train, ds.X_test], ignore_index=True)
    y_all = np.concatenate([ds.y_train, ds.y_test])
    n = len(y_all)
    split = len(ds.y_train)

    # Left: rolling positive class rate across full chronological timeline
    ax = axes[row_idx, 0]
    kernel = np.ones(win) / win
    rate = np.convolve(y_all.astype(float), kernel, mode="valid") * 100
    xs = np.arange(win, n + 1)
    ax.fill_between(xs, rate, color="crimson", alpha=0.25)
    ax.plot(xs, rate, color="crimson", linewidth=1.2)
    ax.axvline(split, color="navy", linestyle="--", linewidth=1.5, label="Warm-Start / Test Split")
    ax.set_title(f"{title}\nRolling Positive-Class Rate (W={win})")
    ax.set_xlabel("Chronological Row Index")
    ax.set_ylabel("Positive Rate (%)")
    ax.set_ylim(-2, 105)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Right: chunk-wise KS statistic vs warm-start train + consecutive L2 shift
    ax2 = axes[row_idx, 1]
    n_chunks = 10
    cs = n // n_chunks
    X_init = ds.X_train
    std = X_all.std().replace(0, 1.0)
    Xz = (X_all - X_all.mean()) / std
    cols_ks = list(X_all.columns[: min(30, X_all.shape[1])])

    ks_means, l2_shifts = [], []
    prev_m = Xz.iloc[:cs].mean().to_numpy()
    for k in range(n_chunks):
        s = k * cs
        e = (k + 1) * cs if k < n_chunks - 1 else n
        Xc = X_all.iloc[s:e]
        ks_vals = [ks_2samp(X_init[c], Xc[c]).statistic for c in cols_ks]
        ks_means.append(float(np.mean(ks_vals)))
        cm = Xz.iloc[s:e].mean().to_numpy()
        l2_shifts.append(float(np.linalg.norm(cm - prev_m)) if k > 0 else 0.0)
        prev_m = cm

    chunks = np.arange(n_chunks)
    ax2.bar(chunks - 0.18, ks_means, width=0.35, color="steelblue", label="Mean KS vs. Train")
    ax2_r = ax2.twinx()
    ax2_r.plot(chunks, l2_shifts, color="darkorange", marker="o", linewidth=1.8, label="L2 Z-Mean Shift (prev)")
    ax2.set_title(f"{title}\nFeature Distribution Drift Across 10 Chronological Chunks")
    ax2.set_xlabel("Sequential 10% Chunk Index")
    ax2.set_ylabel("Mean KS Statistic", color="steelblue")
    ax2_r.set_ylabel("Consecutive L2 Z-Mean Shift", color="darkorange")
    ax2.set_xticks(chunks)
    ax2.grid(True, alpha=0.3)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8)

plt.tight_layout()
plt.savefig(OUT, dpi=150)
plt.close(fig)
print(f"Saved updated 3-dataset drift profile -> {OUT}")
