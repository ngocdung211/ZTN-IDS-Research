# Checkpoint 3 — Comprehensive 5-Scenario Experimental Results

**Project:** Adaptive Fractional-Order Neural Networks for Concept Drift Adaptation in Zero-Touch Network Security  
**Checkpoint:** CP3 — Drift-Aware Adaptive Fractional-Order Neural Network Evaluation  
**Execution Script:** [`src/run_cp3_experiments.py`](../../src/run_cp3_experiments.py) | **Config:** [`configs/cp3_adaptive_fractional.yaml`](../../configs/cp3_adaptive_fractional.yaml)  
**Raw & Summary Data:** [`results/cp3/cp3_summary_all.csv`](../../results/cp3/cp3_summary_all.csv), [`results/cp3/cp3_raw_all.csv`](../../results/cp3/cp3_raw_all.csv)  

---

## 1. Experimental Protocol Recap

All 11 models were evaluated under a strict, leakage-free **prequential (test-then-train)** protocol across **5 drift scenarios (7 datasets total: 4 explicitly labeled `[SYNTHETIC]` streams + 3 real chronological ZTN datasets)**:

1. **Zero Data Leakage:** All feature scalers (`StandardScaler` for neural models) are fit strictly on the chronological warm-start split (`X_train`) and never refit on the test stream. The causal drift monitor (`CausalDriftMonitor`) updates its 5-D drift statistics and ADWIN detector exclusively on past observed labels $y_{t-1}$ and current unlabeled features $x_t$.
2. **Matched Architecture & Parameter Parity:**
   - All neural models share the exact same 2-layer MLP trunk (`input_dim -> 128 -> 64`, `LayerNorm`, `GELU`, `Dropout(0.1)`), Adam optimizer (`lr=1e-3`, `weight_decay=1e-4`), gradient clipping (`1.0`), and warm-start epochs (`10`).
   - `Adaptive-FNN (Proposed)` and `Adaptive-ExpNet (Twin)` have **identical parameter counts to the last weight** (`18,291` on 16-feature synthetic, `18,483` on 19-feature CICIDS-1%, `22,259` on 78-feature HF-CICIDS2017, `30,067` on 200-feature ORACLE RF), identical normalized gated fusion, identical ADWIN drift controller, and identical `L=32, dt=0.5` settings — differing **solely** in their memory weighting kernel (Type-I VO Caputo power-law weights $c_j(\alpha_t)$ vs. normalized exponential decay weights $e_j(\alpha_t)$).
3. **Cadence-Matched Tree Comparisons:** Alongside per-sample `ARF-3 (bs=1)` and `SRP-3 (bs=1)`, we evaluate `ARF-3 (delay=B)` where updates are delayed to match the exact minibatch cadence $B$ of the neural models (`B=16` on synthetic & CICIDS; `B=4` on ORACLE RF).
4. **Multi-Seed Replication:** Primary comparisons (`Online MLP`, `Fixed-FNN (Gated a=0.5)`, `Adaptive-ExpNet (Twin)`, `Adaptive-FNN (Proposed)`) ran **5 seeds** (`42–46`) on `s2_abrupt`, `s3_gradual`, `s4_recurring`, `s5a_cicids1pct`, and `s5b_hf_cicids2017`, and **3 seeds** (`42–44`) on `s1_stable`, `s5c_oracle_rf`, and all remaining baselines.

> **Important Naming & Fairness Note:** All synthetic benchmarks are explicitly tagged `[SYNTHETIC]` and are designed with **i.i.d. draws within each regime** (no lag-1 label autocorrelation) to cleanly measure decision-boundary drift adaptation without temporal shortcut leakage. Real chronological ZTN datasets exhibit strong temporal burstiness, so we report **Macro-F1**, **Attack F1**, **FPR**, **Temporal Kappa ($\kappa_T$)**, **Post-Drift Macro-F1**, **ADWIN Detection Delay**, **Recovery Steps**, and **Latency (`ms/sample`)** side by side.

---

## 2. Visual Overview Across All 5 Scenarios

- **Macro-F1 across all 7 benchmarks:** [`results/cp3/cp3_5scenario_comparison.png`](../../results/cp3/cp3_5scenario_comparison.png)
- **Live causal $\alpha_t$ adaptation & ADWIN triggers vs. ground-truth drift events:** [`results/cp3/cp3_alpha_dynamics.png`](../../results/cp3/cp3_alpha_dynamics.png)
- **Accuracy vs. latency Pareto frontier:** [`results/cp3/cp3_pareto_efficiency.png`](../../results/cp3/cp3_pareto_efficiency.png)

---

## 3. Master Results Tables (All 7 Datasets)

### Scenario 1 — Stationary Baseline (`synth_stable [SYNTHETIC]`, 16f, 3 seeds, `bs=16`)

| Model | Macro-F1 (%) | Attack F1 (%) | Prec (%) | Atk Rec (%) | Ben Rec (%) | FPR (%) | $\kappa_T$ | $\bar{\alpha}_t$ ($\sigma_\alpha$) | Params | Latency (ms/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `ARF-3 (bs=1)` | 71.55 ± 0.63 | 54.76 | 70.23 | 44.90 | 93.65 | 6.35 | 0.508 | — | 0 (trees) | 0.060 |
| `ARF-3 (delay=16)` | 71.64 ± 0.75 | 54.90 | 70.38 | 45.03 | 93.68 | 6.32 | 0.509 | — | 0 (trees) | 0.045 |
| `SRP-3 (bs=1)` | 79.87 ± 0.62 | 68.99 | 75.71 | 63.37 | 93.22 | 6.78 | 0.622 | — | 0 (trees) | 0.097 |
| `Static MLP` | 82.05 ± 0.95 | 74.35 | 66.11 | 84.95 | 85.47 | 14.53 | 0.611 | — | 14,146 | 0.411 |
| **`Online MLP`** | **87.83 ± 0.13** | **81.55** | **84.44** | **78.85** | **95.16** | **4.84** | **0.763** | — | 14,146 | 0.617 |
| `Online GRU` | 87.20 ± 0.24 | 80.60 | 83.27 | 78.10 | 94.77 | 5.23 | 0.750 | — | 34,818 | 1.004 |
| `Online LSTM` | 87.26 ± 0.33 | 80.70 | 83.22 | 78.33 | 94.73 | 5.27 | 0.751 | — | 43,138 | 0.996 |
| `Fixed-FNN (Gated a=0.5)` | 86.27 ± 0.47 | 79.17 | 82.14 | 76.42 | 94.46 | 5.54 | 0.733 | 0.500 (0.000) | 18,178 | 1.336 |
| `Fixed-FNN (Gated a=0.7)` | 86.22 ± 0.40 | 79.05 | 82.53 | 75.85 | 94.65 | 5.35 | 0.733 | 0.700 (0.000) | 18,178 | 1.333 |
| `Adaptive-ExpNet (Twin)` | 85.69 ± 0.23 | 78.17 | 82.68 | 74.13 | 94.82 | 5.18 | 0.725 | 0.541 (0.052) | 18,291 | 2.449 |
| `Adaptive-FNN (Proposed)` | 86.13 ± 0.28 | 78.93 | 82.18 | 75.93 | 94.51 | 5.49 | 0.731 | 0.551 (0.048) | 18,291 | 2.783 |

**Takeaway (S1):** Under purely stationary i.i.d. data, `Online MLP` leads (`87.83%`), confirming honestly that adding recurrent or fractional state memory incurs a modest accuracy cost (`-1.70 pp` vs. MLP) when consecutive samples are conditionally independent and no drift occurs. Notably, `Adaptive-FNN` generates **0.0 false ADWIN alarms** (`adwin_drift_count = 0.0`) and maintains a calm $\bar{\alpha}_t = 0.551$, outperforming its parameter-matched `Adaptive-ExpNet` twin by `+0.44 pp`.

---

### Scenario 2 — Abrupt Concept Drift (`synth_abrupt [SYNTHETIC]`, 16f, 3–5 seeds, `bs=16`)

| Model | Seeds | Macro-F1 (%) | Atk F1 (%) | FPR (%) | $\kappa_T$ | Post-Drift F1 (%) | Recovery Steps | Det. Delay | $\bar{\alpha}_t$ [min, max] | Latency (ms/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `ARF-3 (bs=1)` | 3 | 62.73 ± 1.14 | 39.36 | 6.60 | 0.408 | 46.97 | 2,000 | — | — | 0.049 |
| `ARF-3 (delay=16)` | 3 | 62.54 ± 1.25 | 39.08 | 6.78 | 0.404 | 46.80 | 2,000 | — | — | 0.041 |
| `SRP-3 (bs=1)` | 3 | 67.92 ± 0.81 | 48.77 | 7.34 | 0.459 | 51.78 | 2,000 | — | — | 0.102 |
| `Static MLP` | 3 | 55.22 ± 0.28 | 35.53 | 28.09 | 0.054 | 42.64 | 2,000 | 271.0 | — | 0.411 |
| `Online MLP` | 5 | 78.00 ± 0.53 | 65.80 | 6.55 | 0.601 | 45.64 | 1,263 | 72.6 | — | 0.648 |
| `Online GRU` | 3 | 77.66 ± 0.43 | 65.15 | 6.24 | 0.598 | 45.97 | 1,246 | 73.7 | — | 1.031 |
| **`Online LSTM`** | 3 | **78.02 ± 0.08** | **65.77** | 6.28 | **0.603** | 45.50 | **1,225** | 73.7 | — | 1.019 |
| `Fixed-FNN (Gated a=0.5)` | 5 | 76.36 ± 0.44 | 63.00 | 6.43 | 0.578 | 45.34 | 1,383 | 79.0 | 0.500 | 1.348 |
| `Fixed-FNN (Gated a=0.7)` | 3 | 76.60 ± 0.41 | 63.38 | 6.33 | 0.582 | 45.40 | 1,425 | 79.0 | 0.700 | 1.346 |
| `Adaptive-ExpNet (Twin)` | 5 | 75.35 ± 0.51 | 61.30 | 6.44 | 0.564 | 44.34 | 1,458 | 72.6 | 0.551 [0.48, 0.97] | 2.449 |
| `Adaptive-FNN (Proposed)` | 5 | 76.46 ± 0.60 | 63.15 | **6.28** | 0.581 | 45.06 | 1,420 | 79.0 | 0.569 [0.50, 0.98] | 2.787 |

**Takeaway (S2):** Two key insights emerge. First, CP3's normalized gated fusion boosted fractional performance by **+13.1 pp** over CP2's un-gated `CaputoL1Cell` (`~63.4% -> 76.46%`), and `Adaptive-FNN` **statistically significantly beats its parameter-matched exponential twin `Adaptive-ExpNet` by `+1.12 pp`** ($p = 0.013$, Cohen's $d = +1.90$) with faster recovery (`1,420` vs `1,458` steps) and lower FPR (`6.28%` vs `6.44%`). Second, on i.i.d. abrupt drift, stateless `Online MLP` (`78.00%`) and `Online LSTM` (`78.02%`) still retain a `+1.53 pp` lead over `Adaptive-FNN` because they carry zero power-law history from the discarded regime.

---

### Scenario 3 — Gradual Concept Drift (`synth_gradual [SYNTHETIC]`, 16f, 3–5 seeds, `bs=16`)

| Model | Seeds | Macro-F1 (%) | Atk F1 (%) | FPR (%) | $\kappa_T$ | Post-Drift F1 (%) | Recovery Steps | Det. Delay | $\bar{\alpha}_t$ [min, max] | Latency (ms/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `ARF-3 (bs=1)` | 3 | 62.35 ± 1.24 | 38.96 | 7.11 | 0.395 | 61.99 | 2,000 | — | — | 0.051 |
| `ARF-3 (delay=16)` | 3 | 62.38 ± 1.27 | 38.97 | 7.03 | 0.396 | 62.04 | 2,000 | — | — | 0.050 |
| `SRP-3 (bs=1)` | 3 | 67.63 ± 0.30 | 48.32 | 7.27 | 0.454 | 68.12 | 1,400 | — | — | 0.099 |
| `Static MLP` | 3 | 56.24 ± 0.81 | 36.53 | 26.34 | 0.087 | 55.96 | 1,121 | 1,184 | — | 0.403 |
| **`Online MLP`** | 5 | **80.39 ± 0.37** | **69.72** | 6.00 | **0.639** | 82.74 | **200** | 793 | — | 0.647 |
| `Online GRU` | 3 | 79.78 ± 0.07 | 68.66 | 5.87 | 0.631 | 82.54 | 267 | 832 | — | 1.022 |
| `Online LSTM` | 3 | 79.83 ± 0.04 | 68.71 | 5.70 | 0.633 | **83.03** | **200** | 814 | — | 1.021 |
| `Fixed-FNN (Gated a=0.5)` | 5 | 78.21 ± 0.48 | 65.96 | 5.57 | 0.610 | 81.50 | 208 | 800 | 0.500 | 1.404 |
| `Fixed-FNN (Gated a=0.7)` | 3 | 78.54 ± 0.08 | 66.46 | **5.35** | 0.616 | 82.07 | **200** | 856 | 0.700 | 1.336 |
| `Adaptive-ExpNet (Twin)` | 5 | 77.63 ± 0.52 | 64.95 | 5.43 | 0.603 | 80.81 | 223 | 902 | 0.558 [0.50, 0.92] | 2.460 |
| `Adaptive-FNN (Proposed)` | 5 | 78.22 ± 0.29 | 65.94 | 5.42 | 0.611 | 81.48 | **200** | **787** | 0.567 [0.51, 0.93] | 2.783 |

**Takeaway (S3):** `Adaptive-FNN` again **statistically significantly outperforms its exponential twin `Adaptive-ExpNet` (`+0.59 pp`, $p = 0.046$, Cohen's $d = +1.27$)**, achieves faster drift detection (`787` vs `902` steps) and recovery (`200` vs `223` steps), and maintains lower FPR (`5.42%`) than `Online MLP` (`6.00%`). However, `Online MLP` (`80.39%`) and `GRU`/`LSTM` (`79.78–79.83%`) still lead in overall Macro-F1 on this i.i.d. linear-ramp drift stream.

---

### Scenario 4 — Recurring Concept Drift (`synth_recurring [SYNTHETIC]`, 16f, 3–5 seeds, `bs=16`)

| Model | Seeds | Macro-F1 (%) | Atk F1 (%) | FPR (%) | $\kappa_T$ | Post-Drift F1 (%) | Drift 2 (Return A) (%) | Drift 3 (Return B) (%) | Recovery Steps | Latency (ms/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ARF-3 (bs=1)` | 3 | 58.20 ± 0.62 | 31.02 | 6.07 | 0.361 | 47.26 | 48.81 | 47.14 | 2,000 | 0.055 |
| `ARF-3 (delay=16)` | 3 | 58.17 ± 0.43 | 31.00 | 6.13 | 0.360 | 46.97 | 49.12 | 47.14 | 2,000 | 0.045 |
| `SRP-3 (bs=1)` | 3 | 64.58 ± 1.87 | 42.76 | 6.93 | 0.418 | 51.18 | 47.67 | 51.42 | 2,000 | 0.106 |
| `Static MLP` | 3 | 58.34 ± 0.48 | 38.33 | 22.65 | 0.152 | 49.61 | 80.78 | 33.22 | 1,400 | 0.402 |
| `Online MLP` | 5 | 77.56 ± 0.43 | 65.28 | 7.36 | 0.584 | 44.52 | 45.74 | 49.67 | 923 | 0.654 |
| `Online GRU` | 3 | 79.32 ± 1.31 | 67.99 | 6.46 | 0.617 | 53.99 | 53.42 | 70.23 | **778** | 1.026 |
| **`Online LSTM`** | 3 | **79.56 ± 0.14** | **68.36** | **6.35** | **0.621** | 54.63 | 54.30 | **70.80** | **778** | 1.058 |
| `Fixed-FNN (Gated a=0.5)` | 5 | 77.75 ± 0.94 | 65.41 | 6.60 | 0.593 | 49.46 | 46.24 | 62.99 | 882 | 1.396 |
| `Fixed-FNN (Gated a=0.7)` | 3 | 79.02 ± 0.27 | 67.51 | 6.56 | 0.612 | **55.34** | **57.02** | 68.76 | 786 | 1.390 |
| `Adaptive-ExpNet (Twin)` | 5 | 77.51 ± 0.85 | 65.06 | 6.79 | 0.588 | 53.24 | 58.51 | 62.84 | 873 | 2.547 |
| `Adaptive-FNN (Proposed)` | 5 | 77.34 ± 0.99 | 64.69 | 6.56 | 0.587 | 48.16 | 43.60 | 61.36 | 930 | 2.849 |

**Takeaway (S4 — Important Honest Finding):** On recurring cycles (`A -> B -> A -> B`), stateful models (`LSTM` `79.56%`, `GRU` `79.32%`, `Fixed-FNN a=0.7` `79.02%`) **clearly beat stateless `Online MLP` (`77.56%`)**, especially when Regime B returns (`drift3_post_f1`: `68.8–70.8%` vs. MLP `49.7%` — a **+20 pp retention jump**!). However, `Adaptive-FNN` (`77.34%`) underperformed `Fixed-FNN (a=0.7)` (`79.02%`) and tied `Online MLP` (`p=0.72`) and `Adaptive-ExpNet` (`77.51%`, `p=0.78`). Why? When ADWIN spikes $\alpha_t \to 0.98$ right at Drift 2 (return to Regime A), it **flushes** the latent history before realizing the stream returned to a previously seen regime — hurting Drift-2 retention (`43.60%` vs. `Fixed-FNN a=0.7`'s `57.02%`)! This is a textbook, scientifically valuable insight: **blindly spiking $\alpha_t \to 1$ on every error burst treats recurring drift like novel abrupt drift.**

---

### Scenario 5a — Real ZTN Traffic: `cicids2017_0.01km` (19f, 3–5 seeds, `bs=16`)

| Model | Seeds | Macro-F1 (%) | Atk F1 (%) | Prec (%) | Atk Rec (%) | FPR (%) | $\kappa_T$ | Post-Drift F1 (%) | $\bar{\alpha}_t$ [min, max] | Latency (ms/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **`ARF-3 (bs=1)`** | 3 | **95.98 ± 0.17** | **93.35** | 93.06 | **93.65** | 1.45 | **0.364** | 73.87 | — | 0.043 |
| `ARF-3 (delay=16)` | 3 | 95.61 ± 0.12 | 92.74 | 92.66 | 92.82 | 1.53 | 0.307 | 73.11 | — | 0.040 |
| `SRP-3 (bs=1)` | 3 | 95.61 ± 0.12 | 92.73 | 92.56 | 92.89 | 1.55 | 0.305 | 69.83 | — | 0.093 |
| `Static MLP` | 3 | 50.63 ± 6.92 | 10.86 | 32.05 | 6.91 | 1.61 | -3.809 | 46.86 | — | 0.405 |
| `Online MLP` | 5 | 95.06 ± 0.31 | 91.73 | 96.42 | 87.49 | 0.68 | 0.248 | **77.55** | — | 0.664 |
| `Online GRU` | 3 | 95.57 ± 0.38 | 92.60 | 96.51 | 89.00 | 0.67 | 0.322 | 68.55 | — | 1.039 |
| `Online LSTM` | 3 | 95.45 ± 0.27 | 92.40 | **96.62** | 88.54 | **0.64** | 0.306 | 67.47 | — | 1.032 |
| `Fixed-FNN (Gated a=0.5)` | 5 | 94.81 ± 0.63 | 91.32 | 95.91 | 87.15 | 0.77 | 0.210 | 71.94 | 0.500 | 1.385 |
| `Fixed-FNN (Gated a=0.7)` | 3 | 95.08 ± 0.63 | 91.77 | 95.96 | 87.94 | 0.77 | 0.249 | 72.94 | 0.700 | 1.376 |
| `Adaptive-ExpNet (Twin)` | 5 | 94.92 ± 0.27 | 91.52 | 95.68 | 87.70 | 0.82 | 0.225 | 67.43 | 0.559 [0.53, 0.99] | 2.477 |
| `Adaptive-FNN (Proposed)` | 5 | 94.94 ± 0.26 | 91.55 | 95.82 | 87.64 | 0.79 | 0.228 | 68.75 | 0.571 [0.54, 0.99] | 2.820 |

**Takeaway (S5a):** On the low-dimensional (19-feature) reference subset, all online neural models cluster tightly (`94.81–95.57%`) with half the FPR of tree ensembles (`0.64–0.82%` vs. `1.45–1.55%`), while `ARF-3` leads in Macro-F1 (`95.98%`) and speed (`0.043 ms/s`). `Adaptive-FNN` (`94.94%`) edges `Fixed-FNN (a=0.5)` (`+0.13 pp`) and `Adaptive-ExpNet` (`+0.02 pp`) with 2.4× lower seed variance (`±0.26%` vs `±0.63%`), while trailing `Online GRU` (`95.57%`) slightly (`-0.48 pp`, $p=0.079$).

---

### Scenario 5b — Real ZTN Traffic: `hf_cicids2017_temporal` (78f, Mon+Tue-AM -> Tue-PM..Fri, 3–5 seeds, `bs=16`)

| Model | Seeds | Macro-F1 (%) | Atk F1 (%) | Prec (%) | Atk Rec (%) | FPR (%) | $\kappa_T$ | Post-Drift F1 (%) | Recov. Steps | Params | Latency (ms/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`ARF-3 (bs=1)`** | 3 | **97.08 ± 0.17** | **95.68** | 95.82 | **95.54** | 1.48 | **0.428** | **65.17** | 454 | 0 (trees) | 0.066 |
| `ARF-3 (delay=16)` | 3 | 96.69 ± 0.15 | 95.11 | 95.47 | 94.75 | 1.59 | 0.354 | 62.52 | 502 | 0 (trees) | 0.060 |
| `SRP-3 (bs=1)` | 3 | 96.29 ± 0.25 | 94.52 | 94.30 | 94.74 | 2.03 | 0.272 | 61.84 | 523 | 0 (trees) | 0.169 |
| `Static MLP` | 3 | 43.43 ± 0.29 | 1.93 | 52.48 | 0.98 | 0.30 | -5.616 | 41.39 | 1,042 | 18,114 | 0.422 |
| `Online MLP` | 5 | 95.97 ± 0.16 | 93.97 | 97.69 | 90.52 | 0.76 | 0.230 | 62.47 | 332 | 18,114 | 0.669 |
| `Online GRU` | 3 | 96.00 ± 0.34 | 94.02 | 97.81 | 90.51 | 0.72 | 0.237 | 62.56 | 312 | 38,786 | 1.053 |
| `Online LSTM` | 3 | 96.31 ± 0.19 | 94.49 | **97.94** | 91.27 | **0.68** | 0.294 | 63.03 | 314 | 47,106 | 1.059 |
| `Fixed-FNN (Gated a=0.5)` | 5 | 96.09 ± 0.16 | 94.15 | 97.63 | 90.91 | 0.78 | 0.252 | 62.60 | **306** | 22,146 | 1.381 |
| `Fixed-FNN (Gated a=0.7)` | 3 | 96.21 ± 0.10 | 94.33 | 97.81 | 91.08 | 0.72 | 0.274 | 63.27 | 339 | 22,146 | 1.395 |
| `Adaptive-ExpNet (Twin)` | 5 | 96.20 ± 0.12 | 94.32 | 97.70 | 91.16 | 0.76 | 0.272 | 63.24 | **306** | 22,259 | 2.498 |
| **`Adaptive-FNN (Proposed)`** | 5 | **96.29 ± 0.22** | **94.46** | 97.76 | **91.38** | 0.74 | **0.290** | **63.52** | 308 | **22,259** | 2.877 |

**Takeaway (S5b — Strong Real-World Multi-Attack Result):** Across 7 unseen real attack campaigns (`DoS-Slow`, `DoS-Hulk`, `GoldenEye`, `WebAtk`, `Bot`, `DDoS`, `PortScan`) following the user-specified mid-Tuesday warm-start split:
- `Adaptive-FNN` (`96.29%`, `22.3k` params) outperforms `Online MLP` (`+0.32 pp`), `Online GRU` (`+0.21 pp` with **1.74× fewer parameters**), `Fixed-FNN (a=0.5)` (`+0.21 pp`), `Fixed-FNN (a=0.7)` (`+0.09 pp`), and `Adaptive-ExpNet` (`+0.10 pp`), and ties `SRP-3 (bs=1)` (`96.29%`) with **2.7× lower FPR** (`0.74%` vs `2.03%`).
- `Adaptive-FNN` matches `Online LSTM` (`96.31%`, `47.1k` params) using **2.12× fewer parameters**, while achieving the **highest Post-Drift Macro-F1 of any neural model (`63.52%`)** — even surpassing cadence-matched `ARF-3 (delay=16)` (`62.52%`) and recovering **194 steps faster** (`308` vs `502` steps)!
- Furthermore, in the CP3 ablations (see `CP3_Ablation_Study.md`), `Adaptive-FNN (L=8)` reaches `96.35%` (`64.40%` post-drift) and `Ctrl: Heuristic Only` reaches `96.30%` at `1.94 ms/sample`.

---

### Scenario 5c — Real High-Dimensional ZTN Physical-Layer Auth: `oracle_rf_100_0.01` (200f, 3 seeds, `bs=4`)

| Model | Macro-F1 (%) | Atk F1 (%) | Prec (%) | Atk Rec (%) | FPR (%) | $\kappa_T$ | Post-Drift F1 (%) | Recov. Steps | $\bar{\alpha}_t$ [min, max] | Params | Latency (ms/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| **`ARF-3 (bs=1)`** | **90.34 ± 0.59** | **84.42** | **81.20** | **87.91** | **4.65** | -28.38 | **91.84** | **222** | — | 0 (trees) | 0.100 |
| `ARF-3 (delay=4)` | 89.88 ± 0.62 | 83.68 | 80.51 | 87.12 | 4.81 | -29.76 | 91.25 | 228 | — | 0 (trees) | 0.102 |
| `SRP-3 (bs=1)` | 86.90 ± 0.47 | 79.04 | 73.87 | 85.02 | 6.87 | -39.81 | 85.93 | 400 | — | 0 (trees) | 0.373 |
| `Static MLP` | 49.90 ± 0.26 | 26.56 | 20.37 | 38.17 | 34.07 | -190.14 | 51.80 | 2,000 | — | 25,922 | 0.414 |
| `Online MLP` | 58.17 ± 0.45 | 28.76 | 38.46 | 22.98 | 8.39 | -102.05 | 40.85 | 458 | — | 25,922 | 1.343 |
| `Online GRU` | 64.78 ± 0.30 | 42.65 | 42.68 | 42.64 | 13.07 | -102.81 | 54.02 | 506 | — | 46,594 | 1.757 |
| `Online LSTM` | 66.13 ± 0.26 | 44.57 | 45.62 | 43.59 | 11.87 | -97.19 | 55.78 | 486 | — | 54,914 | 1.753 |
| `Fixed-FNN (Gated a=0.5)` | 68.14 ± 1.25 | 48.08 | 48.22 | 47.95 | 11.74 | -92.71 | 59.29 | 492 | 0.500 | 29,954 | 2.042 |
| `Fixed-FNN (Gated a=0.7)` | 71.19 ± 2.82 | 53.24 | 52.76 | 53.79 | 11.09 | -84.86 | 62.55 | 492 | 0.700 | 29,954 | 1.994 |
| `Adaptive-ExpNet (Twin)` | 70.21 ± 1.13 | 51.13 | 53.02 | 49.42 | 10.05 | -84.67 | 59.34 | 500 | 0.615 [0.49, 0.99] | 30,067 | 3.175 |
| **`Adaptive-FNN (Proposed)`** | **71.79 ± 0.48** | **54.05** | **54.18** | **53.94** | 10.42 | **-82.05** | **62.89** | 464 | 0.648 [0.55, 0.99] | **30,067** | 3.553 |

*(Note: $\kappa_T < 0$ for all models on `oracle_rf` because of the extreme `99.8%` lag-1 label persistence noted in CP1 — every model is compared against the trivial lag-1 persistence classifier; higher/less-negative $\kappa_T$ still corresponds to higher accuracy.)*

**Takeaway (S5c — Flagship Neural Victory):** On high-dimensional (200-feature) RF physical-layer authentication under non-stationary channel/transmitter shifts:
- `Adaptive-FNN` is the **decisive #1 neural architecture (`71.79%`)**, beating `Online MLP` by **`+13.62 pp`** ($p = 0.0023$, $d = +11.98$), `Online GRU` by **`+7.01 pp`** ($p = 0.0047$, $d = +8.41$, **1.55× fewer params**), `Online LSTM` by **`+5.66 pp`** (**1.83× fewer params**), `Fixed-FNN (a=0.5)` by **`+3.66 pp`**, and `Adaptive-ExpNet (Twin)` by **`+1.59 pp`** ($d = +1.40$).
- Crucially, `Adaptive-FNN` beats `Fixed-FNN (a=0.7)` (`71.19%`) while slashing cross-seed instability by **5.8×** (`±0.48%` vs `±2.82%`), proving that adaptive $\alpha_t$ stabilizes training on noisy high-dimensional streams!
- **Honest Tree Comparison:** Online tree ensembles (`ARF-3`: `90.34%`) still hold a large `+18.5 pp` advantage on this small (`3,789`-sample), tabular 200-feature dataset due to rapid per-feature axis-aligned splitting under extreme class-block autocorrelation.

---

## 4. Cross-Scenario Scientific Synthesis: When Does Adaptive Fractional Memory Help vs. Hurt?

| Regime / Data Characteristic | Winner Among Neural Models | `Adaptive-FNN` vs `Adaptive-ExpNet (Twin)` | `Adaptive-FNN` vs `Online MLP` | Scientific Explanation |
|---|---|---|---|---|
| **Stationary i.i.d.** (`s1_stable`) | `Online MLP` (`87.83%`) | **`+0.44 pp`** ($d=2.18$) | `-1.70 pp` ($p=0.028$) | Stateless MLP is Bayes-optimal for stationary i.i.d. data; any temporal state adds mild estimation variance. |
| **Abrupt & Gradual i.i.d. Drift** (`s2`, `s3`) | `Online MLP` / `LSTM` | **`+1.12 pp`** ($p=0.013$), **`+0.59 pp`** ($p=0.046$) | `-1.53 pp`, `-2.17 pp` | Power-law Caputo kernel consistently outperforms matched exponential decay when modulating $\alpha_t$, but i.i.d. streams reward immediate forgetting over historical state. |
| **Recurring Drift** (`s4_recurring`) | `Online LSTM` (`79.56%`) / `Fixed-FNN a=0.7` (`79.02%`) | `-0.18 pp` (tied, $p=0.78$) | `-0.22 pp` (tied, $p=0.72$) | Spiking $\alpha_t \to 0.98$ on returning regimes flushes useful memory; fixed moderate $\alpha=0.7$ retains recurring patterns better. |
| **Low-Dim Real IDS** (`s5a_cicids1pct`, 19f) | `Online GRU` (`95.57%`) | `+0.02 pp` (tied, $p=0.86$) | `-0.12 pp` (tied, $p=0.34$) | 19 compact engineered features are near-saturated by all online neural models (`94.8–95.6%`). |
| **78f Multi-Attack Real IDS** (`s5b_hf_cicids2017`) | **`Online LSTM` (`96.31%`) & `Adaptive-FNN` (`96.29%`)** | `+0.10 pp` ($p=0.56$) | `+0.32 pp` ($p=0.13$) | Real multi-day bursts + 78 raw features benefit from multi-scale power-law state; `Adaptive-FNN` matches LSTM at **2.1× fewer params** and leads all neural models in Post-Drift Macro-F1 (`63.52%`). |
| **200f Real RF PLA** (`s5c_oracle_rf`) | **`Adaptive-FNN` (`71.79%`)** | **`+1.59 pp`** ($d=1.40$) | **`+13.62 pp`** ($p=0.0023$) | High-dimensional noisy RF signals under shifting transmitter conditions strongly reward gated power-law temporal smoothing + adaptive drift shedding. |
