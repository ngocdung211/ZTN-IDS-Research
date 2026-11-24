# CP1 — Baseline Reproduction Results

**Project:** Adaptive Fractional-Order Neural Networks for Concept Drift Adaptation in Zero-Touch Network Security  
**Date:** 2026-11-19  
**Execution Script:** `src/run_cp1_baselines.py`  
**Config:** `configs/cp1_baselines.yaml`  
**Raw Data Artifacts:** `results/cp1/cp1_baseline_summary_all.csv`, `results/cp1/raw_runs_cicids2017_0.01km.csv`, `results/cp1/raw_runs_oracle_rf_100_0.01.csv`, `results/cp1/raw_runs_hf_cicids2017_temporal.csv`  
**Figures:** `results/cp1/cp1_cicids2017_0.01km_prequential.png`, `results/cp1/cp1_oracle_rf_100_0.01_prequential.png`, `results/cp1/cp1_hf_cicids2017_temporal_prequential.png`, `results/cp1/cp1_dataset_drift_profile.png`

---

## 1. Experimental Protocol & Leakage Controls

- **Environment:** WSL2 Ubuntu 24.04 (`Linux 6.18.58`), Conda env `ztn_frac`, Python `3.11.16`, `torch 2.14.0+cu132` (RTX 3060 12 GB available; single-sample streaming executed on CPU to avoid CUDA kernel launch overhead, verified in `CP1_Mathematical_Feasibility.md`), `river 0.27.0`, `scikit-learn 1.9.1`, `lightgbm 4.7.0`.
- **Temporal Split:** Strictly chronological 10% warm-start / 90% prequential test stream (`shuffle=False`), matching the reference repository (`2,830 / 25,473` for CICIDS2017; `378 / 3,411` for ORACLE RF).
- **Prequential Protocol (Test-Then-Train):** For every incoming test flow $x_t$, preprocessing (`CausalOnlineScaler` Welford statistics or `SelectKBest` state) transforms $x_t$ using **only past data** ($< t$), the model outputs $\hat{y}_t$, metrics are logged against $y_t$, and only then is the model updated with $(x_t, y_t)$.
- **Label-Availability Assumption:** Immediate per-sample labels (for direct apples-to-apples comparison with Yang et al., 2025). Mini-batch update delay (`Online MLP bs=16`) is also included to test sensitivity to update cadence.
- **Seeds:** 3 random seeds (`42, 43, 44`) for all stochastic models; deterministic baselines (`Majority-Class`, `No-Change`, `HT`, `EFDT`) evaluated once.
- **Remediation of Reference Repo Flaws:** Eliminated test-stream Hyperopt HPO leakage, eliminated model-state reuse inside `SH-CASH`, fixed drift-triggered AutoFE to refit on a causal 500-sample recent buffer (`ARF-3 + CausalAutoFE`), evaluated true `EFDT` (`max_depth=15, min_samples_reevaluate=200`) separately from `HAT-DDM`, and added `Macro-F1`, `Attack F1`, `FPR`, `Cohen's Kappa`, `Kappa-Temporal (κ_T)`, and `Rolling Macro-F1`.

---

## 2. Dataset 1: CICIDS2017 (1% CLIDS Subset, `cicids2017_0.01km.csv`, $N_{\text{test}}=25{,}473$)

| Model | Accuracy (%) | Attack Prec (%) | Attack Rec (%) | Attack F1 (%) | **Macro-F1 (%)** | FPR (%) | **$\kappa_T$ (vs Lag-1)** | Mean Rolling Macro-F1 (%) | Latency (ms/sample) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Majority-Class (All Benign) | 82.82 | 0.00 | 0.00 | 0.00 | 45.30 | 0.00 | -3.768 | 63.54 | 0.000 |
| **No-Change (Lag-1)** *(diagnostic)* | 96.40 | 89.51 | 89.51 | 89.51 | 93.67 | 2.18 | **0.000** | 77.05 | 0.000 |
| Static LightGBM | 85.02 ± 0.00 | 76.97 ± 0.00 | 18.32 ± 0.00 | 29.60 ± 0.00 | 60.61 ± 0.00 | 1.14 | -3.156 | 52.23 | 0.001 |
| Static MLP (PyTorch) | 84.22 ± 0.42 | 63.86 ± 4.96 | 19.26 ± 0.11 | 29.56 ± 0.54 | 60.34 ± 0.40 | 2.30 | -3.379 | 49.56 | 0.208 |
| HT (River) | 90.54 | 76.14 | 65.46 | 70.39 | 82.38 | 4.26 | -1.625 | 66.80 | 0.003 |
| HAT-DDM (River) | 87.35 ± 6.51 | 62.82 ± 18.72 | 46.79 ± 31.33 | 51.92 ± 27.13 | 72.31 ± 15.40 | 4.23 | -2.510 | 66.49 | 0.041 |
| AMF-3 (River) | 87.41 ± 0.03 | 71.20 ± 0.07 | 44.88 ± 0.21 | 55.05 ± 0.17 | 73.87 ± 0.10 | 3.77 | -2.494 | 63.80 | 0.038 |
| EFDT (River, bounded) | 91.87 | 72.26 | 85.47 | 78.31 | 86.65 | 6.81 | -1.257 | 63.17 | 0.120 |
| HAT (River, ADWIN) | 93.50 ± 4.30 | 78.52 ± 14.12 | 91.69 ± 0.22 | 83.88 ± 8.81 | 89.90 ± 5.81 | 6.13 | -0.805 | 70.34 | 0.094 |
| LB-3 (River) | 96.95 ± 0.52 | 94.49 ± 0.30 | 87.38 ± 3.47 | 90.75 ± 1.73 | 94.47 ± 1.02 | 1.06 | +0.155 | 77.47 | 0.040 |
| SRP-3 (River) | 97.50 ± 0.07 | 92.56 ± 0.29 | 92.89 ± 0.13 | 92.73 ± 0.20 | 95.61 ± 0.12 | 1.55 | +0.305 | 73.94 | 0.057 |
| ARF-3 + CausalAutoFE | 97.50 ± 0.17 | 92.52 ± 0.48 | 92.96 ± 0.77 | 92.74 ± 0.52 | 95.61 ± 0.31 | 1.56 | +0.306 | 75.55 | 0.059 |
| ARF-3 (River) | 97.71 ± 0.11 | 93.06 ± 0.80 | 93.65 ± 0.27 | 93.35 ± 0.28 | 95.98 ± 0.17 | 1.45 | +0.364 | 77.76 | **0.029** |
| **SH-CASH (Clean, River)** | 97.88 ± 0.06 | 93.98 ± 0.42 | 93.69 ± 0.21 | 93.83 ± 0.17 | 96.28 ± 0.10 | 1.25 | +0.412 | 78.74 | 0.109 |
| Online MLP (`bs=16`, PyTorch) | 97.49 ± 0.05 | 96.28 ± 0.08 | 88.83 ± 0.23 | 92.40 ± 0.16 | 95.45 ± 0.09 | 0.71 | +0.304 | 80.36 | 0.323 |
| **Online MLP (`bs=1`, PyTorch)** | **98.86 ± 0.04** | **97.48 ± 0.02** | **95.86 ± 0.21** | **96.66 ± 0.11** | **97.99 ± 0.07** | **0.52** | **+0.684** | **86.00** | 1.623 |

---

## 3. Dataset 2: ORACLE RF Fingerprinting (1% PLA Subset, `oracle_rf_100_0.01.csv`, $N_{\text{test}}=3{,}411$)

| Model | Accuracy (%) | Rogue Prec (%) | Rogue Rec (%) | Rogue F1 (%) | **Macro-F1 (%)** | FPR (%) | **$\kappa_T$ (vs Lag-1)** | Mean Rolling Macro-F1 (%) | Latency (ms/sample) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Majority-Class (All Legit) | 81.41 | 0.00 | 0.00 | 0.00 | 44.88 | 0.00 | -89.571 | 73.43 | 0.000 |
| **No-Change (Lag-1)** *(diagnostic)* | **99.79** | **99.37** | **99.53** | **99.45** | **99.66** | **0.14** | **0.000** | **99.52** | 0.000 |
| Static LightGBM | 54.82 ± 0.00 | 20.65 ± 0.00 | 50.32 ± 0.00 | 29.28 ± 0.00 | 48.04 ± 0.00 | 44.15 | -219.143 | 40.58 | 0.002 |
| Static MLP (PyTorch) | 56.64 ± 0.82 | 19.38 ± 0.70 | 42.17 ± 1.10 | 26.56 ± 0.87 | 47.90 ± 0.77 | 40.06 | -210.286 | 40.59 | 0.223 |
| HT (River) | 80.53 | 21.15 | 1.74 | 3.21 | 46.19 | 1.48 | -93.857 | 69.39 | 0.018 |
| EFDT (River, bounded) | 80.53 | 21.15 | 1.74 | 3.21 | 46.19 | 1.48 | -93.857 | 69.39 | 0.256 |
| AMF-3 (River) | 78.41 ± 0.26 | 33.11 ± 1.85 | 15.88 ± 1.22 | 21.46 ± 1.51 | 54.47 ± 0.82 | 7.31 | -104.190 | 63.83 | 0.796 |
| HAT (River, ADWIN) | 80.66 ± 0.30 | 46.06 ± 1.52 | 23.55 ± 0.75 | 31.16 ± 0.95 | 59.96 ± 0.55 | 6.30 | -93.238 | 69.12 | 0.364 |
| HAT-DDM (River) | 80.59 ± 0.49 | 46.29 ± 2.03 | 26.71 ± 0.20 | 33.85 ± 0.39 | 61.24 ± 0.36 | 7.11 | -93.571 | 68.70 | 0.337 |
| LB-3 (River) | 82.58 ± 0.65 | 52.93 ± 1.69 | 58.99 ± 3.86 | 55.68 ± 1.34 | 72.42 ± 0.68 | 12.04 | -83.905 | 60.84 | 0.262 |
| SRP-3 (River) | 91.63 ± 0.21 | 73.87 ± 0.24 | 85.02 ± 2.11 | 79.04 ± 0.83 | 86.90 ± 0.47 | 6.87 | -39.810 | 82.89 | 0.256 |
| SH-CASH (Clean, River) | 93.43 ± 1.00 | 78.92 ± 3.22 | 88.43 ± 1.51 | 83.38 ± 2.25 | 89.65 ± 1.44 | 5.43 | -31.000 | 86.91 | 0.804 |
| ARF-3 (River) | 93.97 ± 0.34 | 81.20 ± 0.70 | 87.91 ± 1.55 | 84.42 ± 0.96 | 90.34 ± 0.59 | 4.65 | -28.381 | 88.30 | **0.069** |
| **ARF-3 + CausalAutoFE** | **94.09 ± 0.32** | **81.68 ± 0.41** | **87.91 ± 1.55** | **84.67 ± 0.93** | **90.51 ± 0.56** | **4.50** | -27.810 | **88.51** | 0.481 |
| Online MLP (`bs=1`, PyTorch) | 91.77 ± 0.22 | 76.42 ± 0.39 | 80.60 ± 0.93 | 78.45 ± 0.64 | 86.68 ± 0.38 | 5.68 | -39.095 | 84.59 | 1.632 |
| Online MLP (`bs=16`, PyTorch) | 78.68 ± 0.28 | 8.32 ± 2.77 | 1.47 ± 0.52 | 2.50 ± 0.88 | 45.26 ± 0.48 | 3.70 | -102.905 | 66.04 | 0.335 |

---

## 4. Dataset 3: HuggingFace `lacg030175/CICIDS2017` Mid-Tuesday Split (`stride=100`, 78 features, $N_{\text{train}}=7{,}500$ Mon + Tue-AM, $N_{\text{test}}=20{,}779$ Tue-PM → Friday)

| Model | Accuracy (%) | Attack Prec (%) | Attack Rec (%) | Attack F1 (%) | **Macro-F1 (%)** | FPR (%) | **$\kappa_T$ (vs Lag-1)** | Mean Rolling Macro-F1 (%) | Latency (ms/sample) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Majority-Class (All Benign) | 73.86 | 0.00 | 0.00 | 0.00 | 42.48 | 0.00 | -5.624 | 52.20 | 0.000 |
| **No-Change (Lag-1)** *(diagnostic)* | 96.05 | 92.45 | 92.45 | 92.45 | 94.89 | 2.67 | **0.000** | 74.42 | 0.000 |
| Static LightGBM | 73.99 ± 0.00 | 88.89 ± 0.00 | 0.59 ± 0.00 | **1.17 ± 0.00** | 43.10 ± 0.00 | 0.03 | -5.590 | 55.23 | 0.001 |
| Static MLP (PyTorch) | 73.94 ± 0.03 | 63.05 ± 4.62 | 0.75 ± 0.09 | **1.48 ± 0.17** | 43.23 ± 0.09 | 0.16 | -5.604 | 47.63 | 0.429 |
| HT (River) | 73.86 | 0.00 | 0.00 | 0.00 | 42.48 | 0.00 | -5.624 | 52.20 | 0.008 |
| EFDT (River, bounded) | 73.86 | 0.00 | 0.00 | 0.00 | 42.48 | 0.00 | -5.624 | 52.20 | 0.010 |
| AMF-3 (River) | 83.10 ± 0.02 | 97.99 ± 0.30 | 36.11 ± 0.04 | 52.78 ± 0.00 | 71.24 ± 0.01 | 0.26 | -3.281 | 61.19 | 0.104 |
| LB-3 (River) | 93.34 ± 5.83 | 94.60 ± 1.36 | 78.88 ± 23.15 | 84.05 ± 15.71 | 89.91 ± 9.63 | 1.54 | -0.687 | 74.14 | 0.116 |
| HAT (River, ADWIN) | 94.73 ± 1.33 | 86.93 ± 3.92 | 94.24 ± 1.04 | 90.39 ± 2.19 | 93.38 ± 1.57 | 5.10 | -0.335 | 68.33 | 0.362 |
| SH-CASH (Clean, River) | 95.10 ± 1.66 | 87.72 ± 4.66 | 94.81 ± 0.82 | 91.08 ± 2.82 | 93.85 ± 2.00 | 4.79 | -0.241 | 72.23 | 0.463 |
| HAT-DDM (River) | 96.76 ± 0.59 | 93.33 ± 1.97 | 94.39 ± 0.50 | 93.84 ± 1.06 | 95.82 ± 0.74 | 2.40 | +0.178 | 78.24 | 0.406 |
| ARF-3 + CausalAutoFE | 96.76 ± 0.32 | 93.23 ± 0.60 | 94.48 ± 0.61 | 93.85 ± 0.60 | 95.83 ± 0.41 | 2.43 | +0.180 | 74.57 | 0.190 |
| SRP-3 (River) | 97.13 ± 0.20 | 94.30 ± 0.69 | 94.74 ± 0.44 | 94.52 ± 0.37 | 96.29 ± 0.25 | 2.03 | +0.272 | 76.32 | 0.166 |
| Online MLP (`bs=16`, PyTorch) | 97.16 ± 0.11 | 97.65 ± 0.19 | 91.34 ± 0.31 | 94.39 ± 0.22 | 96.24 ± 0.15 | 0.78 | +0.280 | 84.53 | 0.652 |
| ARF-3 (River) | 97.74 ± 0.13 | 95.82 ± 0.50 | 95.54 ± 0.08 | 95.68 ± 0.24 | 97.08 ± 0.17 | 1.48 | +0.428 | 77.46 | **0.066** |
| **Online MLP (`bs=1`, PyTorch)** | **98.99 ± 0.02** | **98.44 ± 0.07** | **97.67 ± 0.03** | **98.06 ± 0.04** | **98.69 ± 0.03** | **0.55** | **+0.743** | **87.90** | 3.429 |

---

## 5. Key Analytical Observations

1. **Faithful Baseline Reproduction Verified:**
   - Static LightGBM reproduces the reference notebooks identically on both reference datasets (`85.02%` Acc / `29.60%` Attack F1 on CICIDS2017-1%; `54.82%` Acc / `29.28%` Rogue F1 on ORACLE RF).
   - On the 3rd dataset (`hf_cicids2017_temporal`, 78 features, warm-started on **Mon + First Half of Tuesday** and streamed across **Tue-PM → Fri**), both static baselines collapse completely (`Static LightGBM` = `1.17%` Attack F1; `Static MLP` = `1.48%` Attack F1), confirming multi-day zero-day concept drift across 7 unseen attack campaigns (`DoS slowloris/Slowhttptest/Hulk/GoldenEye`, `Web Attacks`, `Infiltration`, `Bot`, `DDoS`, `PortScan`).
2. **Fair Online Selection & Strong Multi-Model $\kappa_T > 0$ Benchmark:**
   - Warm-starting candidate models on `Mon + Tue-AM` before starting online Successive Halving (`SH-CASH`) prevents premature Monday benign-only collapse (`SH-CASH` recovers to `93.85%` Macro-F1 / `91.08%` Attack F1, though still trailing `ARF-3`'s `97.08%` Macro-F1 because irreversible early halving can still prune strong ensembles on Tue-PM before Wed–Fri drifts).
   - Six adaptive baselines cleanly beat `No-Change (Lag-1)` ($\kappa_T > 0$): `HAT-DDM` (`+0.178`), `ARF-3 + CausalAutoFE` (`+0.180`), `SRP-3` (`+0.272`), `Online MLP (bs=16)` (`+0.280`), `ARF-3` (`+0.428`), and `Online MLP (bs=1)` (`+0.743`).
3. **Clear Accuracy–Latency Gap That Motivates CP2–CP3:**
   - `Online MLP (bs=1)` achieves the strongest detection (`98.69%` Macro-F1, `0.55%` FPR, `+0.743` $\kappa_T$) but costs **`3.429 ms/sample`** (52× slower than `ARF-3`'s `0.066 ms/sample` and 6.9× above the `0.50 ms/sample` ZTN target).
   - Mini-batching to `bs=16` cuts latency by 5.3× (`0.652 ms/sample`), but loses `-2.45%` Macro-F1 (`-6.33%` Attack Recall) on HF-CICIDS and collapses (`2.50%` F1) on ORACLE RF.
4. **Memory Footprint:** Parameter counts for `SimpleMLP` (`hidden=64`) are compact (`5,826` params on CICIDS-1%, `9,602` on HF-CICIDS-78f, `17,410` on ORACLE-200f). Process RSS is `~0.87–1.24 GB` on the 1% CSVs and `~2.7–3.0 GB` when loading the 2.83M-row raw Parquet table before stride thinning.
