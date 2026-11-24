# CP1 — Dataset Assessment

**Project:** Adaptive Fractional-Order Neural Networks for Concept Drift Adaptation in Zero-Touch Network Security  
**Date:** 2026-11-19

---

## 1. Datasets Evaluated (3 Chronological Security Benchmarks)

Per researcher instructions, we evaluate **three datasets**: the two public 1% subsets bundled with the reference ZTN repository (`reference_repo/Data/`) plus the full day-based temporal **HuggingFace `lacg030175/CICIDS2017`** dataset (CC-BY-4.0, stored locally in `data/hf_cicids2017_temporal/`, accessed via uniform chronological thinning `stride=100` for fast CP1–CP3 iteration and trivially expandable to `stride=10` or `stride=1` = 2.83M flows).

| Dataset | Security Layer / Task | Working Rows (Full Rows) | Features | Label Columns | Missing / Inf | Duplicate $X$ Rows | Warm-Start Split (`train`) | Streaming Split (`test`) |
|---|---|---:|---:|---|---|---:|---|---|
| `cicids2017_0.01km.csv` | Cross-Layer IDS (CLIDS, 1% km) | 28,303 | 19 flow features | `Labelb` $\in \{0,1\}$ | 0 / 0 | **2,966 (10.48%)** | 2,830 rows (44.66% attack) | 25,473 rows (17.18% attack) |
| `oracle_rf_100_0.01.csv` | Physical-Layer Auth (PLA, 1%) | 3,789 | 200 IQI symbols | `Label` $\in \{0,1\}$ | 0 / 0 | 0 (0.00%) | 378 rows (43.65% rogue) | 3,411 rows (18.59% rogue) |
| **`hf_cicids2017_temporal`** (`stride=100`, mid-Tue cut) | **Cross-Layer IDS (Mon+Tue½ → Fri)** | **28,279** *(2,827,876 full)* | **78 full flow features** | `label` $\in \{0,1\}$ + **`Label` (15 classes)** | **0 / 0** | **3.03%** *(at s=50)* | **7,500 rows** (Mon + Tue-AM, 1.45% attack: `FTP/SSH-Patator`) | **20,779 rows** (Tue-PM → Fri, 26.26% attack: 7 unseen campaigns) |

---

## 2. Temporal Structure, Drift Authenticity, and Class Imbalance Analysis

### A. `cicids2017_0.01km.csv` (Primary CLIDS Dataset)

1. **Chronological Ordering & Construction:**
   - **[Established Fact]** Contains no explicit timestamp column and no multiclass attack-type label column (binarized into `Labelb`: `0 = Benign`, `1 = Attack`).
   - According to Yang et al. (2025, Section VI-B & Table V), CICIDS2017 records are ordered chronologically by attack campaign: initial warm-start contains Benign + Brute-Force, followed by sequential introductions of DoS, Web-Attack, Infiltration, Botnet, Sniffing, and DDoS (`dr = [9900, 12600, 14200, 15800, 18800, 21600]` in the test stream).
   - The suffix `_0.01km` indicates a 1% k-means-based representative sampling of the underlying CICIDS2017 blocks.
2. **Quantitative Evidence of Non-Stationarity (Genuine Distribution Shift):**
   - **Label Prevalence Shift Across Sequential 10% Chunks:**
     - Chunk 0 (`0..2830`, train): 44.7% attack
     - Chunk 1 (`2830..5660`): 58.7% attack (`L2 z-mean shift = 1.921`, mean KS vs train `= 0.448`)
     - Chunks 2–5 (`5660..16980`): **0.0%–0.7% attack** (chunks 3 and 4 are **100.0% benign**!)
     - Chunk 6 (`16980..19810`): 4.4% attack
     - Chunk 7 (`19810..22640`): 22.4% attack
     - Chunk 8 (`22640..25470`): **65.0% attack** (`L2 z-mean shift = 1.789`, mean KS vs train `= 0.304`)
     - Chunk 9 (`25470..28303`): 3.0% attack (`L2 z-mean shift = 2.230`)
   - **Static Model Collapse Confirms Concept Drift:** Static LightGBM trained on the first 10% achieves only **29.60% Attack F1** (18.32% Recall) on the remaining 90%, proving severe distribution shift between the initial regime and subsequent attack campaigns.
3. **Critical Limitations & Data Hygiene Findings:**
   - **Severe Temporal Autocorrelation:** Only **918 label transitions** occur across 25,473 test samples (vs. ~7,246 expected if i.i.d.). Consequently, a trivial **No-Change (Lag-1)** predictor ($\hat{y}_t = y_{t-1}$) achieves **96.40% Accuracy** and **93.67% Macro-F1**! Therefore, any streaming model claiming success on `cicids2017_0.01km.csv` **must** report **Kappa-Temporal ($\kappa_T$)**, **delayed-label sensitivity**, and **Macro-F1**, not raw Accuracy.
   - **CICFlowMeter Artifacts (consistent with Engelen et al., 2021):** Negative values exist in `Flow Duration` (2 rows), `Flow IAT Mean` (2 rows), `Flow IAT Min` (22 rows), and sentinel `-1` values in `Init_Win_bytes_forward` (9,972 rows) and `Init_Win_bytes_backward` (14,306 rows) representing non-TCP flows.
   - **Duplicate Rows (10.46%):** 2,960 exact duplicate rows exist (including 6 feature-identical rows with conflicting labels). We retain them in CP1 for faithful comparison against the reference repository, while flagging deduplication sensitivity for CP4 audit.
   - **No Explicit Recurring-Drift Ground Truth:** Because attack types are merged into binary `Labelb` and campaigns occur largely sequentially, `cicids2017_0.01km.csv` captures **realistic non-stationary traffic with abrupt/gradual attack bursts**, but cannot isolate controlled **recurring drift** or measure exact ground-truth drift-detection delay without auxiliary controlled benchmarks.

### B. `oracle_rf_100_0.01.csv` (Secondary PLA Dataset)

1. **Structure & Drift Type:**
   - Concatenates 16 physical RF devices sequentially (devices #2, #6, #10, #14 labeled `1 = rogue`; remaining 12 devices labeled `0 = legitimate`).
   - Initial 10% (`378` rows) contains Device #1 (`0`) and part of Device #2 (`1`). Three abrupt regime switches occur when rogue devices #6 (rows `1194..1471`), #10 (`2289..2434`), and #14 (`3036..3214`) appear.
2. **Critical Limitation (Extreme Block-Label Autocorrelation):**
   - Contains **only 7 label transitions in the entire 3,411-row test stream** (`100%` pure contiguous class blocks!).
   - A trivial **No-Change (Lag-1)** predictor achieves **99.79% Accuracy** and **99.66% Macro-F1**!
   - Under immediate-label prequential evaluation (`predict` then `learn` at every single sample), **every single model in the reference repository achieves negative Kappa-Temporal ($\kappa_T < 0$)** because an online learner needs tens of samples after each device switch to adapt, whereas a lag-1 predictor adapts in 1 sample.
   - **Implication:** `oracle_rf_100_0.01.csv` is useful as a secondary high-dimensional (`d=200`) stress test, especially under **delayed labels** or **block-interleaved** evaluation, but **must NOT be interpreted as strong evidence of drift adaptation using raw immediate-label accuracy alone**.

### C. `hf_cicids2017_temporal` (`lacg030175/CICIDS2017`, Mon + Mid-Tuesday Warm-Start → Tue-PM..Friday Stream)

1. **Verified Genuine Chronological Ordering & Mid-Tuesday Split (Row `750,000`):**
   - Directly inspecting per-attack row-index quantiles in the raw 2,827,876-row Mon–Fri sequence confirms strict Monday → Friday chronological order without internal shuffling.
   - Because Monday (`rows 0..540,813`) is 100% BENIGN, cutting the warm-start split at the **midpoint of Tuesday (`row 750,000`)** gives a realistic, clean ZTN deployment protocol aligned with Yang et al. (2025, Table V):
     - **Warm-Start (`train`, `rows 0..750,000` → `7,500` rows at `stride=100`, `1.45%` attack):** Monday Benign + Tuesday morning `FTP-Patator` & first half of `SSH-Patator` (ensuring both classes are present before online deployment without discarding Monday's benign baseline).
     - **Online Prequential Stream (`test`, `rows 750,000..2,827,876` → `20,779` rows at `stride=100`, `26.26%` attack):** Second half of Tuesday (`SSH-Patator`) → Wednesday (`DoS slowloris`, `DoS Slowhttptest`, `DoS Hulk`, `DoS GoldenEye`, `Heartbleed`) → Thursday (`Web Attacks`, `Infiltration`) → Friday (`Bot`, `DDoS`, `PortScan`) — **7 major real-world unseen attack campaigns** with exact ground-truth onset indices!
2. **Quantitative Evidence of Genuine Multi-Day Concept Drift:**
   - Both static baselines trained on `Mon + Tue-AM` completely collapse across `Tue-PM → Fri`: Static LightGBM achieves **1.17% Attack F1** and Static MLP achieves **1.48% Attack F1**.
   - Feature KS distance vs. warm-start climbs up to `0.35` with consecutive L2 Z-mean shifts up to `5.0` across Wednesday–Friday.
   - Lower autocorrelation than both the Friday-only split (`97.27%`) and ORACLE RF (`99.79%`): `No-Change (Lag-1)` accuracy is `96.05%` (`820` transitions across `20,779` test flows), allowing strong adaptive models to achieve clearly positive $\kappa_T$.
3. **Remaining Limitations:**
   - Inherits upstream CICFlowMeter feature-extraction quirks (Engelen et al., 2021) and lacks recurring repetitions of earlier attack campaigns (still requires controlled synthetic streams in CP2–CP3 to isolate recurring-drift catastrophic forgetting).
   - Uniform `stride=100` keeps fast CP1–CP3 experimentation practical (`28,279` rows); `hf_stride` in `src/data_utils.py` can be reduced to `10` (`283k` rows) or `1` (`2.83M` rows) in CP4 for large-scale validation.

---

## 3. Label Availability & Streaming Realism Assessment

| Assumption | Reference Repo Setting | Realism for ZTN Security | Planned Treatment Across CP1–CP4 |
|---|---|---|---|
| **Immediate per-sample labels** ($y_t$ available right after $\hat{y}_t$) | Used throughout | Optimistic upper bound (unrealistic for zero-day flows requiring IDS verification/SIEM triage) | Use in CP1 for direct reference reproduction; report $\kappa_T$ alongside all metrics |
| **Delayed / batched labels** ($y_t$ arrives after lag $\Delta$ or mini-batch $B$) | Not evaluated | Much more realistic for ZTN autonomous loops | Evaluate mini-batch / delayed-update protocols in CP2–CP3 |
| **Controlled Synthetic Drift Benchmarks** | Not used | Essential for isolating **Abrupt, Gradual, Recurring, and Stable** regimes with exact known drift timestamps $t^*$ | Clearly separated and labeled as **[Synthetic Controlled Benchmark]** in CP2–CP3 alongside real traffic (`cicids2017_0.01km.csv` + future expanded dataset) |

---

## 4. Dataset Strategy Going Forward

1. **Primary Real-World Streaming Benchmarks (3 Chronological Datasets):**
   - `hf_cicids2017_temporal` (`stride=100`, 28,280 rows × 78 features; expandable to 2.83M rows): richest zero-day day-based temporal split with named `Bot` / `DDoS` / `PortScan` drift timestamps.
   - `cicids2017_0.01km.csv` (28,303 rows × 19 features): direct anchor to the reference IEEE TCOM 2025 CLIDS repository.
   - `oracle_rf_100_0.01.csv` (3,789 rows × 200 features): secondary high-dimensional PLA stress test (always reported with $\kappa_T$ and block-autocorrelation caveats).
2. **Controlled Synthetic Drift Suite (CP2–CP3, Explicitly Labeled Synthetic):** Four clean streaming generators with exact drift points $t^*$ and known regime IDs—(S1) Stationary, (S2) Abrupt Drift, (S3) Gradual Drift, (S4) Recurring Drift (Regime A $\to$ B $\to$ A $\to$ B)—to rigorously isolate stability–plasticity, drift-detection delay, recovery time, and catastrophic forgetting / backward transfer without dataset confounding.
