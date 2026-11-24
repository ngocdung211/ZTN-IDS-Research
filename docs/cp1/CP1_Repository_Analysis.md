# CP1 — Reference Repository Analysis

**Project:** Adaptive Fractional-Order Neural Networks for Concept Drift Adaptation in Zero-Touch Network Security  
**Reference Repository:** `https://github.com/Western-OC2-Lab/Cross-Layer-Autonomous-Cybersecurity-Framework`  
**Associated Publication:** L. Yang, S. Naser, A. Shami, S. Muhaidat, L. Ong, and M. Debbah, *"Towards Zero Touch Networks: Cross-Layer Automated Security Solutions for 6G Wireless Networks,"* *IEEE Transactions on Communications (TCOM)*, pp. 1–30, 2025. DOI: `10.1109/TCOMM.2025.3547764` (arXiv: `2502.20627`).  
**Date Inspected:** 2026-11-19

---

## 1. Repository Metadata & Artifacts

| Property | Value |
|---|---|
| Local Clone Path | `reference_repo/` |
| Git Commit Hash (HEAD) | `570a3b5` (`Update README.md`) |
| Primary Code Artifacts | `TCOM_AutoML_PLA_Dataset_1.ipynb` (37 cells), `TCOM_AutoML_CLIDS_Dataset_2.ipynb` (38 cells) |
| Included Sample Datasets | `Data/oracle_rf_100_0.01.csv` (3,789 rows × 201 cols, 14 MB), `Data/cicids2017_0.01km.csv` (28,303 rows × 20 cols, 2.5 MB) |
| Included Paper Copy | `Paper_2502.20627v1.pdf` (30 pages) |
| Declared Dependencies | Python 3.6+, `scikit-learn`, `river`, `lightgbm`, `hyperopt`, `imblearn`, `pandas`, `numpy`, `matplotlib`, `seaborn` |
| Neural Network / Fractional Code Present? | **None.** The repository implements strictly tree-based online learners via River and static LightGBM. |

---

## 2. System Architecture & Pipeline Breakdown

Both notebooks implement the same four-stage streaming pipeline inside `adaptive_learning(model, X_train, y_train, X_test, y_test)`:

1. **Chronological Split (`shuffle=False`):** Splits the CSV into 10% initial warm-start (`X_train, y_train`) and 90% streaming evaluation (`X_test, y_test`).
2. **Automated Data Balancing (Intended):** Checks if `minority_count < 0.5 * majority_count` in `y_train`; if so, attempts to run River's `imblearn.ChebyshevOverSampler(regressor=linear_model.LinearRegression())`.
3. **Automated Feature Engineering (AutoFE):** Uses `river.feature_selection.SelectKBest(similarity=stats.PearsonCorr(), k=15)` fitted on `X_train, y_train`.
4. **Online Learning + Dual Drift Detection:**
   - Warm-starts `model.learn_one(xi, yi)` on `X_train`.
   - Loops prequentially over `X_test`: transforms `xi`, calls `y_pred = model.predict_one(xi)`, immediately updates `model.learn_one(xi, yi)`, updates cumulative `metrics.Accuracy()`, and feeds misclassification indicator `y_pred != yi` to both `ADWIN()` and `EDDM()`.
   - Stores `(adwin.drift_detected, eddm.drift_detected)` in a sliding `deque` of length `min(1000, max(20, int(0.1 * len(X_train))))`. When both ADWIN and EDDM have fired at least once within the deque, confirms drift and triggers feature re-selection.
5. **Combined Algorithm Selection & Hyperparameter Optimization (SH-CASH):**
   - Evaluates 7 base online models: `HT`, `LB(n=3)`, `ARF(n=3)`, `SRP(n=3)`, `AMF(n=3)`, `HAT(DDM)` (labeled as EFDT), `HAT(ADWIN)`.
   - Uses `hyperopt` (TPE, 10 trials) to tune `n_models` $\in [2, 10]$ and `drift_detector` $\in \{\text{ADWIN}, \text{EDDM}\}$ for ARF and SRP.
   - Feeds models into `river.model_selection.SuccessiveHalvingClassifier` (`eta=2`, `budget=20000` or `40000`).

---

## 3. Critical Code Audit: Discrepancies, Bugs, and Methodological Flaws

Line-by-line inspection of `TCOM_AutoML_CLIDS_Dataset_2.ipynb` and `TCOM_AutoML_PLA_Dataset_1.ipynb` revealed **six major implementation and methodological issues** that prevent direct reuse of the notebook scripts as a scientifically valid benchmark without remediation:

| # | Location | Issue / Bug | Scientific Consequence | Our Remediation in `src/` |
|---|---|---|---|---|
| **1** | CLIDS Cells 30–31; PLA Cells 29–30 | **Severe HPO Data Leakage:** Hyperopt `objective(params)` runs `adaptive_learning(clf, X_train, y_train, X_test, y_test)` on the **entire test stream** and minimizes `-m[-1]`. Cells 32–36 then evaluate those tuned hyperparameters on the exact same `X_test, y_test`. | Optimistic bias in "Optimized ARF", "Optimized SRP", and "SH-CASH" numbers; violates online zero-lookahead assumption. | Never tune hyperparameters on `X_test`. Evaluate uncontaminated default/documented configs or strictly causal online selection. |
| **2** | CLIDS Cells 28, 34–36; PLA Cells 27, 33–35 | **Trained Model State Reuse (Double-Pass Leakage):** `model_list = [model1, ..., model7]` passes **already-trained** model objects from prior cells (which have already updated on all of `X_test, y_test`!) into `SuccessiveHalvingClassifier` and runs `adaptive_learning` again. | Causes Cell 34 to report `best Accuracy: 100.00%` in rounds 1–2 on data the models already memorized. | Always instantiate fresh, uncontaminated candidate models inside `SuccessiveHalvingClassifier` (`SH-CASH (Clean)`). |
| **3** | CLIDS Cell 18 (L237); PLA Cell 17 (L234) | **Stale Drift Feature Re-Selection Bug:** On confirmed drift at test index `i`, the code resets `selector` and retrains it on the **original `X_train, y_train`** instead of recent post-drift stream samples. | Feature re-selection produces the exact same feature subset from $t=0$; drift adaptation in AutoFE is effectively a no-op. | Maintain a causal sliding buffer of recent `(x, y)` pairs observed prior to step `i`, and refit `SelectKBest` only on that causal post-drift window (`ARF-3 + CausalAutoFE`). |
| **4** | CLIDS Cells 32–33; PLA Cells 31–32 | **Inverted Hyperopt Choice Mapping:** `hp.choice('drift_detector', ['ADWIN', 'EDDM'])` maps `0 -> ADWIN, 1 -> EDDM`, but downstream cells decode `ADWIN() if best['drift_detector'] == 1 else EDDM()`. | Runs the opposite drift detector from what Hyperopt selected. | Eliminated by avoiding leaky Hyperopt decoding and specifying detectors explicitly. |
| **5** | CLIDS Cell 18 (L186–203); PLA Cell 17 (L183–200) | **Dead-Code & Broken Oversampler (`ChebyshevOverSampler`):** `ChebyshevOverSampler` is a *regression* oversampler whose `learn_one` returns `self` (not `(x, y)`), and `DataFrame.append` was removed in pandas 2.0. It never crashed only because initial `y_train` has 44.7% (CICIDS) and 43.7% (ORACLE) positive rates, so `< 0.5 * majority` is `False`. | Balancing module never actually ran on either reference dataset. | Documented transparently; handle class imbalance via class-weighted losses (neural models) and evaluate imbalance-aware metrics (Macro-F1, Attack F1, FPR). |
| **6** | CLIDS Cell 26; PLA Cell 25 | **Mislabeled EFDT Baseline & Accuracy-Only Metric:** `ExtremelyFastDecisionTreeClassifier()` is commented out and replaced with `HoeffdingAdaptiveTreeClassifier(drift_detector=DDM())` while still titled `"EFDT model"`. Only cumulative Accuracy is logged in the notebooks (unlike the paper, which reports Precision, Recall, F1). | Misattributes HAT+DDM results to EFDT; cumulative Accuracy hides class-imbalance failures and temporal autocorrelation. | Run true `ExtremelyFastDecisionTreeClassifier` separately; report Accuracy, Attack P/R/F1, Macro-F1, FPR, Cohen's $\kappa$, Kappa-Temporal ($\kappa_T$), and rolling Macro-F1. |

---

## 4. Paper vs. Public Repository Discrepancies

Comparing `Paper_2502.20627v1.pdf` (Tables IV–VI) against the public repository notebooks:
- **Dataset Scale:** The IEEE TCOM 2025 paper evaluates CLIDS on **141,537 CICIDS2017 records** (Table V, 5% subset with 6 named attack drifts) and achieves ARF Accuracy `99.274%` / F1 `97.818%`, SRP `99.308%` / F1 `97.922%`, SH-CASH `99.450%` / F1 `98.349%`. The public repository provides only a **1% subset** (`28,303` rows for CICIDS2017; `3,789` rows for ORACLE RF) due to GitHub's 25 MB limit, where the notebook's own outputs are lower (`ARF 98.50%`, `SRP 98.51%`, `HT 85.79%` on CICIDS; `ARF 94.20%`, `SRP 91.64%` on ORACLE RF).
- **Exact Paper Reproduction:** Exact numerical reproduction of Tables IV and VI of the paper is **impossible** from the public repository alone because the 141,537-row CICIDS2017 subset and full ORACLE RF processed splits are not included in the repository. However, exact reproduction of the **repository's 1% subset benchmark** (Static LightGBM and all River online learners) IS fully feasible and has been executed in clean, leakage-free Python (`src/run_cp1_baselines.py`).

---

## 5. Reusable Components

| Component from Reference Repo | Reusable? | Usage in Our Framework |
|---|---|---|
| `Data/cicids2017_0.01km.csv` & `Data/oracle_rf_100_0.01.csv` | **Yes** | Initial subset benchmarks for CP1–CP3 (expandable later when larger subsets are supplied). |
| River online learners (`ARF`, `SRP`, `HT`, `HAT`, `EFDT`, `AMF`, `LB`, `SH-CASH`) | **Yes** (re-implemented cleanly) | Strong non-neural streaming baselines in `src/baselines.py`. |
| ADWIN + EDDM dual drift detection concept | **Yes** (re-implemented cleanly) | Candidate drift indicator signals $z_t$ for CP3 adaptive fractional-order control. |
| Notebook `adaptive_learning()` & Hyperopt code | **No** (do not reuse as-is) | Replaced by leakage-free, multi-seed, comprehensive prequential harness in `src/`. |
