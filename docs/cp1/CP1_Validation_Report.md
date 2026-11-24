# CP1 — Research Validation Report

**Project:** Adaptive Fractional-Order Neural Networks for Concept Drift Adaptation in Zero-Touch Network Security  
**Checkpoint:** 1 — Literature Review, Research Gap Identification, and Baseline Reproduction  
**Date:** 2026-11-19

---

## 1. Deliverable Completeness Audit

| # | Required Deliverable | File Path | Status | Verification |
|---|---|---|---|---|
| 1 | `CP1_Literature_Review` | `docs/cp1/CP1_Literature_Review.md` | **COMPLETE** | Covers ZTN security, NIDS concept drift, continual learning, catastrophic forgetting, 5 distinct fractional-ML paradigms (through Nov 2026), and VO-FDE theory. |
| 2 | `CP1_Research_Gap_Matrix` | `docs/cp1/CP1_Research_Gap_Matrix.md` | **COMPLETE** | 10-paper structured matrix, overlap-risk analysis (explicitly including Mansuri 2026, NvoFDE 2025, CFDNN 2026), evidence-grounded novelty statement. |
| 3 | `CP1_Repository_Analysis` | `docs/cp1/CP1_Repository_Analysis.md` | **COMPLETE** | Commit `570a3b5`, paper vs. repo audit, 6 documented bugs/leakage flaws, component reuse plan. |
| 4 | `CP1_Dataset_Assessment` | `docs/cp1/CP1_Dataset_Assessment.md` | **COMPLETE** | Full statistical & drift audit of all **3 datasets** (`cicids2017_0.01km.csv`, `oracle_rf_100_0.01.csv`, and HuggingFace `lacg030175/CICIDS2017` day-based temporal split), duplicates, autocorrelation ($\kappa_T$), synthetic benchmark plan. |
| 5 | `CP1_Baseline_Results` | `docs/cp1/CP1_Baseline_Results.md` | **COMPLETE** | 16 models × **3 datasets** × 3 seeds, leakage-free prequential tables + rolling Macro-F1 & $\kappa_T$ figures. |
| 6 | `CP1_Mathematical_Feasibility` | `docs/cp1/CP1_Mathematical_Feasibility.md` | **COMPLETE** | Caputo L1, GL, Short-Memory, SOE, Type-I/II/III VO operators; Mittag-Leffler convergence, autograd grad check (`<1e-9` rel err), CPU/GPU latency benchmark. |
| 7 | Reproducible Baseline Code & Guide | `src/`, `configs/cp1_baselines.yaml`, `env/`, `docs/cp1/CP1_Implementation_Guide.md` | **COMPLETE** | Executed end-to-end with exit code 0 in `ztn_frac` conda env; intermediate-researcher implementation guide with Mermaid flows & layer tables included. |
| 8 | `CP1_Validation_Report` | `docs/cp1/CP1_Validation_Report.md` | **COMPLETE** | This document. |

---

## 2. Validation Criteria Assessment

| Criterion | Status | Evidence |
|---|---|---|
| Major relevant literature reviewed (through Nov 2026) | **PASS** | Verified IEEE TCOM 2025 (Yang et al.), AAAI 2025 (NvoFDE, Adjoint FDE), NeurIPS 2025 (FADE), ICLR 2024 (FROND), INFOCOM 2025 (SSF), Scientific Reports 2026 (CFDNN), Mansuri et al. (2026), CADE, OWAD, INSOMNIA, Tarasov (2018), Sun et al. (2019), Jiang et al. (2017), Žliobaitė et al. (2015), Engelen et al. (2021). |
| Proposed gap not already directly addressed by prior work | **PASS** | Explicitly distinguishes fractional *hidden-state neural dynamics* under causal streaming concept drift from static VO-FDEs (NvoFDE), local conformable optimizers (CFDNN), and weight-space GL optimization (Mansuri 2026). |
| At least one baseline executed successfully (leakage-free) | **PASS** | 16 baselines executed cleanly across 3 seeds on both reference subsets (`results/cp1/cp1_baseline_summary_all.csv`), reproducing static LightGBM exactly and establishing clean River + PyTorch anchors. |
| Dataset limitations documented transparently | **PASS** | Documented 1% k-means sampling, 10.46% exact duplicates & CICFlowMeter artifacts in CICIDS2017, pure block autocorrelation ($\kappa_T < 0$ for all models on ORACLE RF), lack of timestamps/multiclass attack IDs, and need for controlled synthetic + larger real subsets. |
| Mathematical approach technically feasible | **PASS** | Verified Caputo L1 & GL convergence on exact Mittag-Leffler IVP (empirical orders `0.457, 0.698, 0.929` matching theory `0.5, 0.7, 0.9`), PyTorch autograd relative error `2.99e-10` wrt $\alpha$, and streaming CPU latency `0.040–0.060 ms/step` (well under reference `0.50 ms/sample`). |
| No unsupported performance or novelty claims | **PASS** | Epistemic labels strictly maintained; zero claims that fractional models outperform baselines; high overlap risks and strong `Online MLP (bs=1)` baseline (`97.99%` Macro-F1) openly reported. |

---

## 3. Main Scientific Risks Identified

1. **Strong Online Neural Baseline Bar (`Online MLP bs=1` = `97.99%` Macro-F1 on CICIDS2017):** Under immediate per-sample labels on bursty streams, pure online gradient descent already achieves very high accuracy—meaning fractional memory may show *no gain or slight adaptation lag* on abrupt bursts unless evaluated on **recurring drift (catastrophic forgetting)**, **gradual drift**, and **delayed/mini-batch label regimes** (`bs=16`), where standard online MLPs degrade sharply.
2. **Confounding Fractional Power-Law Memory vs. General Memory/Gating:** Any improvement from a fractional neural state could stem from simply adding recurrence/memory rather than non-local fractional calculus. CP2 must benchmark against capacity-matched GRU/LSTM, and CP3 must include a matched **Adaptive Non-Fractional Memory** (exponential-decay) ablation.
3. **Overlap Proximity with Mansuri et al. (2026) and NvoFDE (AAAI 2025):** Publication defensibility requires clear mathematical differentiation (causal Type-I VO Caputo/GL *hidden-state dynamics* with drift-conditioned $\alpha_t$ and bounded streaming memory) and rigorous empirical characterization of when power-law memory helps vs. hurts.
4. **Subset Scale & Block Autocorrelation:** The 1% CICIDS2017 subset lacks explicit attack-type labels/timestamps and has 10.46% duplicates; ORACLE RF has only 7 test label transitions. Results on the 1% subsets must be treated as initial validation pending larger/richer chronological streams and controlled synthetic benchmarks.

---

## 4. Recommendation

**APPROVE RECOMMENDED** — Proceed to **Checkpoint 2 (Fixed-Order Fractional Neural Network Development)**.

**Rationale:** The research gap is genuine, precisely scoped, and cleanly differentiated from closely related 2025–2026 literature; the mathematical formulation (Caputo L1 / GL with Short-Memory & SOE) is numerically verified and computationally well within ZTN latency budgets; and a clean, leakage-free multi-seed baseline suite is operational and reproducible.
