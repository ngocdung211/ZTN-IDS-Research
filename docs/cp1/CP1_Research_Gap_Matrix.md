# CP1 — Research Gap Matrix & Preliminary Novelty Analysis

**Project:** Adaptive Fractional-Order Neural Networks for Concept Drift Adaptation in Zero-Touch Network Security  
**Date:** 2026-11-19

---

## 1. Structured Literature Comparison Matrix

| Paper | Problem | Method | Dataset | Evaluation | Limitations | Potential Gap |
|---|---|---|---|---|---|---|
| **Yang et al. (IEEE TCOM 2025)** *Towards ZTN Cross-Layer Automated Security* (Reference Repo) | Autonomous PLA & CLIDS under concept drift in 6G ZTNs | Tree ensembles (ARF, SRP, HT, HAT, AMF, LB) + ADWIN/EDDM + SelectKBest + SH-CASH AutoML | ORACLE RF (PLA, 1% subset = 3,789 rows); CICIDS2017 (CLIDS, 1% subset = 28,303 rows) | Prequential cumulative Accuracy, wall time | No neural dynamics; accuracy-only metric masks severe imbalance & temporal autocorrelation ($\kappa_T$ absent); public repo has HPO test-stream leakage, model-state reuse in SH-CASH, and dead-code COS/feature-reselection bugs; tree resets lose recurring regime memory | Leakage-free prequential benchmark with Macro-F1 / $\kappa_T$ / recovery delay; neural dynamical memory models for ZTN drift adaptation |
| **Zhang et al. (IEEE INFOCOM 2025)** *SSF: Strategic Selection and Forgetting* | Catastrophic forgetting & drift in continual NIDS | Rehearsal buffer with strategic sample selection (drifted points) + strategic forgetting (stale points) | NSL-KDD, UNSW-NB15 | Continual task accuracy, forgetting, adaptation speed | Explicit sample replay buffer increases storage/privacy risk in ZTN; discrete sample retention rather than continuous dynamical memory | Implicit continuous/fractional state-space memory without storing raw historical traffic flows |
| **Andresini et al. (ACM AISec 2021)** *INSOMNIA* | Concept drift robustness in NIDS with limited labels | Semi-supervised active learning + label estimation + XAI | CICIDS2017, UNSW-NB15 | Time-aware AUT (TESSERACT extension), F1 | Relies on iterative retraining & active query budgets; no continuous-time or variable-order memory architecture | Intrinsic dynamical memory modulation complementing online/delayed-label updates |
| **Han et al. (NDSS 2023)** *OWAD* | Unsupervised normality shift in deep anomaly detection | Distribution-level shift detection + calibrated retraining | Kitsune, SCADA, network traffic | AUC, FPR, labeling cost | Targets zero-positive (normal-only) anomaly detection; full model retraining on shift rather than online state adaptation | Supervised/online multi-regime adaptation under abrupt, gradual, and recurring attack + benign drift |
| **Yang et al. (USENIX Security 2021)** *CADE* | Detecting & explaining individual drifting security samples | Contrastive autoencoder + latent centroid distance | Drebin malware, IDS | Drift detection TPR/FPR, explanation fidelity | Focuses on sample-level drift *detection* and explanation, not an adaptive neural dynamical predictor | Coupling drift indicators directly into a variable-order fractional state-evolution law |
| **Cui, Kang et al. (AAAI 2025)** *NvoFDE* | Capturing evolving memory in continuous-depth neural networks | Variable-order Caputo FDE where $\alpha(h(t))$ depends on hidden features | Static graph benchmarks (node classification), Image classification (Nvo-IC) | Static test accuracy | Strictly **offline/static** representation learning over depth; no online streaming, no concept drift, no drift-indicator control of $\alpha_t$, no cybersecurity/imbalance analysis | Online streaming variable-order FDE where $\alpha_t = g_\phi(z_t)$ responds to causal drift/error signals under non-stationary distributions |
| **Kang et al. (ICLR 2024; AAAI 2025; NeurIPS 2025)** *FROND / Adjoint FDE / FADE* | Long-range memory & oversmoothing in continuous GNNs; scalable FDE training | Constant-order Caputo Neural FDE (`torchfde`), adjoint backpropagation, fractional attention | Static graphs, dynamical systems | Node accuracy, memory/runtime scaling | Constant fractional order (FROND) or attention over static graphs (FADE); not formulated for streaming non-stationary concept drift or ZTN IDS latency | Adapting `torchfde`/Caputo/GL solvers to streaming prequential learning with bounded short-memory/SOE complexity |
| **Coelho et al. (Appl. Math. Model. 2025; Fractal & Fract. 2024)** *Neural FDEs & Order Optimization* | Modeling hereditary dynamical systems with learnable $\alpha$ | Caputo Neural FDE with PECE solver (`FDEint`) and differentiable scalar $\alpha$ | Synthetic/physical ODE/FDE systems, time series | MSE trajectory error, runtime | Offline trajectory fitting with fixed global $\alpha$; no online concept drift or classification under imbalance | Time-varying drift-conditioned $\alpha_t$ for online non-stationary classification |
| **Ajarmah & Iwidat (Scientific Reports 2026)** *CFDNN* | Fast DNN training for cyber-attack detection | Conformable fractional gradient descent ($\alpha \in [1.2, 1.8]$) | NSL-KDD, CIC-IDS2018 | Static accuracy, training epochs/time | **Local operator** ($t^{1-\alpha} f'(t)$) lacking non-local memory (Tarasov 2018); modifies optimizer only; static offline evaluation without concept drift | Genuine **non-local** fractional neural dynamics (Caputo/GL) evaluated under streaming concept drift |
| **Mansuri et al. (2026)** *Adaptive Fractional Optimization for Streaming ML* | Stability–plasticity trade-off in streaming ML under concept drift | Discrete Grünwald–Letnikov fractional **gradient descent** with drift-aware $\alpha_t$ | Streaming ML benchmarks, quadratic loss theory | Recovery time, prequential error | Operates purely in **parameter-update (optimizer) space**; does not model fractional neural hidden-state dynamics, deep architectures, severe IDS class imbalance, recurring-drift retention, or ZTN tree/GRU baselines | **Fractional hidden-state dynamics** vs. fractional optimization; rigorous ablation against non-fractional adaptive memory (GRU / exponential decay) on imbalanced ZTN IDS streams |

---

## 2. Problem Landscape Synthesis

### Problems Already Solved
1. **Offline/static fractional neural modeling:** Constant-order Neural FDEs (FROND, `torchfde`, `FDEint`), adjoint training (Kang et al., AAAI 2025), and static feature-dependent variable-order FDEs (NvoFDE, AAAI 2025) are mathematically and computationally established in PyTorch.
2. **Classical tree-based ZTN streaming security:** Online ensembles (ARF, SRP) with ADWIN/EDDM detectors achieve high streaming accuracy on benchmark cybersecurity streams when labels arrive immediately.
3. **Drift-aware fractional *optimization*:** Mansuri et al. (2026) already introduced drift-aware variable-order GL operators for *weight-space gradient descent* under concept drift.

### Problems Partially Addressed
1. **Stability–plasticity in streaming NIDS:** Replay-based continual learners (SSF, INFOCOM 2025) mitigate catastrophic forgetting but require storing historical samples and explicit buffer-management heuristics.
2. **Evaluation realism in ZTN IDS:** Yang et al. (2025) adopt sequential 10%/90% splits, but public scripts lack temporal-dependence controls ($\kappa_T$), imbalance-robust metrics (Macro-F1, minority recall, FPR), delayed-label analysis, and leakage-free HPO.

### Unresolved Challenges
1. **Power-Law vs. Exponential Memory Under Diverse Drift Types:** It is **unknown** whether non-local power-law memory induced by Caputo/GL fractional hidden-state dynamics actually improves adaptation or knowledge retention over comparable exponential-decay/gated memory (e.g., GRU, adaptive leaky integrator) across stable, abrupt, gradual, recurring, and real network-traffic drift regimes.
2. **Causal Drift-Aware Variable-Order State Dynamics:** Existing variable-order Neural FDEs (NvoFDE) condition $\alpha$ on static hidden depth features rather than causal streaming drift signals (error rate, predictive entropy, ADWIN/Page-Hinkley statistics) in a mathematically consistent Type-I/II/III variable-order framework.
3. **Real-Time Computational Feasibility in ZTN:** Naive fractional history convolution scales as $\mathcal{O}(T)$ per step ($\mathcal{O}(T^2)$ total), which is prohibitive for continuous 24/7 ZTN streams unless bounded via the Short-Memory Principle (window $L$) or Sum-of-Exponentials (SOE) approximation—whose interaction with variable orders $\alpha_t$ and ZTN latency budgets remains empirically uncharacterized.

---

## 3. Risks of Overlapping with Existing Research

| Overlap Risk | Closest Work | Severity | Mitigation Strategy |
|---|---|---|---|
| **Risk 1: Confusion with Fractional Optimization under Drift** | Mansuri et al. (2026) | **High** | Explicitly focus on **fractional neural hidden-state dynamics** (${}^C D_t^\alpha h(t) = f_\theta(h(t), x(t))$), not just GL gradient descent; optionally compare against GL fractional optimization as a baseline in CP3 to isolate state-space vs. optimizer-space effects. |
| **Risk 2: Overlap with Variable-Order Neural FDEs** | Cui et al. (AAAI 2025, NvoFDE) | **Medium–High** | Differentiate clearly: NvoFDE operates across static layer-depth pseudo-time on graphs/images; our formulation operates across **streaming sequential time** with causal drift-conditioned $\alpha_t = g_\phi(z_t)$, bounded online memory ($L$ / SOE), and prequential adaptation under non-stationary security streams. |
| **Risk 3: Confusion with Conformable Fractional IDS** | Ajarmah & Iwidat (2026, CFDNN) | **Medium** | Explicitly demonstrate (via Tarasov 2018) that conformable derivatives are local and memoryless; restrict our work strictly to genuine non-local Caputo / Grünwald–Letnikov operators. |
| **Risk 4: Improvements Caused Merely by Adding Memory/Gating, Not Fractional Calculus** | GRU / LSTM / Adaptive Leaky Integrator | **Critical (Scientific Risk)** | Mandate an **Adaptive Non-Fractional Memory** ablation baseline (matched parameter count, matched memory horizon, matched drift controller) in CP3 to test whether fractional power-law kernels provide any genuine advantage over exponential decay. |

---

## 4. Preliminary Novelty Statement (Grounded in Evidence)

> **Preliminary Research Opportunity (Subject to Experimental Validation):**  
> Prior work has separately established (i) tree-based drift adaptation for Zero-Touch Network security (Yang et al., 2025), (ii) variable-order fractional neural dynamics for static representation learning (Cui et al., 2025), and (iii) drift-aware fractional-order parameter optimization for generic streams (Mansuri et al., 2026). To the best of our review through November 2026, no rigorous empirical and mathematical study has investigated **causal, drift-aware variable-order fractional neural hidden-state dynamics** for **non-stationary Zero-Touch Network intrusion detection**, nor systematically quantified when non-local power-law memory outperforms—or underperforms—conventional online tree ensembles, gated recurrent units, and non-fractional adaptive memory baselines across abrupt, gradual, recurring, and realistic network traffic drift under leakage-free prequential evaluation.

*(Note: This statement explicitly makes **no** premature claim of superior predictive performance. Both positive and negative/trade-off findings from rigorous comparison are scientifically valuable.)*
