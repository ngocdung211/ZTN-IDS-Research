# CP1 — Literature Review

**Project:** Adaptive Fractional-Order Neural Networks for Concept Drift Adaptation in Zero-Touch Network Security  
**Checkpoint:** 1 (Literature Review, Research Gap Identification, and Baseline Reproduction)  
**Date:** 2026-11-19  
**Epistemic Labeling Convention:** Throughout this review, claims are separated into **[Established Fact]** (verified in peer-reviewed or primary sources), **[Critical Distinction]** (mathematical or methodological clarification), and **[Open Question / Hypothesis]** (to be tested experimentally).

---

## 1. Zero-Touch Network (ZTN) Security and Autonomous Intrusion Detection

**[Established Fact]** Zero-Touch Networks (ZTNs), standardized under ETSI ZSM and widely studied for 5G/6G wireless networks, aim to automate the full lifecycle of network management and security—data collection, preprocessing, model selection, deployment, monitoring, and adaptation—with minimal human intervention.

The reference framework for this project is:
- **Yang, L., Naser, S., Shami, A., Muhaidat, S., Ong, L., & Debbah, M. (2025).** *"Towards Zero Touch Networks: Cross-Layer Automated Security Solutions for 6G Wireless Networks."* *IEEE Transactions on Communications (TCOM)*, pp. 1–30. DOI: `10.1109/TCOMM.2025.3547764` (arXiv: `2502.20627`).
  - **Scope:** Addresses Physical-Layer Authentication (PLA, evaluated on ORACLE RF fingerprinting) and Cross-Layer Intrusion Detection Systems (CLIDS, evaluated on CICIDS2017).
  - **Methodology:** Combines automated data balancing (Chebyshev Over-Sampling), drift-triggered dynamic feature selection (Pearson Correlation Select-K-Best), dual drift detection (ADWIN for abrupt drift + EDDM for gradual drift), online tree/ensemble learners (Hoeffding Tree, HAT, EFDT, AMF, Leveraging Bagging, Adaptive Random Forest [ARF], Streaming Random Patches [SRP]), and Successive Halving-based Combined Algorithm Selection and Hyperparameter Optimization (SH-CASH).
  - **Key Characteristic:** Relies exclusively on **tree-based streaming ensembles** and reactive detector-triggered resets/re-selections. It does not investigate deep neural architectures, continuous-time or fractional-order dynamical memory, or knowledge retention across recurring regimes.

---

## 2. Network Intrusion Detection Under Concept Drift

**[Established Fact]** Network traffic is inherently non-stationary: benign user behavior evolves (normality shift), new services appear, and adversaries continuously mutate attack payloads, rates, and protocols. Formally, concept drift occurs when the joint distribution $P_t(X, Y)$ changes over time $t$ (Gama et al., 2014):
- **Virtual drift (covariate shift):** $P_t(X)$ changes while $P_t(Y \mid X)$ remains unchanged.
- **Real concept drift:** $P_t(Y \mid X)$ changes, invalidating existing decision boundaries.
- **Temporal drift patterns:** *Abrupt* (sudden regime switch), *gradual* (probabilistic transition between concepts), *incremental* (continuous smooth shift), and *recurring* (reappearance of previously seen benign or malicious regimes).

### Classical Stream-Learning & Drift-Adaptive Benchmarks
- **Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., & Bouchachia, A. (2014).** *"A Survey on Concept Drift Adaptation."* *ACM Computing Surveys*, 46(4), 1–37. Establishes taxonomy of drift types, prequential (test-then-train) evaluation, and detector-based vs. implicit adaptation.
- **Bifet, A., & Gavaldà, R. (2007).** *ADWIN (Adaptive Windowing)*, SDM 2007. Maintains variable-length windows and triggers drift when sub-window means differ beyond Hoeffding-type bounds.
- **Baena-García, M., et al. (2006).** *EDDM (Early Drift Detection Method)*. Tracks distance between classification errors to improve sensitivity to gradual drift.
- **Gomes, H. M., et al. (2017).** *"Adaptive Random Forests for Evolving Data Stream Classification."* *Machine Learning*, 106, 1469–1495. Combines online bagging, random feature subspaces, and per-tree warning/drift detectors (ADWIN) that train background replacement trees.
- **Gomes, H. M., Read, J., & Bifet, A. (2019).** *"Streaming Random Patches for Evolving Data Stream Classification."* *IEEE ICDM 2019*. Combines random subspaces and online bagging with drift-triggered background learners; often the strongest classical tabular streaming baseline.

### Security-Specific Drift & Continual Learning Frameworks (2021–2026)
- **Yang, L., Guo, W., Hao, Q., Ciptadi, A., Ahmadzadeh, A., Xing, X., & Wang, G. (2021).** *"CADE: Detecting and Explaining Concept Drift Samples for Security Applications."* *USENIX Security 2021*. Uses contrastive autoencoders to detect individual drifting security samples via latent-space distance and provides distance-based explanations.
- **Andresini, G., Pendlebury, F., Pierazzi, F., Loglisci, C., Ceci, M., & Cavallaro, L. (2021).** *"INSOMNIA: Towards Concept-Drift Robustness in Network Intrusion Detection."* *ACM AISec 2021*, pp. 111–122. DOI: `10.1145/3474369.3486864`. Combines active learning, label estimation, and XAI with time-aware evaluation (TESSERACT extension) to mitigate drift under limited labeling budgets.
- **Han, D., et al. (2023).** *"Anomaly Detection in the Open World: Normality Shift Detection, Explanation, and Adaptation (OWAD)."* *NDSS 2023*. Addresses unsupervised normality shift for zero-positive deep anomaly detectors via distribution-level shift detection and calibrated retraining.
- **Zhang, X., Zhao, R., Jiang, Z.-H., Chen, H., Ding, Y.-L., Ngai, E. C. H., & Yang, S.-H. (2025).** *"Continual Learning with Strategic Selection and Forgetting (SSF) for Network Intrusion Detection."* *IEEE INFOCOM 2025*. Rehearsal-based continual learning NIDS pairing strategic sample selection (prioritizing drifted samples) with strategic forgetting (purging obsolete buffer entries), evaluated on NSL-KDD and UNSW-NB15.

### Critical Methodological Pitfalls in Streaming NIDS Evaluation
- **Žliobaitė, I., Bifet, A., Read, J., Pfahringer, B., & Holmes, G. (2015).** *"Evaluation methods and decision theory for classification of streaming data with temporal dependence."* *Machine Learning*, 98(3), 455–482. Demonstrates that in temporally autocorrelated streams, standard accuracy and Cohen's Kappa can severely mislead because a trivial **No-Change (Persistent / Lag-1)** predictor ($\hat{y}_t = y_{t-1}$) achieves deceptively high accuracy. Introduces **Kappa-Temporal ($\kappa_T$ / $\kappa^+$)** to benchmark online learners against the No-Change baseline.
- **Engelen, G., Rimmer, V., & Joosen, W. (2021).** *"Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study."* *IEEE Security and Privacy Workshops (SPW) 2021*. Identifies significant flow-construction and ground-truth labeling bugs in raw CICFlowMeter outputs of CICIDS2017, as well as leakage pitfalls under random splitting.

---

## 3. Online Learning, Continual Learning, and Catastrophic Forgetting

**[Established Fact]** Neural networks updated online via gradient descent suffer from the **stability–plasticity dilemma**:
1. **Catastrophic forgetting (excessive plasticity):** Adapting weights rapidly to a new concept overwrites decision boundaries for previous concepts, causing severe regression if an earlier attack or benign traffic profile recurs (recurring drift).
2. **Adaptation inertia (excessive stability):** Strong regularization (e.g., EWC, MAS) or long replay buffers preserve historical accuracy at the expense of slow recovery after abrupt concept drift.

Standard non-fractional mechanisms to balance stability and plasticity include:
- **Replay / rehearsal buffers** (Experience Replay, DER++, SSF) — explicit external sample storage.
- **Parameter regularization** (EWC, SI, MAS) — quadratic penalties around past parameter snapshots.
- **Gated recurrent / state-space memory** (GRU, LSTM, exponential moving averages / leaky integrators) — exponential memory decay $e^{-\lambda \Delta t}$ controlled by learned gates.
- **Ensemble replacement** (ARF, SRP) — discarding drifted trees entirely (high plasticity, weak structural retention of old regimes unless archived).

**[Open Question / Hypothesis]** Standard exponential-decay memory (integer-order ODEs, leaky RNNs, exponential moving averages) forgets past states exponentially fast, whereas **fractional-order differential operators** induce **power-law (algebraic) memory kernels** $(t - \tau)^{-\alpha}$ with heavy tails. Whether power-law memory—and dynamically modulating its exponent $\alpha_t$—provides a measurable advantage over exponential/gated memory in non-stationary network security streams is an empirical question requiring controlled testing.

---

## 4. Fractional Calculus in Deep Learning: Taxonomy and Critical Distinctions

**[Critical Distinction]** Literature combining "fractional calculus" and "neural networks" spans **five mathematically distinct paradigms** that are frequently conflated. Treating them as equivalent is a major scientific error.

| Paradigm | Where Fractional Operator Acts | Mathematical Nature | True Non-Local Memory? | Representative Literature |
|---|---|---|---|---|
| **1. Fractional Optimization (FGD / FrAdam)** | Parameter update rule $\theta_{k+1} = \theta_k - \eta D_\theta^\alpha \mathcal{L}$ or GL-weighted past gradients | Discrete/continuous fractional derivative wrt parameters or optimizer trajectory | Depends on truncation (GL history has memory over *parameter trajectory*; Caputo wrt $\theta$ often fails stationarity without modification) | Wei et al. (2020); Shin, Darbon, & Karniadakis (2023, *Neural Networks*); Mansuri et al. (2026) |
| **2. Conformable "Fractional" Deep Learning** | Replaces classical derivative with $T_\alpha f(t) = t^{1-\alpha} f'(t)$ in backprop/layers | **Local** time-rescaled integer-order derivative | **NO** (proven by Tarasov 2018; Ortigueira & Machado 2015) | Ajarmah & Iwidat (2026, *Scientific Reports*, CFDNN) |
| **3. Constant-Order Fractional Neural Dynamics (Neural FDEs)** | Hidden-state evolution ${}^C D_t^\alpha h(t) = f_\theta(h(t), x(t))$, $\alpha \in (0, 1]$ fixed | Non-local Volterra integral / Caputo FDE | **YES** (power-law kernel $(t-\tau)^{\alpha-1} / \Gamma(\alpha)$) | Kang et al. (ICLR 2024, FROND); Coelho et al. (2024, 2025, *Appl. Math. Model.*); Kang et al. (AAAI 2025, Adjoint) |
| **4. Fractional Memory Kernels / Fractional Attention** | Explicit power-law or attention-modulated integral kernels in sequence/graph propagation | Non-local convolution / fractional attention differential equations | **YES** (explicit kernel history) | Kang et al. (NeurIPS 2025, FADE) |
| **5. Variable-Order Fractional Neural Dynamics** | Hidden-state evolution with state- or time-varying order $\alpha(t)$ or $\alpha(h(t), z_t)$ | Variable-order Caputo / Coimbra / GL operator | **YES**, with time-varying memory decay rate (requires mathematically valid VO definition) | Cui, Kang, Li, Zhao, Tay, Deng, & Li (AAAI 2025, NvoFDE); Sun et al. (2019); Patnaik et al. (2020) |

### Key Fractional-Neural Papers Examined (Through November 2026)

1. **Tarasov, V. E. (2018).** *"No Nonlocality. No Fractional Derivative."* *Communications in Nonlinear Science and Numerical Simulation*, 62, 157–163; and **Ortigueira, M. D., & Machado, J. A. T. (2015).** *"What is a fractional derivative?"* *Journal of Computational Physics*, 293, 4–13.
   - **[Established Fact]** Any local operator reducible to an integer-order derivative via a weight function (such as the conformable derivative $T_\alpha f(t) = t^{1-\alpha} f'(t)$) possesses **zero hereditary memory** and violates the nonlocality criterion of fractional calculus.

2. **Ajarmah, B., & Iwidat, H. (2026).** *"Conformable Fractional Deep Neural Networks (CFDNN) for high-speed cyber-attack detection."* *Scientific Reports* (Springer Nature).
   - **[Established Fact]** Applies conformable fractional gradient descent ($\alpha \in [1.2, 1.8]$) to static offline IDS benchmarks (NSL-KDD, CIC-IDS2018), reporting ~40% faster training convergence and >99% static accuracy.
   - **[Critical Distinction]** Despite its cybersecurity domain, CFDNN is (i) an **optimization modification**, (ii) based on a **local** conformable operator without hereditary memory, and (iii) evaluated strictly on **static offline** datasets with no concept drift or streaming adaptation. It does **not** address non-local fractional neural dynamics or concept drift.

3. **Kang, Q., Zhao, K., Ding, Q., Ji, F., Li, X., Liang, W., Song, Y., & Tay, W. P. (2024).** *"Unleashing the Potential of Fractional Calculus in Graph Neural Networks with FROND."* *ICLR 2024 (Spotlight)*.
   - **[Established Fact]** Replaces integer-order Graph Neural ODEs with Caputo fractional-order differential equations (${}^C D_t^\beta X(t) = \mathcal{F}(W, X(t))$), proving non-Markovian random-walk dynamics mitigate oversmoothing. Releases `torchfde` PyTorch library (`github.com/kangqiyu/torchfde`).

4. **Coelho, C., Costa, M. F. P., & Ferrás, L. L. (2024, 2025).** *"Neural Fractional Differential Equations"* (*Applied Mathematical Modelling*, 2025) and *"Optimising the Order of the Fractional Derivative"* (*Fractal and Fractional*, 2024).
   - **[Established Fact]** Generalizes Neural ODEs to Caputo Neural FDEs using fixed-step Predictor-Corrector (PECE) solvers (`FDEint`, `github.com/zimmer-ing/FDEint`) and learns scalar fractional order $\alpha$ via backpropagation on dynamical systems and time series.

5. **Kang, Q., Li, X., Zhao, K., Cui, W., Zhao, Y., Deng, W., & Tay, W. P. (2025).** *"Efficient Training of Neural Fractional-Order Differential Equation via Adjoint Backpropagation."* *AAAI 2025*.
   - **[Established Fact]** Derives an adjoint sensitivity method for Neural FDEs solving an augmented backward FDE, reducing training memory overhead relative to naive autograd through long solver histories.

6. **Cui, W., Kang, Q., Li, X., Zhao, K., Tay, W. P., Deng, W., & Li, Y. (2025).** *"Neural Variable-Order Fractional Differential Equation Networks (NvoFDE)."* *AAAI 2025*.
   - **[Established Fact]** Introduces variable-order fractional differential equation networks where the fractional order varies continuously as a neural function of hidden features, generalizing Neural ODEs and constant-order FROND. Evaluated on static graph node classification and image classification (Nvo-IC).
   - **[Critical Distinction]** NvoFDE adapts $\alpha$ over continuous **network depth / feature-evolution pseudo-time** on **static** graphs/images. It does **not** operate in an online streaming regime, does **not** couple $\alpha_t$ to concept-drift detectors or streaming prediction errors, and does **not** study stability–plasticity trade-offs under abrupt, gradual, or recurring concept drift.

7. **Kang, Q., Cui, W., Li, X., Ma, Y., Fu, X., Tay, W. P., Li, Y., & Zha, Z.-J. (2025).** *"Neural Fractional Attention Differential Equations (FADE)."* *NeurIPS 2025*.
   - **[Established Fact]** Combines fractional calculus with contextual learnable attention kernels. Still focused on representation learning rather than online streaming drift adaptation in cybersecurity.

8. **Mansuri, M. S. A., et al. (2026).** *"Adaptive Fractional Calculus-Based Optimization for Streaming Machine Learning under Concept Drift."* (Preprint / 2026).
   - **[Established Fact & High-Overlap Risk]** Directly investigates concept drift in online streaming ML using a discrete Grünwald–Letnikov (GL) fractional operator with a drift-aware adaptive order $\alpha_t$ that decreases $\alpha_t$ (or reduces memory weight) during drift to mitigate the "memory penalty" of stale history. Provides closed-form quadratic-loss recovery analysis.
   - **[Critical Distinction]** Mansuri et al. (2026) apply adaptive fractional calculus strictly to **weight-space optimization (fractional gradient descent)** rather than **hidden-state neural dynamics** (${}^C D_t^\alpha h(t) = f_\theta(h(t), x(t))$). Furthermore, it does not address deep sequential/state-space architectures, imbalanced Zero-Touch Network cybersecurity streams, recurring-drift knowledge retention vs. catastrophic forgetting, or empirical comparisons against gated neural memory (GRU/LSTM), adaptive exponential forgetting, and ZTN streaming tree ensembles (ARF/SRP).

---

## 5. Mathematical & Numerical Foundations of Variable-Order Fractional Calculus

**[Established Fact]** Foundational references governing valid formulation and scalable discretization:
- **Podlubny, I. (1999).** *Fractional Differential Equations.* Academic Press. Establishes the Caputo derivative, Grünwald–Letnikov equivalence, and the **Short-Memory Principle** (truncating the history tail to horizon $L$ with bounded truncation error).
- **Diethelm, K., Ford, N. J., & Freed, A. D. (2002).** *"A Predictor-Corrector Approach for the Numerical Solution of Fractional Differential Equations."* *Nonlinear Dynamics*, 29, 3–22. Standard fractional Adams–Bashforth–Moulton (PECE) solver for Caputo IVPs.
- **Coimbra, C. F. M. (2003).** *"Mechanics with Variable-Order Differential Operators."* *Annalen der Physik*, 12(11–12), 692–703; **Sun, H., Chang, A., Zhang, Y., & Chen, W. (2019).** *"A Review on Variable-Order Fractional Differential Equations."* *Fractional Calculus and Applied Analysis*, 22(1), 27–59; **Patnaik, S., Hollkamp, J. P., & Semperlotti, F. (2020).** *"Applications of variable-order fractional operators: a review."* *Proc. Royal Society A*, 476(2234).
  - **[Critical Distinction]** Variable-order (VO) fractional operators are **not unique**! Three major Type-I/II/III definitions exist depending on whether the order is evaluated at current time $\alpha(t)$, integration time $\alpha(\tau)$, or elapsed lag $\alpha(t - \tau)$. Naively plugging $\alpha_t$ into a constant-order solver does not automatically yield a well-posed VO-FDE; the chosen VO definition and memory semantics (forgetting past states vs. retaining historical orders) must be explicitly derived and verified.
- **Zhao, X., Sun, Z.-Z., & Karniadakis, G. E. (2015).** *"Second-order approximations for variable order fractional derivatives: algorithms and applications."* *Journal of Computational Physics*, 293, 184–200. Provides convergent finite-difference discretizations for Type-I Caputo variable-order derivatives.
- **Jiang, S., Zhang, J., Zhang, Q., & Zhang, Z. (2017).** *"Fast Evaluation of the Caputo Fractional Derivative and its Applications to Fractional Diffusion Equations."* *Communications in Computational Physics*, 21(3), 650–678. Approximates the power-law kernel $t^{-1-\alpha}$ via a **Sum-of-Exponentials (SOE)**, reducing complexity from $\mathcal{O}(N^2)$ time / $\mathcal{O}(N)$ memory to $\mathcal{O}(N \log N)$ time / $\mathcal{O}(\log N)$ memory—crucial for assessing whether fractional dynamics can satisfy real-time ZTN latency/memory budgets.

---

## 6. Synthesis of Literature Findings

1. **Genuine Gap Exists, But Narrower Than Naive Assumptions:** Prior work already covers (a) tree-based ZTN drift adaptation (Yang et al., 2025), (b) replay-based continual NIDS (SSF, INFOCOM 2025), (c) constant- and variable-order Neural FDEs for static graphs/images (FROND 2024, NvoFDE 2025), (d) conformable fractional optimization for static IDS (CFDNN 2026), and (e) drift-aware GL fractional *optimization* for streaming ML (Mansuri et al., 2026).
2. **Unaddressed Core Intersection:** No verified peer-reviewed study investigates **drift-aware variable-order fractional neural hidden-state dynamics** for **online concept-drift adaptation in imbalanced Zero-Touch Network cybersecurity**, with (i) strict non-local Caputo/GL formulations (avoiding local conformable operators), (ii) rigorous disentanglement of fractional power-law memory from non-fractional adaptive exponential/gated memory, (iii) evaluation across abrupt, gradual, recurring, and realistic network streams with leakage-free prequential protocols and temporal-dependence controls ($\kappa_T$), and (iv) explicit measurement of memory–adaptation–latency trade-offs against strong ZTN streaming baselines (ARF, SRP).
