# CP3 — Proposed Method: Drift-Aware Adaptive Fractional-Order Neural Network (`Adaptive-FNN`)

**Project:** Adaptive Fractional-Order Neural Networks for Concept Drift Adaptation in Zero-Touch Network Security  
**Checkpoint:** 3 — Drift-Aware Adaptive Fractional-Order Neural Networks  
**Source Implementation:** `src/adaptive_fractional_nn.py`  
**Date:** 2026-11-19

---

## 1. Design Motivation (Grounded in CP1 & CP2 Evidence)

Checkpoints 1 and 2 established three empirical constraints that directly shaped our proposed architecture:
1. **No single fixed fractional order $\alpha$ fits every drift regime (CP2):** Recurring/gradual synthetic drift favored heavy memory ($\alpha = 0.3$), 78-feature multi-day CICIDS2017 favored moderate memory ($\alpha = 0.7$), and abrupt high-dimensional rogue-device shifts (ORACLE RF) favored short memory ($\alpha = 0.9$).
2. **Un-gated residual fusion causes norm dominance (CP2 Failure Mode 2):** Directly summing `e_t + h_t` allowed $\|h_t\|_2 \approx 15.5$ to overpower instantaneous flow embeddings $\|e_t\|_2 \approx 6.4$, delaying adaptation after abrupt flips.
3. **Zero-Touch Network streams require strict causality and bounded complexity (CP1–CP2):** Models must operate indefinitely ($T \to \infty$) with $\mathcal{O}(L d)$ memory, zero future lookahead, and low per-flow latency.

---

## 2. Five-Component Architecture

`AdaptiveFractionalSecurityNet` integrates five tightly coupled, strictly causal modules:

1. **Causal Telemetry Preprocessing & Feature Encoding:**
   - Incoming raw flows $x_t \in \mathbb{R}^p$ are standardized online via `CausalOnlineScaler` (Welford running mean/variance + signed $\log(1+|x|)$ for heavy-tailed network flows), **always transformed before updating statistics**.
   - Shared encoder `Linear(p -> 64) + LayerNorm(64) + GELU` produces instantaneous flow embedding $e_t \in \mathbb{R}^{64}$.
2. **Causal Drift Monitoring (`CausalDriftMonitor`):**
   - Tracks 5 strictly past-only signals $z_t \in \mathbb{R}^5$ computed **before** predicting step $t$: short/long error EMAs ($\bar{e}_{\text{short}}, \bar{e}_{\text{long}}$), causal error surge $\max(0, \bar{e}_{\text{short}} - \bar{e}_{\text{long}})$, decaying ADWIN alarm trace $d_{\text{ADWIN}}(t-1) \in [0,1]$, and label-free predictive entropy $\widetilde{H}(\hat{p}_{t-1})$.
3. **Drift-Aware Adaptive Order Controller (`AdaptiveOrderController`):**
   - Maps $z_t$ to bounded fractional order $\alpha_t = g_\phi(z_t) \in [0.25, 0.995]$ by combining a lightweight differentiable MLP ($5 \to 16 \to 1$, `113` parameters) with a monotone causal drift prior $\psi_{\text{drift}}(z_t)$.
   - Under abrupt drift or error surges, $\alpha_t \to 1^-$ immediately sheds stale memory; under stationary or recurring periods, $\alpha_t$ relaxes downward to engage power-law retention.
4. **Type-I Variable-Order Caputo L1 Dynamical Core (`VariableOrderMemoryCell`):**
   - Evolves hidden state $h_t \in \mathbb{R}^{64}$ over a causal ring buffer $H_t \in \mathbb{R}^{L \times 64}$ ($L=32$, $\Delta t=0.5$) using exact Type-I Caputo L1 weights $w_k^{\text{Caputo}}(\alpha_t)$ and BIBO-damped dynamics $f_\theta(h_{t-1}, e_t) = -\text{softplus}(\gamma_{\text{raw}})\odot h_{t-1} + \tanh(W_h h_{t-1} + W_e e_t + b)$.
5. **Normalized Gated Residual Fusion & Online Classification Head:**
   - Normalizes $h_t$ via `LayerNorm(h_t)` and applies a feature-wise sigmoid gate $g_t = \sigma(W_g[e_t;\, \text{LN}(h_t)])$ so historical context complements without drowning out $e_t$: $\hat{y}_t = \arg\max W_{\text{out}}\,\text{LN}(e_t + g_t \odot \text{LN}(h_t))$.

---

## 3. Online Training Strategy & Justification for Avoiding Reinforcement Learning

- **Selected Training Strategy:** End-to-end differentiable online **truncated Backpropagation Through Time (BPTT)** using `Adam(lr=1e-3, grad_clip=1.0)` over causal mini-batches (`bs=16`, or `bs=4` on ORACLE RF) after a 12-epoch chronological warm-start on `X_train`.
- **Why Differentiable Hybrid Control Rather Than Reinforcement Learning (RL)?**
  1. `type1_vo_caputo_weights(alpha_t)` is **analytically differentiable** wrt $\alpha_t$ (`rel_err = 1.30e-6` verified in `cp3_vo_verification.py`), giving low-variance, exact first-order gradients $\nabla_\phi \mathcal{L}$ directly from the supervised cross-entropy loss.
  2. RL controllers (e.g., PPO/DQN over $\alpha_t$) suffer from high sample complexity, noisy delayed rewards, and exploration instability during short unseen cyber-attack bursts—whereas our hybrid differentiable controller + monotone drift prior responds within tens of flows with only `113` extra parameters and zero exploration noise.
- **Fairness Discipline:** All neural models (`Online MLP`, `Online GRU`, `Online LSTM`, `Fixed-FNN`, `Adaptive-ExpNet`, and `Adaptive-FNN`) share the **exact same optimizer, learning rate, warm-start epochs, mini-batch cadence, and normalized gated fusion**, ensuring differences come purely from the memory mechanism.

---

## 4. Explicit Differentiation from Closest Prior Work

| Dimension | NvoFDE (Cui et al., AAAI 2025) | Mansuri et al. (2026) | **Our Proposed `Adaptive-FNN` (CP3)** |
|---|---|---|---|
| **Where Fractional Operator Acts** | Continuous **layer depth** of static GNN/CNN | **Optimizer weight updates** (GL gradient descent) | **Streaming hidden-state dynamics** over arriving network flows |
| **What Drives $\alpha_t$** | Static node/image hidden features | Scalar drift error / quadratic loss controller | Causal 5-D drift monitor (ADWIN + error surge + label-free entropy) via hybrid differentiable controller |
| **Memory Bound** | Full finite depth `[0, T]` | Truncated GL gradient history | Bounded causal ring buffer (`O(L d)`) for open-ended $T \to \infty$ ZTN streams |
| **Attribution Control** | Compares vs static ODE / constant FDE | Quadratic loss theory & stream error | **Exact parameter-matched non-fractional twin (`Adaptive-ExpNet`)** isolating power-law vs. exponential kernels |
