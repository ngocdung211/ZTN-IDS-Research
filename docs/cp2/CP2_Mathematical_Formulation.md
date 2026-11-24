# CP2 — Mathematical Formulation: Fixed-Order Fractional Neural Dynamics

**Project:** Adaptive Fractional-Order Neural Networks for Concept Drift Adaptation in Zero-Touch Network Security  
**Checkpoint:** 2 — Fixed-Order Fractional Neural Network Development  
**Date:** 2026-11-19  
**Epistemic Labeling:** **[Established Fact]** (mathematical theorem/literature), **[Mathematical Assumption]**, **[Proposed Design]**.

---

## 1. Continuous-Time Fractional Neural Dynamical System

**[Proposed Design]** Let $\{x(t)\}_{t \ge 0} \subset \mathbb{R}^p$ denote a stream of causally standardized network telemetry observations. We first map $x(t)$ through a lightweight neural encoder $e(t) = \text{Enc}_\theta(x(t)) \in \mathbb{R}^d$, and govern a latent dynamical state $h(t) \in \mathbb{R}^d$ by a **Caputo fractional-order differential equation** of fixed order $\alpha \in (0, 1]$:
$$
{}^C D_{0^+}^\alpha h(t) = f_\theta\!\big(h(t), e(t)\big), \qquad h(0) = h_0,
$$
where the left-sided Caputo fractional derivative of order $\alpha \in (0, 1)$ is defined as (Podlubny, 1999):
$$
{}^C D_{0^+}^\alpha h(t) = \frac{1}{\Gamma(1 - \alpha)} \int_0^t \frac{h'(\tau)}{(t - \tau)^\alpha}\, d\tau.
$$

### Why the Caputo Operator (and Not Riemann–Liouville or Conformable)?
1. **[Established Fact] Physical Initial Conditions:** Unlike the Riemann–Liouville derivative (which requires fractional-order initial conditions $I^{1-\alpha} h(0^+)$), the Caputo derivative accepts classical initial conditions $h(0) = h_0$ (set to $h_0 = \mathbf{0} \in \mathbb{R}^d$) and satisfies ${}^C D^\alpha c = 0$ for any constant equilibrium state $c$.
2. **[Established Fact] Genuine Non-Local Power-Law Memory:** Rewriting the IVP in equivalent Volterra integral form yields:
   $$
   h(t) = h_0 + \frac{1}{\Gamma(\alpha)} \int_0^t (t - \tau)^{\alpha - 1} f_\theta\!\big(h(\tau), e(\tau)\big)\, d\tau.
   $$
   The kernel $(t - \tau)^{\alpha - 1} / \Gamma(\alpha)$ decays **algebraically (power-law)** rather than exponentially ($e^{-\lambda(t-\tau)}$ as in integer-order ODEs or standard gated RNNs). Smaller $\alpha \in (0, 1)$ increases memory persistence; $\alpha \to 1^-$ smoothly recovers local Markovian integer-order dynamics $\frac{dh}{dt} = f_\theta(h(t), e(t))$.
3. **[Established Fact] Exclusion of Conformable Derivatives:** Following Tarasov (2018) and Ortigueira & Machado (2015), conformable derivatives $T_\alpha h(t) = t^{1-\alpha} h'(t)$ are purely local and carry zero hereditary memory; they are strictly excluded.

---

## 2. Stabilized Dissipative Vector Field (BIBO Stability)

**[Mathematical Assumption / Proposed Design]** Over an infinite Zero-Touch Network stream ($t \to \infty$), an unbounded or undamped vector field $f_\theta(h, e) = \tanh(W_h h + W_e e + b)$ integrated with a heavy-tailed fractional kernel accumulates sustained input bias, causing $\|h(t)\|_2$ and BPTT gradients to diverge (verified empirically in Test 5 of `CP2_Numerical_Validation.md`, where undamped states grow to $\|h\| > 6{,}100$ over 5,000 steps!).

To guarantee **Bounded-Input Bounded-Output (BIBO) stability**, we parameterize $f_\theta$ with a learnable elementwise dissipative damping rate $\gamma = \text{softplus}(\gamma_{\text{raw}}) \in \mathbb{R}_{>0}^d$:
$$
f_\theta(h, e) = -\gamma \odot h + \tanh\!\big(W_h h + W_e e + b\big).
$$
Since $|\tanh(\cdot)| \le 1$ coordinatewise, each hidden coordinate is attracted toward the bounded invariant box $[-1/\gamma_i, +1/\gamma_i]$, while the fractional derivative ${}^C D^\alpha$ governs the **power-law relaxation timescale** (Mittag-Leffler decay $E_\alpha(-\gamma_i t^\alpha)$ instead of exponential decay $e^{-\gamma_i t}$!).

---

## 3. Discrete-Time Caputo L1 Short-Memory Discretization

Network flows arrive at discrete steps $t_n = n\,\Delta t$ ($\Delta t > 0$). Applying the classical **L1 Caputo finite-difference scheme** (Sun & Wu, 2006; Lin & Xu, 2007) truncated via **Podlubny's Short-Memory Principle** (Podlubny, 1999) to a finite causal horizon $L \ge 1$:
$$
{}^C D_{t_n - L\Delta t}^\alpha h(t_n) \approx \frac{\Delta t^{-\alpha}}{\Gamma(2 - \alpha)} \left[ b_0 h_n - \sum_{k=1}^{L-1} (b_{k-1} - b_k) h_{n-k} - b_{L-1} h_{n-L} \right],
$$
where the analytical L1 coefficients are:
$$
b_j(\alpha) = (j + 1)^{1 - \alpha} - j^{1 - \alpha}, \qquad j = 0, 1, \dots, L-1,
$$
with the continuous limit $0^{1-\alpha} \equiv 0$ enforced for all $\alpha \in (0, 1]$ (including $\alpha = 1$, preventing the `0.0 ** 0.0 == 1.0` floating-point discontinuity!).

Rearranging the explicit step ${}^C D^\alpha h_n = f_\theta(h_{n-1}, e_n)$ gives the exact **Caputo L1 Streaming Update Rule**:
$$
h_n = \sum_{k=1}^{L} w_k(\alpha)\, h_{n-k} \;+\; \Gamma(2 - \alpha)\, \Delta t^\alpha\, f_\theta(h_{n-1}, e_n),
$$
with history weights:
$$
w_k(\alpha) = \begin{cases}
b_{k-1}(\alpha) - b_k(\alpha), & 1 \le k \le L - 1, \\
b_{L-1}(\alpha), & k = L.
\end{cases}
$$

### Key Analytical Properties of This Discretization
1. **Exact Convex Power-Law Combination:** For all $\alpha \in (0, 1)$ and $L \ge 1$, $w_k(\alpha) > 0$ strictly, $w_1 > w_2 > \dots > w_{L-1}$ decays algebraically as $\mathcal{O}(k^{-1-\alpha})$, and telescoping cancellation guarantees $\sum_{k=1}^L w_k(\alpha) = b_0 = 1$ identically.
2. **Exact Integer-Order Limit ($\alpha \to 1^-$):** At $\alpha = 1$, $b_0 = 1$ and $b_j = 0$ for all $j \ge 1$, so $w_1 = 1$, $w_{k \ge 2} = 0$, and $\Gamma(1)\Delta t^1 = \Delta t$, recovering the exact integer-order Euler residual network:
   $$
   h_n = h_{n-1} + \Delta t\, f_\theta(h_{n-1}, e_n).
   $$
3. **Bounded Streaming Complexity:** Storing the causal ring buffer $H_n = [h_{n-1}, \dots, h_{n-L}] \in \mathbb{R}^{L \times d}$ requires $\mathcal{O}(L d)$ memory and $\mathcal{O}(L d)$ floating-point operations per arriving packet/flow—independent of total deployment lifetime $T$.
4. **CFL-Type Step-Size Stability Constraint:** For the explicit damped update $h_n = \sum w_k h_{n-k} - \eta(\alpha)\gamma h_{n-1} + \eta(\alpha)\tanh(\cdot)$ with $\eta(\alpha) = \Gamma(2-\alpha)\Delta t^\alpha$, stability requires $\eta(\alpha)\,\gamma < 1 + w_1(\alpha)$. Choosing $\Delta t = 0.2$ and $\gamma_{\text{init}} = 0.5$ yields $\eta(\alpha)\gamma \in [0.10, 0.35] \ll 1$, ensuring unconditional contractive stability while larger step sizes ($\Delta t \ge 2.0$) can trigger numerical oscillation (verified in CP2 Task E Failure Analysis).

---

## 4. Fusion Architecture & Online Prequential Training Procedure

To ensure fair comparison across memory mechanisms (MLP vs. GRU vs. LSTM vs. Fixed-FNN), all models share the exact same residual encoder-fusion-head architecture:
$$
e_t = \text{GELU}\!\big(\text{LN}(W_{\text{in}} x_t + b_{\text{in}})\big), \qquad
\hat{y}_t = \arg\max\; \Big(W_{\text{out}}\, \text{LN}(e_t + h_t) + b_{\text{out}}\Big).
$$
- **Why Residual Fusion ($e_t + h_t$)?** The instantaneous branch $e_t$ preserves direct feature discrimination for the current network flow $x_t$, while the fractional state $h_t$ injects power-law historical context across the traffic stream.
- **Online Truncated BPTT (Leakage-Free Prequential Loop):**
  1. **Warm-Start (`X_train`):** Fit `CausalOnlineScaler` on `X_train`; train for 12 epochs over chronological sequence windows (`seq_len = 32`, `Adam(lr=1e-3)`, `grad_clip = 1.0`, capped class weights `[0.5, 5.0]`); roll hidden state cleanly through the tail of `X_train`.
  2. **Prequential Streaming (`X_test`):** For each flow $x_t$, causally scale $x_t$, predict $\hat{y}_t$ using the live state $H_t$ **before** observing $y_t$, update the scaler, and accumulate a causal mini-batch of size $B$ (`bs=16`). Every $B$ steps, perform 1 truncated-BPTT Adam step across the $B$-step window starting from the detached pre-batch history buffer $H_{t-B}.\text{detach}()$, and carry the freshly updated detached buffer forward.
