# CP3 — Mathematical Definition: Drift-Aware Type-I Variable-Order Fractional Neural Dynamics

**Project:** Adaptive Fractional-Order Neural Networks for Concept Drift Adaptation in Zero-Touch Network Security  
**Checkpoint:** 3 — Drift-Aware Adaptive Fractional-Order Neural Networks  
**Verification Artifact:** `results/cp3/cp3_vo_verification.json` (`src/cp3_vo_verification.py`)  
**Date:** 2026-11-19

---

## 1. Continuous-Time Type-I Variable-Order Caputo Formulation

**[Established Fact]** Replacing a constant order $\alpha$ with a time-varying order $\alpha(t)$ inside a constant-order solver does **not** define a unique fractional differential equation (Coimbra, 2003; Sun et al., 2019; Patnaik et al., 2020). Depending on where $\alpha$ is evaluated inside the convolution integral, three mathematically distinct definitions exist (Type-I: $\alpha(t)$, Type-II: $\alpha(\tau)$, Type-III: $\alpha(t-\tau)$).

**[Proposed Method]** We adopt the **Type-I Variable-Order Caputo Fractional Differential Equation**:
$$
{}^{C1} D_{0^+}^{\alpha(t)} h(t) \;=\; \frac{1}{\Gamma\big(1 - \alpha(t)\big)} \int_0^t \frac{h'(\tau)}{(t - \tau)^{\alpha(t)}}\, d\tau \;=\; f_\theta\!\big(h(t), e(t)\big), \qquad h(0) = \mathbf{0},
$$
with dissipative BIBO-stabilized vector field:
$$
f_\theta(h, e) \;=\; -\gamma \odot h + \tanh\!\big(W_h h + W_e e + b\big), \qquad \gamma = \text{softplus}(\gamma_{\text{raw}}) \in \mathbb{R}_{>0}^d,
$$
and causal drift-conditioned fractional order:
$$
\alpha(t) \;=\; g_\phi(z_t) \;\in\; [\alpha_{\min}, \alpha_{\max}] \subset (0, 1], \qquad \alpha_{\min} = 0.25,\;\; \alpha_{\max} = 0.995.
$$

### Why Type-I Variable-Order Caputo Is Mathematically Valid & Operationally Suited for Concept Drift
1. **Instantaneous Memory-Shedding Semantics:** Because the exponent $\alpha(t)$ is evaluated at the **current observation time $t$** across the entire history kernel $(t - \tau)^{-\alpha(t)}$, raising $\alpha(t) \to 1^-$ when abrupt concept drift occurs immediately suppresses the historical tail weights for all stale past states $\tau \ll t$. Conversely, lowering $\alpha(t)$ during stable or recurring regimes re-engages heavy-tailed power-law retention across the retained buffer.
2. **Provable Numerical Consistency (Zhao, Sun & Karniadakis, 2015):** The Type-I L1 finite-difference scheme is provably convergent of order $\mathcal{O}\!\big(h^{2 - \max_t \alpha(t)}\big)$ on smooth trajectories.

---

## 2. Discrete Type-I VO Caputo L1 Short-Memory Discretization

On discrete streaming arrival indices $t_n = n\,\Delta t$ with causal Short-Memory horizon $L \ge 1$ and strictly causal fractional order $\alpha_n = g_\phi(z_n)$:
$$
b_j(\alpha_n) \;=\; (j + 1)^{1 - \alpha_n} - j^{1 - \alpha_n}, \qquad j = 0, 1, \dots, L - 1 \qquad (\text{enforcing } 0^{1-\alpha_n} \equiv 0),
$$
$$
w_k^{\text{Caputo}}(\alpha_n) \;=\; \begin{cases}
b_{k-1}(\alpha_n) - b_k(\alpha_n), & 1 \le k \le L - 1, \\
b_{L-1}(\alpha_n), & k = L,
\end{cases}
$$
$$
h_n \;=\; \sum_{k=1}^{L} w_k^{\text{Caputo}}(\alpha_n)\, h_{n-k} \;+\; \Gamma(2 - \alpha_n)\, \Delta t^{\alpha_n}\, f_\theta(h_{n-1}, e_n).
$$

**Guaranteed Algebraic Invariants (Verified in `cp3_vo_verification.py`):**
- **Non-negativity & Exact Convexity:** For every $n$ and any $\alpha_n \in (0, 1]$, $w_k^{\text{Caputo}}(\alpha_n) \ge 0$ and $\sum_{k=1}^L w_k^{\text{Caputo}}(\alpha_n) = b_0(\alpha_n) = 1$ to machine precision (`max sum error = 0.0`).
- **Exact Integer-Order Limit:** As $\alpha_n \to 1^-$, $w_1 \to 1$, $w_{k \ge 2} \to 0$, and $\Gamma(2-\alpha_n)\Delta t^{\alpha_n} \to \Delta t$, recovering local Euler dynamics.
- **Bounded Streaming Memory:** $\mathcal{O}(L d)$ state storage and $\mathcal{O}(L d)$ per-step work, independent of stream length $T$.

---

## 3. Strictly Causal Drift-Indicator Vector $z_n$ and Order Controller $g_\phi(z_n)$

To eliminate any risk of future data leakage, $z_n \in \mathbb{R}^5$ is constructed strictly from information available **before** predicting step $n$ (i.e., steps $0, \dots, n-1$ only):
$$
z_n \;=\; \Big[\;\bar{e}_{\text{short}}(n-1),\;\; \bar{e}_{\text{long}}(n-1),\;\; \max\!\big(0,\, \bar{e}_{\text{short}} - \bar{e}_{\text{long}}\big),\;\; d_{\text{ADWIN}}(n-1),\;\; \widetilde{H}(\hat{p}_{n-1})\;\Big]^\top,
$$
where:
- $\bar{e}_{\text{short}}$ ($\beta_s = 0.90$) and $\bar{e}_{\text{long}}$ ($\beta_l = 0.99$) are short- and long-horizon EMAs of binary classification error $\mathbb{I}[\hat{y}_{k} \ne y_k]$;
- $z_{n,3} = \max(0, \bar{e}_{\text{short}} - \bar{e}_{\text{long}})$ measures causal error surge;
- $d_{\text{ADWIN}}(n-1) \in [0, 1]$ jumps to $1.0$ whenever ADWIN ($\delta = 0.002$) triggers on past errors and decays smoothly by $0.95$ per step;
- $\widetilde{H}(\hat{p}_{n-1}) = -\frac{1}{\ln 2}\sum_{c\in\{0,1\}} \hat{p}_{n-1,c}\ln \hat{p}_{n-1,c} \in [0,1]$ is normalized predictive entropy.

The hybrid differentiable controller combines a compact 2-layer MLP ($5 \to 16 \to 1$) with a monotone causal drift prior $\psi_{\text{drift}}(z_n)$:
$$
\psi_{\text{drift}}(z_n) \;=\; 5.0\, z_{n,3} + 2.5\, z_{n,4} + 1.5\,\max(0,\, z_{n,1} - 0.10),
$$
$$
\alpha_n \;=\; \alpha_{\min} + (\alpha_{\max} - \alpha_{\min})\, \sigma\!\big(\text{MLP}_\phi(z_n) + \psi_{\text{drift}}(z_n)\big).
$$

---

## 4. Normalized Gated Residual Fusion (Addressing CP2 Failure Analysis)

CP2 Failure Analysis proved that un-gated addition $\text{LN}(e_n + h_n)$ allowed $\|h_n\|_2 \approx 15.5$ to drown out instantaneous flow embeddings $\|e_n\|_2 \approx 6.4$. In CP3, we normalize $h_n$ and apply a learnable feature-wise gate identically across all memory models:
$$
\tilde{h}_n = \text{LN}(h_n), \qquad g_n = \sigma\!\big(W_g [e_n;\, \tilde{h}_n] + b_g\big) \in (0, 1)^d, \qquad \hat{y}_n = \arg\max\;\big(W_{\text{out}}\,\text{LN}(e_n + g_n \odot \tilde{h}_n) + b_{\text{out}}\big).
$$

---

## 5. Exact Non-Fractional Twin Kernel for Causal Attribution Ablation (`Adaptive-ExpNet`)

To isolate whether performance stems from **fractional power-law calculus** versus **merely adding an adaptive gate + ADWIN drift controller**, our twin ablation `Adaptive-ExpNet` keeps the **exact same architecture, exact same parameter count (`18,291` at `d_in=16`), exact same buffer $L$, exact same ADWIN monitor, and exact same controller $g_\phi(z_n) \to \alpha_n$**, replacing ONLY $w_k^{\text{Caputo}}(\alpha_n)$ with normalized **exponential-decay weights**:
$$
w_k^{\text{Exp}}(\alpha_n) \;=\; \frac{\exp\!\big(-\lambda(\alpha_n)\,(k - 1)\big)}{\sum_{j=1}^{L} \exp\!\big(-\lambda(\alpha_n)\,(j - 1)\big)}, \qquad \lambda(\alpha_n) = 0.15 + 24.85\left(\frac{\alpha_n - 0.25}{0.75}\right)^2.
$$

---

## 6. Direct Mathematical Verification of Type-I VO Operator (`cp3_vo_verification.py`)

Testing on the smooth analytical variable-order benchmark $y(t) = t^2$ with time-varying order $\alpha(t) = 0.55 + 0.30\sin(\pi t) \in [0.55, 0.85]$ (${}^{C1} D^{\alpha(t)}(t^2) = \frac{2}{\Gamma(3 - \alpha(t))} t^{2 - \alpha(t)}$):

| Grid $N$ | Step $h$ | Max Abs Error vs. Exact $t^2$ |
|---:|---:|---:|
| `20` | `0.05000` | `1.727e-2` |
| `40` | `0.02500` | `7.556e-3` |
| `80` | `0.01250` | `3.287e-3` |
| `160` | `0.00625` | `1.428e-3` |
| `320` | `0.003125` | `6.206e-4` |

- **Empirical Convergence Order ($160 \to 320$):** **`1.202`** (satisfies Zhao et al.'s theoretical lower bound $2 - \max_t \alpha(t) = 1.15$).
- **Twin Parameter Parity:** `Adaptive-FNN` = `18,291` params vs. `Adaptive-ExpNet` = `18,291` params (**100% exact parity**).
- **Controller Autograd Check (`float64`, $\epsilon = 10^{-6}$):** Autograd `-3.512328e-5` vs. Central FD `-3.512324e-5` (**rel. err `1.30e-6`**).
