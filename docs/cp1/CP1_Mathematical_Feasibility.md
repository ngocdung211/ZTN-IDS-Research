# CP1 — Mathematical & Computational Feasibility Assessment

**Project:** Adaptive Fractional-Order Neural Networks for Concept Drift Adaptation in Zero-Touch Network Security  
**Date:** 2026-11-19  
**Verification Script:** `src/math_feasibility_check.py`  
**Raw Verification Artifacts:** `results/cp1/math_feasibility_results.json`

---

## 1. Mathematical Foundations: Candidate Fractional Neural Dynamics

### 1.1 Continuous-Time Caputo Formulation (Fixed Order)
Consider a neural hidden state $h(t) \in \mathbb{R}^d$ driven by network traffic observations $x(t) \in \mathbb{R}^p$:
$$
{}^C D_{0^+}^\alpha h(t) = f_\theta(h(t), x(t)), \quad h(0) = h_0, \quad \alpha \in (0, 1],
$$
where the left-sided **Caputo fractional derivative** of order $\alpha \in (0, 1)$ is defined as (Podlubny, 1999):
$$
{}^C D_{0^+}^\alpha h(t) = \frac{1}{\Gamma(1 - \alpha)} \int_0^t \frac{h'(\tau)}{(t - \tau)^\alpha}\, d\tau.
$$

**[Established Fact]** Equivalent Volterra integral formulation:
$$
h(t) = h(0) + \frac{1}{\Gamma(\alpha)} \int_0^t (t - \tau)^{\alpha - 1} f_\theta(h(\tau), x(\tau))\, d\tau.
$$

**Key Mathematical Properties Relevant to Concept Drift:**
1. **Genuine Non-Local Power-Law Memory:** Unlike integer-order ODEs ($\alpha = 1$, Markovian) or leaky integrators / GRUs (exponential kernel $e^{-\lambda (t-\tau)}$), the Caputo operator integrates past dynamics weighted by the algebraic (power-law) kernel $(t - \tau)^{\alpha - 1} / \Gamma(\alpha)$. Smaller $\alpha \in (0, 1)$ produces heavier tails (slower forgetting / stronger historical retention), whereas $\alpha \to 1^-$ recovers local, memoryless integer-order dynamics.
2. **Physical Initial Conditions:** Unlike the Riemann–Liouville derivative, the Caputo derivative accepts classical initial conditions $h(0) = h_0$ and satisfies ${}^C D^\alpha c = 0$ for any constant state $c$, making it well-suited for neural hidden states.
3. **Rejection of Conformable Operators:** Following Tarasov (2018) and Ortigueira & Machado (2015), conformable derivatives $T_\alpha h(t) = t^{1-\alpha} h'(t)$ are strictly **local** and carry zero hereditary memory; they are **excluded** from this research.

---

## 2. Numerical Discretizations for Discrete-Time Streaming

Network security telemetry arrives as a discrete sequence $\{x_n\}_{n=0}^T$ (step size $h > 0$). Three rigorous discretizations are evaluated:

### 2.1 L1 Caputo Discretization (Lin & Xu, 2007; Sun & Wu, 2006)
On a uniform grid $t_n = n h$:
$$
{}^C D_{0^+}^\alpha h(t_n) \approx \frac{h^{-\alpha}}{\Gamma(2 - \alpha)} \left[ b_0 h_n - \sum_{k=1}^{n-1} (b_{n-1-k} - b_{n-k}) h_k - b_{n-1} h_0 \right],
$$
where $b_j = (j+1)^{1-\alpha} - j^{1-\alpha}$ ($b_0 = 1$, $b_j > 0$, strictly decreasing, telescoping sum $\sum_{k=1}^{n-1}(b_{n-1-k}-b_{n-k}) + b_{n-1} = 1$). Solving explicitly (forward-Euler-style RHS) for $h_n$:
$$
h_n = \sum_{k=1}^{n-1} (b_{n-1-k} - b_{n-k}) h_k + b_{n-1} h_0 + \Gamma(2-\alpha) h^\alpha f_\theta(h_{n-1}, x_n).
$$
- **Positivity & Convexity:** All history weights $w_{n,k} = b_{n-1-k} - b_{n-k} > 0$ sum to $1$, yielding an exact **convex power-law combination** of past states plus the scaled fractional innovation $\Gamma(2-\alpha) h^\alpha f_\theta$. As $\alpha \to 1^-$, $b_0 = 1$ and $b_j \to 0$ for $j \ge 1$, recovering standard Euler $h_n = h_{n-1} + h f_\theta(h_{n-1}, x_n)$!
- **Differentiability:** Fully smooth wrt $\alpha \in (0, 1]$ via `torch.lgamma` and `pow`.

### 2.2 Grünwald–Letnikov (GL) Discretization
$$
{}^{GL} D_h^\alpha h_n = h^{-\alpha} \sum_{j=0}^{n} (-1)^j \binom{\alpha}{j} h_{n-j}, \quad c_0 = 1,\; c_j = \left(1 - \frac{\alpha + 1}{j}\right) c_{j-1}.
$$
Setting ${}^{GL} D_h^\alpha (h_n - h_0) = f_\theta(h_{n-1}, x_n)$ yields:
$$
h_n = h_0 - \sum_{j=1}^{n} c_j (h_{n-j} - h_0) + h^\alpha f_\theta(h_{n-1}, x_n),
$$
where $-c_j > 0$ for all $j \ge 1$ and $\alpha \in (0, 1)$, decaying asymptotically as $\frac{\alpha}{\Gamma(1-\alpha)} j^{-1-\alpha}$.

### 2.3 Bounded Memory for Infinite ZTN Streams: Short-Memory Principle vs. Sum-of-Exponentials (SOE)
Naive full-history convolution requires $\mathcal{O}(n)$ work per step ($\mathcal{O}(T^2)$ total) and $\mathcal{O}(T d)$ memory—infeasible for continuous 24/7 ZTN streams. Two mathematically grounded remedies exist:
1. **Short-Memory Principle (Podlubny, 1999):** Truncate history to a sliding window of length $L$ ($t_n - Lh$ to $t_n$), yielding $\mathcal{O}(L d)$ memory and $\mathcal{O}(L d)$ work per step, with truncation error bounded by $\mathcal{O}(L^{-\alpha})$. Critically, to remain a genuine truncated Caputo/GL operator (and not an arbitrary weighted average), weights **must** follow the exact analytical L1 ($b_{j-1}-b_j$, tail weight $b_{L-1}$) or GL ($-c_j$) coefficients derived from the fractional derivative.
2. **Sum-of-Exponentials (SOE) Fast Kernel Approximation (Jiang et al., 2017):** Approximates the weakly singular kernel $t^{-1-\alpha} \approx \sum_{m=1}^M \omega_m e^{-s_m t}$ over $[\Delta t, T_{\max}]$ using $M = \mathcal{O}(\log T_{\max})$ geometric poles, reducing memory to $\mathcal{O}(M d)$ and per-step cost to $\mathcal{O}(M d)$ while preserving power-law decay over decades of time scales.

---

## 3. Variable-Order (VO) Fractional Operators: Critical Caveat for CP3

**[Mathematical Assumption / Warning]** Replacing a constant $\alpha$ with $\alpha_t$ inside a constant-order solver does **not** automatically define a unique or valid variable-order fractional differential equation! As shown by Coimbra (2003), Sun et al. (2019), and Patnaik et al. (2020), three distinct Caputo-type variable-order definitions exist:
- **Type-I (Current-Time Order $\alpha(t)$):**
  $$
  {}^{C1} D_{0^+}^{\alpha(t)} h(t) = \frac{1}{\Gamma(1 - \alpha(t))} \int_0^t \frac{h'(\tau)}{(t - \tau)^{\alpha(t)}}\, d\tau.
  $$
  *Physical/Drift Meaning:* At time $t$, the model re-evaluates its entire memory kernel using the **current** order $\alpha(t)$. When abrupt drift occurs and $\alpha(t) \to 1^-$, historical weights $(b_{j-1}(\alpha_t) - b_j(\alpha_t))$ collapse rapidly toward $0$ for $j \ge 2$, enabling **immediate shedding of stale memory**! Its L1 discretization (Zhao, Sun, & Karniadakis, 2015) uses $b_j(\alpha_n) = (j+1)^{1-\alpha_n} - j^{1-\alpha_n}$, which remains convex, positive, and convergent.
- **Type-II (History-Time Order $\alpha(\tau)$):** Kernel exponent depends on when each past event $\tau$ occurred: $(t - \tau)^{-\alpha(\tau)}$.
- **Type-III (Lag-Dependent Order $\alpha(t-\tau)$):** Kernel depends on elapsed lag.

**Preliminary Design Implication (for CP3):** Type-I Caputo variable-order dynamics (`alpha_n = g_phi(z_n)` computed causally from pre-step drift/error statistics) has both (i) a well-established convergent L1 numerical scheme (Zhao et al., 2015) and (ii) direct operational semantics for concept drift: raising $\alpha_n \to 1$ during abrupt drift discards stale history; lowering $\alpha_n$ during stable/recurring regimes engages heavy-tailed power-law retention.

---

## 4. Local Empirical Verification Results (PyTorch 2.14.0+cu132, RTX 3060)

We verified numerical accuracy, integer-order limit behavior, PyTorch autograd correctness, and streaming latency directly in `src/math_feasibility_check.py` on the benchmark linear Caputo IVP:
$$
{}^C D_{0^+}^\alpha y(t) = -\lambda y(t), \quad y(0) = 1, \quad \lambda = 1, \quad t \in [0, 1],
$$
whose exact analytical solution is the **Mittag-Leffler function** $y(t) = E_\alpha(-t^\alpha)$.

### 4.1 Discretization Convergence Against Exact Mittag-Leffler Solution

| $\alpha$ | $N=20$ ($h=0.05$) L1 Max Err | $N=40$ L1 Max Err | $N=80$ L1 Max Err | $N=160$ L1 Max Err | $N=160$ GL Max Err | Empirical L1 Order ($80 \to 160$) | Theoretical Order (Non-Smooth $t^\alpha$) |
|---|---|---|---|---|---|---|---|
| `0.5` | `0.04423` | `0.03320` | `0.02448` | `0.01783` | `0.01004` | **0.457** | `0.50` |
| `0.7` | `0.02454` | `0.01525` | `0.00943` | `0.00581` | `0.00303` | **0.698** | `0.70` |
| `0.9` | `0.01106` | `0.00583` | `0.00306` | `0.00161` | `0.00110` | **0.929** | `0.90` |
| `0.999` | `0.00902` | `0.00455` | `0.00229` | `0.00115` | `0.00115` | ~`1.00` | `1.00` |

- **Result:** Both L1 and GL monotonically converge to $E_\alpha(-t^\alpha)$ at the exact theoretical $\mathcal{O}(h^\alpha)$ rate expected on a uniform grid for weakly singular solutions $y'(t) \sim t^{\alpha-1}$.
- **Integer-Order Limit Check:** At $\alpha = 0.999, N = 160$, $\max_t |y_{L1}(t) - e^{-t}| = \mathbf{0.00121}$ ($y(1) = 0.36909$ vs. $e^{-1} = 0.36788$).

### 4.2 PyTorch Autograd Gradient Verification (Double Precision, $N=40, \alpha=0.7$)

| Parameter | Autograd Gradient | Central Finite Difference ($\epsilon = 10^{-6}$) | Relative Error | Status |
|---|---|---|---|---|
| $\partial \mathcal{L} / \partial \alpha$ | `8.1995599943` | `8.1995599919` | **`2.99e-10`** | **PASS** |
| $\partial \mathcal{L} / \partial \lambda$ | `-11.5124049322` | `-11.5124049245` | **`6.71e-10`** | **PASS** |

### 4.3 Per-Step Streaming Latency & Memory Overhead ($d=64$, `batch_size=1`, 1,000 steps)

| Operator / Memory Scheme | State Floats ($d=64$) | CPU Latency (ms/step) | CUDA RTX 3060 Latency (ms/step, `bs=1`) | ZTN Budget Comparison (Ref. SH-CASH = `0.50 ms`) |
|---|---|---|---|---|
| Integer Leaky Integrator ($L=1$) | `64` | `0.021 ms` | `0.336 ms` | 23.8× faster (CPU) |
| Short-Memory Caputo L1 ($L=16$) | `1,024` | `0.056 ms` | `0.365 ms` | 8.9× faster (CPU) |
| Short-Memory Caputo L1 ($L=64$) | `4,096` | `0.057 ms` | `0.292 ms` | 8.8× faster (CPU) |
| Short-Memory Caputo L1 ($L=256$) | `16,384` | `0.060 ms` | `0.275 ms` | 8.3× faster (CPU) |
| SOE Recursive Kernel ($M=12$ modes) | `768` | `0.040 ms` | `0.216 ms` | 12.5× faster (CPU) |

**Key Engineering Insights:**
1. **CPU vs. GPU for Single-Sample Streaming:** For `batch_size = 1` online inference, CPU execution (`0.04–0.06 ms/step`) is ~5× faster than GPU due to CUDA kernel-launch latency (`~0.22–0.36 ms/step`). GPU acceleration will shine during batched initial training and mini-batch online updates.
2. **Feasibility Conclusion:** A genuine, differentiable Caputo L1 / GL fractional neural dynamical cell with Short-Memory ($L \le 256$) or SOE ($M = 12$) is **mathematically sound, numerically verified, and well within ZTN real-time inference budgets** (`< 0.1 ms/step` forward pass on CPU). Existing PyTorch libraries (`torchfde`, `FDEint`) will also be evaluated in CP2 before deciding whether to wrap them or use a verified custom streaming L1/SOE module tailored for online step-by-step state evolution (since `torchfde`/`FDEint` target offline fixed-interval trajectory integration rather than streaming ring-buffered online inference).
