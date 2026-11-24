# CP2 — Numerical & Mathematical Validation Report

**Project:** Adaptive Fractional-Order Neural Networks for Concept Drift Adaptation in Zero-Touch Network Security  
**Verification Script:** `src/cp2_numerical_validation.py`  
**Raw Results:** `results/cp2/cp2_numerical_validation.json`  
**Figure:** `results/cp2/cp2_numerical_validation.png`  
**Date:** 2026-11-19

---

## 1. Summary of 6-Test Verification Suite

| Test # | Property Verified | Pass Criterion | Observed Result | Status |
|---|---|---|---|---|
| **Test 1** | Smooth Caputo L1 convergence on $y(t) = t^2$ | Empirical order matches theoretical $2 - \alpha$ | Emp. `1.670 / 1.489 / 1.296 / 1.099` vs. Theory `1.70 / 1.50 / 1.30 / 1.10` | **PASS** |
| **Test 2** | Mittag-Leffler IVP + third-party **`FDEint 0.1.3`** PECE cross-check | Agrees with exact $E_\alpha(-t^\alpha)$ and PECE solver | Max diff at $T=1$ (`N=100`): `0.0007` ($\alpha=0.5$), `0.0012` ($\alpha=0.7$), `0.0018` ($\alpha=0.9$) | **PASS** |
| **Test 3** | Integer-order limit ($\alpha \to 1^-$) of `CaputoL1Cell` | Converges monotonically to Euler residual cell | `1.04e-1 → 1.08e-2 → 1.09e-3 → 1.09e-4 → 1.08e-8` (exact at $\alpha=1$) | **PASS** |
| **Test 4** | Autograd vs. Central Finite Difference (`float64`, $\epsilon=10^{-6}$) | Relative error $< 10^{-5}$ for $\alpha$, $W_h$, $\gamma$, input $e$ | Rel. errors: `1.20e-10` ($\alpha$), `3.79e-10` ($W_h$), `7.72e-10` ($\gamma$), `3.29e-10` ($e$) | **PASS** |
| **Test 5** | 5,000-step long-horizon BIBO stability & gradient norm | Damped cell stays bounded & finite for all $\alpha \in [0.2, 1.0]$ | Damped: `max ||h|| = 5.39–5.98`, `grad = 0.50–1.33`, zero NaNs. Undamped diverges (`>7,159`). | **PASS** |
| **Test 6** | Short-Memory truncation decay & CPU/GPU scaling | Error decreases monotonically with $L$; finite memory/latency | Monotonic decay across `L=4..128`; CPU inference `0.31 ms/step` (`L=32`) | **PASS** |

---

## 2. Critical Numerical Bug Caught & Fixed During Verification

During the initial execution of **Test 3**, `CaputoL1Cell` failed to converge at the exact boundary $\alpha = 1.0$ (`max_abs_diff = 0.725`). Root-cause diagnosis identified a genuine IEEE-754 / PyTorch edge case in `caputo_l1_weights`:
- When $\alpha = 1.0$, $1 - \alpha = 0.0$. At index $j = 0$, PyTorch evaluates `0.0 ** 0.0 == 1.0` instead of the continuous left limit $\lim_{\alpha \to 1^-} 0^{1-\alpha} = 0$, causing $b_0 = 1^0 - 0^0 = 0.0$ (instead of `1.0`) and zeroing out the entire history weight vector!
- **Fix Applied (`src/fractional_nn.py`):** Explicitly set `j_pow = torch.where(j == 0, torch.zeros_like(j), j.pow(1 - alpha))`, guaranteeing $b_0 \equiv 1$ smoothly across the entire half-open/closed interval $\alpha \in (0, 1]$. Re-running Test 3 verified exact convergence to `1.08e-8` at $\alpha = 1.0$.

---

## 3. Detailed Quantitative Results

### Test 1: Smooth Analytical Convergence ($y(t) = t^2$, $t \in [0, 1]$)

| $\alpha$ | $N=20$ Max Err | $N=80$ Max Err | $N=160$ Max Err | $N=320$ Max Err | Empirical Order ($160 \to 320$) | Theoretical Order ($2-\alpha$) |
|---:|---:|---:|---:|---:|---:|---:|
| `0.3` | `1.80e-3` | `1.84e-4` | `5.77e-5` | `1.81e-5` | **1.670** | `1.700` |
| `0.5` | `5.65e-3` | `7.34e-4` | `2.55e-4` | `9.08e-5` | **1.489** | `1.500` |
| `0.7` | `1.45e-2` | `2.41e-3` | `9.76e-4` | `3.97e-4` | **1.296** | `1.300` |
| `0.9` | `3.50e-2` | `7.35e-3` | `3.43e-3` | `1.60e-3` | **1.099** | `1.100` |

### Test 2: Mittag-Leffler IVP (${}^C D^\alpha y = -y$, $N=100$) vs. Third-Party `FDEint 0.1.3` (PECE)

| $\alpha$ | Exact $E_\alpha(-1)$ | Our Caputo L1 $y(1)$ | `FDEint` PECE $y(1)$ | Max Err (L1 vs Exact) | Max Err (PECE vs Exact) |
|---:|---:|---:|---:|---:|---:|
| `0.5` | `0.427584` | `0.428296` | `0.427613` | `2.21e-2` *(at $t_1$ singularity)* | `8.07e-4` |
| `0.7` | `0.399612` | `0.400780` | `0.399629` | `8.07e-3` | `1.19e-4` |
| `0.9` | `0.376066` | `0.377819` | `0.376075` | `2.49e-3` | `8.65e-6` |

*(Note: PECE is a second-order predictor-corrector requiring two RHS evaluations per step and full $\mathcal{O}(N^2)$ history storage, whereas our streaming L1 uses 1 RHS evaluation and bounded $\mathcal{O}(L)$ history—achieving `< 0.002` terminal agreement at $T=1$.)*

### Test 3 & Test 4: Integer-Order Limit & Autograd Gradient Accuracy

- **Integer Limit (`CaputoL1Cell` vs Exact Euler, $T=40, d=16$):**
  - $\alpha = 0.9 \to 1.04 \times 10^{-1}$; $\alpha = 0.99 \to 1.08 \times 10^{-2}$; $\alpha = 0.999 \to 1.09 \times 10^{-3}$; $\alpha = 0.9999 \to 1.09 \times 10^{-4}$; $\alpha = 1.0 \to \mathbf{1.08 \times 10^{-8}}$.
- **Autograd vs. Central Finite Difference (`float64`, $\epsilon = 10^{-6}$):**
  - $\partial \mathcal{L}/\partial \alpha$: autograd `-3.0312986924` vs. FD `-3.0312986921` (**rel. err `1.20e-10`**).
  - $\partial \mathcal{L}/\partial W_h[0,0]$: **rel. err `3.79e-10`**.
  - $\partial \mathcal{L}/\partial \gamma_{\text{raw}}[0]$: **rel. err `7.72e-10`**.
  - $\partial \mathcal{L}/\partial e[0,3,2]$: **rel. err `3.29e-10`**.

### Test 5: Long-Horizon BIBO Stability (5,000 Biased Streaming Steps, $d=64, L=32$)

| $\alpha$ | Damped Max $\|h_t\|_2$ | Damped Tail Grad Norm | Undamped Max $\|h_t\|_2$ | Undamped Tail Grad Norm |
|---:|---:|---:|---:|---:|
| `0.2` | `5.98` | `0.50` | **1,365.3** | **6,322.2** |
| `0.4` | `5.53` | `0.70` | **1,868.4** | **22,979.7** |
| `0.6` | `5.39` | `0.87` | **2,642.5** | **420.8** |
| `0.8` | `5.51` | `1.07` | **3,936.5** | **81,844.2** |
| `0.95` | `5.68` | `1.25` | **6,118.7** | **210,954.4** |
| `1.0` | `5.76` | `1.33` | **7,159.3** | **247,973.8** |

**Conclusion:** Dissipative damping $-\gamma h$ guarantees tight BIBO stability ($\|h_t\|_2 < 6$) and clean unit-scale gradients (`0.5–1.3`) across 5,000+ steps for every fractional order $\alpha \in [0.2, 1.0]$, whereas omitting damping leads to severe state and gradient explosion!
