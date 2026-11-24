# CP2 — Failure Analysis & Limitations of Fixed-Order Fractional Dynamics

**Project:** Adaptive Fractional-Order Neural Networks for Concept Drift Adaptation in Zero-Touch Network Security  
**Probe Data:** `results/cp2/cp2_failure_analysis.json`, `results/cp2/cp2_numerical_validation.json`  
**Date:** 2026-11-19

---

## 1. Documented Failure Modes & Unsuccessful Configurations

Per scientific integrity standards, we systematically provoked, quantified, and diagnosed five concrete failure modes of Fixed-Order Fractional Neural Networks rather than hiding unfavorable results.

### Failure Mode 1: Catastrophic State Explosion Without Dissipative Damping (`use_damping=False`)
- **Experiment:** Removed $-\gamma h$ from `CaputoL1Cell` (`f_theta = tanh(W_h h + W_e e + b)` only) and tested both a 5,000-step biased input stream (`Test 5`) and real `cicids2017_0.01km` traffic (`Task E Probe 1`).
- **Observed Failure:**
  - On 5,000 synthetic biased steps: `max ||h_t||` exploded from **`5.39–5.98`** (damped) to **`1,365–7,159`** (undamped), and BPTT gradient norms exploded to **`247,974`**!
  - On real `cicids2017_0.01km`: `max ||h_t||` exploded **742×** (`15.11 → 11,214.39`), causing Macro-F1 to crash **`-9.23 pp`** (`94.82% → 85.59%`).
- **Root Cause & Mitigation:** Because Caputo power-law weights sum to `1` (an integrator without exponential leakage), any non-zero mean drift in `tanh(...)` integrates monotonically without bound. Learnable positive damping $-\text{softplus}(\gamma_{\text{raw}})\odot h$ completely eliminates this failure (`max ||h_t|| <= 15.6`, zero NaNs across all runs).

### Failure Mode 2: Severe Adaptation Lag on Synthetic Abrupt & Recurring Drift (Un-Gated Residual Dominance + Small `dt`)
- **Experiment:** On `synth_abrupt` and `synth_recurring` (where concepts switch abruptly between orthogonal nonlinear boundaries), `Fixed-FNN` (`dt=0.2`) scored `61.8–65.2%` Macro-F1 vs `Online MLP` (`76.6–77.8%`) and `Online GRU` (`72.7–74.7%`). In `cp2_synthetic_drift_curves.png`, `Fixed-FNN` remained stuck near `~43%` across the entire first abrupt shift `B1` (`2,500` steps!).
- **Root Cause Diagnosis (Verified by `dt` Sweep Probe):**
  1. **Step-size under-scaling (`dt = 0.2`):** Increasing `dt` monotonically accelerated abrupt adaptation on `synth_abrupt`:
     | `dt` | `0.1` | `0.2` | `0.5` | `1.0` | `2.0` |
     |---|---:|---:|---:|---:|---:|
     | `synth_abrupt` Macro-F1 (%) | `62.00` | `62.75` | `64.19` | `66.01` | **`68.11`** |
     | Post-Drift Macro-F1 (%) | `40.93` | `41.51` | `41.67` | `41.60` | **`44.18`** |
  2. **Un-gated Fusion Norm Imbalance:** In `StreamingSecurityNet`, `||h_t||_2 ≈ 15.5` is **2.4× larger** than `||e_t||_2 ≈ 6.4` (whereas `GRU` and `LSTM` maintain `||h_t||_2 ≈ 3.6–6.5` via bounded sigmoid gates!). Consequently, `LayerNorm(e_t + h_t)` is dominated by sluggish historical state $h_t$, suppressing the instantaneous observation $e_t$ immediately after an abrupt regime flip!
- **Architectural Lesson for CP3:** Checkpoint 3 must (a) **normalize or gate the fractional state contribution** (`e_t + gate * LayerNorm(h_t)`) so $h_t$ cannot drown out $e_t$, (b) **raise $\alpha_t \to 1^-$** (shedding stale history) and optionally increase effective responsiveness when drift is detected, and (c) tune `dt` / damping properly!

### Failure Mode 3: Stale Long-Tail Memory Penalty on Bursty Real Traffic (Horizon $L$ Sweep)
- **Experiment:** Swept Short-Memory horizon $L \in \{8, 32, 64, 128\}$ at fixed $\alpha = 0.5$:
  | Horizon $L$ | `synth_recurring` Macro-F1 (%) | `cicids2017_0.01km` Macro-F1 (%) | CPU Latency (ms/sample) |
  |---:|---:|---:|---:|
  | `8` | `62.18` | **`95.29`** *(matches MLP `95.36%`, beats GRU `94.77%`!)* | `1.12–1.19` |
  | `32` | `62.36` | `94.82` | `1.17–1.19` |
  | `64` | **`62.42`** | `94.24` | `1.16–1.21` |
  | `128` | `62.06` | `94.28` | `1.14–1.18` |
- **Diagnosis:** On bursty CICIDS2017 traffic, a **fixed** long horizon (`L = 64..128`) at fixed $\alpha = 0.5$ retains pre-burst benign state too long, costing `-1.05 pp` Macro-F1 relative to `L = 8` (`95.29%`). Conversely, `synth_recurring` peaks at `L = 64`! This proves quantitatively that **fixed-horizon, fixed-order memory forces an unavoidable trade-off** that only an adaptive mechanism can resolve.

### Failure Mode 4: Mini-Batch Cadence Collapse on High-Dimensional Sparse-Transition Streams (`ORACLE RF`)
- **Experiment:** At `bs=16`, ALL four neural models collapse on `oracle_rf_100_0.01` (`MLP 45.6%`, `GRU 45.7%`, `LSTM 45.9%`, `Fixed-FNN 48.0%`) because each unseen rogue device appears for only `146–278` rows (`9–17` mini-batch steps), leaving insufficient gradient updates before the device disappears.
- **Verification (`bs=4` Probe):** Reducing update cadence to `bs=4` dramatically rescues performance—and reveals a **major fractional advantage**: `MLP 56.01%` → `GRU 61.29%` → `Fixed-FNN (α=0.5) 66.18%` → **`Fixed-FNN (α=0.9) 70.36%`**!

### Failure Mode 5: Computational Overhead of Truncated-BPTT Through Ring-Buffer Slices
- **Observed Overhead:** Total CPU streaming cost (`bs=16`) of `Fixed-FNN (L=32)` is `1.12–1.21 ms/sample` (vs `0.51–0.53 ms` MLP, `0.88–0.90 ms` GRU, `0.066 ms` ARF-3).
- **Breakdown:** Forward inference alone is **`0.27–0.31 ms/sample`** (within the `0.50 ms` ZTN budget!), whereas backpropagating through 16 sequential ring-buffer `torch.cat` allocations accounts for `~0.85 ms/sample`. Optimizing ring-buffer indexing or evaluating a **Sum-of-Exponentials (SOE)** recursive kernel in CP3 can reduce update overhead significantly.

### Failure Mode 6 (Caught & Fixed in Numerical Verification): Exact Boundary Discontinuity at $\alpha = 1.0$
- Naive `j.pow(1 - alpha)` evaluates `0.0 ** 0.0 == 1.0` at $j=0, \alpha=1.0$, silently zeroing all history weights. Fixed cleanly via `torch.where(j == 0, 0, j.pow(1 - alpha))` and verified to `1.08e-8` accuracy against exact Euler dynamics.
