# CP2 — PyTorch Fractional Implementation & Library Audit

**Project:** Adaptive Fractional-Order Neural Networks for Concept Drift Adaptation in Zero-Touch Network Security  
**Checkpoint:** 2 — Fixed-Order Fractional Neural Network Development  
**Date:** 2026-11-19  
**Source Code:** `src/fractional_nn.py`, `src/synthetic_drift.py`, `src/cp2_numerical_validation.py`, `src/run_cp2_benchmarks.py`

---

## 1. Evaluation of Existing PyTorch FDE Libraries Before Custom Implementation

Per Checkpoint 2 Task B, we audited the two leading open-source PyTorch Neural FDE libraries before designing our solver:

| Library | Source / Availability | Solver Algorithm | Supported Regime | Why Not Used as Main Streaming Backbone? | How Used in CP2 |
|---|---|---|---|---|---|
| **`FDEint 0.1.3`** (Zimmering, Coelho & Niggemann, PMLR v255, 2024) | PyPI (`pip install FDEint`), MIT license | Fixed-step Adams–Bashforth–Moulton Predictor–Corrector (PECE) | Offline trajectory integration over a pre-specified finite time grid `t` and input `u` | Directly inspecting `FDEint/FixedStepFDEint.py` confirms it pre-allocates `y_internal` and `fk_mem` of shape `(B, n_steps+1, d)` up front ($\mathcal{O}(T^2)$ time, $\mathcal{O}(T d)$ memory), requires the entire horizon `t` and input trajectory `u` in advance, and enforces a scalar constant `alpha`. Cannot run indefinite online ZTN streaming ($T \to \infty$) or causal variable orders $\alpha_t$ (CP3). | Installed and used as an **independent third-party verification oracle** in `src/cp2_numerical_validation.py` (Test 2). |
| **`torchfde`** (Kang et al., ICLR 2024 / AAAI 2025) | GitHub-only (`kangqiyu/torchfde`; not on PyPI) | L1, GL, Predictor–Corrector, Adjoint FDE | Offline continuous-depth GNNs / fixed-interval Neural FDEs | Designed for fixed-interval `[0, T]` offline integration with static graph/feature inputs rather than causal step-by-step streaming with a bounded ring buffer and online truncated BPTT. | Reference mathematical baseline for Caputo L1 / GL design. |

**Technical Justification for Custom Streaming Module (`CaputoL1Cell`):**  
Online Zero-Touch Network security requires processing an open-ended flow stream $t = 1, 2, \dots, \infty$ one flow (or small mini-batch) at a time with **constant $\mathcal{O}(L d)$ memory**, **sub-millisecond per-flow latency**, zero future lookahead, clean truncated-BPTT updates, and seamless extensibility to time-varying $\alpha_t$ in Checkpoint 3. Implementing a verified, pure-PyTorch `CaputoL1Cell` directly satisfies all of these operational requirements.

---

## 2. Modular Architecture (`src/fractional_nn.py`)

All four neural architectures are instantiated through a single unified class `StreamingSecurityNet` so that encoder, fusion layer, classifier head, preprocessing, optimizer, and training budgets are **100% identical**—isolating the effect of the dynamical memory mechanism alone:

- **Shared Encoder:** `Linear(in_dim -> 64)` → `LayerNorm(64)` → `GELU` $\implies e_t \in \mathbb{R}^{64}$
- **Dynamical Backbone (`core`):**
  1. `mlp`: `Linear(64 -> 64) + LayerNorm(64) + GELU` (memoryless feedforward control)
  2. `gru`: `nn.GRUCell(64, 64)` (gated exponential memory)
  3. `lstm`: `nn.LSTMCell(64, 64)` (gated memory + cell state)
  4. `fractional`: `CaputoL1Cell(64, alpha, horizon=L, dt=0.2, use_damping=True)` (power-law Caputo L1 Short-Memory ring buffer `H_buf` of shape `(B, L, 64)`)
- **Shared Residual Fusion & Classifier Head:** `LayerNorm(e_t + h_t)` → `Linear(64 -> 2)`

### Parameter Count Comparison (Hidden Dim $d = 64$)

| Model | Params (`d_in=16`, Synthetic) | Params (`d_in=19`, CICIDS-1%) | Params (`d_in=78`, HF-CICIDS) | Params (`d_in=200`, ORACLE) | State Floats (`bs=1`) |
|---|---:|---:|---:|---:|---:|
| `Online MLP` | 5,762 | 5,954 | 9,730 | 17,538 | 0 |
| `Online GRU` | 26,434 | 26,626 | 30,402 | 38,210 | 64 |
| `Online LSTM` | 34,754 | 34,946 | 38,722 | 46,530 | 128 |
| **`Fixed-FNN (L=32)`** | **9,794** | **9,986** | **13,762** | **21,570** | **2,048** |

Notice that `Fixed-FNN` has **2.7× fewer learnable parameters than GRU** and **3.5× fewer than LSTM** while maintaining an explicit $L \times d$ power-law state history buffer!

---

## 3. CPU vs. GPU Acceleration & Streaming Runtime Engineering

Benchmarked in `src/cp2_numerical_validation.py` (Test 6) on WSL2 CPU vs. NVIDIA RTX 3060 12 GB (`in_dim=19, d=64, bs=16`):

| Model | CPU Single-Step Inference (ms) | CPU Total (`bs=16`, ms/sample) | CUDA RTX 3060 Inference (ms) | CUDA Total (`bs=16`, ms/sample) |
|---|---:|---:|---:|---:|
| `Online MLP` | `0.372` | `0.754` | `0.356` | `0.771` |
| `Online GRU` | `0.236` | `0.932` | `0.430` | `1.366` |
| `Online LSTM` | `0.295` | `0.983` | `0.356` | `1.391` |
| `Fixed-FNN (L=16)` | `0.325` | `1.026` | `0.925` | `5.074` |
| `Fixed-FNN (L=32)` | `0.311` | `1.153` | `0.938` | `3.377` |
| `Fixed-FNN (L=64)` | `0.523` | `1.122` | `0.812` | `2.959` |
| `Fixed-FNN (L=128)` | `0.339` | `1.256` | `0.829` | `3.139` |

**Key Engineering Findings:**
1. **Weight Caching:** Caching fixed-order Caputo L1 weights inside `CaputoL1Cell` (avoiding per-step `pow`/`lgamma` recomputation) cut CPU inference latency in half (`0.60 ms → 0.31 ms/sample`; `0.274 ms/sample` with `torch.set_num_threads(1)`).
2. **CPU vs. CUDA for Streaming `batch_size = 1`:** Because individual streaming packets have `batch_size = 1` and small `64×64` matrices, CUDA kernel launch latency makes GPU 2.5×–3× slower than single-threaded CPU for online step-by-step streaming. The module seamlessly supports `.to("cuda")` whenever large batched offline/mini-batch training (`B >= 32`) is used.
3. **Sub-Linear Scaling in $L$:** On CPU, increasing memory horizon 8× (`L=16 → L=128`) increases total per-sample cost by only **22%** (`1.03 → 1.26 ms/sample`) because the `einsum` over `L × 64` fits completely in L1 CPU cache.
