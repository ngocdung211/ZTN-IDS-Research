# CP2 — Implementation Guide & Architecture Walkthrough

**Target Audience:** Intermediate ML / Cybersecurity Researcher  
**Purpose:** Visual, step-by-step guide explaining exactly how we built the **Fixed-Order Fractional Neural Network (`Fixed-FNN`)** and the capacity-matched baselines (`MLP`, `GRU`, `LSTM`), how the Caputo L1 ring buffer works inside PyTorch, how many layers and parameters each model has, and how the online truncated-BPTT training loop runs without data leakage.

---

## 1. High-Level Model Comparison: What Changes Between MLP, GRU, LSTM, and Fixed-FNN?

To make sure our experiments are **100% fair**, all four neural networks use the **exact same Input Encoder, Residual Fusion Layer, and Output Classifier Head** (`StreamingSecurityNet` in `src/fractional_nn.py`). **Only the middle "Memory Core" changes!**

```mermaid
flowchart LR
    X["Scaled Flow Vector x_t<br/>(dim = 16 / 19 / 78 / 200)"] --> ENC["Shared Encoder<br/>Linear(in_dim -> 64)<br/>LayerNorm(64) + GELU"]
    ENC --> E["Embedding e_t (64-dim)"]

    E --> CORE["Swappable Dynamical Core<br/>• MLP: Linear(64->64) + LN + GELU (no state)<br/>• GRU: GRUCell(64, 64) (exponential memory)<br/>• LSTM: LSTMCell(64, 64) (gated cell memory)<br/>• Fixed-FNN: CaputoL1Cell(64, α, L=32) (power-law memory)"]

    E --> ADD(("+ Residual Fusion"))
    CORE --> H["Hidden State h_t (64-dim)"] --> ADD
    ADD --> FN["LayerNorm(64)"] --> HEAD["Output Head<br/>Linear(64 -> 2 logits)<br/>argmax -> {0: Benign, 1: Attack}"]
```

### Exact Layer-by-Layer Architecture & Parameter Count Table (CICIDS2017-1%, `in_dim=19`, `d=64`)

| Component | Online MLP | Online GRU | Online LSTM | **Fixed-FNN (`CaputoL1Cell`, `L=32`)** |
|---|---|---|---|---|
| **1. Input Encoder** | `Linear(19,64)` + `LN(64)` + `GELU` (`1,408` params) | *Identical* (`1,408`) | *Identical* (`1,408`) | *Identical* (`1,408`) |
| **2. Dynamical Core** | `Linear(64,64)` + `LN(64)` + `GELU` (`4,288` params) | `GRUCell(64,64)` (`24,960` params: 3 gates × 2 matrices) | `LSTMCell(64,64)` (`33,280` params: 4 gates × 2 matrices) | `lin_h: Linear(64,64)` (`4,160`) + `lin_e: Linear(64,64, bias=False)` (`4,096`) + `gamma_raw(64)` (`64`) = **`8,320` params** |
| **3. Fusion Norm** | `LayerNorm(64)` (`128` params) | *Identical* (`128`) | *Identical* (`128`) | *Identical* (`128`) |
| **4. Output Head** | `Linear(64,2)` (`130` params) | *Identical* (`130`) | *Identical* (`130`) | *Identical* (`130`) |
| **Total Learnable Params** | **`5,954`** | **`26,626`** | **`34,946`** | **`9,986`** *(2.7× smaller than GRU!)* |
| **Stored State Size (`bs=1`)** | `0` floats | `64` floats (`h`) | `128` floats (`h, c`) | `32 × 64 = 2,048` floats (`H_buf` ring buffer) |
| **Memory Decay Law** | None | Exponential ($e^{-\lambda \Delta t}$) | Exponential / Gated | **Power-Law** ($w_k \propto k^{-1-\alpha}$) |

*(Total trainable parameters across all 4 datasets: Synthetic `d=16`: `9,794`; CICIDS-1% `d=19`: `9,986`; HF-CICIDS `d=78`: `13,762`; ORACLE `d=200`: `21,570`.)*

---

## 2. Inside `CaputoL1Cell`: How the Fractional Ring Buffer Works

Think of `CaputoL1Cell` as a recurrent cell that doesn't just look at the single previous hidden state $h_{t-1}$—it holds a **sliding window ("ring buffer") of the past $L=32$ hidden states** `H_buf = [h_{t-1}, h_{t-2}, ..., h_{t-32}]` and blends them using the **exact mathematical weights** derived from the Caputo fractional derivative of order $\alpha$:

```mermaid
flowchart TD
    BUF["History Ring Buffer H_buf (shape: B x L x 64)<br/>[ h_{t-1},  h_{t-2},  h_{t-3},  ...,  h_{t-L} ]"]
    W["Analytical Caputo L1 Weights w_1 .. w_L<br/>b_j = (j+1)^(1-α) - j^(1-α)<br/>w_k = b_{k-1} - b_k (sum = 1.0)"]

    BUF --> EINSUM["Power-Law History Combination<br/>h_hist = sum_{k=1}^L w_k * h_{t-k}<br/>(torch.einsum 'l,bld->bd')"]
    W --> EINSUM

    BUF --> PREV["Most Recent State h_{t-1}"]
    ET["Current Flow Embedding e_t"] --> VF["Dissipative Vector Field f_theta<br/>f = -softplus(gamma) * h_{t-1}<br/>    + tanh(W_h h_{t-1} + W_e e_t + b)"]
    PREV --> VF

    VF --> SCALE["Fractional Scale Multiplier<br/>eta = Gamma(2 - α) * (dt^α)"]
    EINSUM --> SUM(("+"))
    SCALE --> SUM
    SUM --> HNEW["New Hidden State h_t (B x 64)"]
    HNEW --> SHIFT["Update Ring Buffer Causally:<br/>Prepend h_t, Drop oldest h_{t-L}<br/>next_buf = [ h_t, h_{t-1}, ..., h_{t-L+1} ]"]
```

### Annotated Code Snippet (`src/fractional_nn.py`)

```python
def caputo_l1_weights(alpha: torch.Tensor, horizon: int, dt: float = 0.2):
    j = torch.arange(horizon, dtype=alpha.dtype, device=alpha.device)
    one_minus_a = 1.0 - alpha
    # Critical numerical guard: enforce 0^(1-alpha) = 0 even at exact alpha == 1.0
    j_pow = torch.where(j == 0, torch.zeros_like(j), j.pow(one_minus_a))
    b = (j + 1.0).pow(one_minus_a) - j_pow  # b_0 == 1.0 always!

    if horizon == 1:
        weights = b
    else:
        weights = torch.cat([b[:-1] - b[1:], b[-1:]], dim=0)  # Exact convex sum == 1.0

    # Gamma(2 - alpha) * dt^alpha (smoothly differentiable via torch.lgamma)
    step_scale = torch.exp(torch.lgamma(2.0 - alpha)) * (dt ** alpha)
    return weights, step_scale
```

```python
# One causal step inside CaputoL1Cell.step():
h_prev = h_buf[:, 0, :]                                  # Most recent state h_{t-1}
h_hist = torch.einsum("l,bld->bd", weights, h_buf)       # Power-law weighted past L states
f_val = -F.softplus(self.gamma_raw) * h_prev + torch.tanh(self.lin_h(h_prev) + self.lin_e(e_t))
h_new = h_hist + step_scale * f_val                      # Caputo L1 update
next_buf = torch.cat([h_new.unsqueeze(1), h_buf[:, :-1, :]], dim=1)  # Shift ring buffer
```

### Intuitive Meaning of $\alpha$ (Why We Sweep $\alpha \in \{0.3, 0.5, 0.7, 0.9, 1.0\}$)
- **Small $\alpha$ (e.g., $\alpha = 0.3$):** Slow power-law decay (`w_1 ≈ 0.38`, heavy tail across `h_{t-2}..h_{t-32}`) $\implies$ **strong historical memory**, resists noise, but slower to forget after sudden drift.
- **Large $\alpha$ (e.g., $\alpha = 0.9$):** Fast decay (`w_1 ≈ 0.93`, light tail) $\implies$ **fast adaptation**, weak long-range memory.
- **Integer limit ($\alpha = 1.0$):** `w_1 = 1.0`, `w_2..w_L = 0.0` $\implies$ **standard Euler integer-order network** (zero non-local fractional memory).

---

## 3. Leakage-Free Prequential Training Flow (`run_streaming_neural_model`)

How do we train a stateful fractional network online without (a) leaking future data or (b) letting the backpropagation graph grow to 25,000 steps and run out of RAM? We use **Causal Mini-Batch Truncated BPTT**:

```mermaid
flowchart TD
    P1["Phase 1: Chronological Warm-Start (X_train)<br/>1. Fit CausalOnlineScaler on X_train<br/>2. Slice X_train into chronological seq_len=32 windows<br/>3. Train 12 epochs (Adam lr=1e-3, capped class weights, grad_clip=1.0)<br/>4. Roll hidden ring buffer H_buf through tail of X_train -> live_state"]

    P1 --> P2["Phase 2: Prequential Loop over X_test (t = 0 .. N_test - 1)"]
    P2 --> S1["1. x_scaled = scaler.transform_one(x_t)   (ONLY past stats!)"]
    S1 --> S2["2. Predict y_hat_t = argmax(forward_step(x_scaled, live_state))<br/>(Prediction recorded BEFORE true label y_t is ever seen!)"]
    S2 --> S3["3. True label y_t arrives<br/>scaler.update_one(x_t); append (x_scaled, y_t) to buffer"]
    S3 --> S4{"len(buffer) == 16?"}
    S4 -- "No" --> P2
    S4 -- "Yes (Every 16 flows)" --> S5["4. Truncated BPTT Update:<br/>• Re-run forward_sequence over the 16-flow buffer starting from<br/>  detached pre-batch buffer state_at_buf_start.detach()<br/>• Compute CrossEntropyLoss -> backward() -> clip_grad(1.0) -> Adam.step()<br/>• Detach updated ring buffer -> becomes new live_state<br/>• Clear buffer"]
    S5 --> P2
```

**Why Truncated BPTT Every 16 Samples Works So Well:**
1. **Zero leakage:** Every $\hat{y}_t$ is predicted before $y_t$ is added to the buffer or scaler.
2. **Bounded GPU/CPU memory:** Autograd only unrolls across 16 steps (never 25,000 steps!), while `state_at_buf_start` still carries the fractional ring buffer `H_buf` continuously across the entire stream!
3. **Practical latency:** Cuts backpropagation overhead by ~5× compared to `bs=1` while keeping gradients smooth.

---

## 4. Synthetic Controlled Drift Suite (`src/synthetic_drift.py`)

To test RQ1 (gradual & recurring drift) and Task E (abrupt drift lag) without real-dataset label autocorrelation confounding (`No-Change (Lag-1)` is ~96–99.8% on real datasets!), we created three clean 16-feature nonlinear synthetic benchmarks (`~25%` positive class, i.i.d. within each regime):

- **`synth_gradual` (`1,000` train / `8,000` test):** Concept A (`0..2000`) → linear probabilistic transition A→B (`2000..5000`) → Concept B (`5000..8000`).
- **`synth_recurring` (`1,200` train / `9,500` test):** `A1` (`0..2000`) → `B1` (`2000..4500`) → **`A2` returns (`4500..7000`)** → **`B2` returns (`7000..9500`)**.
- **`synth_abrupt` (`1,000` train / `8,500` test):** Sudden nonlinear boundary switches `A` (`0..2500`) → `B` (`2500..5500`) → `C` (`5500..8500`).
