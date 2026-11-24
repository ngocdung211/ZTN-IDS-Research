# CP3 — Implementation Guide & Architecture Walkthrough

**Target Audience:** Intermediate ML / Cybersecurity Researcher  
**Purpose:** Visual, step-by-step guide explaining how our **Proposed Drift-Aware Adaptive Fractional-Order Neural Network (`Adaptive-FNN`)** works, how it fixes the CP2 "loud memory" problem, how the causal drift monitor turns the $\alpha_t$ dial automatically, and how we built the **exact non-fractional twin (`Adaptive-ExpNet`)** for a clean scientific ablation.

---

## 1. Complete Architecture Flow (`AdaptiveFractionalSecurityNet`)

```mermaid
flowchart TD
    X["Arriving Flow x_t<br/>(causally standardized by CausalOnlineScaler)"] --> ENC["Shared Input Encoder<br/>Linear(in_dim -> 64) + LayerNorm(64) + GELU"]
    ENC --> E["Flow Embedding e_t (64-dim)"]

    MON["Causal Drift Monitor (Steps 0..t-1 ONLY!)<br/>z_t = [ema_err_short, ema_err_long,<br/>       error_surge, adwin_trace, prev_entropy]"] --> CTRL["Adaptive Order Controller g_phi(z_t)<br/>MLP(5->16->1) + Monotone Drift Prior<br/>Outputs dial α_t in [0.25, 0.995]"]

    CTRL --> KERN["Variable-Order Memory Kernel (L=32)<br/>• Proposed Adaptive-FNN: Type-I Caputo L1 Power-Law Weights<br/>• Twin Adaptive-ExpNet: Normalized Exponential Decay Weights"]

    BUF["Sliding Ring Buffer H_buf (L x 64)<br/>[ h_{t-1}, h_{t-2}, ..., h_{t-32} ]"] --> KERN
    E --> VF["Dissipative Vector Field f_theta<br/>-softplus(gamma)*h_{t-1} + tanh(W_h h_{t-1} + W_e e_t + b)"]
    BUF --> VF

    KERN --> SUM(("+"))
    VF --> SUM
    SUM --> HT["New Hidden State h_t (64-dim)"]

    HT --> HN["LayerNorm(h_t)<br/>(Fixes CP2 loud-memory dominance!)"]
    E --> GATE["Learned Residual Gate<br/>g_t = sigmoid(Linear(128 -> 64)([e_t, h_norm]))"]
    HN --> GATE
    GATE --> MUL(("×"))
    HN --> MUL
    E --> FUSE(("+"))
    MUL --> FUSE
    FUSE --> FN["LayerNorm(64)"] --> HEAD["Output Head<br/>Linear(64 -> 2 logits)"]
```

---

## 2. How the Two Major CP2→CP3 Improvements Work

### Improvement 1: Normalized Gated Fusion (Fixes CP2's "Loud Memory" Problem!)
- **In CP2:** We added `e_t + h_t` directly. Because `||h_t|| ≈ 15.5` was ~2.4× larger than `||e_t|| ≈ 6.4`, old memory drowned out brand-new packets on sudden synthetic drift!
- **In CP3:** We normalize `h_t` first (`h_norm = LayerNorm(h_t)`) so both vectors have matched scale, then multiply `h_norm` by a learned sigmoid gate `g_t ∈ (0, 1)` before adding it to `e_t`:
```python
def _fuse(self, e_t: torch.Tensor, h_t: torch.Tensor) -> torch.Tensor:
    h_n = self.state_norm(h_t)                                     # Match scale to e_t
    gate = torch.sigmoid(self.fusion_gate(torch.cat([e_t, h_n], dim=-1)))
    return self.head(self.fusion_norm(e_t + gate * h_n))           # Memory assists without drowning e_t
```

### Improvement 2: Causal Drift Monitor + Automatic $\alpha_t$ Dial
At step $t$ — **strictly BEFORE true label $y_t$ is seen** — `CausalDriftMonitor` builds a 5-number summary of recent network health (`z_t`):
1. `ema_err_short`: fast moving average of recent errors (~last 10 flows).
2. `ema_err_long`: slow moving average of historical errors (~last 100 flows).
3. `error_surge = max(0, ema_err_short - ema_err_long)`: spikes right when a drift hits!
4. `adwin_trace`: jumps to `1.0` whenever River's ADWIN detector flags drift, then gently decays (`× 0.95` per flow).
5. `prev_entropy`: how uncertain the model was on the previous flow (requires **zero labels**!).

Then `AdaptiveOrderController` converts `z_t` into a bounded fractional order $\alpha_t \in [0.25, 0.995]$:
```python
# Hybrid controller: differentiable 2-layer MLP + monotone drift prior
drift_prior = 5.0 * surge + 2.5 * adwin_tr + 1.5 * (short_err - 0.10).clamp(min=0.0)
logit = self.mlp(z_t).squeeze(-1) + drift_prior
alpha_t = self.alpha_min + (self.alpha_max - self.alpha_min) * torch.sigmoid(logit)
```
- **When drift hits:** `surge` and `adwin_tr` jump → `alpha_t` spikes toward **`0.95–0.995`** → Type-I Caputo immediately drops stale history weights toward `0%` so the network adapts fast!
- **When traffic stabilizes or repeats:** `surge` and `adwin_tr` fade to `0` → `alpha_t` relaxes downward toward **`0.40–0.55`** → heavy-tailed power-law memory re-engages!

---

## 3. Exact Layer-by-Layer & Parameter Comparison (Proving Twin Parity!)

Look at the exact parameter counts on `hf_cicids2017_temporal` (`in_dim = 78`, `hidden_dim = 64`) and `synth_*` (`in_dim = 16`, `hidden_dim = 64`):

| Layer / Module | `Online MLP` | `Online GRU` | `Fixed-FNN (Gated)` | **`Adaptive-ExpNet` (Twin)** | **`Adaptive-FNN` (Proposed)** |
|---|---:|---:|---:|---:|---:|
| Input Encoder (`in->64 + LN + GELU`) | `1,216` / `5,184` | `1,216` / `5,184` | `1,216` / `5,184` | `1,216` / `5,184` | `1,216` / `5,184` |
| Dynamical Core (`h_t` update) | `4,288` | `24,960` | `8,320` | `8,320` | `8,320` |
| Order Controller (`5->16->1`) | `0` | `0` | `0` | **`113`** | **`113`** |
| Normalized Gated Fusion (`LN + 128->64 + LN`) | `8,512` | `8,512` | `8,512` | `8,512` | `8,512` |
| Output Head (`64->2`) | `130` | `130` | `130` | `130` | `130` |
| **Total Params (`d_in=16` Synth)** | **`14,146`** | **`34,818`** | **`18,178`** | **`18,291`** | **`18,291`** |
| **Total Params (`d_in=78` HF-CICIDS)** | **`18,114`** | **`38,786`** | **`22,146`** | **`22,259`** | **`22,259`** |
| **Kernel Law on Ring Buffer (`L=32`)** | None | GRU gates | Fixed Caputo L1 | **Adaptive Exponential** | **Adaptive Type-I Caputo L1** |

**Why this table is scientifically bulletproof:**
`Adaptive-FNN (Proposed)` and `Adaptive-ExpNet (Twin)` have the **EXACT SAME parameter count down to the single weight** (`18,291` on Synthetic; `22,259` on HF-CICIDS), the exact same gate, the exact same ADWIN drift monitor, and the exact same controller (`113` params!). **The ONLY difference is the mathematical memory kernel: Power-Law Caputo vs. Exponential Decay.**

---

## 4. Prequential Online Training Loop (Zero Data Leakage!)

```mermaid
flowchart TD
    W["Warm-Start on X_train<br/>12 epochs (seq_len=32) with neutral z=[0.05,0.05,0,0,0.25]<br/>Roll live ring buffer through tail of X_train"]
    --> L["Streaming Loop over X_test (t = 0 .. N_test - 1)"]
    L --> A["1. x_scaled = scaler.transform_one(x_t)<br/>2. z_t = monitor.get_features()  (steps 0..t-1 ONLY!)"]
    A --> B["3. Predict y_hat_t & record α_t BEFORE seeing y_t"]
    B --> C["4. True label y_t arrives<br/>monitor.update(t, y_t, y_hat_t, probs)  (updates EMAs + ADWIN)<br/>scaler.update_one(x_t); append (x_scaled, z_t, y_t) to buffer"]
    C --> D{"Buffer size == update_bs?<br/>(16 for CICIDS/Synth, 4 for ORACLE)"}
    D -- "No" --> L
    D -- "Yes" --> E["5. One Truncated-BPTT Adam Step (lr=1e-3, clip=1.0)<br/>Backprop updates Encoder, Vector Field, Gate, Head, AND Controller g_phi!<br/>Carry detached ring buffer forward; clear buffer"]
    E --> L
```
