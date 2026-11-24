# CP1 — Implementation Guide & Architecture Walkthrough

**Target Audience:** Intermediate ML / Cybersecurity Researcher  
**Purpose:** Visual, code-annotated walkthrough of everything implemented in Checkpoint 1—how data flows without leakage, how the prequential training/evaluation loop runs, exact neural network layers & parameter counts, how the River streaming models work, and how our Caputo L1 fractional solver prototype is coded.

---

## 1. End-to-End CP1 Pipeline Flow

The diagram below shows the complete Checkpoint 1 execution pipeline across all modules in `src/`.

```mermaid
flowchart TD
    A["3 Chronological Datasets<br/>1. cicids2017_0.01km.csv (28,303 x 19)<br/>2. oracle_rf_100_0.01.csv (3,789 x 200)<br/>3. HF CICIDS2017 Temporal (stride=100: 28,280 x 78; full: 2.83M)"] --> B["Chronological Split (shuffle=False)<br/>src/data_utils.py"]
    B --> C["Warm-Start Split<br/>X_train, y_train<br/>(10% ref CSVs / Mon + Tue-AM HF)"]
    B --> D["Streaming Evaluation Split<br/>X_test, y_test<br/>(90% ref CSVs / Tue-PM -> Fri HF)"]

    C --> E1["Path 1: Static Models<br/>LightGBM / Static MLP<br/>(Fit ONCE on X_train)"]
    C --> E2["Path 2: River Tree Ensembles<br/>HT, HAT, EFDT, AMF, LB, ARF, SRP, SH-CASH<br/>(Warm-start via learn_one)"]
    C --> E3["Path 3: Online PyTorch MLP<br/>CausalOnlineScaler + 15-epoch warm-start"]

    D --> F["Strict Prequential Loop (t = 0 .. N_test - 1)<br/>1. Transform x_t using ONLY past stats<br/>2. Predict y_hat_t BEFORE seeing y_t<br/>3. Record prediction vs true y_t<br/>4. Update scaler & model with (x_t, y_t)"]

    E1 --> F
    E2 --> F
    E3 --> F

    F --> G["Evaluation Engine<br/>src/metrics_eval.py<br/>Accuracy, Macro-F1, Attack F1, FPR,<br/>Kappa-Temporal, Rolling Macro-F1, Latency"]
    G --> H["Saved Artifacts (results/cp1/)<br/>CSV tables + Prequential Plots"]
```

---

## 2. How Leakage-Free Preprocessing Works (`src/data_utils.py`)

### Why Standard `StandardScaler` Causes Data Leakage
If you call `StandardScaler().fit(X_all)` before streaming, the model's input at step `t = 10` secretly knows the mean and standard deviation of attack traffic that won't arrive until `t = 20,000`. In a real Zero-Touch Network, future statistics do not exist yet.

### Our Solution: `CausalOnlineScaler` (Welford's Online Algorithm)
We maintain a running mean $\mu_n$ and running sum-of-squared deviations $M_{2,n}$ updated strictly **one sample at a time, AFTER predicting**. For heavy-tailed network flows (CICIDS2017), we also apply a signed log transform $\text{sign}(x)\cdot\log(1 + |x|)$ so extreme values like `Flow Duration = 1e8` don't destabilize neural gradients.

```mermaid
flowchart LR
    X["Incoming raw flow x_t"] --> LOG["Optional signed log1p<br/>sign(x) * log(1 + |x|)"]
    LOG --> T["1. transform_one(x_t)<br/>Uses ONLY mean & std from steps 0..t-1<br/>Clips z to [-10, +10]"]
    T --> PRED["2. Model predicts y_hat_t"]
    PRED --> Y["3. True label y_t arrives"]
    Y --> U["4. update_one(x_t)<br/>Updates Welford mean & variance for step t+1"]
```

**Annotated Code Snippet (`src/data_utils.py`):**
```python
class CausalOnlineScaler:
    def _preprocess(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if self.use_signed_log:
            # Compresses heavy-tailed network flow features while preserving negatives (-1 sentinels)
            return np.sign(x) * np.log1p(np.abs(x))
        return x

    def _update_raw(self, row: np.ndarray) -> None:
        # Welford's numerically stable single-pass running mean & variance
        self.n += 1
        delta = row - self.mean
        self.mean += delta / self.n
        delta2 = row - self.mean
        self.m2 += delta * delta2

    def transform_one(self, x: np.ndarray) -> np.ndarray:
        # Called BEFORE prediction -> zero future leakage
        return self._scale_raw(self._preprocess(x))

    def update_one(self, x: np.ndarray) -> None:
        # Called AFTER prediction -> incorporates x_t for future steps only
        self._update_raw(self._preprocess(x))
```

---

## 3. Neural Baseline Architecture (`SimpleMLP` in `src/baselines.py`)

Before introducing fractional-order neural dynamics in Checkpoint 2, we built a clean, standard PyTorch Multi-Layer Perceptron (`SimpleMLP`) as our neural baseline.

### Layer-by-Layer Architecture Diagram

```mermaid
flowchart LR
    IN["Input Vector x_t<br/>CICIDS2017: 19 features<br/>ORACLE RF: 200 features"]
    --> L1["Layer 1 (Hidden)<br/>Linear(in_dim -> 64)<br/>LayerNorm(64)<br/>GELU"]
    --> L2["Layer 2 (Hidden)<br/>Linear(64 -> 64)<br/>LayerNorm(64)<br/>GELU"]
    --> OUT["Layer 3 (Output Head)<br/>Linear(64 -> 2 logits)<br/>argmax -> {0: Benign, 1: Attack}"]
```

### Exact Layer & Parameter Table

| Layer | PyTorch Module | Output Shape | Why We Used It | Params (CICIDS-1%, `in=19`) | Params (HF-CICIDS, `in=78`) | Params (ORACLE, `in=200`) |
|---|---|---:|---|---:|---:|---:|
| Layer 1 | `nn.Linear(in_dim, 64)` | `(B, 64)` | Projects raw scaled features to hidden space | `1,280` | `5,056` | `12,864` |
| Norm 1 | `nn.LayerNorm(64)` | `(B, 64)` | Works with `batch_size = 1`! (`BatchNorm` breaks at `bs=1`) | `128` | `128` | `128` |
| Act 1 | `nn.GELU()` | `(B, 64)` | Smooth activation (better gradients than hard ReLU) | `0` | `0` | `0` |
| Layer 2 | `nn.Linear(64, 64)` | `(B, 64)` | Non-linear feature interaction layer | `4,160` | `4,160` | `4,160` |
| Norm 2 | `nn.LayerNorm(64)` | `(B, 64)` | Stabilizes hidden activations during online updates | `128` | `128` | `128` |
| Act 2 | `nn.GELU()` | `(B, 64)` | Smooth non-linearity | `0` | `0` | `0` |
| Output | `nn.Linear(64, 2)` | `(B, 2)` | Raw class logits `[benign_score, attack_score]` | `130` | `130` | `130` |
| **Total** | **3 Linear Layers (2 Hidden + 1 Head)** | — | Compact capacity for fair ZTN latency comparison | **`5,826`** | **`9,602`** | **`17,410`** |

*(Note: Parameter count is `5,826` on CICIDS2017-1%, `9,602` on HF-CICIDS2017-78f, and `17,410` on ORACLE RF—lightweight enough for sub-millisecond edge inference. In CP2, we will match this hidden dimension `d=64` across MLP, GRU, LSTM, and Fixed-Order Fractional Neural Networks so comparisons are capacity-fair.)*

### Online PyTorch Training Flow (`run_mlp_baseline`)

```mermaid
flowchart TD
    S0["Phase 1: Warm-Start on X_train (10%)<br/>Fit CausalOnlineScaler on X_train<br/>Class-weighted CrossEntropyLoss<br/>15 epochs, batch_size=64, Adam(lr=1e-3), grad_clip=1.0"]
    --> S1["Phase 2: Streaming Loop over X_test (90%)<br/>For each sample t = 0 .. N_test - 1:"]
    S1 --> S2["1. x_scaled = scaler.transform_one(x_t)<br/>2. model.eval(); y_hat_t = argmax(model(x_scaled))"]
    S2 --> S3{"online_update == True?"}
    S3 -- "No (Static MLP)" --> S1
    S3 -- "Yes (Online MLP)" --> S4["3. scaler.update_one(x_t)<br/>4. Append (x_scaled, y_t) to mini-batch buffer"]
    S4 --> S5{"len(buffer) >= update_batch_size?<br/>(bs=1 or bs=16)"}
    S5 -- "No" --> S1
    S5 -- "Yes" --> S6["5. model.train(); 1 Adam step (lr=1e-3)<br/>CrossEntropyLoss + clip_grad_norm(1.0)<br/>Clear buffer"]
    S6 --> S1
```

**Annotated Code Snippet (`src/baselines.py`):**
```python
class SimpleMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),  # LayerNorm works for single-sample (bs=1) streaming
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2),  # 2-class logits: 0=Benign, 1=Attack
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
```

---

## 4. Reference River Tree Baselines & Bug Fixes (`src/baselines.py`)

We re-implemented all reference repository baselines cleanly using `river 0.27.0`:

| Model Name | What It Is Internally | How It Handles Drift | Reference Repo Bug We Fixed |
|---|---|---|---|
| `HT` | Single Hoeffding Tree | None (grows monotonically) | Evaluated with Macro-F1 & $\kappa_T$, not accuracy only |
| `HAT` | Hoeffding Adaptive Tree | Runs ADWIN at internal nodes; swaps stale subtrees | Multi-seed evaluation (3 seeds) |
| `HAT-DDM` | HAT with DDM detector | Replaces ADWIN with Drift Detection Method | Reference Cell 26 mislabeled this as "EFDT" |
| `EFDT` | Extremely Fast Decision Tree | Re-evaluates best split at internal nodes | Added `max_depth=15, min_samples_reevaluate=200` to prevent runaway memory |
| `AMF` | 3 Aggregated Mondrian Trees | Random Mondrian partitions (no explicit drift reset) | Multi-seed evaluation |
| `LB` | Leveraging Bagging (3 HTs) | Poisson($\lambda=6$) online bagging + ADWIN resets | Multi-seed evaluation |
| `ARF-3` | Adaptive Random Forest (3 trees) | Per-tree ADWIN warning -> grows background replacement tree | Multi-seed + leakage-free |
| `ARF-3 + CausalAutoFE` | ARF-3 + `SelectKBest(k=15)` + ADWIN/EDDM | When both ADWIN & EDDM fire, refits feature selector on **last 500 causal stream samples** | Fixed repo bug that refitted selector on stale `X_train`! |
| `SRP-3` | Streaming Random Patches (3 trees) | Random feature subspaces + bagging + ADWIN background trees | Multi-seed + no test-stream Hyperopt leakage |
| `SH-CASH (Clean)` | Successive Halving over 6 **fresh** candidates (HT, HAT, ARF-3/5, SRP-3/5) | Eliminates weaker models online by `MacroF1` within budget 20,000 | Fixed repo bug that passed already-trained models (double-pass leakage)! |

### Causal Feature Re-Selection Flow (`ARF-3 + CausalAutoFE`)

```mermaid
flowchart TD
    A["Receive (x_t, y_t)"] --> B["Predict with current SelectKBest(k=15) features"]
    B --> C["Update ARF model + append (x_t, y_t) to causal recent_buf (max 500)"]
    C --> D["Update ADWIN(err) and EDDM(err)"]
    D --> E{"Did BOTH ADWIN and EDDM<br/>trigger inside drift_window?"}
    E -- "No" --> A
    E -- "Yes (Confirmed Drift)" --> F["Reset SelectKBest(k=15)<br/>Refit ONLY on recent_buf (last 500 causal samples)<br/>Clear drift_window"]
    F --> A
```

---

## 5. Prequential Evaluation Metrics (`src/metrics_eval.py`)

Why accuracy alone hides failures in ZTN cybersecurity:
- In CICIDS2017 (`cicids2017_0.01km.csv`), **82.82%** of test flows are benign, and consecutive labels repeat **96.40%** of the time.
- Therefore, `compute_stream_metrics()` computes:
  1. **Macro-F1** = $\frac{1}{2}(\text{F1}_{\text{benign}} + \text{F1}_{\text{attack}})$ — treats attack and benign equally despite imbalance.
  2. **Attack Precision, Recall, F1, and False Positive Rate (FPR)** — operationally critical for SOC/ZTN alerting.
  3. **Kappa-Temporal ($\kappa_T$)** (Žliobaitė et al., 2015):
     $$\kappa_T = \frac{\text{Acc}_{\text{model}} - \text{Acc}_{\text{No-Change}}}{1 - \text{Acc}_{\text{No-Change}}}$$
     - $\kappa_T > 0$: Model genuinely beats simply repeating yesterday's label ($\hat{y}_t = y_{t-1}$).
     - $\kappa_T \le 0$: Model does **worse** than the trivial No-Change predictor!
  4. **Rolling-Window Macro-F1 ($W=500$ / $W=200$):** Evaluates Macro-F1 inside a moving window so post-drift drops and recovery curves are immediately visible (whereas cumulative accuracy averages over thousands of old benign flows and hides drops).

---

## 6. Mathematical Feasibility Prototype (`src/math_feasibility_check.py`)

Before building full neural FDE models in Checkpoint 2, we coded and verified the core **Caputo L1 discretization** in pure differentiable PyTorch:

### How Caputo L1 Memory Works (Intuition for Intermediate Researchers)
In a standard recurrent layer (integer order $\alpha = 1$), the next hidden state $h_n$ depends **only** on the previous state $h_{n-1}$:
$$h_n = h_{n-1} + \Delta t \cdot f_\theta(h_{n-1}, x_n).$$
In a **Caputo fractional-order layer** ($\alpha \in (0, 1)$), the next hidden state $h_n$ is a **power-law weighted memory combination** of the past $L$ hidden states plus the scaled neural update:
$$h_n = \underbrace{\sum_{k=1}^{L-1} (b_{k-1} - b_k)\, h_{n-k} + b_{L-1}\, h_{n-L}}_{\text{Power-law memory (weights sum to 1)}} \;+\; \underbrace{\Gamma(2-\alpha)\,\Delta t^\alpha\, f_\theta(h_{n-1}, x_n)}_{\text{Fractional neural innovation}},$$
where $b_j = (j+1)^{1-\alpha} - j^{1-\alpha}$.
- When $\alpha \to 1$: $b_0 = 1$ and $b_1, b_2, \dots \to 0$, so all old states drop out and it smoothly becomes an ordinary integer-order network!
- When $\alpha$ is smaller (e.g., $\alpha = 0.5$): $b_j$ decays slowly (like a power law $j^{-\alpha}$), keeping a heavy tail of historical states alive!

**Annotated PyTorch Code Snippet (`src/math_feasibility_check.py`):**
```python
def solve_caputo_l1_linear(alpha: torch.Tensor, lam: torch.Tensor, T: float, N: int) -> torch.Tensor:
    h = T / N
    # Gamma(2 - alpha) computed via torch.lgamma so autograd flows smoothly to `alpha`
    coef = (h ** (-alpha)) / torch.exp(torch.lgamma(2.0 - alpha))
    j = torch.arange(N, dtype=alpha.dtype, device=alpha.device)
    b = (j + 1.0).pow(1.0 - alpha) - j.pow(1.0 - alpha)  # L1 power-law weights

    ys = [torch.ones((), dtype=alpha.dtype, device=alpha.device)]
    denom = coef * b[0] + lam
    for n in range(1, N + 1):
        hist = b[n - 1] * ys[0]
        if n > 1:
            # Convex combination weights w_k = b_{n-1-k} - b_{n-k} > 0
            w = b[: n - 1].flip(0) - b[1:n].flip(0)
            hist = hist + torch.dot(w, torch.stack(ys[1:n]))
        ys.append((coef * hist) / denom)
    return torch.stack(ys)
```

We verified this implementation against the exact analytical **Mittag-Leffler** solution $E_\alpha(-t^\alpha)$ and confirmed:
- Convergence rates match theory (`0.457 / 0.698 / 0.929` for $\alpha = 0.5 / 0.7 / 0.9$).
- PyTorch `autograd` matches numerical finite differences wrt $\alpha$ to `2.99e-10` relative error.
- Running a ring-buffered $L=64$ or Sum-of-Exponentials ($M=12$) layer takes just `0.040–0.057 ms/step` on CPU!

---

## 7. Quick File Map (Where Everything Lives)

| File | Role |
|---|---|
| `src/data_utils.py` | Chronological 10%/90% data loader + `CausalOnlineScaler` (Welford online scaler) |
| `src/metrics_eval.py` | Accuracy, Macro-F1, Attack P/R/F1, FPR, Cohen's $\kappa$, $\kappa_T$, Rolling Macro-F1 |
| `src/baselines.py` | All 16 CP1 models (Trivial, Static LightGBM, 10 River online models, Static/Online PyTorch MLP) |
| `src/run_cp1_baselines.py` | Multi-seed experiment runner + prequential plotting script |
| `src/math_feasibility_check.py` | Mittag-Leffler convergence, autograd verification, CPU/CUDA latency benchmark |
| `src/plot_dataset_profile.py` | Generates rolling attack rate + KS/L2 drift profile diagnostic figure |
