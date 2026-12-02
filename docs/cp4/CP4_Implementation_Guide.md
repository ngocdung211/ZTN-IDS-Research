# CP4 — Complete System Implementation Guide & 60 GB AWS MLOps Roadmap

**Target Audience:** Intermediate ML / Cybersecurity Engineer  
**Purpose:** Plain-English, end-to-end guide to every module in this repository (CP1 → CP4), how all five upgraded ZTN stages fit together, how to reproduce the IEEE paper in one command, and how to transition directly into your **60 GB AWS ETL → Local Streaming Training & Deployment** phase.

---

## 1. Visual Map of the Final Repository

```mermaid
flowchart LR
    subgraph DATA["Data & Setup"]
        SD["scripts/setup_data.py<br/>(Downloads Ref CSVs + HF Parquet)"]
        DU["src/data_utils.py<br/>(Chronological Loaders + CausalOnlineScaler)"]
        SYN["src/synthetic_drift.py<br/>(Controlled S1-S4 Generators)"]
    end

    subgraph CORE["Core Streaming Models"]
        BASE["src/baselines.py<br/>(River ARF/SRP/HT + Clean SH-CASH)"]
        FNN2["src/fractional_nn.py<br/>(CP2 Fixed CaputoL1Cell)"]
        FNN3["src/adaptive_fractional_nn.py<br/>(CP3 Type-I VO Adaptive-FNN & ExpNet Twin)"]
        SH["src/sh_cash_hybrid.py<br/>(Hybrid Trees+Neural SH-CASH & PCA/SelectK)"]
        UPG["src/cp3_system_upgrades.py<br/>(40us FastFNNMirror + Drift-PCA + RegimeBank + Focal)"]
    end

    subgraph PAPER["CP4 Paper & Reproduction"]
        GEN["src/generate_cp4_paper_assets.py<br/>(5 IEEE PDF/PNG Figs + 4 LaTeX Tables)"]
        TEX["paper/main.tex -> ZTN_Adaptive_FNN_IEEE_Manuscript.pdf"]
        REP["scripts/reproduce_all.sh<br/>(One-Command Smoke or Full Run)"]
    end

    DATA --> CORE --> PAPER
```

---

## 2. Plain-English Walkthrough of the 4 System Upgrades (`src/cp3_system_upgrades.py`)

### Upgrade A: `FastFNNMirror` + Event-Triggered Backprop (`< 0.50 ms/sample`)
- **Problem:** PyTorch spends `~350 µs` on C++ wrapper overhead and `~2.5 ms` on backpropagation per packet — even when 95% of packets are easy benign traffic!
- **Solution:** `FastFNNMirror` keeps a synchronized NumPy float32 copy of the 10 small weight matrices (`max diff = 5.56e-6` vs PyTorch) and predicts every packet in **`~40 µs`**. We only call PyTorch `loss.backward()` when:
  ```python
  need_grad = (pred != y_true) or (max_prob < conf_threshold) or (monitor.adwin_trace > 0.30)
  ```
  On real CICIDS traffic, `need_grad` is `True` on only **`3%–7%` of flows**, cutting CPU latency **6.5×–9.1×** down to **`0.34–0.46 ms/sample`**!

### Upgrade B: `RegimeMemoryBank` (Fixing Blind Memory Flush on Recurring Drift)
- **Problem:** On `A -> B -> A -> B`, ADWIN detects an error spike when returning to `A` and spikes $\alpha_t \to 1$, wiping out memory.
- **Solution:** `RegimeMemoryBank` keeps a 200-step lag-protected snapshot of stable regimes (`max_slots=4`). When ADWIN fires, it tests saved snapshots on the recent 48-sample causal window using **Macro-F1** — if an old regime clearly wins, it restores weights + ring-buffer state (resetting Adam `m_t -> 0` while keeping `v_t` scale intact!).

### Upgrade C: `SubspaceAlignedDriftPCA` (Updating PCA Without Scrambling Weights)
- **Problem:** Refitting PCA mid-stream flips eigenvector signs (`+v` vs `-v`) and rotates axes, breaking the neural encoder's first layer `W_enc`.
- **Solution:** Whenever `Drift-PCA-16` refits from $P_{\text{old}}$ to $P_{\text{new}}$ on ADWIN drift, we analytically rotate the encoder weights in 2 lines of PyTorch:
  ```python
  T_mat = torch.tensor(P_old @ P_new.T, dtype=torch.float32)   # (16 x 16) transition matrix
  model.encoder[0].weight.copy_(model.encoder[0].weight @ T_mat)
  ```
  Result: **`+1.32 pp`** over frozen `Static PCA-16` on `ORACLE RF`!

### Upgrade D: `CausalBalancedFocalLoss` (Handling Online Class Imbalance)
- **Problem:** Plain online `CrossEntropyLoss` lets 85% benign traffic dominate gradients.
- **Solution:** Tracks causal EMA positive rate $\hat{\pi}_t = 0.995\hat{\pi}_{t-1} + 0.005 y_t$ and weights hard minority errors via $-w_{y_t}(1 - p_{y_t})^{1.5}\log p_{y_t}$, pushing `ORACLE RF` to **`92.96%` Macro-F1 at `0.59 ms/sample`**!

---

## 3. One-Command Reproduction Cheat Sheet

```bash
conda activate ztn_frac

# 1. Fast end-to-end verification + regenerate all CP4 figures, tables & IEEE PDF (~30 sec):
bash scripts/reproduce_all.sh --quick

# 2. Full multi-seed reproduction of CP1-CP4 from scratch:
bash scripts/reproduce_all.sh --full
```

---

## 4. Next Engineering Phase: 60 GB AWS ETL → Local Streaming MLOps Blueprint

When you are ready to start the **60 GB full-dataset industry expansion**, we will build three modular components on top of `src/cp3_system_upgrades.py`:

1. **AWS Cloud ETL (`aws_etl/glue_chronological_parquet.py`):**
   - Reads raw 60 GB CICIDS CSV/PCAPs and ORACLE SigMF I/Q files in S3.
   - Sorts strictly by timestamp, cleans `Inf/NaN`, and writes partitioned Zstd Parquet (`s3://<bucket>/curated/dataset=cicids/day=01/part-*.parquet`, `64 MB` row groups → shrinks 60 GB down to **~6–8 GB**!).
2. **Zero-RAM-Explosion Local Streamer (`src/s3_pyarrow_stream.py`):**
   - Uses `pyarrow.dataset` + `s3fs` background prefetching (`batch_size=65,536` rows, `< 256 MB` local RAM cap) to stream directly from S3 into `Fast-FNN` on this workstation (`daniel-lab`).
3. **Production Serving & Monitoring (`serving/fastapi_ztn_node.py`):**
   - Exports versioned checkpoints on every ADWIN regime change, serves `< 0.5 ms` REST/gRPC flow scoring, and exposes live rolling Macro-F1, FPR, and $\alpha_t$ drift metrics.
