# CP3 Research Take-Home Notes ("Rules of Thumb" for Paper & Report)

**Last Updated:** 2026-11-27  
These concise, evidence-backed takeaways summarize every experimental finding from CP1–CP3 and CP3-Extension so they can be cited directly in the paper.

---

### 1. Fractional Power-Law Memory vs. Exponential Memory
> **Rule of thumb:** *Power-law (Caputo) memory consistently beats parameter-matched exponential decay (6 of 7 benchmarks), with the largest gains on abrupt drift (`+1.12 pp`, $p=0.013$) and high-dimensional RF authentication (`+1.59 pp`), because power-law tails retain multi-scale burst context without tuning decay timescales.*

### 2. When Does Fractional Memory Beat Stateless `Online MLP`?
> **Rule of thumb:** *Use `Adaptive-FNN` on temporally correlated, high-dimensional physical/network streams (`+6.5 pp` at `bs=1` and `+13.6 pp` at `bs=4` over `Online MLP` on 200-feature ORACLE RF); use simple `Online MLP` on purely independent (i.i.d.) streams where past samples carry no temporal signal.*

### 3. Update Cadence (`bs=1` vs. `bs=16`) & Comparing Against `ARF-3`
> **Rule of thumb:** *Neural models only trailed `ARF-3` when handicapped by delayed mini-batch updates (`bs=16`). At matched per-sample updates (`bs=1`), `Adaptive-FNN` beats `ARF-3` on all 7 benchmarks (`+1.8` to `+2.6 pp` on real ZTN traffic) and cuts false alarms by ~3×, while `ARF-3` remains the champion of pure CPU speed (`0.06 ms` vs. `3.1 ms`/sample).*

### 4. Drift Controller Design & Memory Horizon ($L$)
> **Rule of thumb:** *Simple deterministic control (`Heuristic Only`: ADWIN + error rate) matches learned MLP control while running **33% faster**, and short memory windows (`L=8–16` steps, just `2–4 KB` RAM) outperform long windows (`L=32–64`) by shedding stale pre-drift states faster.*

### 5. Hybrid `SH-CASH` Model Selection
> **Rule of thumb:** *Adding streaming neural candidates (`Online MLP`, `GRU`, `Adaptive-FNN`) into `SH-CASH` upgrades accuracy across all real datasets (`+1.0` to `+9.2 pp` over tree-only `SH-CASH`), cuts unnecessary drift resets nearly in half on CICIDS, and automatically selects `Adaptive-FNN`/`ExpNet` 86% of the time on RF authentication.*

### 6. Feature Selection (`PCA` vs. `SelectKBest`)
> **Rule of thumb:** *`PCA-16` works best for network flow traffic (CICIDS) with neural/hybrid models (cutting features by nearly 80% while boosting `SH-CASH Hybrid` by `+0.75 pp`), whereas PCA hurts axis-aligned trees (`ARF-3`); conversely, `SelectKBest (ANOVA-F)` works best for raw physical-layer RF signals (ORACLE), cutting 200 features in half with 2× better stability.*

### 7. Event-Triggered Selective Updating (Solving the `<0.50 ms` Speed Bottleneck)
> **Rule of thumb:** *Pairing an exact lightweight forward pass with event-triggered backpropagation (updating weights only on errors, confidence $<\tau$, or ADWIN drift — just `3%–13%` of traffic) cuts CPU latency by **6×–9×** down to **`0.34–0.50 ms/sample`** while preserving **`98.4%–98.6%`** Macro-F1 on CICIDS and **`92.4%–93.0%`** on ORACLE RF.*

### 8. Online Imbalance Handling (`CausalBalancedFocalLoss`)
> **Rule of thumb:** *Replacing plain online Cross-Entropy with Causal EMA Class-Balanced Focal Loss (`gamma=1.5`) boosts minority attack recall across every benchmark (`+1.9` to `+5.3 pp`) and pushes ORACLE RF Macro-F1 to **`92.96%` at `0.59 ms/sample`** — beating even 100%-backprop `Adaptive-FNN` at **6.3× higher speed**.*

### 9. Dynamic Drift-PCA With Encoder Subspace Alignment
> **Rule of thumb:** *Never refit PCA mid-stream without aligning encoder weights — SVD sign flips scramble neural layers. Projecting $W_{\text{enc}} \leftarrow W_{\text{enc}} (P_{\text{old}} P_{\text{new}}^\top)$ on ADWIN drift beats frozen `Static PCA-16` on all 3 real ZTN datasets (up to **`+1.32 pp`** on ORACLE RF).*

### 10. Regime Memory Bank for Recurring Drift
> **Rule of thumb:** *Checking a compact bank of lag-protected stable snapshots on ADWIN triggers (`Macro-F1` gate) recovers `+0.18` to `+0.35 pp` on recurring `A → B → A → B` drift with **zero false recalls** on novel abrupt drift.*

### 11. Active Uncertainty Labeling Under Tight SOC Budgets (`10%–20%` Labels)
> **Rule of thumb:** *When ZTN label budgets are scarce, querying labels only on low-confidence/ADWIN flows (`Fast-FNN Active Query`) at just **20% label budget (`97.69%`)** beats **100%-labeled `ARF-3` (`97.08%`)** with 5× fewer labels, and outperforms `Online MLP` by **`+26.8 pp`** (`75.36%` vs `48.58%`) on ORACLE RF.*

### 12. Wireless SNR Noise & Packet-Drop Robustness
> **Rule of thumb:** *Power-law state memory naturally smooths single-packet feature corruption: under heavy channel noise ($\sigma=0.40$ + 5% feature dropout), `Fast-FNN + Focal` rises to **`93.62%`** on ORACLE RF (`+3.3 pp` over `ARF-3` and `+7.4 pp` over `Online MLP`), whereas verification delays must stay well below the regime duration ($D \le 50 \ll T_{\text{regime}}$).*

### 13. Hyperparameter Stability ($\tau, \gamma, L$)
> **Rule of thumb:** *`Fast-FNN` requires no fragile tuning: any confidence threshold $\tau \in [0.60, 0.90]$ maintains `< 0.41 ms/sample` and `> 98.4%` Macro-F1 on CICIDS, while increasing Focal $\gamma$ (`1.5 → 3.0`) monotonically lifts imbalanced RF authentication up to **`94.88% ± 0.33%`** at `0.69 ms/sample`.*

### 14. Self-Accelerating Multi-Million Flow Scalability (`2.83M` Flows in `< 1.9 GB` RAM)
> **Rule of thumb:** *Unlike fixed-cost learners, event-triggered `Fast-FNN` **gets faster as stream volume grows**: scaling 100× from `28k` to **`2.83 million` unthinned CICIDS flows** drops backprop frequency `8×` (`3.24% → 0.40%`), accelerating throughput to **`6,393 flows/sec` (`0.156 ms/sample`)** and **`99.84%` Macro-F1 (`0.068%` FPR — 7.7× fewer false alarms than `ARF-3`)** in flat $O(1)$ PyArrow memory.*
