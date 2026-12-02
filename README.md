# Concept Drift Adaptation in Zero-Touch Networks: A Fractional Neural Approach

Reproducible research workspace investigating **fixed-order and drift-aware variable-order (Type-I Caputo) fractional neural networks** for streaming concept drift adaptation in autonomous Zero-Touch Network (ZTN) intrusion detection and physical-layer authentication.

---

## Project Status

| Checkpoint | Milestone | Status |
|---|---|---|
| **CP1** | Literature Review, Reference Repo Audit (`570a3b5`), 3-Dataset Leakage-Free Baselines | `APPROVED` |
| **CP2** | Fixed-Order Caputo L1 Neural Cell (`CaputoL1Cell`), 6/6 Numerical Validation, Failure Analysis | `APPROVED` |
| **CP3** | Drift-Aware Type-I VO `Adaptive-FNN`, Hybrid `SH-CASH`, `PCA`/`SelectK`, `<0.50 ms` Fast Upgrades | `APPROVED` |
| **CP4** | **17-Page Data Science Final Report (`paper/ZTN_Data_Science_Final_Report_17p.pdf`)**, 2.83M-Flow Scalability, Robustness & IEEE Companion Manuscript | `COMPLETE` |

See [`paper/ZTN_Data_Science_Final_Report_17p.pdf`](paper/ZTN_Data_Science_Final_Report_17p.pdf) for the **17-page Data Science Final Project Report**, [`paper/ZTN_Adaptive_FNN_IEEE_Manuscript.pdf`](paper/ZTN_Adaptive_FNN_IEEE_Manuscript.pdf) for the two-column IEEE companion paper, [`PROJECT_STATUS.md`](PROJECT_STATUS.md) for the live checklist, and [`docs/cp3/CP3_Rules_of_Thumb_Notes.md`](docs/cp3/CP3_Rules_of_Thumb_Notes.md) for the 10 practitioner design rules.

---

## Headline Results at a Glance (Matched `bs=1` & Sub-0.50 ms Real-Time Upgrades)

| Real Chronological ZTN Stream | `ARF-3` | `SH-CASH` (Trees) | **`SH-CASH` (Hybrid)** | **`Adaptive-FNN` (`bs=1`)** | **`Fast-FNN` ($\tau=0.80$)** | **`Fast-FNN + Focal` (Ours)** |
|---|---:|---:|---:|---:|---:|---:|
| **`s5a_cicids1pct` (19f)** | 95.98% (`0.05 ms`) | 88.46% | 97.64% | **97.93%** *(PCA-16: 98.17%)* | **97.14% (`0.43 ms` < 0.50 ms)** | **97.55% (`0.57 ms`)** |
| **`s5b_hf_cicids2017` (78f)** | 97.08% (`0.07 ms`) | 96.98% | 97.99% *(PCA-16: 98.74%)* | **98.85% (#1, FPR 0.49%)** | **98.39% (`0.34 ms` < 0.50 ms)** | **98.58% (`0.46 ms` < 0.50 ms)** |
| **`s5c_oracle_rf` (200f)** | 90.34% (`0.12 ms`) | 90.78% | **92.65%** | **92.89%** (`+6.48 pp` vs MLP) | **92.37% (`0.50 ms`, 7.5×)** | **92.96% (#1, `0.59 ms`, 6.3×)** |

### Delayed Mini-Batch (`bs=16`) Exact Kernel Isolation (`Adaptive-FNN` vs. `Adaptive-ExpNet` Twin)

All neural and tree models were evaluated under a strict **leakage-free prequential (test-then-train)** protocol across **5 drift scenarios (7 datasets: 4 controlled `[SYNTHETIC]` + 3 real chronological ZTN datasets)** with 3–5 random seeds:

| Benchmark | `ARF-3 (bs=1)` | `Online MLP` | `Online GRU` | `Online LSTM` | `Adaptive-ExpNet (Twin)` | **`Adaptive-FNN (Proposed)`** |
|---|---:|---:|---:|---:|---:|---:|
| `s1_stable [SYNTHETIC]` (16f) | 71.55% | **87.83%** | 87.20% | 87.26% | 85.69% | 86.13% |
| `s2_abrupt [SYNTHETIC]` (16f) | 62.73% | 78.00% | 77.66% | **78.02%** | 75.35% | 76.46% (`+1.12 pp` vs Twin, $p=0.013$) |
| `s3_gradual [SYNTHETIC]` (16f) | 62.35% | **80.39%** | 79.78% | 79.83% | 77.63% | 78.22% (`+0.59 pp` vs Twin, $p=0.046$) |
| `s4_recurring [SYNTHETIC]` (16f) | 58.20% | 77.56% | 79.32% | **79.56%** | 77.51% | 77.34% |
| `s5a_cicids1pct` (19f) | **95.98%** | 95.06% | 95.57% | 95.45% | 94.92% | 94.94% |
| `s5b_hf_cicids2017` (78f) | **97.08%** | 95.97% | 96.00% | 96.31% | 96.20% | **96.29%** *(L=8: 96.35%, 2.1× fewer params than LSTM)* |
| `s5c_oracle_rf` (200f) | **90.34%** | 58.17% | 64.78% | 66.13% | 70.21% | **71.79%** (`+13.62 pp` vs MLP $p=0.0023$; `+7.01 pp` vs GRU $p=0.0047$) |

- **Power-Law Kernel Isolation:** With **exact parameter parity** (`18,291 == 18,291` on synthetic; `22,259` on HF-CICIDS; `30,067` on ORACLE RF), `Adaptive-FNN` outperforms its matched exponential-decay twin (`Adaptive-ExpNet`) on **6 of 7 benchmarks**.
- **Actionable Ablation Insights:** `Ctrl: Heuristic Only` (monotone ADWIN + error prior) matches `Hybrid` while cutting latency by **33%** (`1.92–1.94 ms/s` vs `2.89 ms/s`), and compact horizons `L=8–16` outperform `L=32–64`.
- **Honest Limitations:** `Online MLP`/`GRU` still lead on i.i.d. synthetic streams without temporal correlation, `ARF-3` leads on real tabular speed (`0.04–0.10 ms/s`) and Macro-F1, and eager Python CPU latency (`1.94–2.88 ms/s`) exceeds `<0.50 ms/s`.

---

## Quick Setup on a New Computer

### 1. Clone the Repository

```bash
git clone git@github.com:ngocdung211/ZTN-IDS-Research.git
cd ZTN-IDS-Research
```
*(Or use HTTPS if SSH keys are not configured on the new machine: `git clone https://github.com/ngocdung211/ZTN-IDS-Research.git`.)*

### 2. Create the Python Environment

**Option A — Conda (Recommended):**
```bash
conda create -n ztn_frac python=3.11 -y
conda activate ztn_frac

# Optional (NVIDIA GPU): install CUDA-enabled PyTorch from https://pytorch.org/get-started/locally/
# Then install all project dependencies:
pip install -r requirements.txt
```

**Option B — Standard `venv`:**
```bash
python3 -m venv .venv
source .venv/bin/activate        # On Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(Exact pinned workstation versions are preserved in [`env/requirements.txt`](env/requirements.txt) and [`env/environment_snapshot.json`](env/environment_snapshot.json).)*

### 3. Download External Datasets (One Command)

Large datasets (~340 MB total) are excluded from Git so the repository stays lightweight. Run the bundled helper script once on any new computer:

```bash
python scripts/setup_data.py
```

This automatically populates:
1. `reference_repo/Data/cicids2017_0.01km.csv` (2.5 MB, 19 features) and `reference_repo/Data/oracle_rf_100_0.01.csv` (14 MB, 200 features) from [`Western-OC2-Lab/Cross-Layer-Autonomous-Cybersecurity-Framework`](https://github.com/Western-OC2-Lab/Cross-Layer-Autonomous-Cybersecurity-Framework) at commit `570a3b5`.
2. `data/hf_cicids2017_temporal/train.parquet` (253 MB) and `test.parquet` (69 MB) from HuggingFace [`lacg030175/CICIDS2017`](https://huggingface.co/datasets/lacg030175/CICIDS2017) (`temporal` split, CC-BY-4.0), split chronologically at **mid-Tuesday (row 750,000)** with `stride=100` (`7,500` warm-start -> `20,779` online Tue-PM..Fri flows covering 7 unseen attack campaigns).

---

## Reproducing Each Checkpoint

All scripts use portable relative paths (`Path(__file__).resolve().parent.parent`) and can be run from the repository root on Linux, macOS, Windows, or WSL2.

### Checkpoint 1 — Leakage-Free Baselines & Feasibility
```bash
python src/math_feasibility_check.py   # Caputo L1 numerical feasibility check
python src/plot_dataset_profile.py     # 3-dataset drift & autocorrelation profiles
python src/run_cp1_baselines.py        # 16 baselines x 3 real datasets (3 seeds)
```

### Checkpoint 2 — Fixed-Order Caputo L1 Neural Network
```bash
python src/cp2_numerical_validation.py # 6-test math & FDEint 0.1.3 PECE validation (6/6 PASS)
python src/run_cp2_benchmarks.py       # 3-seed benchmarks + failure probes
```

### Checkpoint 3 — Drift-Aware Variable-Order `Adaptive-FNN`
```bash
python src/cp3_vo_verification.py      # Type-I VO convergence, twin parity & autograd check
python src/run_cp3_experiments.py      # Full 5-scenario (7 datasets) benchmark, stats & ablations
```

---

## Repository Structure

```text
.
├── README.md                          # Setup & reproduction guide (this file)
├── PROJECT_STATUS.md                  # Persistent checkpoint status & artifact index
├── requirements.txt                   # Portable cross-platform Python dependencies
├── scripts/
│   └── setup_data.py                  # One-command download of reference_repo & HF CICIDS2017
├── configs/
│   ├── cp1_baselines.yaml             # CP1 baseline experiment config
│   ├── cp2_fixed_fractional.yaml      # CP2 fixed-order FNN config
│   └── cp3_adaptive_fractional.yaml   # CP3 adaptive VO FNN & ablation config
├── src/
│   ├── data_utils.py                  # Leakage-free chronological loaders (3 real datasets)
│   ├── synthetic_drift.py             # Controlled [SYNTHETIC] drift generators (S1-S4)
│   ├── metrics_eval.py                # Macro-F1, FPR, Temporal Kappa (kappa_T), rolling windows
│   ├── baselines.py                   # River (ARF/SRP/HT/EFDT/SH-CASH), LightGBM, Online MLP
│   ├── fractional_nn.py               # CP2 CaputoL1Cell & StreamingSecurityNet
│   ├── adaptive_fractional_nn.py      # CP3 Type-I VO Adaptive-FNN, CausalDriftMonitor & ExpNet Twin
│   ├── math_feasibility_check.py      # CP1 feasibility check
│   ├── plot_dataset_profile.py        # CP1 dataset drift visualizations
│   ├── run_cp1_baselines.py           # CP1 benchmark runner
│   ├── cp2_numerical_validation.py    # CP2 6-test numerical verification suite
│   ├── run_cp2_benchmarks.py          # CP2 benchmark & failure-mode runner
│   ├── cp3_vo_verification.py         # CP3 Type-I VO & twin-parity verification
│   └── run_cp3_experiments.py         # CP3 full 5-scenario benchmark, stats & ablation runner
├── docs/
│   ├── cp1/                           # 8 CP1 reports + CP1_Implementation_Guide.md
│   ├── cp2/                           # 7 CP2 reports + CP2_Implementation_Guide.md
│   └── cp3/                           # 8 CP3 reports + CP3_Implementation_Guide.md
├── results/
│   ├── cp1/                           # CP1 CSV/JSON outputs & figures
│   ├── cp2/                           # CP2 CSV/JSON outputs & figures
│   └── cp3/                           # CP3 CSV/JSON outputs, stats, ablations & figures
├── env/                               # Exact workstation snapshot (requirements.txt, json)
├── data/                              # Local HF CICIDS2017 parquet cache (git-ignored)
└── reference_repo/                    # Local clone of IEEE TCOM 2025 reference repo (git-ignored)
```

---

## Working Across Multiple Computers (Git Workflow)

When switching between computers:
```bash
# On Computer A (save & push your latest work):
git add -A
git commit -m "Describe your update"
git push

# On Computer B (pull latest work):
git pull
# (First time only on Computer B: run `python scripts/setup_data.py`)
```

---

## Intermediate-Researcher Implementation Guides

Each checkpoint includes a plain-English guide with Mermaid architecture diagrams, layer-by-layer parameter tables, and annotated code walkthroughs:
- **CP1:** [`docs/cp1/CP1_Implementation_Guide.md`](docs/cp1/CP1_Implementation_Guide.md)
- **CP2:** [`docs/cp2/CP2_Implementation_Guide.md`](docs/cp2/CP2_Implementation_Guide.md)
- **CP3:** [`docs/cp3/CP3_Implementation_Guide.md`](docs/cp3/CP3_Implementation_Guide.md)

---

## References & Licenses

- **Reference Framework:** L. Yang et al., *"Cross-Layer Autonomous Cybersecurity Framework for Zero-Touch Networks"*, IEEE TCOM 2025 (DOI: `10.1109/TCOMM.2025.3547764`), [`Western-OC2-Lab/Cross-Layer-Autonomous-Cybersecurity-Framework`](https://github.com/Western-OC2-Lab/Cross-Layer-Autonomous-Cybersecurity-Framework).
- **Extended CICIDS2017 Temporal Dataset:** [`lacg030175/CICIDS2017`](https://huggingface.co/datasets/lacg030175/CICIDS2017) (CC-BY-4.0).
