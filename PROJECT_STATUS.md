# Persistent Project Status — ZTN Adaptive Fractional-Order Neural Networks

**Last Updated:** 2026-11-19  
**Current Checkpoint:** Checkpoint 3 (`COMPLETE — PENDING RESEARCHER APPROVAL`)  
**Approval Status:**
- CP1: `APPROVED` (2026-11-19)
- CP2: `APPROVED` (2026-11-19)
- CP3: `COMPLETE — PENDING APPROVAL`
- CP4: `LOCKED` (awaits explicit `APPROVE CP3`)

---

## Completed Tasks

### Checkpoint 1 (APPROVED)
- [x] Literature review through Nov 2026, 10-paper research gap matrix, reference repo audit (commit `570a3b5`, 6 flaws documented)
- [x] 3 chronological real datasets integrated & audited: `cicids2017_0.01km.csv` (19f), `oracle_rf_100_0.01.csv` (200f), and HuggingFace `lacg030175/CICIDS2017` (`hf_cicids2017_temporal`, 78f, Mon+Tue-AM warm-start -> Tue-PM..Fri 7 zero-day campaigns)
- [x] Leakage-free multi-seed prequential baseline reproduction (16 models x 3 datasets) + mathematical feasibility prototype + `CP1_Implementation_Guide.md`

### Checkpoint 2 (APPROVED)
- [x] Continuous-time Caputo FDE + dissipative vector field + discrete L1 Short-Memory formulation (`docs/cp2/CP2_Mathematical_Formulation.md`)
- [x] Modular PyTorch `CaputoL1Cell` & capacity-matched `StreamingSecurityNet` (`src/fractional_nn.py`), 6/6 numerical validation suite (`src/cp2_numerical_validation.py`, including `FDEint 0.1.3` PECE cross-check)
- [x] 3-seed benchmarks across 3 synthetic drift scenarios + 3 real ZTN datasets + 6 documented failure modes (`CP2_Failure_Analysis.md`) + `CP2_Implementation_Guide.md`

### Checkpoint 3 (COMPLETE — READY FOR REVIEW)
- [x] Task A: Type-I Variable-Order Caputo mathematical formulation & BIBO proof (`docs/cp3/CP3_Mathematical_Definition.md`)
- [x] Task B: Causal 5-D drift monitor + ADWIN + adaptive controller + normalized gated residual fusion fixing CP2 norm dominance (`src/adaptive_fractional_nn.py`, `docs/cp3/CP3_Proposed_Method.md`, `docs/cp3/CP3_Implementation_Guide.md`)
- [x] Task C: Programmatic VO verification (`src/cp3_vo_verification.py`: Type-I empirical order `1.202 >= 1.15`, exact twin parameter parity `18,291 == 18,291`, convex weights sum error `0.0`, autograd rel err `1.30e-6`)
- [x] Task D: Full 5-scenario (7-dataset: 4 `[SYNTHETIC]` + 3 real ZTN), 11-model, 3–5 seed benchmark suite (`src/run_cp3_experiments.py`, `configs/cp3_adaptive_fractional.yaml`, `docs/cp3/CP3_Experiment_Results.md`)
- [x] Task E: 4-axis ablation study (4-way core isolation, CP2 vs CP3 fusion fix, controller strategy, memory horizon `L ∈ {8,16,32,64}`) (`docs/cp3/CP3_Ablation_Study.md`)
- [x] Task F: Paired statistical tests (28 pairs: paired $t$-test, 95% CI, Cohen's $d$) (`docs/cp3/CP3_Statistical_Analysis.md`)
- [x] Task G: Complexity, memory, latency breakdown & Pareto analysis (`docs/cp3/CP3_Complexity_Analysis.md`)
- [x] Task H: Validation Report & publication-readiness verdict (`docs/cp3/CP3_Validation_Report.md`)

## Pending Tasks
- [ ] Await researcher decision (`APPROVE CP3` or requested revisions)
- [ ] Checkpoint 4 (LOCKED): IEEE-style research paper draft, publication-grade figures/tables, full reproducibility package, and final quality gate

## Standing Researcher Preferences
1. Clean, modular, intermediate-researcher-friendly Python code with plain-English comments.
2. Dedicated `CP[N]_Implementation_Guide.md` at every checkpoint with Mermaid flow diagrams, exact layer/parameter tables, and annotated code snippets.
3. Three real chronological datasets (`cicids2017_0.01km`, `oracle_rf_100_0.01`, `hf_cicids2017_temporal` Mon+Tue½ -> Fri) + explicitly labeled controlled synthetic drift benchmarks.

## Artifact Index (CP3)
- `docs/cp3/CP3_Mathematical_Definition.md`
- `docs/cp3/CP3_Proposed_Method.md`
- `docs/cp3/CP3_Implementation_Guide.md`
- `docs/cp3/CP3_Experiment_Results.md`
- `docs/cp3/CP3_Ablation_Study.md`
- `docs/cp3/CP3_Statistical_Analysis.md`
- `docs/cp3/CP3_Complexity_Analysis.md`
- `docs/cp3/CP3_Validation_Report.md`
- `src/adaptive_fractional_nn.py`, `src/cp3_vo_verification.py`, `src/run_cp3_experiments.py`, `configs/cp3_adaptive_fractional.yaml`
- `results/cp3/cp3_vo_verification.json`, `results/cp3/cp3_summary_all.csv`, `results/cp3/cp3_raw_all.csv`, `results/cp3/cp3_statistical_tests.csv`, `results/cp3/cp3_ablation_summary.csv`, `results/cp3/cp3_ablation_raw.csv`
- `results/cp3/cp3_alpha_dynamics.png`, `results/cp3/cp3_5scenario_comparison.png`, `results/cp3/cp3_pareto_efficiency.png`
