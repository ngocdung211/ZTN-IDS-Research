"""
Controlled Synthetic Concept Drift Benchmarks (EXPLICITLY LABELED SYNTHETIC).

Purpose:
  Real network datasets (CICIDS2017, ORACLE RF) have strong label autocorrelation
  and merged/sequential attack regimes that confound gradual vs. recurring drift.
  These controlled synthetic streams isolate:
    1. 'synth_gradual'   : Smooth probabilistic transition Concept A -> Concept B
    2. 'synth_recurring' : Cyclic recurrence A -> B -> A -> B (tests knowledge retention
                           and catastrophic forgetting when Concept A reappears!)
    3. 'synth_abrupt'    : Sudden regime switches A -> B -> C (tests adaptation delay
                           and fractional memory inertia!)

Design properties:
  - 16 continuous features (comparable to CICIDS2017-1%'s 19 features).
  - Realistic ~25% positive (attack) class imbalance.
  - ZERO artificial label autocorrelation within regimes (i.i.d. draws per regime,
    so No-Change Lag-1 achieves only ~62%, ensuring high Macro-F1 reflects genuine
    decision-boundary learning!).
  - Each concept (A, B, C) combines a distinct nonlinear decision hyperplane +
    mild background traffic shift so stateful dynamical networks can infer regime
    context causally from incoming observations x_t alone (never from y_{t-1}).
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd

from data_utils import StreamDataset


def _sample_concept(
    rng: np.random.Generator,
    n: int,
    concept_id: int,
    dim: int = 16,
    pos_quantile: float = 0.75,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate n i.i.d. samples (X, y) from one of three nonlinear concepts (A=0, B=1, C=2).
    Each concept has its own subtle covariate signature (mean shift on context channels)
    AND a genuinely rotated nonlinear decision boundary (real concept drift P(y|x)).
    """
    # Subtle regime context shift in channels 0..3 (models evolving background traffic)
    mean_shifts = {
        0: np.array([0.8, -0.6, 0.4, -0.4] + [0.0] * (dim - 4)),
        1: np.array([-0.8, 0.7, -0.5, 0.5] + [0.0] * (dim - 4)),
        2: np.array([0.2, 0.9, 0.8, -0.8] + [0.0] * (dim - 4)),
    }
    X = rng.normal(loc=0.0, scale=1.0, size=(n, dim)) + mean_shifts[concept_id]

    # Nonlinear scoring rule that rotates sharply between concepts A, B, and C
    if concept_id == 0:
        # Concept A: quadratic + interaction on features 4..9
        score = (
            1.4 * X[:, 4]
            - 1.2 * X[:, 5]
            + 0.9 * (X[:, 6] * X[:, 7])
            + 0.6 * np.sin(X[:, 8])
            - 0.7 * X[:, 9]
        )
    elif concept_id == 1:
        # Concept B: flipped signs + different feature subset (features 5..12)
        score = (
            -1.4 * X[:, 4]
            + 1.3 * X[:, 5]
            - 0.9 * (X[:, 6] * X[:, 7])
            + 1.1 * X[:, 10]
            - 0.9 * X[:, 11]
            + 0.7 * np.cos(X[:, 12])
        )
    else:
        # Concept C: third distinct attack mechanism (features 8..15)
        score = (
            1.2 * X[:, 8]
            + 1.1 * X[:, 12]
            - 1.3 * X[:, 13]
            + 0.8 * (X[:, 14] ** 2 - 1.0)
            - 0.8 * X[:, 15]
        )

    # Add realistic observation noise so Bayes-optimal accuracy is ~94-95%
    score = score + rng.normal(0.0, 0.45, size=n)
    thresh = np.quantile(score, pos_quantile)
    y = (score >= thresh).astype(np.int64)
    return X, y


def make_synthetic_drift_dataset(
    scenario: str,
    seed: int = 12345,
    dim: int = 16,
) -> StreamDataset:
    """
    Build one of three deterministic synthetic concept-drift streams:
      - 'synth_gradual'   : Warm-start A (1,000) -> Test: A (2,000) -> Gradual A->B (3,000) -> B (3,000)
      - 'synth_recurring' : Warm-start A (1,200) -> Test: A (2,000) -> B (2,500) -> A (2,500) -> B (2,500)
      - 'synth_abrupt'    : Warm-start A (1,000) -> Test: A (2,500) -> B (3,000) -> C (3,000)
    """
    rng = np.random.default_rng(seed)
    cols = [f"f{i}" for i in range(dim)]

    if scenario == "synth_stable":
        # Scenario 1: Completely stationary stream (Concept A throughout, no drift)
        X_tr, y_tr = _sample_concept(rng, 1000, concept_id=0, dim=dim)
        X_te, y_te = _sample_concept(rng, 8000, concept_id=0, dim=dim)
        drift_pts = []
        drift_lbls = []
        regimes = np.full(8000, "A")

    elif scenario == "synth_gradual":
        X_tr, y_tr = _sample_concept(rng, 1000, concept_id=0, dim=dim)
        X_p1, y_p1 = _sample_concept(rng, 2000, concept_id=0, dim=dim)

        # Gradual transition over 3,000 steps: P(Concept B) ramps linearly 0 -> 1
        n_grad = 3000
        X_a, y_a = _sample_concept(rng, n_grad, concept_id=0, dim=dim)
        X_b, y_b = _sample_concept(rng, n_grad, concept_id=1, dim=dim)
        p_b = np.linspace(0.0, 1.0, n_grad)
        choose_b = rng.random(n_grad) < p_b
        X_g = np.where(choose_b[:, None], X_b, X_a)
        y_g = np.where(choose_b, y_b, y_a)

        X_p3, y_p3 = _sample_concept(rng, 3000, concept_id=1, dim=dim)
        X_te = np.vstack([X_p1, X_g, X_p3])
        y_te = np.concatenate([y_p1, y_g, y_p3])
        drift_pts = [2000, 5000]
        drift_lbls = ["Gradual Start (A->B)", "Gradual End (B)"]
        regimes = np.concatenate([
            np.full(2000, "A"),
            np.full(n_grad, "A->B"),
            np.full(3000, "B"),
        ])

    elif scenario == "synth_recurring":
        X_tr, y_tr = _sample_concept(rng, 1200, concept_id=0, dim=dim)
        X1, y1 = _sample_concept(rng, 2000, concept_id=0, dim=dim)
        X2, y2 = _sample_concept(rng, 2500, concept_id=1, dim=dim)
        X3, y3 = _sample_concept(rng, 2500, concept_id=0, dim=dim)  # Recurrence of A!
        X4, y4 = _sample_concept(rng, 2500, concept_id=1, dim=dim)  # Recurrence of B!
        X_te = np.vstack([X1, X2, X3, X4])
        y_te = np.concatenate([y1, y2, y3, y4])
        drift_pts = [2000, 4500, 7000]
        drift_lbls = ["A->B", "B->A (Recur)", "A->B (Recur)"]
        regimes = np.concatenate([
            np.full(2000, "A1"),
            np.full(2500, "B1"),
            np.full(2500, "A2"),
            np.full(2500, "B2"),
        ])

    elif scenario == "synth_abrupt":
        X_tr, y_tr = _sample_concept(rng, 1000, concept_id=0, dim=dim)
        X1, y1 = _sample_concept(rng, 2500, concept_id=0, dim=dim)
        X2, y2 = _sample_concept(rng, 3000, concept_id=1, dim=dim)
        X3, y3 = _sample_concept(rng, 3000, concept_id=2, dim=dim)
        X_te = np.vstack([X1, X2, X3])
        y_te = np.concatenate([y1, y2, y3])
        drift_pts = [2500, 5500]
        drift_lbls = ["Abrupt A->B", "Abrupt B->C"]
        regimes = np.concatenate([
            np.full(2500, "A"),
            np.full(3000, "B"),
            np.full(3000, "C"),
        ])
    else:
        raise ValueError(f"Unknown synthetic scenario: {scenario}")

    return StreamDataset(
        name=f"{scenario} [SYNTHETIC]",
        X_train=pd.DataFrame(X_tr, columns=cols),
        y_train=y_tr,
        X_test=pd.DataFrame(X_te, columns=cols),
        y_test=y_te,
        feature_names=cols,
        drift_points_test=drift_pts,
        drift_labels_test=drift_lbls,
        multiclass_test=regimes,
    )
