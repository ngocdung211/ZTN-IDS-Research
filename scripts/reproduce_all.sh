#!/usr/bin/env bash
# One-command reproducibility script for ZTN Adaptive Fractional-Order Neural Networks (CP1-CP4).
# Usage:
#   bash scripts/reproduce_all.sh --quick   # Fast verification + regenerate CP4 figures/tables/PDF (~30s)
#   bash scripts/reproduce_all.sh --full    # Re-run all CP1-CP4 benchmarks from scratch + compile PDF

set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

MODE="${1:---quick}"
PYTHON_BIN="${PYTHON_BIN:-python}"
if [ -x "$HOME/miniforge3/envs/ztn_frac/bin/python" ]; then
    PYTHON_BIN="$HOME/miniforge3/envs/ztn_frac/bin/python"
fi

echo "=== Using Python: $PYTHON_BIN (Mode: $MODE) ==="
"$PYTHON_BIN" scripts/setup_data.py

if [ "$MODE" = "--quick" ]; then
    echo "[1/3] Running CP2 & CP3 mathematical verification suites ..."
    "$PYTHON_BIN" src/cp2_numerical_validation.py
    "$PYTHON_BIN" src/cp3_vo_verification.py

    echo "[2/3] Generating CP4 publication figures and LaTeX tables ..."
    "$PYTHON_BIN" src/generate_cp4_paper_assets.py
elif [ "$MODE" = "--full" ]; then
    echo "[1/5] Running CP1 feasibility & baselines ..."
    "$PYTHON_BIN" src/math_feasibility_check.py
    "$PYTHON_BIN" src/plot_dataset_profile.py
    "$PYTHON_BIN" src/run_cp1_baselines.py

    echo "[2/5] Running CP2 validation & fixed-order benchmarks ..."
    "$PYTHON_BIN" src/cp2_numerical_validation.py
    "$PYTHON_BIN" src/run_cp2_benchmarks.py

    echo "[3/5] Running CP3 VO verification & 5-scenario ablations ..."
    "$PYTHON_BIN" src/cp3_vo_verification.py
    "$PYTHON_BIN" src/run_cp3_experiments.py

    echo "[4/6] Running CP3 extensions (bs=1 SH-CASH, PCA/SelectK, System Upgrades A-D) ..."
    "$PYTHON_BIN" src/run_cp3_extension.py
    "$PYTHON_BIN" src/run_cp3_system_upgrades.py

    echo "[5/6] Running Bucket 2 analytics & Bucket 3 robustness/sensitivity/2.83M scalability ..."
    "$PYTHON_BIN" src/extract_bucket2_analytics.py
    "$PYTHON_BIN" src/run_bucket3_robustness_sensitivity.py
    "$PYTHON_BIN" src/run_bucket3_scalability.py

    echo "[6/6] Generating CP4 publication figures, learning curves & LaTeX tables ..."
    "$PYTHON_BIN" src/generate_cp4_paper_assets.py
    "$PYTHON_BIN" src/generate_learning_curves.py
else
    echo "Unknown mode: $MODE (use --quick or --full)"
    exit 1
fi

if command -v pdflatex >/dev/null 2>&1; then
    echo "[PDF 1/2] Compiling 17-page Final Project Report paper/ZTN_Data_Science_Final_Report_17p.pdf ..."
    (
        cd paper
        pdflatex -interaction=nonstopmode report_17p.tex >/dev/null
        bibtex report_17p >/dev/null
        pdflatex -interaction=nonstopmode report_17p.tex >/dev/null
        pdflatex -interaction=nonstopmode report_17p.tex >/dev/null
        cp report_17p.pdf ZTN_Data_Science_Final_Report_17p.pdf
    )
    echo "[OK] Compiled paper/ZTN_Data_Science_Final_Report_17p.pdf"

    echo "[PDF 2/2] Compiling IEEE companion manuscript paper/ZTN_Adaptive_FNN_IEEE_Manuscript.pdf ..."
    (
        cd paper
        pdflatex -interaction=nonstopmode main.tex >/dev/null
        bibtex main >/dev/null
        pdflatex -interaction=nonstopmode main.tex >/dev/null
        pdflatex -interaction=nonstopmode main.tex >/dev/null
        cp main.pdf ZTN_Adaptive_FNN_IEEE_Manuscript.pdf
    )
    echo "[OK] Compiled paper/ZTN_Adaptive_FNN_IEEE_Manuscript.pdf"
fi

echo "=== Reproduction ($MODE) completed successfully! ==="
