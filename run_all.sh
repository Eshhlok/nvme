#!/usr/bin/env bash
set -euo pipefail

python -u generate_multilabel_dataset.py
python -u extract_multilabel_features.py
python -u train_multilabel.py
python -u evaluate_multilabel.py
python -u analyze_multilabel_diagnostics.py
python -u generate_bonus_charts.py
python -u run_phase2_robustness.py          # writes phase2_cv_oof_predictions.csv, LCO, sweeps
python -u run_masking_b10000.py             # needs phase2_cv_oof_predictions.csv
python -u run_stage_restricted_lco.py
python -u run_stage_addback_lco.py          # no argument = all four held-out combinations
python -u run_stage_addback_analysis.py
python -u run_stage_restricted_cv_ci.py
python -u run_intensity_sweep_models.py     # needs multilabel_models.joblib
python -u plot_phase2_robustness.py
python -u generate_readme.py

echo "Full pipeline, robustness suite, ablations, figures, and README regenerated."