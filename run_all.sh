#!/usr/bin/env bash
set -euo pipefail

python -u generate_multilabel_dataset.py
python -u extract_multilabel_features.py
python -u train_multilabel.py
python -u evaluate_multilabel.py
python -u analyze_multilabel_diagnostics.py
python -u generate_bonus_charts.py
python -u run_phase2_robustness.py
python -u run_stage_restricted_lco.py
python -u run_stage_addback_lco.py
python -u run_stage_addback_analysis.py
python -u run_stage_restricted_cv_ci.py
python -u plot_phase2_robustness.py
python -u generate_readme.py

echo "Full pipeline, robustness suite, ablations, figures, and README regenerated."