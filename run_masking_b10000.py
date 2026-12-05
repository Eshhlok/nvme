"""Re-run the pooled 60-run masking test with B=10,000 bootstrap draws (p floor 1e-4).
Requires output/phase2_cv_oof_predictions.csv from run_phase2_robustness.py.
Output: output/phase2_cv_masking_bh_controlled_B10000.csv
"""
import pandas as pd
from eval_extensions import intensity_controlled_masking

oof = pd.read_csv("output/phase2_cv_oof_predictions.csv")
m = intensity_controlled_masking(oof, model_name="xgb_classifier_chain", mode="default",
                                 out_csv="output/phase2_cv_masking_bh_controlled_B10000.csv", n_boot=10000)
print("pairs with 1-sided intensity-controlled BH q < 0.05:", int((m.q_bh_1sided_int_ctrl < 0.05).sum()), "of", len(m))