"""Phase 2C-ext: intensity sweep for all-63 chain vs stage-restricted XGB vs stage-threshold rule.
All models are fit on the Phase 1 training split (runs 1-36). Output: output/phase2_intensity_sweep_models.csv
Note: re-runs run_phase2_robustness.run_intensity_sweep per model; the chain file output/phase2_intensity_sweep.csv is restored last.
"""
import contextlib, io
import pandas as pd, joblib
import run_phase2_robustness as r
from common import FAULT_CLASSES, PerStageThresholdRule
from run_stage_restricted_lco import StageRestrictedXGB

df = pd.read_csv("output/multilabel_fault_features.csv")
b = joblib.load("output/multilabel_models.joblib")
cc = b["xgb_classifier_chain"]["model"]; qc = b["xgb_classifier_chain"]["feature_columns"]
tr = df[df.split == "train"]; Ytr = tr[[f"y_{f}" for f in FAULT_CLASSES]].values


class RuleW:
    def __init__(self): self.m = PerStageThresholdRule().fit(tr, Ytr)
    def predict(self, X): return self.m.predict(X)


class StageW:
    def __init__(self): self.m = StageRestrictedXGB(qc).fit(tr, Ytr)
    def predict(self, X): return self.m.predict(X)


res = []
for name, model in [("chain_all63", cc), ("stage_restricted", StageW()), ("rule", RuleW())]:
    with contextlib.redirect_stdout(io.StringIO()):
        r.run_intensity_sweep(model, qc)
    d = pd.read_csv("output/phase2_intensity_sweep.csv"); d["model"] = name; res.append(d)
with contextlib.redirect_stdout(io.StringIO()):
    r.run_intensity_sweep(cc, qc)  # restore chain-only file
al = pd.concat(res); al.to_csv("output/phase2_intensity_sweep_models.csv", index=False)
print(al.groupby(["intensity", "model"])[["recall", "exact_match"]].mean().round(3).unstack().to_string())