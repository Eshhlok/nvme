"""Phase 2F: in-distribution paired run-clustered bootstrap: all-63 vs stage-restricted vs rule (5-fold grouped CV, 60 runs)."""
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.multioutput import MultiOutputClassifier
from xgboost import XGBClassifier
from common import FAULT_CLASSES, XGB_PARAMS, PerStageThresholdRule
from run_stage_restricted_lco import StageRestrictedXGB

df = pd.read_csv("output/multilabel_fault_features.csv")
qc = [c for c in df.columns if "_q_" in c]
Y = df[[f"y_{f}" for f in FAULT_CLASSES]].values
g = df["run_id"].values
oof = {k: np.zeros_like(Y) for k in ["rule", "all63_BR", "stage_restricted"]}
for tr, te in GroupKFold(n_splits=5).split(df, Y, g):
    a, b = df.iloc[tr], df.iloc[te]
    oof["rule"][te] = PerStageThresholdRule().fit(a, Y[tr]).predict(b)
    oof["all63_BR"][te] = MultiOutputClassifier(XGBClassifier(**XGB_PARAMS)).fit(a[qc], Y[tr]).predict(b[qc])
    oof["stage_restricted"][te] = StageRestrictedXGB(qc).fit(a, Y[tr]).predict(b)

runs = np.unique(g); pos = {r: i for i, r in enumerate(runs)}; rp = np.array([pos[x] for x in g])
def stats(P):
    tp = ((P == 1) & (Y == 1)).sum(0); fp = ((P == 1) & (Y == 0)).sum(0); fn = ((P == 0) & (Y == 1)).sum(0)
    return tp, fp, fn
# per-run sufficient statistics
S = {}
for k, P in oof.items():
    tp = np.zeros((len(runs), 5)); fp = tp.copy(); fn = tp.copy(); ex = np.zeros(len(runs)); n = np.zeros(len(runs))
    for j in range(5):
        np.add.at(tp[:, j], rp, ((P[:, j] == 1) & (Y[:, j] == 1)))
        np.add.at(fp[:, j], rp, ((P[:, j] == 1) & (Y[:, j] == 0)))
        np.add.at(fn[:, j], rp, ((P[:, j] == 0) & (Y[:, j] == 1)))
    np.add.at(ex, rp, (P == Y).all(1)); np.add.at(n, rp, 1)
    S[k] = (tp, fp, fn, ex, n)
def macro(k, w):
    tp, fp, fn, ex, n = S[k]
    t, f, m = (w[:, None] * tp).sum(0), (w[:, None] * fp).sum(0), (w[:, None] * fn).sum(0)
    d = 2 * t + f + m
    return float(np.mean(np.where(d > 0, 2 * t / np.maximum(d, 1), 0))), float((w * ex).sum() / (w * n).sum())
rng = np.random.default_rng(11); B = 5000
boots = []
for _ in range(B):
    w = np.bincount(rng.integers(0, len(runs), len(runs)), minlength=len(runs)).astype(float)
    boots.append({k: macro(k, w) for k in S})
one = np.ones(len(runs)); pt = {k: macro(k, one) for k in S}
rows = []
for k in S:
    mb = np.array([b[k][0] for b in boots]); eb = np.array([b[k][1] for b in boots])
    rows.append({"model": k, "macro_f1": round(pt[k][0], 4), "macro_ci": f"[{np.percentile(mb,2.5):.4f}, {np.percentile(mb,97.5):.4f}]",
                 "exact_match": round(pt[k][1], 4), "exact_ci": f"[{np.percentile(eb,2.5):.4f}, {np.percentile(eb,97.5):.4f}]"})
print(pd.DataFrame(rows).to_string(index=False)); pd.DataFrame(rows).to_csv("output/phase2f_cv_ci.csv", index=False)
print("\nPAIRED macro-F1 differences")
drows = []
for a, b_ in [("stage_restricted", "all63_BR"), ("stage_restricted", "rule"), ("all63_BR", "rule")]:
    d = np.array([x[a][0] - x[b_][0] for x in boots]); p = pt[a][0] - pt[b_][0]
    drows.append({"A": a, "B": b_, "delta": round(p, 4), "ci95": f"[{np.percentile(d,2.5):+.4f}, {np.percentile(d,97.5):+.4f}]"})
print(pd.DataFrame(drows).to_string(index=False)); pd.DataFrame(drows).to_csv("output/phase2f_cv_paired_diffs.csv", index=False)