"""
Stage-restricted feature experiment (Phase 2D).

Hypothesis: full-feature learned models generalise poorly to unseen fault
combinations because they learn combination-specific signatures across all 7
queues. If each label's classifier sees ONLY the queue features of the stage
where that fault acts, generalisation to unseen combinations should improve.

Compares, on identical run-disjoint folds:
  - Stage-Threshold Rule
  - XGB Binary Relevance (all 63 features)          [existing]
  - XGB Stage-Restricted (per-label, own-stage only) [new]
Also reports in-distribution 5-fold grouped CV so the cost of restriction is visible.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score, accuracy_score, recall_score
from sklearn.multioutput import MultiOutputClassifier
from xgboost import XGBClassifier

from common import FAULT_CLASSES, SHORT_NAMES, XGB_PARAMS, PerStageThresholdRule

DATASET_FILE = "output/multilabel_fault_features.csv"
TARGET_COLUMNS = [f"y_{f}" for f in FAULT_CLASSES]

# Stages where each fault acts (matches the simulator / paper Fig. 1)
STAGE_PREFIXES = {
    "cpu_contention": ["host_cpu"],
    "pcie_contention": ["host_pcie"],
    "network_congestion": ["network"],
    "noisy_neighbour": ["target_nic", "target_pcie"],
    "ssd_saturation": ["ssd"],
}

COMBOS = [
    ("CPU + Network", ["cpu_contention", "network_congestion"]),
    ("Network + SSD", ["network_congestion", "ssd_saturation"]),
    ("PCIe + SSD", ["pcie_contention", "ssd_saturation"]),
    ("CPU + PCIe + NoisyNeigh", ["cpu_contention", "pcie_contention", "noisy_neighbour"]),
]


class StageRestrictedXGB:
    """One binary XGBoost per label, each using only its own stage's queue features."""

    def __init__(self, queue_cols):
        self.cols = {
            f: [c for c in queue_cols if any(c.startswith(p + "_q_") for p in STAGE_PREFIXES[f])]
            for f in FAULT_CLASSES
        }
        self.models = {}

    def fit(self, X_df, Y):
        for j, f in enumerate(FAULT_CLASSES):
            m = XGBClassifier(**XGB_PARAMS)
            m.fit(X_df[self.cols[f]], Y[:, j])
            self.models[f] = m
        return self

    def predict(self, X_df):
        out = np.zeros((len(X_df), len(FAULT_CLASSES)), dtype=int)
        for j, f in enumerate(FAULT_CLASSES):
            out[:, j] = self.models[f].predict(X_df[self.cols[f]])
        return out


def main():
    df = pd.read_csv(DATASET_FILE)
    queue_cols = [c for c in df.columns if "_q_" in c]
    groups = df["run_id"].values
    Y_all = df[TARGET_COLUMNS].values
    gkf = GroupKFold(n_splits=5)

    probe = StageRestrictedXGB(queue_cols)
    print("Features per label:", {SHORT_NAMES[f]: len(c) for f, c in probe.cols.items()})

    # ---------- in-distribution 5-fold grouped CV ----------
    oof = {"Stage-Threshold Rule": np.zeros_like(Y_all),
           "XGB Binary Relevance (63 feat)": np.zeros_like(Y_all),
           "XGB Stage-Restricted": np.zeros_like(Y_all)}
    for tr, te in gkf.split(df, Y_all, groups):
        tr_df, te_df = df.iloc[tr], df.iloc[te]
        oof["Stage-Threshold Rule"][te] = PerStageThresholdRule().fit(tr_df, Y_all[tr]).predict(te_df)
        br = MultiOutputClassifier(XGBClassifier(**XGB_PARAMS)).fit(tr_df[queue_cols], Y_all[tr])
        oof["XGB Binary Relevance (63 feat)"][te] = br.predict(te_df[queue_cols])
        oof["XGB Stage-Restricted"][te] = StageRestrictedXGB(queue_cols).fit(tr_df, Y_all[tr]).predict(te_df)

    cv_rows = []
    print("\nIN-DISTRIBUTION 5-fold grouped CV (all 60 runs, 4800 windows)")
    for name, P in oof.items():
        row = {
            "model": name,
            "macro_f1": round(f1_score(Y_all, P, average="macro", zero_division=0), 4),
            "micro_f1": round(f1_score(Y_all, P, average="micro", zero_division=0), 4),
            "exact_match": round(accuracy_score(Y_all, P), 4),
        }
        cv_rows.append(row)
        print(" ", row)
    pd.DataFrame(cv_rows).to_csv("output/phase2d_stage_restricted_cv.csv", index=False)

    # ---------- run-disjoint leave-combination-out ----------
    rows = []
    print("\nRUN-DISJOINT LEAVE-COMBINATION-OUT")
    for label, faults in COMBOS:
        is_combo = np.ones(len(df), dtype=bool)
        contains = np.ones(len(df), dtype=bool)
        for f in FAULT_CLASSES:
            v = df[f"y_{f}"].values
            is_combo &= (v == 1) if f in faults else (v == 0)
        for f in faults:
            contains &= df[f"y_{f}"].values == 1

        preds = {k: [] for k in oof}
        ys = []
        for tr, te in gkf.split(df, Y_all, groups):
            clean_tr = tr[~contains[tr]]
            eval_te = te[is_combo[te] & (df.iloc[te]["is_pure_full_coverage"].values == 1)]
            if len(eval_te) == 0:
                continue
            tr_df, te_df = df.iloc[clean_tr], df.iloc[eval_te]
            preds["Stage-Threshold Rule"].append(PerStageThresholdRule().fit(tr_df, Y_all[clean_tr]).predict(te_df))
            br = MultiOutputClassifier(XGBClassifier(**XGB_PARAMS)).fit(tr_df[queue_cols], Y_all[clean_tr])
            preds["XGB Binary Relevance (63 feat)"].append(br.predict(te_df[queue_cols]))
            preds["XGB Stage-Restricted"].append(StageRestrictedXGB(queue_cols).fit(tr_df, Y_all[clean_tr]).predict(te_df))
            ys.append(Y_all[eval_te])
        Y_eval = np.vstack(ys)
        for name, pl in preds.items():
            P = np.vstack(pl)
            rec = {SHORT_NAMES[f]: round(recall_score(Y_eval[:, FAULT_CLASSES.index(f)],
                                                      P[:, FAULT_CLASSES.index(f)], zero_division=0), 3)
                   for f in faults}
            rows.append({
                "held_out_combination": label, "model": name, "eval_windows": len(Y_eval),
                "micro_f1": round(f1_score(Y_eval, P, average="micro", zero_division=0), 4),
                "exact_match": round(accuracy_score(Y_eval, P), 4),
                "component_recalls": str(rec),
            })
    out = pd.DataFrame(rows)
    out.to_csv("output/phase2d_stage_restricted_lco.csv", index=False)
    print(out.to_string(index=False))

    summ = out.groupby("model")[["micro_f1", "exact_match"]].mean().round(4)
    print("\nMEAN OVER THE 4 HELD-OUT COMBINATIONS")
    print(summ.to_string())


if __name__ == "__main__":
    main()