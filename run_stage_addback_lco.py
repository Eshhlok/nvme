"""
Phase 2E: stage add-back test for leave-combination-out generalisation.

For each held-out combination (run-disjoint, all windows containing the pair
stripped from training), per-label XGBoost models are trained on:
  own      : only the label's own stage features
  own+1    : own stage + ONE other stage (every choice, averaged)
  own+3    : own stage + THREE other stages (2 fixed random subsets, averaged)
  all      : all 7 stages (63 features)
plus the Stage-Threshold Rule. Per-window predictions are saved so that
run-clustered bootstrap CIs can be computed afterwards.

Usage: python run_stage_addback_lco.py [combo_index 0-3]   (no argument = run all four)
"""
import sys
import itertools
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from xgboost import XGBClassifier

from common import FAULT_CLASSES, XGB_PARAMS, PerStageThresholdRule

DATASET_FILE = "output/multilabel_fault_features.csv"
TARGET_COLUMNS = [f"y_{f}" for f in FAULT_CLASSES]
ALL_STAGES = ["host_cpu", "host_pcie", "host_nic", "network", "target_nic", "target_pcie", "ssd"]
OWN = {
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


def cols_for(queue_cols, stages):
    return [c for c in queue_cols if any(c.startswith(s + "_q_") for s in stages)]


def variants(fault):
    """Return {variant_name: [list of stage-sets]} for this label."""
    own = OWN[fault]
    others = [s for s in ALL_STAGES if s not in own]
    rng = np.random.default_rng(7)
    v = {"own": [own]}
    v["own+1"] = [own + [o] for o in others]
    v["own+3"] = [own + list(rng.choice(others, 3, replace=False)) for _ in range(2)]
    v["all"] = [ALL_STAGES]
    return v


def run_combo(ci):
    label, faults = COMBOS[ci]
    df = pd.read_csv(DATASET_FILE)
    queue_cols = [c for c in df.columns if "_q_" in c]
    Y_all = df[TARGET_COLUMNS].values
    groups = df["run_id"].values
    gkf = GroupKFold(n_splits=5)

    is_combo = np.ones(len(df), dtype=bool)
    contains = np.ones(len(df), dtype=bool)
    for f in FAULT_CLASSES:
        v = df[f"y_{f}"].values
        is_combo &= (v == 1) if f in faults else (v == 0)
    for f in faults:
        contains &= df[f"y_{f}"].values == 1

    recs = []
    for tr, te in gkf.split(df, Y_all, groups):
        clean = tr[~contains[tr]]
        ev = te[is_combo[te] & (df.iloc[te]["is_pure_full_coverage"].values == 1)]
        if len(ev) == 0:
            continue
        tr_df, te_df = df.iloc[clean], df.iloc[ev]
        # rule
        P = PerStageThresholdRule().fit(tr_df, Y_all[clean]).predict(te_df)
        for k, (idx, run) in enumerate(zip(ev, te_df["run_id"].values)):
            recs.append(("rule", 0, idx, run, P[k]))
        # per-label variants
        preds = {}  # (variant, repeat) -> array [n_eval, 5]
        for j, f in enumerate(FAULT_CLASSES):
            for vname, sets in variants(f).items():
                for r, stages in enumerate(sets):
                    cols = cols_for(queue_cols, stages)
                    m = XGBClassifier(**XGB_PARAMS).fit(tr_df[cols], Y_all[clean][:, j])
                    key = (vname, r)
                    preds.setdefault(key, np.zeros((len(ev), len(FAULT_CLASSES)), dtype=int))
                    preds[key][:, j] = m.predict(te_df[cols])
        for (vname, r), arr in preds.items():
            for k, (idx, run) in enumerate(zip(ev, te_df["run_id"].values)):
                recs.append((vname, r, idx, run, arr[k]))

    rows = []
    for variant, rep, idx, run, p in recs:
        row = {"combo": label, "variant": variant, "repeat": rep, "row_index": idx, "run_id": run}
        for j, f in enumerate(FAULT_CLASSES):
            row[f"pred_{f}"] = int(p[j])
            row[f"y_{f}"] = int(Y_all[idx, j])
        rows.append(row)
    pd.DataFrame(rows).to_csv(f"output/phase2e_addback_preds_{ci}.csv", index=False)
    print(f"saved combo {ci} ({label}): {len(rows)} prediction rows")


def main():
    targets = [int(sys.argv[1])] if len(sys.argv) > 1 else range(len(COMBOS))
    for ci in targets:
        run_combo(ci)


if __name__ == "__main__":
    main()