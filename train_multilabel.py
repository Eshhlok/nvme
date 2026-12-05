import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.multioutput import ClassifierChain, MultiOutputClassifier
from xgboost import XGBClassifier

from common import (
    FAULT_CLASSES,
    RF_PARAMS,
    SHORT_NAMES,
    TARGET_COLUMNS,
    XGB_PARAMS,
    PerStageThresholdRule,
)

os.makedirs("output", exist_ok=True)
DATASET_FILE = "output/multilabel_fault_features.csv"
PRED_OUT = "output/multilabel_test_predictions.csv"
MODEL_OUT = "output/multilabel_models.joblib"
THRESH_OUT = "output/stage_thresholds.json"


def tune_thresholds(Y_val, P_val):
    grid = np.linspace(0.20, 0.80, 61)
    best_thresholds = []
    for j in range(Y_val.shape[1]):
        best_t, best_score = 0.50, -1.0
        for t in grid:
            score = f1_score(Y_val[:, j], (P_val[:, j] >= t).astype(int), zero_division=0)
            if score > best_score:
                best_score = score
                best_t = float(t)
        best_thresholds.append(best_t)
    return best_thresholds


def extract_positive_probs(model, X):
    raw = model.predict_proba(X)
    if isinstance(raw, list):
        return np.column_stack([p[:, 1] if p.shape[1] > 1 else p[:, 0] for p in raw])
    return np.asarray(raw)


def main():
    df = pd.read_csv(DATASET_FILE)
    queue_cols = [c for c in df.columns if "_q_" in c]
    latency_cols = ["latency_mean", "latency_max", "latency_p95", "latency_p99", "latency_std"]

    train_df = df[df["run_id"] <= 36].reset_index(drop=True)
    val_df = df[(df["run_id"] >= 37) & (df["run_id"] <= 48)].reset_index(drop=True)
    test_df = df[df["run_id"] >= 49].reset_index(drop=True)

    Y_train = train_df[TARGET_COLUMNS].values
    Y_val = val_df[TARGET_COLUMNS].values

    print("=" * 78)
    print("UNIFIED MULTI-LABEL MODEL TRAINING (common.py HYPERPARAMETERS & RULE)")
    print("=" * 78)
    print(f"Train windows : {len(train_df)} (runs 1-36)")
    print(f"Val windows   : {len(val_df)} (runs 37-48)")
    print(f"Test windows  : {len(test_df)} (runs 49-60)")
    print(f"Queue features: {len(queue_cols)}")

    # 1. Unified Per-Stage Threshold Rule (saved to JSON)
    rule = PerStageThresholdRule().fit(train_df, Y_train)
    rule.save_json(THRESH_OUT)
    rule_test_pred = rule.predict(test_df)

    # 2. Latency-Only XGBoost Baseline
    lat_xgb = MultiOutputClassifier(XGBClassifier(**XGB_PARAMS))
    lat_xgb.fit(train_df[latency_cols], Y_train)
    lat_test_prob = extract_positive_probs(lat_xgb, test_df[latency_cols])
    lat_test_pred = (lat_test_prob >= 0.50).astype(int)

    # 3. Random Forest Multi-Output (unified RF_PARAMS)
    rf_model = MultiOutputClassifier(RandomForestClassifier(**RF_PARAMS))
    rf_model.fit(train_df[queue_cols], Y_train)
    rf_val_prob = extract_positive_probs(rf_model, val_df[queue_cols])
    rf_test_prob = extract_positive_probs(rf_model, test_df[queue_cols])
    rf_thresh = tune_thresholds(Y_val, rf_val_prob)

    # 4. XGBoost Binary Relevance (unified XGB_PARAMS)
    br_model = MultiOutputClassifier(XGBClassifier(**XGB_PARAMS))
    br_model.fit(train_df[queue_cols], Y_train)
    br_val_prob = extract_positive_probs(br_model, val_df[queue_cols])
    br_test_prob = extract_positive_probs(br_model, test_df[queue_cols])
    br_thresh = tune_thresholds(Y_val, br_val_prob)

    # 5. XGBoost Classifier Chain (unified XGB_PARAMS)
    cc_model = ClassifierChain(XGBClassifier(**XGB_PARAMS), order=[0, 1, 2, 3, 4], random_state=42)
    cc_model.fit(train_df[queue_cols], Y_train)
    cc_val_prob = extract_positive_probs(cc_model, val_df[queue_cols])
    cc_test_prob = extract_positive_probs(cc_model, test_df[queue_cols])
    cc_thresh = tune_thresholds(Y_val, cc_val_prob)

    # Assemble test predictions with full metadata
    meta_cols = [
        "run_id", "window_start", "window_end", "regime",
        "active_fault_count", "combo_label", "is_pure_full_coverage",
        "mean_active_intensity",
    ]
    for f in FAULT_CLASSES:
        meta_cols.extend([f"y_{f}", f"overlap_ms_{f}", f"is_full_coverage_{f}", f"intensity_{f}"])
    meta_cols = [c for c in meta_cols if c in test_df.columns]

    out_df = test_df[meta_cols].copy()

    for j, f in enumerate(FAULT_CLASSES):
        out_df[f"stage_threshold_rule_prob_{f}"] = rule_test_pred[:, j].astype(float)
        out_df[f"stage_threshold_rule_pred_default_{f}"] = rule_test_pred[:, j]

        out_df[f"latency_xgb_prob_{f}"] = lat_test_prob[:, j]
        out_df[f"latency_xgb_pred_default_{f}"] = lat_test_pred[:, j]

        for name, prob, th in [
            ("rf_multilabel", rf_test_prob, rf_thresh),
            ("xgb_binary_relevance", br_test_prob, br_thresh),
            ("xgb_classifier_chain", cc_test_prob, cc_thresh),
        ]:
            out_df[f"{name}_prob_{f}"] = prob[:, j]
            out_df[f"{name}_pred_default_{f}"] = (prob[:, j] >= 0.50).astype(int)
            out_df[f"{name}_pred_tuned_{f}"] = (prob[:, j] >= th[j]).astype(int)

    out_df.to_csv(PRED_OUT, index=False)

    artifacts = {
        "stage_threshold_rule": {
            "model": rule,
            "thresholds": rule.thresholds,
            "feature_columns": queue_cols,
        },
        "latency_xgb": {
            "model": lat_xgb,
            "feature_columns": latency_cols,
            "thresholds": [0.50] * len(FAULT_CLASSES),
        },
        "rf_multilabel": {
            "model": rf_model,
            "feature_columns": queue_cols,
            "thresholds": rf_thresh,
        },
        "xgb_binary_relevance": {
            "model": br_model,
            "feature_columns": queue_cols,
            "thresholds": br_thresh,
        },
        "xgb_classifier_chain": {
            "model": cc_model,
            "feature_columns": queue_cols,
            "thresholds": cc_thresh,
        },
        "queue_features": queue_cols,
        "latency_features": latency_cols,
        "fault_classes": FAULT_CLASSES,
    }
    joblib.dump(artifacts, MODEL_OUT)

    print(f"Saved stage thresholds : {THRESH_OUT}")
    print(f"Saved test predictions : {PRED_OUT}")
    print(f"Saved model bundle     : {MODEL_OUT}")
    for f, t in rule.thresholds.items():
        print(f"  Rule threshold [{SHORT_NAMES[f]:10s}] = {t:.4f}")


if __name__ == "__main__":
    main()
