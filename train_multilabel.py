import os
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, hamming_loss
from sklearn.multioutput import ClassifierChain, MultiOutputClassifier
from xgboost import XGBClassifier

os.makedirs("output", exist_ok=True)

INPUT_FILE = "output/multilabel_fault_features.csv"
MODEL_OUT = "output/multilabel_models.joblib"
PRED_OUT = "output/multilabel_test_predictions.csv"
THRESH_OUT = "output/multilabel_thresholds.csv"

FAULT_CLASSES = [
    "cpu_contention",
    "pcie_contention",
    "network_congestion",
    "noisy_neighbour",
    "ssd_saturation",
]
TARGET_COLUMNS = [f"y_{f}" for f in FAULT_CLASSES]

LATENCY_COLUMNS = [
    "latency_mean",
    "latency_max",
    "latency_p95",
    "latency_p99",
    "latency_std",
]

STAGE_QUEUE_MAP = {
    "cpu_contention": ["host_cpu_q_mean"],
    "pcie_contention": ["host_pcie_q_mean"],
    "network_congestion": ["network_q_mean"],
    "noisy_neighbour": ["target_nic_q_mean", "target_pcie_q_mean"],
    "ssd_saturation": ["ssd_q_mean"],
}


class PerStageThresholdRule:
    """
    Domain-grounded multi-label rule baseline analogous to the single-label
    busiest-queue heuristic: monitors each fault's target stage queue depth
    and learns a single F1-optimal threshold per stage on the training split.
    """

    def __init__(self, stage_map=None):
        self.stage_map = stage_map or STAGE_QUEUE_MAP
        self.thresholds_ = {}

    def _stage_signal(self, df, fault_name):
        cols = self.stage_map[fault_name]
        return df[cols].sum(axis=1).values

    def fit(self, train_df, Y_train):
        for j, fault_name in enumerate(FAULT_CLASSES):
            sig = self._stage_signal(train_df, fault_name)
            y_true = Y_train[:, j]

            pos_vals = sig[sig > 0]
            if len(pos_vals) == 0:
                self.thresholds_[fault_name] = 0.0
                continue

            candidates = np.unique(
                np.concatenate([
                    np.linspace(0.01, np.percentile(pos_vals, 95), 200),
                    np.quantile(pos_vals, np.linspace(0.05, 0.95, 91)),
                ])
            )

            best_f1 = -1.0
            best_tau = float(candidates[0])
            for tau in candidates:
                preds = (sig >= tau).astype(int)
                score = f1_score(y_true, preds, zero_division=0)
                if score > best_f1:
                    best_f1 = score
                    best_tau = float(tau)

            self.thresholds_[fault_name] = round(best_tau, 4)
        return self

    def predict(self, df):
        preds = np.zeros((len(df), len(FAULT_CLASSES)), dtype=int)
        for j, fault_name in enumerate(FAULT_CLASSES):
            sig = self._stage_signal(df, fault_name)
            preds[:, j] = (sig >= self.thresholds_[fault_name]).astype(int)
        return preds


def make_xgb_base():
    return XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )


def extract_probabilities(model, X_arr):
    raw_proba = model.predict_proba(X_arr)
    if isinstance(raw_proba, list):
        return np.column_stack([p[:, 1] for p in raw_proba])
    return np.asarray(raw_proba)


def tune_thresholds(y_true, y_prob):
    grid = np.arange(0.20, 0.81, 0.02)
    best_thresholds = np.full(y_true.shape[1], 0.50)

    for j in range(y_true.shape[1]):
        best_f1 = -1.0
        best_t = 0.50
        for t in grid:
            preds_j = (y_prob[:, j] >= t).astype(int)
            score = f1_score(y_true[:, j], preds_j, zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_t = float(round(t, 2))
        best_thresholds[j] = best_t

    return best_thresholds


def apply_thresholds(y_prob, thresholds):
    return (y_prob >= thresholds[np.newaxis, :]).astype(int)


def summarize_predictions(name, y_true, y_pred):
    return {
        "model": name,
        "macro_f1": round(f1_score(y_true, y_pred, average="macro", zero_division=0), 4),
        "micro_f1": round(f1_score(y_true, y_pred, average="micro", zero_division=0), 4),
        "hamming_loss": round(hamming_loss(y_true, y_pred), 4),
        "exact_match": round(accuracy_score(y_true, y_pred), 4),
    }


def main():
    df = pd.read_csv(INPUT_FILE)
    queue_cols = [c for c in df.columns if "_q_" in c]
    assert len(queue_cols) == 63, f"Expected 63 queue features, got {len(queue_cols)}"

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    X_train_q = train_df[queue_cols].values
    X_val_q = val_df[queue_cols].values
    X_test_q = test_df[queue_cols].values

    X_train_lat = train_df[LATENCY_COLUMNS].values
    X_val_lat = val_df[LATENCY_COLUMNS].values
    X_test_lat = test_df[LATENCY_COLUMNS].values

    Y_train = train_df[TARGET_COLUMNS].values
    Y_val = val_df[TARGET_COLUMNS].values
    Y_test = test_df[TARGET_COLUMNS].values

    print("=" * 70)
    print("MULTI-LABEL MODEL TRAINING (PRIMARY: t=0.50 & TRAIN-FITTED RULE)")
    print("=" * 70)

    meta_cols = (
        [
            "run_id",
            "window_start",
            "window_end",
            "active_fault_count",
            "regime",
            "combo_label",
            "is_pure_full_coverage",
            "mean_active_intensity",
            "is_full_intensity_window",
        ]
        + TARGET_COLUMNS
        + [f"overlap_ms_{f}" for f in FAULT_CLASSES]
        + [f"is_full_coverage_{f}" for f in FAULT_CLASSES]
        + [f"intensity_{f}" for f in FAULT_CLASSES]
    )
    pred_df = test_df[meta_cols].copy()

    trained_artifacts = {}
    threshold_rows = []
    test_summary_rows = []

    print("Fitting stage_threshold_rule on train runs...")
    stage_rule = PerStageThresholdRule().fit(train_df, Y_train)
    test_pred_rule = stage_rule.predict(test_df)
    test_summary_rows.append(
        summarize_predictions("stage_threshold_rule (train-fit)", Y_test, test_pred_rule)
    )
    for idx, fname in enumerate(FAULT_CLASSES):
        pred_df[f"stage_threshold_rule_pred_default_{fname}"] = test_pred_rule[:, idx]
        pred_df[f"stage_threshold_rule_pred_tuned_{fname}"] = test_pred_rule[:, idx]

    trained_artifacts["stage_threshold_rule"] = {
        "model": stage_rule,
        "thresholds": stage_rule.thresholds_,
        "target_columns": TARGET_COLUMNS,
    }

    models = {
        "latency_xgb": (
            MultiOutputClassifier(make_xgb_base()),
            X_train_lat,
            X_val_lat,
            X_test_lat,
        ),
        "rf_multilabel": (
            RandomForestClassifier(
                n_estimators=300,
                random_state=42,
                n_jobs=-1,
            ),
            X_train_q,
            X_val_q,
            X_test_q,
        ),
        "xgb_binary_relevance": (
            MultiOutputClassifier(make_xgb_base()),
            X_train_q,
            X_val_q,
            X_test_q,
        ),
        "xgb_classifier_chain": (
            ClassifierChain(
                make_xgb_base(),
                order=[0, 1, 2, 3, 4],
                random_state=42,
            ),
            X_train_q,
            X_val_q,
            X_test_q,
        ),
    }

    for model_name, (clf, X_tr, X_va, X_te) in models.items():
        print(f"Training {model_name}...")
        clf.fit(X_tr, Y_train)

        val_prob = extract_probabilities(clf, X_va)
        test_prob = extract_probabilities(clf, X_te)

        default_thresh = np.full(len(TARGET_COLUMNS), 0.50)
        tuned_thresh = tune_thresholds(Y_val, val_prob)

        test_pred_default = apply_thresholds(test_prob, default_thresh)
        test_pred_tuned = apply_thresholds(test_prob, tuned_thresh)

        test_summary_rows.append(
            summarize_predictions(f"{model_name} (t=0.50 primary)", Y_test, test_pred_default)
        )
        test_summary_rows.append(
            summarize_predictions(f"{model_name} (val-tuned secondary)", Y_test, test_pred_tuned)
        )

        thresh_record = {"model": model_name}
        for idx, fname in enumerate(FAULT_CLASSES):
            thresh_record[fname] = tuned_thresh[idx]
            pred_df[f"{model_name}_prob_{fname}"] = np.round(test_prob[:, idx], 4)
            pred_df[f"{model_name}_pred_default_{fname}"] = test_pred_default[:, idx]
            pred_df[f"{model_name}_pred_tuned_{fname}"] = test_pred_tuned[:, idx]
        threshold_rows.append(thresh_record)

        trained_artifacts[model_name] = {
            "model": clf,
            "default_thresholds": default_thresh,
            "tuned_thresholds": tuned_thresh,
            "feature_columns": LATENCY_COLUMNS if model_name == "latency_xgb" else queue_cols,
            "target_columns": TARGET_COLUMNS,
        }

    thresh_df = pd.DataFrame(threshold_rows)
    test_summary_df = pd.DataFrame(test_summary_rows)

    joblib.dump(trained_artifacts, MODEL_OUT)
    pred_df.to_csv(PRED_OUT, index=False)
    thresh_df.to_csv(THRESH_OUT, index=False)

    print("\n--- Train-Fitted Per-Stage Queue Mean Thresholds ---")
    for fname, tau in stage_rule.thresholds_.items():
        print(f"  {fname:<22}: >= {tau:.4f} requests")

    print("\n--- Validation-Tuned Probability Thresholds (Secondary) ---")
    print(thresh_df.to_string(index=False))

    print("\n--- Untouched Test Split Performance (Runs 49-60) ---")
    print(test_summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
