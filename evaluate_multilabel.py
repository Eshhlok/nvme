import os
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    hamming_loss,
    jaccard_score,
    precision_score,
    recall_score,
)

os.makedirs("output", exist_ok=True)

PRED_FILE = "output/multilabel_test_predictions.csv"
GROUND_TRUTH_FILE = "output/multilabel_fault_ground_truth.csv"

FAULT_CLASSES = [
    "cpu_contention",
    "pcie_contention",
    "network_congestion",
    "noisy_neighbour",
    "ssd_saturation",
]
TARGET_COLUMNS = [f"y_{f}" for f in FAULT_CLASSES]

MODELS_TO_EVAL = [
    ("latency_xgb", "tuned"),
    ("rf_multilabel", "tuned"),
    ("xgb_binary_relevance", "default"),
    ("xgb_binary_relevance", "tuned"),
    ("xgb_classifier_chain", "default"),
    ("xgb_classifier_chain", "tuned"),
]


def get_pred_matrix(df, model_name, mode):
    cols = [f"{model_name}_pred_{mode}_{f}" for f in FAULT_CLASSES]
    return df[cols].values


def compute_subset_metrics(y_true, y_pred):
    return {
        "windows": len(y_true),
        "macro_f1": round(f1_score(y_true, y_pred, average="macro", zero_division=0), 4),
        "micro_f1": round(f1_score(y_true, y_pred, average="micro", zero_division=0), 4),
        "weighted_f1": round(f1_score(y_true, y_pred, average="weighted", zero_division=0), 4),
        "hamming_loss": round(hamming_loss(y_true, y_pred), 4),
        "exact_match": round(accuracy_score(y_true, y_pred), 4),
        "jaccard_samples": round(
            jaccard_score(y_true, y_pred, average="samples", zero_division=1), 4
        ),
    }


def compute_diagnosis_latency(pred_df, gt_df, model_name, mode):
    """
    Computes diagnosis latency per ground-truth fault episode on test runs:
    elapsed ms from episode start_time to the end of the first window
    overlapping the episode where the classifier predicts y_fault == 1.
    """
    test_runs = sorted(pred_df["run_id"].unique())
    test_gt = gt_df[gt_df["run_id"].isin(test_runs)].copy()

    records = []
    for _, ep in test_gt.iterrows():
        run_id = ep["run_id"]
        fault = ep["fault"]
        ep_start = ep["start_time"]
        ep_end = ep["end_time"]
        regime_tag = "isolated" if ep["block_type"] == "isolated" else "concurrent"

        pred_col = f"{model_name}_pred_{mode}_{fault}"
        run_windows = pred_df[
            (pred_df["run_id"] == run_id)
            & (pred_df["window_end"] > ep_start)
            & (pred_df["window_start"] < ep_end)
        ].sort_values("window_start")

        detected_windows = run_windows[run_windows[pred_col] == 1]

        if len(detected_windows) > 0:
            first_detect_end = detected_windows.iloc[0]["window_end"]
            latency_ms = max(0.0, float(first_detect_end - ep_start))
            detected = 1
        else:
            latency_ms = np.nan
            detected = 0

        records.append({
            "model": f"{model_name} ({mode})",
            "run_id": run_id,
            "episode_id": ep["episode_id"],
            "fault": fault,
            "episode_regime": regime_tag,
            "intensity": ep["intensity"],
            "detected": detected,
            "diagnosis_latency_ms": latency_ms,
        })

    return pd.DataFrame(records)


def main():
    pred_df = pd.read_csv(PRED_FILE)
    gt_df = pd.read_csv(GROUND_TRUTH_FILE)

    Y_true = pred_df[TARGET_COLUMNS].values

    # --------------------------------------------------
    # 1. Overall Test Set Comparison
    # --------------------------------------------------
    overall_rows = []
    for model_name, mode in MODELS_TO_EVAL:
        Y_pred = get_pred_matrix(pred_df, model_name, mode)
        row = {"model": f"{model_name} ({mode})"}
        row.update(compute_subset_metrics(Y_true, Y_pred))
        overall_rows.append(row)

    overall_df = pd.DataFrame(overall_rows)
    overall_df.to_csv("output/multilabel_eval_summary.csv", index=False)

    print("=" * 75)
    print("1. OVERALL TEST SET PERFORMANCE (RUNS 49-60, N=960 WINDOWS)")
    print("=" * 75)
    print(overall_df.to_string(index=False))

    # --------------------------------------------------
    # 2. Regime-Stratified Breakdown
    # --------------------------------------------------
    regimes = [
        ("baseline (0 faults)", pred_df["active_fault_count"] == 0),
        ("isolated (1 fault)", pred_df["active_fault_count"] == 1),
        ("concurrent_all (>=2 faults)", pred_df["active_fault_count"] >= 2),
        ("concurrent_pairs (2 faults)", pred_df["active_fault_count"] == 2),
        ("concurrent_triples (3 faults)", pred_df["active_fault_count"] == 3),
    ]

    regime_rows = []
    for model_name, mode in MODELS_TO_EVAL:
        Y_pred = get_pred_matrix(pred_df, model_name, mode)
        for regime_name, mask in regimes:
            idx = mask.values
            row = {
                "model": f"{model_name} ({mode})",
                "regime": regime_name,
            }
            row.update(compute_subset_metrics(Y_true[idx], Y_pred[idx]))
            regime_rows.append(row)

    regime_df = pd.DataFrame(regime_rows)
    regime_df.to_csv("output/multilabel_regime_breakdown.csv", index=False)

    print("\n" + "=" * 75)
    print("2. REGIME-STRATIFIED PERFORMANCE (ISOLATED VS. CONCURRENT)")
    print("=" * 75)
    print(regime_df.to_string(index=False))

    # --------------------------------------------------
    # 3. Per-Label Precision, Recall, F1 (Isolated vs. Concurrent)
    # --------------------------------------------------
    per_label_rows = []
    eval_slices = [
        ("overall", np.ones(len(pred_df), dtype=bool)),
        ("isolated", (pred_df["active_fault_count"] == 1).values),
        ("concurrent", (pred_df["active_fault_count"] >= 2).values),
    ]

    for model_name, mode in [
        ("rf_multilabel", "tuned"),
        ("xgb_binary_relevance", "tuned"),
        ("xgb_classifier_chain", "tuned"),
    ]:
        Y_pred = get_pred_matrix(pred_df, model_name, mode)
        for slice_name, mask in eval_slices:
            yt = Y_true[mask]
            yp = Y_pred[mask]
            for j, fname in enumerate(FAULT_CLASSES):
                per_label_rows.append({
                    "model": f"{model_name} ({mode})",
                    "slice": slice_name,
                    "fault": fname,
                    "support": int(yt[:, j].sum()),
                    "precision": round(precision_score(yt[:, j], yp[:, j], zero_division=0), 4),
                    "recall": round(recall_score(yt[:, j], yp[:, j], zero_division=0), 4),
                    "f1": round(f1_score(yt[:, j], yp[:, j], zero_division=0), 4),
                })

    per_label_df = pd.DataFrame(per_label_rows)
    per_label_df.to_csv("output/multilabel_per_label_metrics.csv", index=False)

    print("\n" + "=" * 75)
    print("3. PER-LABEL METRICS (ISOLATED VS. CONCURRENT)")
    print("=" * 75)
    print(per_label_df.to_string(index=False))

    # --------------------------------------------------
    # 4. Episode Diagnosis Latency
    # --------------------------------------------------
    latency_records = []
    latency_summary_rows = []

    for model_name, mode in [
        ("rf_multilabel", "tuned"),
        ("xgb_binary_relevance", "tuned"),
        ("xgb_classifier_chain", "tuned"),
    ]:
        ep_df = compute_diagnosis_latency(pred_df, gt_df, model_name, mode)
        latency_records.append(ep_df)

        for slice_name, sub in [
            ("all_episodes", ep_df),
            ("isolated_episodes", ep_df[ep_df["episode_regime"] == "isolated"]),
            ("concurrent_episodes", ep_df[ep_df["episode_regime"] == "concurrent"]),
        ]:
            valid = sub["diagnosis_latency_ms"].dropna()
            latency_summary_rows.append({
                "model": f"{model_name} ({mode})",
                "episode_slice": slice_name,
                "episodes": len(sub),
                "episode_recall": round(sub["detected"].mean(), 4),
                "median_latency_ms": round(float(valid.median()), 2) if len(valid) else np.nan,
                "mean_latency_ms": round(float(valid.mean()), 2) if len(valid) else np.nan,
                "p95_latency_ms": round(float(np.percentile(valid, 95)), 2) if len(valid) else np.nan,
            })

    all_ep_df = pd.concat(latency_records, ignore_index=True)
    lat_summary_df = pd.DataFrame(latency_summary_rows)

    all_ep_df.to_csv("output/multilabel_episode_detections.csv", index=False)
    lat_summary_df.to_csv("output/multilabel_diagnosis_latency.csv", index=False)

    print("\n" + "=" * 75)
    print("4. EPISODE DIAGNOSIS LATENCY (TEST RUNS 49-60)")
    print("=" * 75)
    print(lat_summary_df.to_string(index=False))


if __name__ == "__main__":
    main()